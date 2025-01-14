#include <unistd.h>
#include <thread>
#include <memory>
#include <unordered_map>
#include "tracker.h"

/****************************************************************************************************/
/****************************************************************************************************/
AlbireoTracker* tracker                           = nullptr;
ThreadPool* managed_tp                            = nullptr;
// std::shared_ptr<RequestManager> managed_rm     = nullptr;
RequestManager* managed_rm                        = nullptr;
SamplingParamsManager* managed_sp                 = nullptr;
Scheduler* managed_scheduler                      = nullptr;
OutputProcessor* managed_op                       = nullptr;
Syncer* managed_syncer                            = nullptr;
/****************************************************************************************************/
/****************************************************************************************************/

void init(bool is_root) {
    if (tracker == nullptr) {
        tracker = new AlbireoTracker(is_root);
    }
}

void stop() {
    albireo_delete_ptr(tracker);
}

AlbireoTracker::AlbireoTracker(bool is_root) {
#ifdef ENABLE_DEBUG
    printf("Initializing AlbireoTracker ...\n");
#endif
#ifdef USE_SHM
    // this->_next_sp_id      = 0;
    this->shm_name_        = SHM_NAME_BOOST;
    this->shm_size_        = SHM_SIZE_BOOST;
    // Clean the old shared memory if exists, and then create a new one
    if (is_root)
        printf("Creating a new shared memory named %s with size %lu MB\n", this->shm_name_.c_str(), this->shm_size_ >> 20UL);
    this->shm_base_         = shm_create(this->shm_name_, this->shm_size_, is_root);
#endif
    managed_op             = nullptr;
    managed_scheduler      = nullptr;
    managed_tp             = is_root ? new ThreadPool(4, 0) : nullptr;
    managed_syncer         = is_root ? new Syncer() : nullptr;
    managed_sp             = new SamplingParamsManager(
#ifdef USE_SHM
        &this->shm_base_
#endif
    );
    managed_rm             = new RequestManager(
#ifdef USE_SHM
        &this->shm_base_
#endif
    );
}

AlbireoTracker::~AlbireoTracker() {
    pybind11::gil_scoped_acquire acquire;
    printf("Freeing AlbireoTracker ...\n");
    if (managed_syncer != nullptr) {
        managed_syncer->stop();
    }
    if (managed_scheduler->state_transition(STATE_WORKING, STATE_DONE)) {
        printf("Stopping asynchronous scheduling ...\n");
    } else {
        printf("Failed to stop asynchronous scheduling\n");
    }
    albireo_delete_ptr(managed_op);
    albireo_delete_ptr(managed_scheduler);
    albireo_delete_ptr(managed_tp);

#ifdef USE_SHM
    shm_delete(this->shm_name_);
#endif
    albireo_delete_ptr(managed_rm);
    albireo_delete_ptr(managed_sp);
    albireo_delete_ptr(managed_syncer);
}

#ifdef USE_SHM
void SequenceGroupToSampleToShm(
    int sgs_id, int sp_id, int seq_len, int query_len, bool is_prompt, 
    std::vector<int>& seq_ids,
    std::vector<int>& prompt_logprob_indices,
    std::vector<int>& sample_indices,
    std::unordered_map<int, SequenceData*>& seq_data
) {
    if (managed_scheduler != nullptr) {
        std::lock_guard<std::mutex> lock(managed_scheduler->mtx_);
        return tracker->sequence_group_to_sample_to_shm(
            sgs_id, sp_id, seq_len, query_len, is_prompt, seq_ids, prompt_logprob_indices, sample_indices, seq_data
        );
    } else {
        return tracker->sequence_group_to_sample_to_shm(
            sgs_id, sp_id, seq_len, query_len, is_prompt, seq_ids, prompt_logprob_indices, sample_indices, seq_data
        );
    }
}

std::pair<std::deque<SequenceGroupToSample*>, std::deque<std::unordered_map<int, SequenceData*>>> 
SequenceGroupToSampleFromShm(int shm_id_begin, int shm_id_end) {
    // On non-root rank, tracker does not exist.
    auto shm = shm_open_only(SHM_NAME_BOOST);
    std::deque<SequenceGroupToSample*> seq_group_to_sample_list;
    std::deque<std::unordered_map<int, SequenceData*>> seq_data_list;
    for (int shm_id = shm_id_begin; shm_id < shm_id_end; shm_id++) {
        std::string name = "sgs_" + std::to_string(shm_id);
        SequenceGroupToSampleShm* sgs_ = shm.find<SequenceGroupToSampleShm>(name.c_str()).first;
        SequenceGroupToSample* sgs = new SequenceGroupToSample(sgs_);
        seq_group_to_sample_list.emplace_back(sgs);

        std::unordered_map<int, SequenceData*> seq_data;
        for (auto seq_id: sgs->seq_ids) {
            auto sd = new SequenceData(seq_id, &shm);
            seq_data[seq_id] = sd;
        }
        seq_data_list.emplace_back(seq_data);
    }
    return std::make_pair(seq_group_to_sample_list, seq_data_list);
}
#endif

bool is_finished(SequenceStatus status) {
    return status > SequenceStatus::SWAPPED;
}

std::string get_finished_reason(SequenceStatus status) {
    std::string reason("");
    return reason;
}

bool scheduled() {
    return managed_scheduler->scheduled();
}

void start_scheduler() {
    auto& scheduler = managed_scheduler;
    if (scheduler->state_equal(STATE_WORKING) == false) {
        if (scheduler->state_equal(STATE_READY) == false) {
            throw std::runtime_error("Scheduler has not been assigned to the thread pool");
        }
        scheduler->state_transition(STATE_READY, STATE_WORKING);
    }
}

std::tuple<std::deque<SequenceGroupMetadata*>, SchedulerOutputs*, bool> pull() {
    auto& scheduler = managed_scheduler;
    // if (has_request) {
    //     scheduler->advance();
    // }
    while (unlikely(!scheduler->scheduled())) {
        if (scheduler->state_equal(STATE_WORKING) == false) {
            if (scheduler->state_equal(STATE_READY) == false) {
                throw std::runtime_error("Scheduler has not been assigned to the thread pool");
            }
            scheduler->state_transition(STATE_READY, STATE_WORKING);
        }
        usleep(1);
    }
    return scheduler->pull();
}