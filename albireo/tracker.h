#pragma once
#ifndef _ALBIREO_TRACKER_H_
#define _ALBIREO_TRACKER_H_

#include "util.h"
#include "comm.h"
#include "sampler.h"
#include "block_manager.h"
#include "sequence.h"
#include "scheduler.h"
#include "output_processor.h"
#include "thread_pool.h"

/**
 * @brief Initialize the albireo module.
 * 
 * @param is_root Is the process root rank?
 *                True: Allocate shared memory;
 *                False: Skip initializing thread pool, shared memory and other resources
 */
void init(bool is_root);
/**
 * @brief Release all resources.
 * 
 */
void stop();

bool is_finished(SequenceStatus status);
/**
 * @brief Is there any unread scheduling result?
 * 
 * @return true 
 * @return false 
 */
bool scheduled();

void start_scheduler();

std::string get_finished_reason(SequenceStatus status);

std::tuple<std::deque<SequenceGroupMetadata*>, SchedulerOutputs*, bool> pull();

struct SequenceGroupToSampleShm {
    bool is_prompt = false;
    int seq_len    = -1;
    int query_len  = -1;
    int sp_id      = -1;
    deque_int seq_ids;
    deque_int prompt_logprob_indices;
    deque_int sample_indices;

    SequenceGroupToSampleShm(const allocator_int& alloc):
        seq_ids(alloc),
        prompt_logprob_indices(alloc),
        sample_indices(alloc) {
    }

    void reinit(
        bool is_prompt_, int seq_len_, int query_len_, int sp_id_,
        std::vector<int>& seq_ids_, std::vector<int>& prompt_logprob_indices_, std::vector<int>& sample_indices_,
        std::unordered_map<int, SequenceData*>& seq_data,
        bip::managed_shared_memory* shm) {
        is_prompt = is_prompt_;
        seq_len = seq_len_;
        query_len = query_len_;
        sp_id = sp_id_;
        seq_ids.clear();
        prompt_logprob_indices.clear();
        sample_indices.clear();
        seq_ids.insert(seq_ids.end(), seq_ids_.begin(), seq_ids_.end());
        prompt_logprob_indices.insert(prompt_logprob_indices.end(), prompt_logprob_indices_.begin(), prompt_logprob_indices_.end());
        sample_indices.insert(sample_indices.end(), sample_indices_.begin(), sample_indices_.end());

        for (auto it = seq_data.begin(); it != seq_data.end(); ++it) {
            it->second->to_shm(it->first, shm);
        }
    }

    std::vector<int> get_seq_ids() {
        std::vector<int> ret;
        ret.resize(seq_ids.size());
        std::copy(seq_ids.begin(), seq_ids.end(), ret.begin());
        return ret;
    }

    std::vector<int> get_prompt_logprob_indices() {
        std::vector<int> ret;
        ret.resize(prompt_logprob_indices.size());
        std::copy(prompt_logprob_indices.begin(), prompt_logprob_indices.end(), ret.begin());
        return ret;
    }

    std::vector<int> get_sample_indices() {
        std::vector<int> ret;
        ret.resize(sample_indices.size());
        std::copy(sample_indices.begin(), sample_indices.end(), ret.begin());
        return ret;
    }

    std::string to_string() {
        std::stringstream ss;
        ss << "SequenceGroupToSampleShm(" 
           << this->is_prompt << ", "
           << this->seq_len << ", "
           << this->query_len << ", "
           << this->sp_id << ", "
           << "len_seqs=" << this->seq_ids.size() << ", "
           << "len_prompt_indices=" << this->prompt_logprob_indices.size() << ", "
           << "len_sample_indices=" << this->sample_indices.size() << ")"; 
        return ss.str();
    }
};

struct SequenceGroupToSample {
    bool is_prompt = false;
    int seq_len    = -1;
    int query_len  = -1;
    int sp_id      = -1;
    std::deque<int> seq_ids;
    std::deque<int> prompt_logprob_indices;
    std::deque<int> sample_indices;

    SequenceGroupToSample(SequenceGroupToSampleShm* other) {
        this->is_prompt = other->is_prompt;
        this->seq_len   = other->seq_len;
        this->query_len = other->query_len;
        this->sp_id     = other->sp_id;
        this->seq_ids.insert(this->seq_ids.end(), other->seq_ids.begin(), other->seq_ids.end());
        this->prompt_logprob_indices.insert(this->prompt_logprob_indices.end(), other->prompt_logprob_indices.begin(), other->prompt_logprob_indices.end());
        this->sample_indices.insert(this->sample_indices.end(), other->sample_indices.begin(), other->sample_indices.end());
    }

    std::string to_string() {
        std::stringstream ss;
        ss << "SequenceGroupToSampleShm(" 
           << this->is_prompt << ", "
           << this->seq_len << ", "
           << this->query_len << ", "
           << this->sp_id << ", "
           << "len_seqs=" << this->seq_ids.size() << ", "
           << "len_prompt_indices=" << this->prompt_logprob_indices.size() << ", "
           << "len_sample_indices=" << this->sample_indices.size() << ")"; 
        return ss.str();
    }
};

class AlbireoTracker {
public:
    AlbireoTracker(bool is_root);
    ~AlbireoTracker();

#ifdef USE_SHM
    void sequence_group_to_sample_to_shm(
        int sgs_id, int sp_id, int seq_len, int query_len, bool is_prompt, 
        std::vector<int>& seq_ids,
        std::vector<int>& prompt_logprob_indices,
        std::vector<int>& sample_indices,
        std::unordered_map<int, SequenceData*>& seq_data
    ) {
        managed_sp->to_shm(sp_id);
        if (sgs_id < (int) this->_seq_group_to_sample.size()) {
            this->_seq_group_to_sample[sgs_id]->reinit(
                is_prompt, seq_len, query_len, sp_id, seq_ids, prompt_logprob_indices, sample_indices, seq_data, &this->shm_base_
            );
        } else {
            if (sgs_id > (int) this->_seq_group_to_sample.size()) {
                throw std::runtime_error("sgs_id > this->_seq_group_to_sample.size()");
            }
            allocator_int alloc(this->shm_base_.get_segment_manager());
            std::string name = "sgs_" + std::to_string(sgs_id);
            this->_seq_group_to_sample.emplace_back(
                this->shm_base_.construct<SequenceGroupToSampleShm>(name.c_str())(alloc)
            );
            this->_seq_group_to_sample[sgs_id]->reinit(
                is_prompt, seq_len, query_len, sp_id, seq_ids, prompt_logprob_indices, sample_indices, seq_data, &this->shm_base_
            );
        }
    }
#endif

private:
#ifdef USE_SHM
    std::deque<SequenceGroupToSampleShm*> _seq_group_to_sample;
    std::string                shm_name_;
    size_t                     shm_size_;
    bip::managed_shared_memory shm_base_;
#endif
};

#ifdef USE_SHM
void SequenceGroupToSampleToShm(
    int sgs_id, int sp_id, int seq_len, int query_len, bool is_prompt, 
    std::vector<int>& seq_ids,
    std::vector<int>& prompt_logprob_indices,
    std::vector<int>& sample_indices,
    std::unordered_map<int, SequenceData*>& seq_data);

std::pair<std::deque<SequenceGroupToSample*>, std::deque<std::unordered_map<int, SequenceData*>>> 
SequenceGroupToSampleFromShm(int shm_id_begin, int shm_id_end);
#endif

#endif
