#ifndef _ALBIREO_SCHEDULER_
#define _ALBIREO_SCHEDULER_
#pragma once

#include <set>
#include <list>
#include <deque>
#include <atomic>
#include <vector>
#include <string>
#include <chrono>
#include <sstream>
#include <utility>
#include <functional>
#include <unordered_map>
#include <pybind11/stl.h>

#include "util.h"
#include "comm.h"
#include "thread_pool.h"
#include "sampler.h"
#include "block_manager.h"
#include "sequence.h"

namespace py = pybind11;


#define STATE_IDLE    0  // Scheduler is initialized, but not added to the thread pool to perform scheduling
#define STATE_READY   1  // The scheduler is ready to run on a dedicated thread 
#define STATE_WORKING 2  // The scheduler is performing the scheduling in a infinite loop
#define STATE_DONE    3  // The scheduler quits the scheduling loop and will be freed
inline std::string scheduler_state(int state) {
    if (state == STATE_IDLE) {
        return "STATE_IDLE";
    } else if (state == STATE_READY) {
        return "STATE_READY";
    } else if (state == STATE_WORKING) {
        return "STATE_WORKING";
    } else if (state == STATE_DONE) {
        return "STATE_DONE";
    } else {
        return "STATE_UNKNOWN";
    }
}

enum class PreemptionMode {
    SWAP        = 1,     // The key-value cache will be swapped to CPU memory when a reqeust is preempted 
    RECOMPUTE   = 2,     // When a request is preempted, it will be recomputed when it is scheduled in at next time
    UNSPECIFIED = 3
};

/**
 * @brief Cache configuration.
 *        An incomplete copy of the real cache configuratoin. 
 *        Just contains the necessary fields for scheduling.
 * 
 */
struct CacheConfig {
    int block_size;      // Number of tokens in a block, not bytes
    int num_gpu_blocks;
    int num_cpu_blocks;
    // double gpu_memory_utilization;
    // double swap_space;
    // std::string cache_dtype;
    // int num_gpu_blocks_override;
    int sliding_window;
    bool enable_prefix_caching;
    // double cpu_offload_gb;

    std::string to_string() {
        std::stringstream ss;
        ss << "Cache Config: bsize=" << this->block_size  
           << " window="             << this->sliding_window
           << " prefix_caching="     << this->enable_prefix_caching
           << " gblocks="            << this->num_gpu_blocks
           << " cblocks="            << this->num_cpu_blocks;
        return ss.str();
    }
};


/**
 * @brief Original scheduler configuration. Some fields are ignored in the asynchronous scheduling.
 * 
 */
struct SchedulerConfig {
    bool use_v2_block_manager_;
    bool chunked_prefill_enabled;
    bool embedding_mode;
    bool send_delta_data;
    int max_num_batched_tokens;
    int max_num_seqs;
    int max_model_len;
    int num_scheduler_steps;
    int num_lookahead_slots;
    double delay_factor;
    PreemptionMode preemption_mode;

    std::string to_string() {
        std::stringstream ss;
        ss << "SchedulerConfig: tokens=" << this->max_num_batched_tokens 
           << ", seqs="                  << this->max_num_seqs 
           << ", len="                   << this->max_model_len 
           << ", v2="                    << this->use_v2_block_manager_
           << ", slots="                 << this->num_lookahead_slots 
           << ", factor="                << this->delay_factor
           << ", chunked="               << this->chunked_prefill_enabled
           << ", embedding="             << this->embedding_mode
           << ", preemption="            << (this->preemption_mode == PreemptionMode::RECOMPUTE ? "recompute" : "swap")
           << ", steps="                 << this->num_scheduler_steps
           << ", delta="                 << this->send_delta_data;
        return ss.str();
    }
};


/**
 * @brief Budget for each round of the scheduling. 
 * 
 */
struct SchedulingBudget {
public:
    SchedulingBudget() {
        this->reinit(0, 0);
    }

    SchedulingBudget(int token_budget, int max_num_seqs) {
        this->reinit(token_budget, max_num_seqs);
    }

    /**
     * @brief Re-initialize the scheduling budget. Should be called at the beginning of each round of scheduling.
     * 
     * @param token_budget Max number of allowed tokens
     * @param max_num_seqs Max number of allowed seqeunces
     */
    void reinit(int token_budget, int max_num_seqs) {
        this->token_budget        = token_budget;
        this->max_num_seqs        = max_num_seqs;
        this->_num_batched_tokens = 0;
        this->_num_curr_seqs      = 0;
        this->_request_ids_num_batched_tokens.clear();
        this->_request_ids_num_curr_seqs.clear();
    }

    inline bool can_schedule(int num_new_tokens, int num_new_seqs) {
        return (this->_num_batched_tokens + num_new_tokens <= this->token_budget) &&
               (this->_num_curr_seqs + num_new_seqs <= this->max_num_seqs);
    }

    inline int remaining_token_budget() {
        return this->token_budget - this->_num_batched_tokens;
    }

    inline void add_num_batched_tokens(std::string& req_id, int num_batched_tokens) {
        if (this->_request_ids_num_batched_tokens.find(req_id) != 
            this->_request_ids_num_batched_tokens.end()) {
            return;
        }
        this->_request_ids_num_batched_tokens.insert(req_id);
        this->_num_batched_tokens += num_batched_tokens;
    }

    inline void subtract_num_batched_tokens(std::string& req_id, int num_batched_tokens) {
        auto it = this->_request_ids_num_batched_tokens.find(req_id);
        if (it != this->_request_ids_num_batched_tokens.end()) {
            this->_request_ids_num_batched_tokens.erase(it);
            this->_num_batched_tokens -= num_batched_tokens;
        }
    }

    inline void add_num_seqs(std::string& req_id, int num_seqs) {
        if (this->_request_ids_num_curr_seqs.find(req_id) != 
            this->_request_ids_num_curr_seqs.end()) {
            return;
        }
        this->_request_ids_num_curr_seqs.insert(req_id);
        this->_num_curr_seqs += num_seqs;
    }

    inline void subtract_num_seqs(std::string& req_id, int num_seqs) {
        auto it = this->_request_ids_num_curr_seqs.find(req_id);
        if (it != this->_request_ids_num_curr_seqs.end()) {
            this->_request_ids_num_curr_seqs.erase(it);
            this->_num_curr_seqs -= num_seqs;
        }
    }

    inline int num_batched_tokens() {
        return this->_num_batched_tokens;
    }

    inline int num_curr_seqs() {
        return this->_num_curr_seqs;
    }

    std::string to_string() {
        std::stringstream ss;
        ss << "Scheduling Budget: tokens=[" << _num_batched_tokens << "/" << token_budget << "] seqs=["
           << _num_curr_seqs << "/" << max_num_seqs << "]";
        return ss.str();
    }

private:
    int token_budget;
    int max_num_seqs;
    int _num_batched_tokens;
    int _num_curr_seqs;
    std::set<std::string> _request_ids_num_batched_tokens;
    std::set<std::string> _request_ids_num_curr_seqs;
};


/**
 * @brief A simple wrapper for the sequence group
 * 
 */
struct ScheduledSequenceGroup {
public:
    ScheduledSequenceGroup() {}
    /**
     * @brief Construct a new Scheduled Sequence Group object
     * 
     * @param sg               Scheduled sequence group
     * @param token_chunk_size How many tokens will be computed:
     *                         In the prefill stage, the field is set to the length of the prompt 
     *                         if `chunked_prefill_enabled` is enabled. Otherwise, it is set to the chunk size.
     *                         In the decode stage, = 1.
     *                         
     */
    ScheduledSequenceGroup(SequenceGroup* sg, int token_chunk_size) {
        this->sg = sg;
        this->token_chunk_size = token_chunk_size;
    }
public:
    SequenceGroup* sg    = nullptr;
    int token_chunk_size = 0;
};


/**
 * @brief Scheduling outputs. 
 * 
 */
struct SchedulerOutputs {
public:
    /**
     * @brief The cost of allocating a scheduling outputs object is expensive. 
     *        Thus, reusing an exising object is a better choice.
     * 
     */
    void clear() {
        scheduled_seq_groups.clear();
        blocks_to_swap_in.clear();
        blocks_to_swap_out.clear();
        blocks_to_copy.clear();
        ignored_seq_groups.clear();
        num_prefill_groups  = 0;
        num_batched_tokens  = 0;
        running_queue_size  = 0;
        preempted           = 0;
        num_lookahead_slots = 0;
        num_loras           = 0;
        num_prompt_adpters  = 0;
        idx_input_tokens    = -1;
        input_tokens        = nullptr;
        scheduled_size_with_padding = 0;
        input_tokens_filled = false;
    }

    int len_scheduled_seq_groups() { 
        return scheduled_seq_groups.size(); 
    }
    int len_blocks_to_swap_in() { 
        return blocks_to_swap_in.size();    
    }
    int len_blocks_to_swap_out() { 
        return blocks_to_swap_out.size();   
    }
    int len_blocks_to_copy() { 
        return blocks_to_copy.size();       
    }
    int len_ignored_seq_groups() { 
        return ignored_seq_groups.size();   
    }

    std::deque<ScheduledSequenceGroup> get_scheduled_seq_groups() { 
        return scheduled_seq_groups; 
    }
    std::deque<SequenceGroup*> get_ignored_seq_groups() { 
        return ignored_seq_groups;   
    }
    std::deque<std::pair<int, int>> get_blocks_to_swap_in() { 
        return blocks_to_swap_in;    
    }
    std::deque<std::pair<int, int>> get_blocks_to_swap_out() { 
        return blocks_to_swap_out;   
    }
    std::deque<std::pair<int, int>> get_blocks_to_copy() { 
        return blocks_to_copy;       
    }

    bool is_empty() {
        return (scheduled_seq_groups.empty() &&
                blocks_to_swap_in.empty()    &&
                blocks_to_swap_out.empty()   &&
                blocks_to_copy.empty());
    }

public:
    std::deque<ScheduledSequenceGroup> scheduled_seq_groups;
    std::deque<std::pair<int, int>> blocks_to_swap_in;
    std::deque<std::pair<int, int>> blocks_to_swap_out;
    std::deque<std::pair<int, int>> blocks_to_copy;
    std::deque<SequenceGroup*> ignored_seq_groups;
    int num_prefill_groups  = 0;
    int num_batched_tokens  = 0;
    int running_queue_size  = 0;
    int preempted           = 0;
    int num_lookahead_slots = 0;
    int num_loras           = 0;
    int num_prompt_adpters  = 0;
    int idx_input_tokens    = -1;
    int scheduled_size_with_padding = 0;
    volatile bool input_tokens_filled = false;
    bool in_prefill_mode    = true;
    int* input_tokens       = nullptr;
    std::mutex mtx;
};


/**
 * @brief Scheduling output from the running queue.
 *        Currently, there three queues in the scheduler:
 *            running queue: sequence groups that running in the GPU
 *            swapped queue: sequence groups that are preempted
 *            waiting queue: new requests that are not processed
 * 
 */
struct SchedulerRunningOutputs {
public: 
    void clear() {
        decode_seq_groups.clear();
        prefill_seq_groups.clear();
        preempted.clear();
        swapped_out.clear();
        blocks_to_swap_out.clear();
        blocks_to_copy.clear();
        decode_seq_groups_list.clear();
        prefill_seq_groups_list.clear();
        num_lookahead_slots = 0;
    }

public:
    std::deque<ScheduledSequenceGroup> decode_seq_groups;
    std::deque<ScheduledSequenceGroup> prefill_seq_groups;
    std::deque<SequenceGroup*> preempted;
    std::deque<SequenceGroup*> swapped_out;
    std::deque<std::pair<int, int>> blocks_to_swap_out;
    std::deque<std::pair<int, int>> blocks_to_copy;
    std::deque<SequenceGroup*> decode_seq_groups_list;
    std::deque<SequenceGroup*> prefill_seq_groups_list;
    int num_lookahead_slots = 0;
};


/**
 * @brief Scheduling output from the swapped queue
 * 
 */
struct SchedulerSwappedInOutputs {
public:
    void clear() {
        decode_seq_groups.clear();
        prefill_seq_groups.clear();
        blocks_to_swap_in.clear();
        blocks_to_copy.clear();
        infeasible_seq_groups.clear();
        num_lookahead_slots = 0;
    }

public:
    std::deque<ScheduledSequenceGroup> decode_seq_groups;
    std::deque<ScheduledSequenceGroup> prefill_seq_groups;
    std::deque<std::pair<int, int>> blocks_to_swap_in;
    std::deque<std::pair<int, int>> blocks_to_copy;
    std::deque<SequenceGroup*> infeasible_seq_groups;
    int num_lookahead_slots = 0;
};


/**
 * @brief Scheduling output from the waiting queue
 * 
 */
struct SchedulerPrefillOutputs {
public:   
    void clear() {
        seq_groups.clear();
        ignored_seq_groups.clear();
        num_lookahead_slots = 0;
    }
public:
    std::deque<ScheduledSequenceGroup> seq_groups;
    std::deque<SequenceGroup*> ignored_seq_groups;
    int num_lookahead_slots;
};


/**
 * @brief Object cache for the scheduler.
 * 
 */
struct SchedulerCache {
public: 
    int step_async;
    int _step_async;
    std::atomic<int> step_sche;
    std::atomic<int> step_read;
    std::atomic<int> step_exec;
    std::atomic<int> step_output;
    SchedulerRunningOutputs**   _running_outputs;
    SchedulerSwappedInOutputs** _swapped_in_outputs;
    SchedulerPrefillOutputs**   _prefill_outputs;
    SchedulerOutputs**          _outputs;

    std::vector<std::deque<SequenceGroupMetadata*>> seq_group_metadata_list;
    std::deque<SequenceGroupMetadata*>   _sgm_cache;

public:
    SchedulerCache(int async): step_sche(0), step_read(0), step_exec(0), step_output(0) {
        step_async          = async;
        _step_async         = async+2;
        _running_outputs    = new SchedulerRunningOutputs*[_step_async];
        _swapped_in_outputs = new SchedulerSwappedInOutputs*[_step_async];
        _prefill_outputs    = new SchedulerPrefillOutputs*[_step_async];
        _outputs            = new SchedulerOutputs*[_step_async];

        for (int i = 0; i < _step_async; i++) {
            _running_outputs[i]    = new SchedulerRunningOutputs();
            _swapped_in_outputs[i] = new SchedulerSwappedInOutputs();
            _prefill_outputs[i]    = new SchedulerPrefillOutputs();
            _outputs[i]            = new SchedulerOutputs();
            seq_group_metadata_list.push_back(std::deque<SequenceGroupMetadata*>());
        }
        for (int i = 0; i < 1024; i++) {
            _sgm_cache.push_back(new SequenceGroupMetadata());
        }
    }
    ~SchedulerCache() {
        for (int i = 0; i < _step_async; i++) {
            albireo_delete_ptr(this->_running_outputs[i]);
            albireo_delete_ptr(this->_swapped_in_outputs[i]);
            albireo_delete_ptr(this->_prefill_outputs[i]);
            albireo_delete_ptr(this->_outputs[i]);
        }

        albireo_delete_arr(_running_outputs);
        albireo_delete_arr(_swapped_in_outputs);
        albireo_delete_arr(_prefill_outputs);
        albireo_delete_arr(_outputs);
    }


    inline void advance_sche() { step_sche++; }
    inline void advance_exec() { step_exec++; }
    inline void advance_output() { step_output++; }
    inline bool can_schedule() {
        return step_sche < step_exec + step_async;
    }
    inline bool output_finished(int exec) {
        return step_output == exec;
    }

    SchedulerRunningOutputs*& get_running_outputs() { 
        return _running_outputs[step_sche % _step_async]; 
    }
    SchedulerSwappedInOutputs*& get_swapped_outputs() { 
        return _swapped_in_outputs[step_sche % _step_async]; 
    }
    SchedulerPrefillOutputs*& get_prefill_outputs() { 
        return _prefill_outputs[step_sche % _step_async]; 
    }
    SchedulerOutputs*& get_outputs() { 
        return _outputs[step_sche % _step_async]; 
    }

    std::deque<SequenceGroupMetadata*>& get_seq_group_metadata_list() { 
        return seq_group_metadata_list[step_sche % _step_async]; 
    }

    SchedulerOutputs*& pull_outputs_read() { 
        return _outputs[step_read % _step_async]; 
    }
    std::deque<SequenceGroupMetadata*>& pull_seq_group_metadata_list_read() { 
        return seq_group_metadata_list[step_read % _step_async]; 
    }
    SchedulerOutputs*& pull_outputs_exec() { 
        return _outputs[step_exec % _step_async]; 
    }
    SchedulerOutputs*& pull_outputs_exec(int exec) { 
        return _outputs[exec % _step_async]; 
    }
    std::deque<SequenceGroupMetadata*>& pull_seq_group_metadata_list_exec() { 
        return seq_group_metadata_list[step_exec % _step_async]; 
    }

    SequenceGroupMetadata* alloc_sgm() {
        if (_sgm_cache.size() > 0) {
            auto ret = _sgm_cache.front();
            _sgm_cache.pop_front();
            return ret;
        } else {
            auto ret = new SequenceGroupMetadata();
            return ret;
        }
    }
    void free_sgm(std::deque<SequenceGroupMetadata*>& sgm_list) {
        _sgm_cache.insert(_sgm_cache.end(), sgm_list.begin(), sgm_list.end());
    }
}; 

class InputTokensCache {
public:
    void init(std::vector<void*>& ptr, int batch_size, int copy_per_batch) {
        data_ptrs_.resize(batch_size * copy_per_batch);
        for (int i = 0; i < batch_size * copy_per_batch; i++) {
            data_ptrs_[i] = (int*) ptr[i];
        }

        indexes_.resize(batch_size, 0);

        batch_ = batch_size;
        copy_ = copy_per_batch;
    }

    std::pair<int*, int> alloc(size_t size) {
        size = size - 1;
        int col = indexes_[size] % copy_;
        int loc = ((int) size) * copy_ + col;
        indexes_[size] = indexes_[size] + 1;
        int* ret = data_ptrs_[loc];
        return std::make_pair(ret, loc);
    }

private:
    int batch_;
    int copy_;
    std::vector<int> indexes_;
    std::vector<int*> data_ptrs_;
};

#ifndef seq_group_metadata_builder
#define seq_group_metadata_builder               \
do {                                             \
    new SequenceGroupMetadata();                 \
} while (0)
#endif

#ifndef scheduler_running_outputs_builder
#define scheduler_running_outputs_builder()      \
do {                                             \
    new SchedulerRunningOutputs();               \
} while (0)
#endif

#ifndef scheduled_seq_group_builder
#define scheduled_seq_group_builder()            \
do {                                             \
    ScheduledSequenceGroup();                    \
} while (0)
#endif

/**
 * @brief Asynchronous scheduler
 * 
 */
class Scheduler {
public:
    Scheduler(
        py::object& scheduler_config,
        py::object& cache_config,
        py::object& lora_config,
        int step_async,
        int pipeline_parallel_size,
        py::object& output_proc_callback
    );

    ~Scheduler();

    /**
     * @brief Get the representation of an object
     * 
     * @return std::string 
     */
    std::string to_string();

    inline int  next_cache_id()                                     { return (this->cache_id + 1) % this->num_cache_iters; }
    inline bool lora_enabled()                                      { return !this->_lora_config.is_none(); }
    inline int  num_decoding_tokens_per_seq()                       { return 1; }
    void add_seq_group(SequenceGroup* seq_group);

    // Used in the non-preempted cases
    SchedulerRunningOutputs*   _schedule_running(bool enabe_chunking=false);
    SchedulerSwappedInOutputs* _schedule_swapped(bool enable_chunking=false);
    SchedulerPrefillOutputs*   _schedule_prefills(bool enable_chunking=false);
    SchedulerOutputs*          _schedule_default();
    /**
     * @brief Is a meaningful scheduling completed?
     * 
     * @return true  When there are pending requests and the budget is sufficient.
     * @return false Otherwise
     */
    bool                       schedule();
    void                       filter();
    // std::tuple<std::deque<SequenceGroupMetadata*>, SchedulerOutputs*, bool> schedule();

    // void abort_seq_group(std::string& request_id);
    void abort_seq_group(std::set<std::string>& reqeust_ids);
    /**
     * @brief Is there any unfinished request in running/waiting/swapped
     * 
     * @return true 
     * @return false 
     */
    bool has_unfinished_seqs();
    inline int get_num_unfinished_seq_groups() {
        return running.size() + waiting.size() + swapped.size();
    }
    inline double get_prefix_hit_rate() {
        return 0;
    }
    inline int _get_num_lookahead_slots(bool is_prefill) {
        if (is_prefill) {
            return 0;
        }
        return this->scheduler_config.num_lookahead_slots;
    }
    /**
     * @brief Get the and reset finished requests ids object
     * 
     * @return std::deque<std::string> 
     */
    std::deque<std::string> get_and_reset_finished_requests_ids();
    int _get_num_new_tokens(SequenceGroup* sg, SequenceStatus status, bool enable_chunking);
    inline int _get_prompt_limit(SequenceGroup* sg) {
        int prompt_limit = 0;
        if (this->scheduler_config.chunked_prefill_enabled == false) {
            prompt_limit = std::min(this->scheduler_config.max_model_len, this->scheduler_config.max_num_batched_tokens);
        } else {
            prompt_limit = this->scheduler_config.max_model_len;
        }
        // TODO
        return prompt_limit;
    }

    inline bool scheduled() {
        return this->scheduler_cache_->step_read < this->scheduler_cache_->step_sche;
    }

    inline bool can_schedule() {
        return this->state_equal(STATE_WORKING) && 
               this->scheduler_cache_->can_schedule();
    }

    inline std::tuple<std::deque<SequenceGroupMetadata*>, SchedulerOutputs*, bool> pull_exec() {
        auto ret = std::make_tuple(
            this->scheduler_cache_->pull_seq_group_metadata_list_exec(),
            this->scheduler_cache_->pull_outputs_exec(),
            false
        );
        return ret;
    }

    inline std::tuple<std::deque<SequenceGroupMetadata*>, SchedulerOutputs*, bool> pull() {
        auto ret = std::make_tuple(
            this->scheduler_cache_->pull_seq_group_metadata_list_read(),
            this->scheduler_cache_->pull_outputs_read(),
            false
        );
        this->scheduler_cache_->step_read++;
        // this->reset_state_for_recompute();
        return ret;
    }

    inline void advance() {
        this->scheduler_cache_->advance_exec();
    }

    inline void advance_sampled_tokens() {
        this->scheduler_cache_->advance_output();
    }
    
    inline bool _allow_async_output_proc(SequenceGroup* sg) {
        // TODO
        return false;
    }
    inline bool _passed_delay(double now) {
        auto curr_time = std::chrono::system_clock::now(); 
        auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
                            curr_time - prev_time)
                            .count();
        return elapsed_time >= 0;
    }
    inline void fork_seq(Sequence* parent, Sequence* child) {
        this->block_manager_->fork(parent, child);
    }
    /**
     * @brief Free a sequence group from a block table
     * 
     * @param seq 
     */
    inline void free_seq(Sequence* seq) {
        this->block_manager_->free(seq);
    }
    inline int max_model_len() {
        return this->scheduler_config.max_model_len;
    }
    void _free_finished_seqs(SequenceGroup* sg);
    void free_finished_seq_groups();
    void _append_slots(SequenceGroup* sg, std::deque<std::pair<int, int>>& blocks_to_copy);

    /**
     * @brief Get the last token id of scheduled sequence groups in the last round of scheduling
     * 
     * @return std::vector<int> 
     */
    void get_last_token_ids(int exec);

    /**
     * @brief A simple wrapper of _preempt_by_recompute and _preempt_by_swap.
     * 
     * @param sg Preempted sequence group
     * @param blocks_to_swap_out Cache blocks that will be swapped out
     * @param preemption_mode recompute or swap (ignored, will use the mode defined in the scheduler config)
     * @return PreemptionMode 
     */
    PreemptionMode _preempt(
        SequenceGroup* sg, 
        std::deque<std::pair<int, int>>& blocks_to_swap_out, 
        PreemptionMode preemption_mode=PreemptionMode::RECOMPUTE
    );

    void set_inflight(SequenceGroup* sg, int num_inflight);

    // State Management
    /**
     * @brief State transition from the source state to the destination state
     * 
     * @param src source state
     * @param dst destination state
     * @return true 
     * @return false 
     */
    bool state_transition(int src, int dst);
    /**
     * @brief Check whether the scheduler is in the given state
     * 
     * @param expected Expected state
     * @return true 
     * @return false 
     */
    bool state_equal(int expected);

    std::pair<int, int> curr_round();

    void register_input_cache(std::vector<void*>& ptrs, int batch_size, int copy_per_batch);

    void push_step(int step);
    int  pull_step();

public:    
    bool prev_prompt;
    bool use_async_output_proc;
    int num_cumulative_preemption;
    int num_cache_iters;
    int cache_id;
    std::queue<int> step_idx;
    std::mutex step_mtx;
    std::chrono::time_point<std::chrono::system_clock> prev_time;
    double last_prompt_latency;

    py::object      _cache_config;
    py::object      _scheduler_config;
    py::object      _lora_config;
    py::object      _sampling_config;
    CacheConfig     cache_config;
    SchedulerConfig scheduler_config;
    py::object      lora_config;

    // SamplingConfig sampling_config;
    PreemptionMode user_specified_preemption_mode;
    PreemptionMode preemption_mode;
    SchedulingBudget budget;

    std::deque<SequenceGroup*> waiting;
    std::deque<SequenceGroup*> running;
    std::deque<SequenceGroup*> swapped;
    std::deque<SequenceGroup*> capped;

    std::mutex mtx_;

    int tp;
    int* input_tokens_buffer;
    SchedulerCache* scheduler_cache_;
private:
    py::object output_proc_callback_;
    std::deque<std::string>    finished_requests_ids_;
    std::deque<SchedulerRunningOutputs*> scheduler_running_scheduler_cache_;
    std::deque<ScheduledSequenceGroup>   scheduled_seq_group_cache_;
    std::deque<SequenceGroup*>           async_stopped_;
    // State of the scheduler: STATE_IDLE -> STATE_READY -> STATE_WORKING -> STATE_DONE
    std::atomic<int> state_;
    // std::deque<Sequence*> seq_to_be_reset_;
    // Cache the scheduling metadata
    BlockSpaceManagerV1* block_manager_;
    InputTokensCache input_tokens_;
};


/************************************************************************************************************/
/********************************************* GLOBAL VARIABLES *********************************************/
extern Scheduler* managed_scheduler;
/************************************************************************************************************/



/************************************************************************************************************/
/********************************************* PYTHON INTERFACE *********************************************/
Scheduler* PyGetScheduler(
    py::object& scheduler_config,
    py::object& cache_config,
    py::object& lora_config,
    int step_async,
    int pipeline_parallel_size,
    py::object& output_proc_callback
);
void PyRegisterInputCache(std::vector<size_t>& ptrs, int batch_size, int copy_per_batch);
/************************************************************************************************************/

#endif
