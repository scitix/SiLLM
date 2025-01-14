#include "scheduler.h"
#include "sequence.h"
#include "util.h"
#include <tuple>

Scheduler::Scheduler(
    py::object& scheduler_config,
    py::object& cache_config,
    py::object& lora_config,
    int step_async,
    int pipeline_parallel_size,
    py::object& output_proc_callback
): state_(STATE_IDLE) {
    printf("Initializing Scheduler ...\n");
    this->_scheduler_config = scheduler_config;
    this->_cache_config     = cache_config;
    this->_lora_config      = lora_config;

    if (this->_scheduler_config.is_none()) {
        throw std::runtime_error("Scheduler config not set for scheduler");
    }
    this->scheduler_config.max_num_batched_tokens  = this->_scheduler_config.attr("max_num_batched_tokens").cast<int>();
    this->scheduler_config.max_num_seqs            = this->_scheduler_config.attr("max_num_seqs").cast<int>();
    this->scheduler_config.max_model_len           = this->_scheduler_config.attr("max_model_len").cast<int>();
    this->scheduler_config.use_v2_block_manager_   = this->_scheduler_config.attr("use_v2_block_manager").cast<bool>();
    this->scheduler_config.num_lookahead_slots     = this->_scheduler_config.attr("num_lookahead_slots").cast<int>();
    this->scheduler_config.delay_factor            = this->_scheduler_config.attr("delay_factor").cast<double>();
    this->scheduler_config.chunked_prefill_enabled = this->_scheduler_config.attr("chunked_prefill_enabled").cast<bool>();
    this->scheduler_config.embedding_mode          = this->_scheduler_config.attr("embedding_mode").cast<bool>();
    this->scheduler_config.num_scheduler_steps     = this->_scheduler_config.attr("num_scheduler_steps").cast<int>();
    this->scheduler_config.send_delta_data         = this->_scheduler_config.attr("send_delta_data").cast<bool>();
    if (this->_scheduler_config.attr("preemption_mode").is_none()) {
        this->scheduler_config.preemption_mode = PreemptionMode::UNSPECIFIED;
        this->user_specified_preemption_mode   = PreemptionMode::UNSPECIFIED;
    } else if (this->_scheduler_config.attr("preemption_mode").cast<std::string>() == "swap") {
        this->scheduler_config.preemption_mode = PreemptionMode::SWAP;
    } else {
        this->scheduler_config.preemption_mode = PreemptionMode::RECOMPUTE;
    }

    // cache_config.gpu_memory_utilization = gpu_memory_utilization;
    // cache_config.swap_sapce = swap_sapce;
    // cache_config.cache_dtype = cache_dtype;
    // cache_config.num_gpu_blocks_override = num_gpu_blocks_override;
    // cache_config.cpu_offload_gb = cpu_offload_gb;
    if (this->_cache_config.is_none()) {
        throw std::runtime_error("Cache config not set for scheduler");
    }
    this->cache_config.block_size            = this->_cache_config.attr("block_size").cast<int>();
    if (this->_cache_config.attr("sliding_window").is_none()) {
        this->cache_config.sliding_window    = 0;
    } else {
        this->cache_config.sliding_window    = this->_cache_config.attr("sliding_window").cast<int>();
    }
    this->cache_config.enable_prefix_caching = this->_cache_config.attr("enable_prefix_caching").cast<bool>();
    this->cache_config.num_gpu_blocks        = this->_cache_config.attr("num_gpu_blocks").cast<int>();
    this->cache_config.num_cpu_blocks        = this->_cache_config.attr("num_cpu_blocks").cast<int>();

    if (this->_lora_config.is_none() == false) {
        printf("Lora config is set, but will be ignored!\n");
    }
    // TODO

    if (this->scheduler_config.use_v2_block_manager_ == false &&
        this->scheduler_config.embedding_mode == false) {
        this->block_manager_ = new BlockSpaceManagerV1(
            this->cache_config.block_size, 
            this->cache_config.num_gpu_blocks / pipeline_parallel_size, 
            this->cache_config.num_cpu_blocks / pipeline_parallel_size,
            this->cache_config.sliding_window,
            this->cache_config.enable_prefix_caching
        );
    } else {
        // TODO
    } 

    this->prev_time = std::chrono::system_clock::now();;
    this->prev_prompt = false;
    this->last_prompt_latency = 0;
    this->user_specified_preemption_mode = this->scheduler_config.preemption_mode;
    this->preemption_mode                = this->scheduler_config.preemption_mode;
    this->num_cumulative_preemption = 0;
    this->output_proc_callback_ = output_proc_callback;
    this->use_async_output_proc = this->output_proc_callback_.is_none() ? false : true;
    this->num_cache_iters = this->use_async_output_proc ? 2 : 1;
    this->cache_id = 0;
    std::queue<int> empty;
    this->step_idx.swap(empty);

    for (int i = 0; i < this->cache_id; i++) {
        this->scheduler_running_scheduler_cache_.push_back(
            new SchedulerRunningOutputs()
        );
        this->scheduled_seq_group_cache_.push_back(
            ScheduledSequenceGroup()
        );
    }
    this->scheduler_cache_ = new SchedulerCache(step_async);
    this->input_tokens_buffer = new int[std::max(this->scheduler_config.max_num_batched_tokens * 4, 8192)];
}

Scheduler::~Scheduler() {
    printf("Freeing Scheduler ...\n");
    albireo_delete_ptr(this->block_manager_);
    albireo_delete_ptr(this->scheduler_cache_);
    albireo_delete_arr(this->input_tokens_buffer);
    this->_cache_config        = py::none();
    this->_scheduler_config    = py::none();
    this->_lora_config         = py::none();
    this->_sampling_config     = py::none();
    // this->cache_config;
    // this->scheduler_config;
    this->lora_config          = py::none();
    this->output_proc_callback_ = py::none();
}

std::string Scheduler::to_string() {
    std::stringstream ss;
    ss << "Configuration of the scheduler" << std::endl
       << "    "                           << this->cache_config.to_string() << std::endl
       << "    "                           << this->scheduler_config.to_string() << std::endl
       << "    prev_prompt="               << this->prev_prompt << std::endl
       << "    use_async_output_proc="     << this->use_async_output_proc << std::endl
       << "    num_cumulative_preemption=" << this->num_cumulative_preemption << std::endl
       << "    num_cache_iters="           << this->num_cache_iters << std::endl
       << "    cache_id="                  << this->cache_id << std::endl
    //    << "    prev_time="                 << this->prev_time << std::endl
       << "    last_prompt_latency="       << this->last_prompt_latency << std::endl
       << "    waiting.size="              << this->waiting.size() << std::endl
       << "    running.size="              << this->running.size() << std::endl
       << "    swapped.size="              << this->swapped.size() << std::endl
       << "    _finished.size="            << this->finished_requests_ids_.size() << std::endl
       << "    _cache_config "             << is_none(this->_cache_config) << std::endl
       << "    _scheduler_config "         << is_none(this->_scheduler_config) << std::endl
       << "    _lora_config "              << is_none(this->_lora_config) << std::endl
       << "    _sampling_config "          << is_none(this->_sampling_config) << std::endl
       << "    output_proc_callback_ "      << is_none(this->output_proc_callback_) << std::endl;
    //     << "    block_size: " << cache_config.block_size << std::endl
    //     << "    num_gpu_blocks: " << cache_config.num_gpu_blocks << std::endl
    //     << "    num_cpu_blocks: " << cache_config.num_cpu_blocks << std::endl
    //     << "    pipeline_parallel_size: " << pipeline_parallel_size << std::endl
    //     << "    sliding window: " << cache_config.sliding_window << std::endl
    //     << "    enable_prefix_caching: " << cache_config.enable_prefix_caching << std::endl
    //     << "    enable_chunked_prefill: " << scheduler_config.enable_chunked_prefill << std::endl
    //     << "    embedding_mode: " << scheduler_config.embedding_mode << std::endl;
    
    // ss << "    preemption_mode: " << (scheduler_config.preemption_mode==PreemptionMode::RECOMPUTE? "RECOMPUTE" : "SWAP") << std::endl
    //     << "    max_num_batched_tokens: " << scheduler_config.max_num_batched_tokens << std::endl
    //     << "    max_num_seqs: " << scheduler_config.max_num_seqs << std::endl
    //     << "    use_v2_block_manager_: " << scheduler_config.use_v2_block_manager_ << std::endl
    //     << "    num_lookahead_slots:" << scheduler_config.num_lookahead_slots << std::endl
    //     << "    delay_factor: " << scheduler_config.delay_factor << std::endl;
    return ss.str();
}

void Scheduler::add_seq_group(SequenceGroup* seq_group) {
    // During scheduling, new requests are not allowed
    std::lock_guard<std::mutex> lock(this->mtx_);
// #ifdef ENABLE_DEBUG
//     printf("Add new sequence group: id=%s, %lu are waiting for scheduling\n", seq_group->request_id.c_str(), this->waiting.size());
// #endif
    this->waiting.push_back(seq_group);
}

bool Scheduler::has_unfinished_seqs() {
    std::lock_guard<std::mutex> lock(this->mtx_);
// #ifdef ENABLE_DEBUG
//     printf("%lu requests in running, %lu in waiting, %lu in swapped\n", running.size(), waiting.size(), swapped.size());
// #endif
    int step_exec = scheduler_cache_->step_exec.load();
    int step_sche = scheduler_cache_->step_sche.load();
    return !running.empty() || !waiting.empty() || !swapped.empty() || step_exec < step_sche;
}

std::deque<std::string> Scheduler::get_and_reset_finished_requests_ids() {
    std::lock_guard<std::mutex> lock(this->mtx_);
    std::deque<std::string> finished_requests_ids;
    finished_requests_ids = std::move(this->finished_requests_ids_);
    this->finished_requests_ids_.clear();
    return finished_requests_ids;
}

void Scheduler::get_last_token_ids(int exec) {
    auto scheduler_output = this->scheduler_cache_->pull_outputs_exec(exec);
    auto prev_output = this->scheduler_cache_->pull_outputs_exec(exec-1);
    if (prev_output->scheduled_size_with_padding > 0 && prev_output->scheduled_size_with_padding % 8 == 0) {
        if (scheduler_output->input_tokens_filled) {
            return;
        } else {
            while (!scheduler_output->input_tokens_filled) {
                usleep(3);
            }
            return;
        }
    }

    auto token_ids = scheduler_output->input_tokens;
    for (size_t idx = 0; idx < scheduler_output->scheduled_seq_groups.size(); idx++) {
        auto& seq_group = scheduler_output->scheduled_seq_groups[idx].sg;
        token_ids[idx] = seq_group->get_seqs()[0]->get_last_token_id();
    }
}

void Scheduler::register_input_cache(std::vector<void*>& ptrs, int batch_size, int copy_per_batch) {
    this->input_tokens_.init(ptrs, batch_size, copy_per_batch);
}

SchedulerRunningOutputs* Scheduler::_schedule_running(bool enable_chunking) {
    auto& ret = this->scheduler_cache_->get_running_outputs();

    auto& blocks_to_swap_out = ret->blocks_to_swap_out;
    auto& blocks_to_copy     = ret->blocks_to_copy;
    auto& decode_seq_groups  = ret->decode_seq_groups;
    auto& prefill_seq_groups = ret->prefill_seq_groups;
    auto& preempted          = ret->preempted;
    auto& swapped_out        = ret->swapped_out;

    // TODO
    // handle sync outputs
    if (this->use_async_output_proc) {
        // TODO
    }

    auto& running_queue = this->running;
    while (running_queue.empty() == false) {
        auto sg = running_queue[0];
        bool is_capped = true;
        auto seqs = sg->get_seqs(SequenceStatus::RUNNING);
        for (auto seq : seqs) {
            if (seq->_get_len() < this->max_model_len()) {
                is_capped = false;
                break;
            }
        }
        if (is_capped) {
            capped.push_back(sg);
            running_queue.pop_front();
            continue;
        }
        int num_running_tokens = this->_get_num_new_tokens(sg, SequenceStatus::RUNNING, enable_chunking);
        if (num_running_tokens == 0) {
            break;
        }

        running_queue.pop_front();

        // TODO: handle sync outputs

        bool swap_self = false;
        while (this->block_manager_->can_append_slots(sg, num_running_tokens) == false) {
            this->budget.subtract_num_batched_tokens(sg->request_id, num_running_tokens);
            int num_running_seqs = sg->get_max_num_running_seqs();
            this->budget.subtract_num_seqs(sg->request_id, num_running_seqs);

            if (running_queue.size() > 0) {
                auto victim_seq_group = running_queue.back();
                running_queue.pop_back();
#ifdef ENABLE_DEBUG
                int step_exec = scheduler_cache_->step_exec.load();
                int step_sche = scheduler_cache_->step_sche.load();
                printf(
                    "[exec=%d sche=%d] %s will preempt %s\n",
                    step_exec, step_sche, 
                    sg->request_id.c_str(), victim_seq_group->request_id.c_str()
                );
#endif
                // TODO
                // Only support RECOMPUTED 
                auto preempt_mode = this->_preempt(
                    victim_seq_group, 
                    blocks_to_swap_out, 
                    this->scheduler_config.preemption_mode
                );
                if (preempt_mode == PreemptionMode::RECOMPUTE) {
                    preempted.push_back(victim_seq_group);
                } else {
                    swapped_out.push_back(victim_seq_group);
                }
            } else {
                auto preempt_mode = this->_preempt(
                    sg, 
                    blocks_to_swap_out, 
                    this->scheduler_config.preemption_mode
                );
                if (preempt_mode == PreemptionMode::RECOMPUTE) {
                    preempted.push_back(sg);
                } else {
                    swapped_out.push_back(sg);
                }
#ifdef ENABLE_DEBUG
                int step_exec = scheduler_cache_->step_exec.load();
                int step_sche = scheduler_cache_->step_sche.load();
                printf(
                    "[exec=%d sche=%d] %s is preempted\n",
                    step_exec, step_sche, sg->request_id.c_str()
                );
#endif
                swap_self = true;
                break;
            }
        }

        if (swap_self == false) {
            if (scheduler_cache_->step_async > 0)
                sg->set_scheduled(num_running_tokens);
            this->_append_slots(sg, blocks_to_copy);
            bool is_prefill = sg->is_prefill();

            if (is_prefill) {
                prefill_seq_groups.push_back(ScheduledSequenceGroup(sg, num_running_tokens));
                ret->prefill_seq_groups_list.push_back(sg);

                // Testing
                if (scheduler_cache_->step_async > 1 && 
                   (num_running_tokens + sg->seqs[0]->data->get_num_computed_tokens() >= sg->seqs[0]->data->get_prompt_len())) {
                    sg->seqs[0]->data->_stage = SequenceStage::DECODE;
                }
            } else {
                decode_seq_groups.push_back(ScheduledSequenceGroup(sg, 1));
                ret->decode_seq_groups_list.push_back(sg);
            }

            this->budget.add_num_batched_tokens(sg->request_id, num_running_tokens);
            // TODO
        }
    }

    ret->num_lookahead_slots = this->_get_num_lookahead_slots(false);
    return ret;
}

SchedulerSwappedInOutputs* Scheduler::_schedule_swapped(bool enable_chunking) {
    auto& ret = this->scheduler_cache_->get_swapped_outputs();

    auto& decode_seq_groups     = ret->decode_seq_groups;
    auto& prefill_seq_groups    = ret->prefill_seq_groups;
    auto& blocks_to_swap_in     = ret->blocks_to_swap_in;
    auto& blocks_to_copy        = ret->blocks_to_copy;
    auto& infeasible_seq_groups = ret->infeasible_seq_groups;

    auto& swapped_queue = this->swapped;
    std::deque<SequenceGroup*> leftover_swapped = std::deque<SequenceGroup*>();

    while (swapped_queue.empty() == false) {
        auto sg = swapped_queue.front();
        bool is_prefill = sg->is_prefill();
        auto alloc_status = this->block_manager_->can_swap_in(sg, this->_get_num_lookahead_slots(is_prefill));
        if (alloc_status == AllocStatus::LATER) {
            break;
        } else if (alloc_status == AllocStatus::NEVER) {
            for (auto& seq : sg->get_seqs()) {
                seq->status = SequenceStatus::FINISHED_IGNORED;
            }
            infeasible_seq_groups.push_back(sg);
            swapped_queue.pop_front();
            continue;
        }
        // TODO
        // lora

        int num_new_seqs = sg->get_max_num_running_seqs();
        int num_new_tokens = this->_get_num_new_tokens(sg, SequenceStatus::SWAPPED, enable_chunking);
        if (num_new_seqs == 0 || budget.can_schedule(num_new_tokens, num_new_seqs) == false) {
            break;
        }

        // TODO
        swapped_queue.pop_front();

        // Load the KV cache
        auto mapping = this->block_manager_->swap_in(sg);
        blocks_to_swap_in.insert(blocks_to_swap_in.end(), mapping.begin(), mapping.end());
        for (auto& seq: sg->get_seqs(SequenceStatus::SWAPPED)) {
            seq->status = SequenceStatus::RUNNING;
        }

        if (scheduler_cache_->step_async > 0)
            sg->set_scheduled(num_new_tokens);
        this->_append_slots(sg, blocks_to_copy);
        is_prefill = sg->is_prefill();
        if (is_prefill) {
            prefill_seq_groups.push_back(ScheduledSequenceGroup(sg, num_new_tokens));
        } else {
            decode_seq_groups.push_back(ScheduledSequenceGroup(sg, num_new_tokens));
        }
        this->budget.add_num_batched_tokens(sg->request_id, num_new_tokens);
        this->budget.add_num_seqs(sg->request_id, num_new_seqs);
    }
    swapped_queue.insert(
        swapped_queue.end(),
        leftover_swapped.begin(),
        leftover_swapped.end()
    );

    ret->num_lookahead_slots = this->_get_num_lookahead_slots(false);
    return ret;
}

SchedulerPrefillOutputs* Scheduler::_schedule_prefills(bool enable_chunking) {
    auto& ret = this->scheduler_cache_->get_prefill_outputs();

    auto& ignored_seq_groups = ret->ignored_seq_groups;
    auto& seq_groups         = ret->seq_groups;
    auto& waitting_queue     = this->waiting;

    std::deque<SequenceGroup*> leftover_waiting_sequences = std::deque<SequenceGroup*>();
    while (_passed_delay(0) == true && waitting_queue.empty() == false) {
        prev_time = std::chrono::system_clock::now();
        auto sg = waitting_queue.front();
        auto waitting_seqs = sg->get_seqs(SequenceStatus::WAITING);

        /**
         * @brief In asynchronous scheduling, reset_state_for_recompute() should not be placed in _preempt(), 
         * because after reset_state_for_recompute() is executed, the output processor may continue to update the state of SequenceData.
         */
        for (auto& seq: waitting_seqs) {
            if (seq->data->_stage != SequenceStage::PREFILL) {
                // && this->scheduler_config.preemption_mode == PreemptionMode::RECOMPUTE
                seq->reset_state_for_recompute();
            }
        }

        int num_new_tokens = this->_get_num_new_tokens(sg, SequenceStatus::WAITING, enable_chunking);
        if (enable_chunking == false) {
            // TODO: assert
        }
        int prompt_limit = this->_get_prompt_limit(sg);
        if (num_new_tokens > prompt_limit) {
            for (auto& seq: waitting_seqs) {
                seq->status = SequenceStatus::FINISHED_IGNORED;
            }
            ignored_seq_groups.push_back(sg);
            waitting_queue.pop_front();
            continue;
        }

        auto can_allocate = this->block_manager_->can_allocate(sg);
        if (can_allocate == AllocStatus::LATER) {
            break;
        } else if (can_allocate == AllocStatus::NEVER) {
            for (auto& seq: waitting_seqs) {
                seq->status = SequenceStatus::FINISHED_IGNORED;
            }
            ignored_seq_groups.push_back(sg);
            waitting_queue.pop_front();
            continue;
        }

        // TODO
        // lora

        int num_new_seqs = sg->get_max_num_running_seqs();
        if (num_new_tokens == 0 || budget.can_schedule(num_new_tokens, num_new_seqs) == false) {
            break;
        }

        // TODO
        // lora
        waitting_queue.pop_front();

        // Allocate block table for this sequence group and set all sequences' status to RUNNING
        this->block_manager_->allocate(sg);
        for (auto& seq : sg->get_seqs(SequenceStatus::WAITING)) {
            seq->status = SequenceStatus::RUNNING;
        }

        sg->init_multi_step(this->_get_num_lookahead_slots(true)+1);
        if (scheduler_cache_->step_async > 1) {
            sg->set_scheduled(num_new_tokens+1);
            if (num_new_tokens + sg->seqs[0]->data->get_num_computed_tokens() >= sg->seqs[0]->data->get_len()) {
                    sg->seqs[0]->data->_stage = SequenceStage::DECODE;
            }
        }
        seq_groups.push_back(ScheduledSequenceGroup(sg, num_new_tokens));
        budget.add_num_batched_tokens(sg->request_id, num_new_tokens);
        budget.add_num_seqs(sg->request_id, num_new_seqs);
    }

    waitting_queue.insert(
        waitting_queue.end(),
        leftover_waiting_sequences.begin(),
        leftover_waiting_sequences.end()
    );
    if (seq_groups.size() > 0) {
        prev_prompt = true;
    }
    ret->num_lookahead_slots = this->_get_num_lookahead_slots(true);
    return ret;
}

SchedulerOutputs* Scheduler::_schedule_default() {
    auto& ret = this->scheduler_cache_->get_outputs();
    ret->clear();
    this->budget.reinit(this->scheduler_config.max_num_batched_tokens, this->scheduler_config.max_num_seqs);

    for (auto& sg: this->running) {
        this->budget.add_num_seqs(sg->request_id, sg->get_max_num_running_seqs());
    }

    // TODO: collect lora ids if lora_enabled
    if (this->lora_enabled()) {}

    auto& prefills = this->scheduler_cache_->get_prefill_outputs();
    auto& running_scheduled = this->scheduler_cache_->get_running_outputs();
    auto& swapped_in = this->scheduler_cache_->get_swapped_outputs();
    prefills->clear();
    running_scheduled->clear();
    swapped_in->clear();
    if (this->swapped.empty())
        prefills = _schedule_prefills(false);
    if (prefills->seq_groups.empty()) {
        running_scheduled = _schedule_running(false);
        if (running_scheduled->preempted.size() + running_scheduled->swapped_out.size() == 0) 
            swapped_in = _schedule_swapped();
    } 

    this->waiting.insert(
        this->waiting.begin(),
        running_scheduled->preempted.rbegin(),
        running_scheduled->preempted.rend()
    );

    if (prefills->seq_groups.size() > 0)
        for (auto& sg: prefills->seq_groups)
            this->running.push_back(sg.sg);
    for (auto& sg: running_scheduled->decode_seq_groups)
        this->running.push_back(sg.sg);
    if (swapped_in->decode_seq_groups.size() > 0) 
        for (auto& sg: swapped_in->decode_seq_groups)
            this->running.push_back(sg.sg);

    this->swapped.insert(
        this->swapped.end(),
        running_scheduled->swapped_out.begin(),
        running_scheduled->swapped_out.end()
    );

    int preempted = running_scheduled->preempted.size() + running_scheduled->swapped_out.size();
    int num_prefill_groups = prefills->seq_groups.size();
    if (num_prefill_groups > 0) {
        ret->scheduled_seq_groups = prefills->seq_groups;
        ret->in_prefill_mode = true;
        ret->scheduled_seq_groups.insert(
            ret->scheduled_seq_groups.end(), 
            running_scheduled->decode_seq_groups.begin(), 
            running_scheduled->decode_seq_groups.end()
        );
    } else {
        ret->scheduled_seq_groups = running_scheduled->decode_seq_groups;
        ret->in_prefill_mode = false;
    }
    ret->scheduled_seq_groups.insert(
        ret->scheduled_seq_groups.end(), 
        swapped_in->decode_seq_groups.begin(), 
        swapped_in->decode_seq_groups.end()
    );
    
    ret->blocks_to_copy = running_scheduled->blocks_to_copy;
    ret->blocks_to_copy.insert(
        ret->blocks_to_copy.end(), 
        swapped_in->blocks_to_copy.begin(), 
        swapped_in->blocks_to_copy.end()
    );
    
    ret->ignored_seq_groups = prefills->ignored_seq_groups;
    ret->ignored_seq_groups.insert(
        ret->ignored_seq_groups.end(),
        swapped_in->infeasible_seq_groups.begin(),
        swapped_in->infeasible_seq_groups.end()
    );

    ret->num_prefill_groups = num_prefill_groups;
    ret->num_batched_tokens = budget.num_batched_tokens();
    ret->blocks_to_swap_in  = swapped_in->blocks_to_swap_in;
    ret->blocks_to_swap_out = running_scheduled->blocks_to_swap_out;
    // ret->blocks_to_copy     = running_scheduled->blocks_to_copy;
    // ret->ignored_seq_groups = prefills->ignored_seq_groups;
    ret->num_lookahead_slots= running_scheduled->num_lookahead_slots;
    ret->running_queue_size = this->running.size();
    ret->preempted          = preempted;

    return ret;
}

// std::tuple<std::deque<SequenceGroupMetadata*>, SchedulerOutputs*, bool> Scheduler::schedule() {
bool Scheduler::schedule() {
    std::lock_guard<std::mutex> lock(this->mtx_);
#ifdef SHOW_GPU_BLOCKS
    this->block_manager_->over_provided = 0;
#endif
    int step_sche = scheduler_cache_->step_sche.load();
#ifdef ENABLE_DEBUG
    int step_exec = scheduler_cache_->step_exec.load();
    size_t len_running = this->running.size();
    size_t len_waiting = this->waiting.size();
    size_t len_swapped = this->swapped.size();
#endif

    if (this->running.size() == 0 && this->waiting.size() == 0 && this->swapped.size() == 0) {
        // wait for new requests
        return false;
    }

    auto scheduler_outputs = this->_schedule_default();
    if (!this->cache_config.enable_prefix_caching) {
        // TODO
    }
    // scheduler_outputs->scheduled_size_with_padding = scheduler_outputs->scheduled_seq_groups.size();
    scheduler_outputs->scheduled_size_with_padding = get_graph_batch_size(scheduler_outputs->scheduled_seq_groups.size());
    scheduler_outputs->input_tokens_filled = false;
    if (scheduler_outputs->scheduled_seq_groups.size() > 0) {
        auto input_tokens_cache = input_tokens_.alloc(get_graph_batch_size(scheduler_outputs->scheduled_seq_groups.size()));
        scheduler_outputs->idx_input_tokens = input_tokens_cache.second;
        scheduler_outputs->input_tokens = input_tokens_cache.first;
        memset(input_tokens_cache.first, 0, get_graph_batch_size(scheduler_outputs->scheduled_seq_groups.size()));
    }
    bool allow_async_output_proc = this->use_async_output_proc;
    auto& seq_group_metadata_list = this->scheduler_cache_->get_seq_group_metadata_list();
    this->scheduler_cache_->free_sgm(seq_group_metadata_list);
    seq_group_metadata_list.clear();

    for (int i = 0; i < (int) scheduler_outputs->scheduled_seq_groups.size(); i++) {
        auto scheduled_seq_group = scheduler_outputs->scheduled_seq_groups[i];
        auto sg = scheduled_seq_group.sg;
        int token_chunk_size = scheduled_seq_group.token_chunk_size;
        // TODO: set schedule timestamp


        auto seq_group_metadata = this->scheduler_cache_->alloc_sgm();
        auto& seq_data = seq_group_metadata->seq_data;
        auto& block_tables = seq_group_metadata->block_tables;
        seq_data.clear();
        block_tables.clear();

        // TODO 

        for (auto& seq: sg->get_seqs(SequenceStatus::RUNNING)) {
            int seq_id = seq->seq_id;
            seq_data[seq_id] = seq->data;
            block_tables[seq_id] = this->block_manager_->get_block_table(seq);
            this->block_manager_->access_all_blocks_in_seq(seq, 0);
        }

        sg->step_exec = step_sche;

        if (this->cache_config.enable_prefix_caching) {
            // TODO
        }

        bool do_sample = true;
        // bool is_prompt = sg->is_prefill();
        bool is_prompt = scheduler_outputs->in_prefill_mode;
        bool is_first_prefill = false;
        if (is_prompt) {
            auto seqs = sg->get_seqs();
            int num_computed_tokens = seqs[0]->data->get_num_computed_tokens();
            is_first_prefill = num_computed_tokens == 0;
            if (token_chunk_size + num_computed_tokens < seqs[0]->data->get_len()) {
                do_sample = true;
            }
        }

        if (is_first_prefill == true || this->scheduler_config.send_delta_data == false) {
            seq_group_metadata->request_id             = sg->request_id;
            seq_group_metadata->is_prompt              = is_prompt;
            // seq_group_metadata->sampling_params        = sg->sampling_params;
            seq_group_metadata->do_sample              = do_sample;
            // seq_group_metadata->pooling_params         = sg->pooling_params;
            seq_group_metadata->token_chunk_size       = token_chunk_size;
            seq_group_metadata->lora_request           = sg->lora_request;
            seq_group_metadata->computed_block_nums    = std::deque<int>();
            seq_group_metadata->encoder_seq_data       = nullptr;
            seq_group_metadata->cross_block_table      = std::deque<int>();
            seq_group_metadata->state                  = sg->state;
            seq_group_metadata->multi_modal_data       = py::none();
            seq_group_metadata->prompt_adapter_request = sg->prompt_adapter_request;
        } else {
            // TODO
        }

        seq_group_metadata_list.push_back(seq_group_metadata);
        if (allow_async_output_proc) {
            allow_async_output_proc = this->_allow_async_output_proc(sg);
        }
    }

#ifdef ENABLE_DEBUG
    size_t len_running_ = this->running.size();
    size_t len_waiting_ = this->waiting.size();
    size_t len_swapped_ = this->swapped.size();
    printf("[exec=%d sche=%d] model_len=%d state=%s waiting=%lu->%lu running=%lu->%lu swapped=%lu->%lu scheduled=%lu\n", 
        step_exec, step_sche, this->max_model_len(),
        scheduler_outputs->in_prefill_mode ? "PREFILL" : "DECODE",
        len_waiting, len_waiting_, len_running, len_running_, len_swapped, len_swapped_, 
        scheduler_outputs->scheduled_seq_groups.size()
    );
#endif
#ifdef SHOW_GPU_BLOCKS
    printf("%.6f [sche=%d] free=%d over_provided=%d\n", time_curr(), step_sche, block_manager_->get_num_free_gpu_blocks(), block_manager_->over_provided);
#endif

    for (auto& scheduled_seq_group: scheduler_outputs->scheduled_seq_groups) {
        this->block_manager_->mark_blocks_as_computed(scheduled_seq_group.sg, scheduled_seq_group.token_chunk_size);
    }
    this->cache_id = this->next_cache_id();
    this->scheduler_cache_->advance_sche();

    return true;

    // return std::make_tuple(seq_group_metadata_list, scheduler_outputs, this->use_async_output_proc);
}

void Scheduler::filter() {
    // TODO
}

int Scheduler::_get_num_new_tokens(SequenceGroup* sg, SequenceStatus status, bool enable_chunking) {
    int num_new_tokens = 0;
    auto seqs = sg->get_seqs(status);
    for (auto seq : seqs) {
        if (seq->_get_len() < this->max_model_len()) {
            num_new_tokens += seq->get_num_new_tokens();
        } else {
            printf("Warning: [%3d] max_model_len is %d, but seq->_get_len() is %d\n", seq->seq_id, this->max_model_len(), seq->_get_len());
        }
    }
    if (enable_chunking == true && seqs.size() == 1) {
        // TODO
    } 
    return num_new_tokens;
}

void Scheduler::_append_slots(SequenceGroup* sg, std::deque<std::pair<int, int>>& blocks_to_copy) {
    int num_lookahead_slots = this->_get_num_lookahead_slots(false);
    sg->init_multi_step(num_lookahead_slots+1);
    for (auto& seq: sg->get_seqs(SequenceStatus::RUNNING)) {
        auto cows = this->block_manager_->append_slots(seq, num_lookahead_slots);
        if (cows.first >= 0) {
            blocks_to_copy.push_back(cows);
        }
    }
}

PreemptionMode Scheduler::_preempt(
    SequenceGroup* sg, 
    std::deque<std::pair<int, int>>& blocks_to_swap_out, 
    PreemptionMode preemption_mode
) {
    // If preemption mode is not specified, we determine the mode as follows:
    // We use recomputation by default since it incurs lower overhead than
    // swapping. However, when the sequence group has multiple sequences
    // (e.g., beam search), recomputation is not currently supported. In
    // such a case, we use swapping instead.
    if (this->user_specified_preemption_mode == PreemptionMode::UNSPECIFIED) {
        if (sg->get_max_num_running_seqs() == 1) {
            preemption_mode = PreemptionMode::RECOMPUTE;
        } else {
            preemption_mode = PreemptionMode::SWAP;
        }
    } else {
        preemption_mode = this->scheduler_config.preemption_mode;
    }

    this->num_cumulative_preemption++;

    if (preemption_mode == PreemptionMode::RECOMPUTE) {
        auto seqs = sg->get_seqs(SequenceStatus::RUNNING);
        for (auto seq : seqs) {
            seq->status = SequenceStatus::WAITING;
            this->free_seq(seq);
            // seq->reset_state_for_recompute();
            // this->seq_to_be_reset_.push_back(seq);
        }
    } else {
        if (this->block_manager_->can_swap_out(sg) == false) {
            throw std::runtime_error("cannot swap out");
        }
        auto mapping = this->block_manager_->swap_out(sg);
        for (auto& seq: sg->get_seqs(SequenceStatus::RUNNING)) {
            seq->status = SequenceStatus::SWAPPED;
        }
    }
    return preemption_mode;
}

// void Scheduler::reset_state_for_recompute() {
//     if (this->seq_to_be_reset_.size() > 0) {
//         for (auto& seq: this->seq_to_be_reset_) {
//             seq->reset_state_for_recompute();
//         }
//         this->seq_to_be_reset_.clear();
//     }
// }

// void Scheduler::abort_seq_group(std::string& request_id) {
//     std::vector<std::string> vec = {request_id};
//     this->abort_seq_group(vec);
// }

void Scheduler::abort_seq_group(std::set<std::string>& request_id) {
    std::lock_guard<std::mutex> lock(this->mtx_);
    
    {
        auto& state_queue = this->waiting;
        std::deque<std::deque<SequenceGroup*>::iterator> aborted_groups;
        for (auto it = state_queue.begin(); it != state_queue.end(); it++) {
            if (request_id.empty()) {
                break;
            }
            auto& sg = *it;
            auto iter = request_id.find(sg->request_id);
            if (iter != request_id.end()) {
                aborted_groups.push_back(it);
                request_id.erase(iter);
            }
        }
        for (auto aborted_sg = aborted_groups.rbegin(); aborted_sg != aborted_groups.rend(); aborted_sg++) {
            auto& sg = *(*aborted_sg);
            this->finished_requests_ids_.push_back(sg->request_id);
            for (auto& seq: sg->get_seqs()) {
                if (seq->is_finished()) {
                    continue;
                }
                seq->status = SequenceStatus::FINISHED_ABORTED;
                this->free_seq(seq);
            }
            state_queue.erase(*aborted_sg);
        }
    }

    {
        auto& state_queue = this->running;
        std::deque<std::deque<SequenceGroup*>::iterator> aborted_groups;
        for (auto it = state_queue.begin(); it != state_queue.end(); it++) {
            if (request_id.empty()) {
                break;
            }
            auto& sg = *it;
            auto iter = request_id.find(sg->request_id);
            if (iter != request_id.end()) {
                aborted_groups.push_back(it);
                request_id.erase(iter);
            }
        }
        for (auto aborted_sg = aborted_groups.rbegin(); aborted_sg != aborted_groups.rend(); aborted_sg++) {
            auto& sg = *(*aborted_sg);
            this->finished_requests_ids_.push_back(sg->request_id);
            for (auto& seq: sg->get_seqs()) {
                if (seq->is_finished()) {
                    continue;
                }
                seq->status = SequenceStatus::FINISHED_ABORTED;
                this->free_seq(seq);
            }
            state_queue.erase(*aborted_sg);
        }
    }

    {
        auto& state_queue = this->swapped;
        std::deque<std::deque<SequenceGroup*>::iterator> aborted_groups;
        for (auto it = state_queue.begin(); it != state_queue.end(); it++) {
            if (request_id.empty()) {
                break;
            }
            auto& sg = *it;
            auto iter = request_id.find(sg->request_id);
            if (iter != request_id.end()) {
                aborted_groups.push_back(it);
                request_id.erase(iter);
            }
        }
        for (auto aborted_sg = aborted_groups.rbegin(); aborted_sg != aborted_groups.rend(); aborted_sg++) {
            auto& sg = *(*aborted_sg);
            this->finished_requests_ids_.push_back(sg->request_id);
            for (auto& seq: sg->get_seqs()) {
                if (seq->is_finished()) {
                    continue;
                }
                seq->status = SequenceStatus::FINISHED_ABORTED;
                this->free_seq(seq);
            }
            state_queue.erase(*aborted_sg);
        }
    }
}

void Scheduler::_free_finished_seqs(SequenceGroup* sg) {
    for (auto& seq: sg->get_seqs()) {
        if (seq->is_finished()) {
            this->free_seq(seq);
        }
    }
}

void Scheduler::free_finished_seq_groups() {
    std::lock_guard<std::mutex> lock(this->mtx_);
    std::deque<SequenceGroup*> remaining;
    for (auto& sg: this->running) {
        if (sg->is_finished()) {
            this->finished_requests_ids_.push_back(sg->request_id);
            managed_rm->free(sg);
            managed_sp->free(sg->request_id);
        } else {
            remaining.push_back(sg);
        }
        this->_free_finished_seqs(sg);
    }
#ifdef ENABLE_DEBUG
    size_t len_running = this->running.size();
    size_t len_running_finished = remaining.size();
#endif
    this->running = std::move(remaining);

    remaining.clear();
    for (auto& sg: this->capped) {
        if (sg->is_finished()) {
            this->finished_requests_ids_.push_back(sg->request_id);
            managed_rm->free(sg);
            managed_sp->free(sg->request_id);
        } else {
            remaining.push_back(sg);
        }
        this->_free_finished_seqs(sg);
    }
#ifdef ENABLE_DEBUG
    size_t len_capped = this->capped.size();
    size_t len_capped_finished = remaining.size();
    int step_exec = scheduler_cache_->step_exec.load();
    int step_sche = scheduler_cache_->step_sche.load();
    printf("[exec=%d sche=%d] %lu/%lu in running and %lu/%lu in capped is freed\n", 
            step_exec, step_sche, len_running_finished, len_running, len_capped_finished, len_capped);
#endif
    this->capped = std::move(remaining);

    // TODO: free sampling parameter backend

    // TODO: async stopped
}

bool Scheduler::state_transition(int src, int dst) {
#ifdef ENABLE_DEBUG
    printf(
        "State of the scheduler will switch from %s to %s\n", 
        scheduler_state(src).c_str(), scheduler_state(dst).c_str()
    );
#endif
    return this->state_.compare_exchange_strong(src, dst);
}

bool Scheduler::state_equal(int expected) {
    return this->state_.compare_exchange_strong(expected, expected);
}

std::pair<int, int> Scheduler::curr_round() {
    int step_sche = scheduler_cache_->step_sche.load();
    int step_exec = scheduler_cache_->step_exec.load();
    return std::make_pair(step_exec, step_sche);
}

void Scheduler::push_step(int step) {
    std::lock_guard<std::mutex> lock(step_mtx);
    this->step_idx.push(step);
}

int Scheduler::pull_step() {
    int step = -1;
    std::lock_guard<std::mutex> lock(step_mtx);
    if (step_idx.size() > 0) {
        step = step_idx.front();
        step_idx.pop();
    }
    return step;
}
void pull_sampled_tokens(void* arg) {
    while (managed_scheduler->state_equal(STATE_DONE) == false) {
        managed_syncer->wait();
        if (managed_syncer->quit() == true) {
            break;
        }

        int step_idx = managed_scheduler->pull_step();
        if (step_idx < 0) {
            continue;
        }
        auto curr_outputs = managed_scheduler->scheduler_cache_->pull_outputs_exec(step_idx);
        auto ret = managed_scheduler->curr_round();

        // There is a low probability that when the function is executed, 
        // the previous round of asynchronous output processing is not finished
        if (step_idx > ret.first) {
            while (step_idx > ret.first || (step_idx+1) >= ret.second) {
                ret = managed_scheduler->curr_round();
                usleep(3);
            }
        }

        auto next_outputs = managed_scheduler->scheduler_cache_->pull_outputs_exec(step_idx + 1);
        if (curr_outputs->scheduled_size_with_padding % 8 != 0 || curr_outputs->scheduled_size_with_padding == 0) {
            continue;
        }
        std::lock_guard<std::mutex> lock(next_outputs->mtx);

        auto& step_exec = step_idx;
        auto& step_sche = ret.second;
        if (step_exec == step_sche) {
            continue;
        }

        if (next_outputs->in_prefill_mode) {
            continue;
        }
        if (next_outputs->input_tokens_filled) {
            continue;
        }

        regather(managed_scheduler->input_tokens_buffer);

        for (size_t idx = 0; idx < curr_outputs->scheduled_seq_groups.size(); idx++) {
            auto& sg = curr_outputs->scheduled_seq_groups[idx].sg;
            sg->output_tokens[0] = managed_scheduler->input_tokens_buffer[2*idx + 1];
        }

        auto token_ids = next_outputs->input_tokens;
        for (size_t idx = 0; idx < next_outputs->scheduled_seq_groups.size(); idx++) {
            auto& seq_group = next_outputs->scheduled_seq_groups[idx].sg;
            if (seq_group->step_exec == step_exec + 1) {
                token_ids[idx] = seq_group->output_tokens[0];
            } else {
                token_ids[idx] = seq_group->get_seqs()[0]->get_last_token_id();
            }
        }
        next_outputs->input_tokens_filled = true;
    }
    printf("Stopping pulling sampled tokens ...\n");
}

Scheduler* PyGetScheduler(
    py::object& scheduler_config,
    py::object& cache_config,
    py::object& lora_config,
    int step_async,
    int pipeline_parallel_size,
    py::object& output_proc_callback
) {
    if (managed_scheduler == nullptr) {
        // will be freed in the deconstructor of tracker
        managed_scheduler = new Scheduler(
            scheduler_config, 
            cache_config, 
            lora_config, 
            step_async, 
            pipeline_parallel_size, 
            output_proc_callback
        );
        // managed_op->set_scheduler(managed_scheduler);

        if (managed_scheduler->state_transition(STATE_IDLE, STATE_READY) == true) {
            managed_tp->enqueue(
                [](void*) {
                    bool status = false;
                    while (managed_scheduler->state_equal(STATE_DONE) == false) {
                        status = false;
                        if (managed_scheduler->can_schedule() == true) {
                            status = managed_scheduler->schedule();
                        } 
                        
                        if (status == true) {
                            usleep(1000);
                        } else {
                            usleep(3);
                        }
                    }
                    printf("Scheduling is finished\n");
                }, nullptr
            );

            managed_tp->enqueue(pull_sampled_tokens, nullptr);
        }
    }

    return managed_scheduler;
}

void PyRegisterInputCache(std::vector<size_t>& ptrs, int batch_size, int copy_per_batch) {
    std::vector<void*> addr;
    for (auto& py_addr: ptrs) {
        addr.push_back(reinterpret_cast<void*>(py_addr));
    }
    managed_scheduler->register_input_cache(addr, batch_size, copy_per_batch);
}