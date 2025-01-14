#include "sequence.h"

SequenceData::SequenceData() {
    this->round_scheduling  = 0;
    this->round_preparation = 0;
    memset(this->scheduled_len_, 0, sizeof(int) * ASYNC_WINDOW);
    memset(this->scheduled_new_, 0, sizeof(int) * ASYNC_WINDOW);
}

void SequenceData::init(std::deque<int>& inputs) {
    this->_prompt_token_ids.insert(
        this->_prompt_token_ids.end(), 
        inputs.begin(), 
        inputs.end()
    );
    py::tuple temp(this->_prompt_token_ids.size());
    for (int i = 0; i < (int) this->_prompt_token_ids.size(); i++) {
        temp[i] = this->_prompt_token_ids[i];
    }
    this->_prompt_token_ids_tuple = temp;
    this->_update_cached_all_tokens();

    this->round_scheduling  = 0;
    this->round_preparation = 0;
    memset(this->scheduled_len_, 0, sizeof(int) * ASYNC_WINDOW);
    memset(this->scheduled_new_, 0, sizeof(int) * ASYNC_WINDOW);
}

SequenceData::SequenceData(std::deque<int>& inputs) {
    this->init(inputs);
}

#ifdef USE_SHM
void SequenceData::init(std::deque<int>& inputs, int seq_id, bip::managed_shared_memory* shm_base) {
    this->seq_id_   = seq_id;
    this->shm_base_ = shm_base;
    this->_prompt_token_ids.insert(
        this->_prompt_token_ids.end(), 
        inputs.begin(), 
        inputs.end()
    );
    py::tuple temp(this->_prompt_token_ids.size());
    for (int i = 0; i < (int) this->_prompt_token_ids.size(); i++) {
        temp[i] = this->_prompt_token_ids[i];
    }
    this->_prompt_token_ids_tuple = temp;
    this->_update_cached_all_tokens();

    // Create a duplicate object in shared memory.
    std::string name_computed = "SD_"+std::to_string(seq_id)+"_computed";
    std::string name_stage    = "SD_"+std::to_string(seq_id)+"_stage";
    std::string name_logprob  = "SD_"+std::to_string(seq_id)+"_logprob";
    std::string name_prompt   = "SD_"+std::to_string(seq_id)+"_prompt";
    std::string name_output   = "SD_"+std::to_string(seq_id)+"_output";
    this->_shm_num_computed_tokens = new_int(shm_base, name_computed);
    this->_shm_stage               = new_SequenceStage(shm_base, name_stage);
    this->_shm_cumulative_logprob  = new_double(shm_base, name_logprob);
    this->_shm_prompt_token_ids    = new_deque_int(shm_base, name_prompt);
    this->_shm_output_token_ids    = new_deque_int(shm_base, name_output);

    this->_shm_prompt_token_ids->clear();
    this->_shm_output_token_ids->clear();
    this->_shm_prompt_token_ids->insert(
        this->_shm_prompt_token_ids->end(),
        inputs.begin(),
        inputs.end()
    );
    this->round_scheduling  = 0;
    this->round_preparation = 0;
    memset(this->scheduled_len_, 0, sizeof(int) * ASYNC_WINDOW);
    memset(this->scheduled_new_, 0, sizeof(int) * ASYNC_WINDOW);
}
// If using shared memory, the above constructor is also needed to create the dummy object in profiling memory.
SequenceData::SequenceData(std::deque<int>& inputs, int seq_id, bip::managed_shared_memory* shm_base) {
    this->init(inputs, seq_id, shm_base);
}

void SequenceData::init(int seq_id, bip::managed_shared_memory* shm_base) {
    this->seq_id_             = seq_id;
    this->readonly_           = true;
    this->shm_base_           = shm_base;
    std::string name_computed = "SD_"+std::to_string(seq_id)+"_computed";
    std::string name_stage    = "SD_"+std::to_string(seq_id)+"_stage";
    std::string name_logprob  = "SD_"+std::to_string(seq_id)+"_logprob";
    std::string name_prompt   = "SD_"+std::to_string(seq_id)+"_prompt";
    std::string name_output   = "SD_"+std::to_string(seq_id)+"_output";
    this->_shm_num_computed_tokens = new_int(shm_base, name_computed);
    this->_shm_stage               = new_SequenceStage(shm_base, name_stage);
    this->_shm_cumulative_logprob  = new_double(shm_base, name_logprob);
    this->_shm_prompt_token_ids    = new_deque_int(shm_base, name_prompt);
    this->_shm_output_token_ids    = new_deque_int(shm_base, name_output);

    // Initialize from shared memory
    this->_num_computed_tokens = *this->_shm_num_computed_tokens;
    this->_stage               = *this->_shm_stage;
    this->_cumulative_logprob  = *this->_shm_cumulative_logprob;
    this->_prompt_token_ids.insert(
        this->_prompt_token_ids.end(),
        this->_shm_prompt_token_ids->begin(),
        this->_shm_prompt_token_ids->end()
    );
    this->_output_token_ids.insert(
        this->_output_token_ids.end(),
        this->_shm_output_token_ids->begin(),
        this->_shm_output_token_ids->end()
    );
    // TODO: _new_appended_tokens is not initialized
    py::tuple temp(this->_prompt_token_ids.size());
    for (int i = 0; i < (int) this->_prompt_token_ids.size(); i++) {
        temp[i] = this->_prompt_token_ids[i];
    }
    this->_prompt_token_ids_tuple = temp;
    this->_update_cached_all_tokens();
    this->round_scheduling  = 0;
    this->round_preparation = 0;
    memset(this->scheduled_len_, 0, sizeof(int) * ASYNC_WINDOW);
    memset(this->scheduled_new_, 0, sizeof(int) * ASYNC_WINDOW);
}

SequenceData::SequenceData(int seq_id, bip::managed_shared_memory* shm_base) {
    this->init(seq_id, shm_base);
}
#endif

void SequenceData::reset() {
    _num_computed_tokens = 0;
    _stage = SequenceStage::PREFILL;
    _cumulative_logprob = 0;
    _prompt_token_ids.clear();
    _output_token_ids.clear();
    _cached_all_token_ids.clear();
    _new_appended_tokens.clear();
    _prompt_token_ids_tuple = py::make_tuple();

    this->round_scheduling  = 0;
    this->round_preparation = 0;
    memset(this->scheduled_len_, 0, sizeof(int) * ASYNC_WINDOW);
    memset(this->scheduled_new_, 0, sizeof(int) * ASYNC_WINDOW);

#ifdef USE_SHM
    if (readonly_ == false) {
        std::string name_computed = "SD_"+std::to_string(seq_id_)+"_computed";
        std::string name_stage    = "SD_"+std::to_string(seq_id_)+"_stage";
        std::string name_logprob  = "SD_"+std::to_string(seq_id_)+"_logprob";
        std::string name_prompt   = "SD_"+std::to_string(seq_id_)+"_prompt";
        std::string name_output   = "SD_"+std::to_string(seq_id_)+"_output";
        if (_shm_num_computed_tokens != nullptr) {
            del_int(shm_base_, name_computed);
        }
        if (_shm_stage != nullptr) {
            del_SequenceStage(shm_base_, name_stage);
        }
        if (_shm_cumulative_logprob != nullptr) {
            del_double(shm_base_, name_logprob);
        }
        if (_shm_prompt_token_ids != nullptr) {
            del_deque_int(shm_base_, name_prompt);
        } 
        if (_shm_output_token_ids != nullptr) {
            del_deque_int(shm_base_, name_output);
        }
    }
    readonly_                = false;
    seq_id_                  = -1;
    shm_base_                = nullptr;
    _shm_num_computed_tokens = nullptr;
    _shm_stage               = nullptr;
    _shm_cumulative_logprob  = nullptr;
    _shm_prompt_token_ids    = nullptr;
    _shm_output_token_ids    = nullptr;
#endif
}

SequenceData::~SequenceData() {
    this->reset();
}

SequenceDataDelta* SequenceData::get_delta_and_reset() {
    // TODO: tracker
    auto delta = new SequenceDataDelta();
    delta->new_stage = this->_stage;
    delta->new_num_computed_tokens = this->get_num_computed_tokens();
    delta->new_cumulative_logprob = this->_cumulative_logprob;
    delta->new_output_token_ids = this->_new_appended_tokens;
    this->_new_appended_tokens.clear();
    return delta;
}

void SequenceData::append_token_id(int token_id, double logprob) {
    this->_output_token_ids.push_back(token_id);
    this->_new_appended_tokens.push_back(token_id);
    this->_cached_all_token_ids.push_back(token_id);
    this->_cumulative_logprob += logprob;
}

void SequenceData::apply_delta(SequenceDataDelta* delta) {
    this->_num_computed_tokens = delta->new_num_computed_tokens;
    this->_cumulative_logprob = delta->new_cumulative_logprob;
    this->_stage = delta->new_stage;
    this->_output_token_ids.insert(
        this->_output_token_ids.end(), 
        delta->new_output_token_ids.begin(), 
        delta->new_output_token_ids.end()
    );
    this->_cached_all_token_ids.insert(
        this->_cached_all_token_ids.end(), 
        delta->new_output_token_ids.begin(), 
        delta->new_output_token_ids.end()
    );
}

void SequenceData::_update_cached_all_tokens() {
    this->_cached_all_token_ids = this->_prompt_token_ids;
    this->_cached_all_token_ids.insert(this->_cached_all_token_ids.end(), this->_output_token_ids.begin(), this->_output_token_ids.end());
}

void SequenceData::update_num_computed_tokens(int num_new_computed_tokens) {
    this->_num_computed_tokens += num_new_computed_tokens;
    if (this->get_num_uncomputed_tokens() == 0) {
        this->_stage = SequenceStage::DECODE;
    }
}

// Reset the number of computed tokens from this sequence. It is
// supposed to be called when a sequence needs to be started from
// the beginning again (e.g., sequence is preempted).
void SequenceData::reset_state_for_recompute() {
    this->_num_computed_tokens = 0;
    this->_stage = SequenceStage::PREFILL;
    this->_new_appended_tokens.clear();

    this->round_scheduling  = 0;
    this->round_preparation = 0;
    memset(this->scheduled_len_, 0, sizeof(int) * ASYNC_WINDOW);
    memset(this->scheduled_new_, 0, sizeof(int) * ASYNC_WINDOW);
}

int SequenceData::get_last_token_id() {
    if (this->_output_token_ids.size() > 0) {
        return this->_output_token_ids.back();
    }
    return this->_prompt_token_ids.back();
}

void SequenceData::set_scheduled(int inflight) {
    int curr_idx = this->round_scheduling % ASYNC_WINDOW;
    int last_idx = (this->round_scheduling + ASYNC_WINDOW - 1) % ASYNC_WINDOW;
    // When round_scheduling is 0, the scheduled_len_[ASYNC_WINDOW-1] will also be 0.
    // Because scheduled_len_ is cleaned in initialization or reset.
    this->scheduled_len_[curr_idx] = this->scheduled_len_[last_idx] + inflight; 
    this->scheduled_new_[curr_idx] = inflight;
    this->round_scheduling++;
}

int SequenceData::get_scheduled() {
    int curr_idx =(this->round_scheduling + ASYNC_WINDOW - 1) % ASYNC_WINDOW;
    // int curr_idx = this->round_scheduling % ASYNC_WINDOW;
    return this->scheduled_len_[curr_idx];
}

int SequenceData::get_len_() {
    int curr_idx = this->round_preparation % ASYNC_WINDOW;
    return this->scheduled_len_[curr_idx];
}
int SequenceData::get_new_() {
    int curr_idx = this->round_preparation % ASYNC_WINDOW;
    return this->scheduled_new_[curr_idx];
}
void SequenceData::advance() {
    this->round_preparation++;
}

std::tuple<py::tuple, py::tuple> SequenceData::get_prefix_token_ids() {
    // TODO
    return std::make_tuple(py::tuple(), py::tuple());
}
    
std::string SequenceData::to_string() {
    std::stringstream ss;
    ss << "SequenceData:" 
       << "num_computed_tokens=" << this->_num_computed_tokens << " "
       << "stage=" << sequence_stage_to_string(this->_stage) << " "
       << "cumulative_logprob=" << this->_cumulative_logprob << " "
       << "len_prompt=" << this->_prompt_token_ids.size() << " "
       << "len_output=" << this->_output_token_ids.size() << " "
       << "len_cached=" << this->_cached_all_token_ids.size();
       
    ss << ", prompt=[ ";
    for (auto id: this->_prompt_token_ids) {
        ss << id << " ";
    }
    ss << "] output=[ ";
    for (auto id: this->_output_token_ids) {
        ss << id << " ";
    }
    ss << " ]";
    return ss.str();
}

#ifdef USE_SHM
void SequenceData::to_shm(int seq_id, bip::managed_shared_memory* shm_base) {
    if (this->_shm_cumulative_logprob != nullptr) {
        (*this->_shm_num_computed_tokens) = this->_num_computed_tokens; 
        (*this->_shm_stage)               = this->_stage;
        (*this->_shm_cumulative_logprob)  = this->_cumulative_logprob;
        // skip to set the prompt, since it is initialized in the constructor
        size_t idx = this->_shm_output_token_ids->size();
        this->_shm_output_token_ids->insert(
            this->_shm_output_token_ids->end(),
            this->_output_token_ids.begin() + idx,
            this->_output_token_ids.end()
        );
    } else {
        std::string name_computed = "SD_"+std::to_string(seq_id)+"_computed";
        std::string name_stage    = "SD_"+std::to_string(seq_id)+"_stage";
        std::string name_logprob  = "SD_"+std::to_string(seq_id)+"_logprob";
        std::string name_prompt   = "SD_"+std::to_string(seq_id)+"_prompt";
        std::string name_output   = "SD_"+std::to_string(seq_id)+"_output";
        this->_shm_num_computed_tokens = new_int(shm_base, name_computed);
        this->_shm_stage               = new_SequenceStage(shm_base, name_stage);
        this->_shm_cumulative_logprob  = new_double(shm_base, name_logprob);
        this->_shm_prompt_token_ids    = new_deque_int(shm_base, name_prompt);
        this->_shm_output_token_ids    = new_deque_int(shm_base, name_output);

        this->_shm_prompt_token_ids->insert(
            this->_shm_prompt_token_ids->end(),
            this->_prompt_token_ids.begin(),
            this->_prompt_token_ids.end()
        );
        (*this->_shm_num_computed_tokens) = this->_num_computed_tokens; 
        (*this->_shm_stage)               = this->_stage;
        (*this->_shm_cumulative_logprob)  = this->_cumulative_logprob;
        this->_shm_output_token_ids->insert(
            this->_shm_output_token_ids->end(),
            this->_output_token_ids.begin(),
            this->_output_token_ids.end()
        );
    }
}
#endif


Sequence* Sequence::fork() {
    // TODO: free forked sequence
#ifndef USE_SHM
    Sequence* sequence = new Sequence(
        this->seq_id, 
        this->_prompt_token_ids,
        this->_prompt,
        this->block_size,
        this->eos_token_id,
        this->from_decoder_prompt
    );
#else
    Sequence* sequence = new Sequence(
        this->seq_id, 
        this->_prompt_token_ids,
        this->_prompt,
        this->block_size,
        this->eos_token_id,
        this->from_decoder_prompt,
        this->shm
    );
#endif
    // This sequence data will be managed by the sequence
    sequence->data = new SequenceData(this->_prompt_token_ids);
    sequence->output_text = this->output_text;
    sequence->status = this->status;
    sequence->stop_reason = this->stop_reason;
    return sequence;
}

std::string Sequence::get_output_text_to_return(int buffer_length) {
    if (buffer_length > 0 && this->is_finished() == false) {
        return this->output_text.substr(0, this->output_text.size() - buffer_length);
    } else {
        return this->output_text;
    }
}

void Sequence::append_token_id(int token_id, std::unordered_map<int, Logprob>& logprobs) {
    this->_num_last_logprobs = (int) logprobs.size();
    this->data->append_token_id(token_id, logprobs[token_id].logprob);
    this->output_logprobs.emplace_back(std::move(logprobs));
}

std::string Sequence::to_string() {
    std::stringstream ss;
    ss << "Sequence (" << this << "): id=" << this->seq_id 
       << ", block_size=" << this->block_size 
       << ", prompt_len=" << this->_prompt.size(); 
    return ss.str();
}




SequenceGroup::SequenceGroup() {
    this->request_id             = "";
    this->arrival_time           = INVALID_DOUBLE;
    this->sp_backend             = nullptr;
    this->sampling_params        = py::none();
    for (auto& seq: seqs) {
        this->seqs_dict[seq->seq_id] = seq;
    }
    this->metrics                = new RequestMetrics(this->arrival_time, this->arrival_time);;
    this->lora_request           = py::none();
    this->prompt_adapter_request = py::none();
    this->embeddings             = py::none();
    this->pooling_params         = py::none();
    this->trace_header           = py::none();
    this->encoder_seq            = py::none();

    this->_lora_int_id           = 0;
    this->_prompt_adapter_id     = 0;
    this->_encoder_prompt        = py::none();
    this->_multi_modal_data      = py::none();
    this->step_exec              = -1;

#ifdef USE_SHM
    this->shm                    = nullptr;
#endif
}
SequenceGroup::SequenceGroup(
    std::string& request_id, 
    std::deque<Sequence*>& seqs, 
    double arrival_time, 
    py::object& sampling_params,
    py::object& lora_request,
    py::object& embeddings,
    py::object& pooling_params,
    py::object& encoder_seq,
    py::object& trace_header,
    py::object& prompt_adapter_request
#ifdef USE_SHM
    , bip::managed_shared_memory* shm_base
#endif
) {
    this->init(
        request_id, seqs, arrival_time, sampling_params, lora_request,
        embeddings, pooling_params, encoder_seq, trace_header, prompt_adapter_request
#ifdef USE_SHM
        , shm_base
#endif
    );
}

void SequenceGroup::init(
    std::string& request_id, 
    std::deque<Sequence*>& seqs, 
    double arrival_time, 
    py::object& sampling_params,
    py::object& lora_request,
    py::object& embeddings ,
    py::object& pooling_params,
    py::object& encoder_seq,
    py::object& trace_header,
    py::object& prompt_adapter_request
#ifdef USE_SHM
    , bip::managed_shared_memory* shm_base
#endif
) {
    this->request_id             = request_id;
    this->seqs                   = seqs;
    this->arrival_time           = arrival_time;
    this->sampling_params        = sampling_params;
    this->sp_backend             = managed_sp->find(this->request_id);
    this->output                 = new RequestOutput();
    int i = 0;
    for (auto& seq: seqs) {
        this->seqs_dict[seq->seq_id] = seq;
        seq->output->index = i++;
        output->outputs.emplace_back(seq->output);
    }
    this->metrics                = new RequestMetrics(this->arrival_time, this->arrival_time);;
    this->lora_request           = lora_request;
    this->prompt_adapter_request = prompt_adapter_request;
    this->embeddings             = embeddings;
    this->pooling_params         = pooling_params;
    this->trace_header           = trace_header;
    this->encoder_seq            = encoder_seq;
    this->step_exec              = -1;

    this->_lora_int_id           = 0;
    this->_prompt_adapter_id     = 0;
    this->_encoder_prompt        = py::none();
    this->_multi_modal_data      = py::none();
    this->prompt                 = this->seqs[0]->_prompt;
    this->prompt_token_ids       = this->seqs[0]->_prompt_token_ids;
#ifdef USE_SHM
    this->shm                    = shm_base;
#endif
    output->prompt               = &this->prompt;
    output->request_id           = &this->request_id;
    output->prompt_token_ids     = &this->prompt_token_ids;
    output->prompt_logprobs      = &this->prompt_logprobs;
    output->metrics              = this->metrics;
    output->lora_request         = &this->lora_request;
}

void SequenceGroup::reset() {
    this->_lora_int_id           = 0;
    this->_prompt_adapter_id     = 0;
    this->arrival_time           = 0;
    if (this->metrics != nullptr)
        this->metrics->reset();
    this->request_id             = "";
    this->state.reset();
    this->seqs.clear();
    this->prompt_logprobs.clear();
    this->seqs_dict.clear();
    // sp_backend is shared by many SequenceGroup instances, don't reset it
    this->sampling_params        = py::none();
    this->lora_request           = py::none();
    this->prompt_adapter_request = py::none();
    this->embeddings             = py::none();
    this->pooling_params         = py::none();
    this->encoder_seq            = py::none();
    this->trace_header           = py::none();
    this->_encoder_prompt        = py::none();
    this->_multi_modal_data      = py::none();
    this->prompt                 = "";
    this->prompt_token_ids.clear();
    this->step_exec              = -1;
    this->output->reset();
#ifdef USE_SHM
    this->shm                    = nullptr;;
#endif
}

SequenceGroup::~SequenceGroup() {
    albireo_delete_ptr(this->metrics);
}

double SequenceGroup::get_last_latency(double now) {
    auto latency = now - this->metrics->last_token_time;
    this->metrics->last_token_time = now;
    return latency;
}

void SequenceGroup::maybe_set_first_token_time(double now) {
    if (this->metrics->first_token_time == INVALID_DOUBLE) {
        if (this->seqs[0]->get_output_len() == 1) {
            this->metrics->first_token_time = now;
        }
    }
}

void SequenceGroup::maybe_set_first_scheduled_time(double now) {
    if (this->metrics->first_scheduled_time == INVALID_DOUBLE) {
        this->metrics->first_scheduled_time = now;
        this->metrics->time_in_queue = now - this->metrics->arrival_time;
    }
}

void SequenceGroup::set_finished_time(double now) {
    this->metrics->finished_time = now;
}

void SequenceGroup::set_scheduled(int inflight) {
    auto seqs = this->get_seqs(SequenceStatus::RUNNING);
    for (auto& seq: seqs) {
        seq->data->set_scheduled(inflight);
    }
}

int SequenceGroup::get_max_num_running_seqs() {
    if (this->sp_backend != nullptr && this->sp_backend->use_beam_search == true) {
        return this->sp_backend->best_of;
    } else {
        if (this->sp_backend != nullptr) {
            if (this->sp_backend->best_of > num_seqs()) {
                return this->sp_backend->best_of;
            }
        }
        return this->num_unfinished_seqs();
    }
}

std::deque<Sequence*> SequenceGroup::get_seqs(SequenceStatus status) {
    if (status == SequenceStatus::UNKNOWN) 
        return this->seqs;
    if (this->seqs.size() == 1) {
        if (this->seqs[0]->status == status) {
            return seqs;
        } else {
            return std::deque<Sequence*>();
        }
    }
    std::deque<Sequence*> seqs_of_status;
    for (auto seq : this->seqs) {
        if (seq->status == status) {
            seqs_of_status.push_back(seq);
        }
    }
    return seqs_of_status;
}
// std::deque<Sequence*> SequenceGroup::get_seqs() {
//     return this->seqs;
// }

std::string SequenceGroup::to_string() {
    std::stringstream ss;
    return ss.str();
}



RequestManager::RequestManager(
#ifdef USE_SHM
    bip::managed_shared_memory* shm_base
#endif
) {
    printf("Initializing RequestManager ...\n");
#ifdef USE_SHM
    this->shm_base_ = shm_base;
#endif
    reserved_ = 65536;
}

RequestManager::~RequestManager() {
    printf("Freeing RequestManager ...\n");
    printf(
        "    Sequence Data: %lu are allocated, %lu are released\n", 
        all_seq_data_.size(), free_seq_data_.size()
    );
    printf(
        "    Sequence: %lu are allocated, %lu are released\n", 
        all_seqs_.size(), free_seqs_.size()
    );
    printf(
        "    Sequence Group: %lu are allocated, %lu are released\n", 
        all_seq_groups_.size(), free_seq_groups_.size()
    );
    printf(
        "    Sequence Group Metadata: %lu are allocated, %lu are released\n", 
        all_seq_group_metadata_.size(), free_seq_group_metadata_.size()
    );
    /**
     * @brief Some dummy data will not be returned to the resource pool. 
     * Here, we only release instances that have already been explicitly marked for release. 
     * Attempting to release all data indiscriminately could result in mistakenly releasing objects 
     * still referenced by Python, potentially causing system crashes.
     * 
     */
    albireo_free_deque(free_seq_data_);
    albireo_free_deque(free_seqs_);
    albireo_free_deque(free_seq_groups_);
    albireo_free_deque(free_seq_group_metadata_);
}

SequenceData* RequestManager::alloc(std::deque<int>& inputs) {
    auto& free = this->free_seq_data_;
    auto& all  = this->all_seq_data_;

    if (free.size() > reserved_) {
        auto ret = free.front();
        free.pop_front();
        ret->reset();
        ret->init(inputs);
        return ret;
    } else {
        auto ret = new SequenceData(inputs);
        all.push_back(ret);
        return ret;
    }
}

Sequence* RequestManager::alloc(
    int seq_id, std::deque<int>& prompt_token_ids, std::string& prompt, 
    int block_size, int eos_token_id, bool from_decoder_prompt
) {
    auto& free = this->free_seqs_;
    auto& all  = this->all_seqs_;

    if (free.size() > reserved_) {
        auto ret = free.front();
        free.pop_front();
        ret->reset();
        ret->init(
            seq_id, prompt_token_ids, prompt, block_size, eos_token_id, from_decoder_prompt
#ifdef USE_SHM
            ,this->shm_base_
#endif
        );
        return ret;
    } else {
        auto ret = new Sequence(
            seq_id, prompt_token_ids, prompt, block_size, eos_token_id, from_decoder_prompt
#ifdef USE_SHM
            ,this->shm_base_
#endif
        );
        all.push_back(ret);
        return ret;
    }
}

SequenceGroup* RequestManager::alloc(
    std::string& request_id, std::deque<Sequence*>& seqs, double arrival_time, 
    py::object& sampling_params, py::object& lora_request,
    py::object& embeddings, py::object& pooling_params,
    py::object& encoder_seq, py::object& trace_header,
    py::object& prompt_adapter_request
) {
    auto& free = this->free_seq_groups_;
    auto& all  = this->all_seq_groups_;

    if (free.size() > reserved_) {
        auto ret = free.front();
        free.pop_front();
        ret->reset();
        ret->init(
            request_id, seqs, arrival_time, 
            sampling_params, lora_request, embeddings, pooling_params, encoder_seq, trace_header, prompt_adapter_request
#ifdef USE_SHM
            ,this->shm_base_
#endif
        );
        return ret;
    } else {
        auto ret = new SequenceGroup(
            request_id, seqs, arrival_time, 
            sampling_params, lora_request, embeddings, pooling_params, encoder_seq, trace_header, prompt_adapter_request
#ifdef USE_SHM
            ,this->shm_base_
#endif
        );
        all.push_back(ret);
        return ret;
    }
}

SequenceGroupMetadata* RequestManager::alloc(
    std::string& request_id, bool is_prompt,
    std::unordered_map<int, SequenceData*>& seq_data,
    py::object& sampling_params,
    bool enable_sampling, bool use_beam_search, int best_of,
    std::unordered_map<int, std::deque<int>>& block_tables,
    bool do_sample, py::object& pooling_params, py::object& lora_request,
    std::deque<int>& computed_block_nums, SequenceGroupState& state,
    py::object& multi_modal_data, SequenceData* encoder_seq_data,
    std::deque<int>& cross_block_table, py::object& prompt_adapter_request,
    int token_chunk_size, int num_speculative_tokens
) {
    auto& free = this->free_seq_group_metadata_;
    auto& all  = this->all_seq_group_metadata_;

    if (free.size() > reserved_) {
        auto ret = free.front();
        free.pop_front();
        ret->reset();
        ret->init(
            request_id, is_prompt, seq_data, sampling_params, enable_sampling,
            use_beam_search, best_of, block_tables, do_sample, pooling_params,
            lora_request, computed_block_nums, state, multi_modal_data, encoder_seq_data,
            cross_block_table, prompt_adapter_request, token_chunk_size, num_speculative_tokens
        );
        return ret;
    } else {
        auto ret = new SequenceGroupMetadata(
            request_id, is_prompt, seq_data, sampling_params, enable_sampling,
            use_beam_search, best_of, block_tables, do_sample, pooling_params,
            lora_request, computed_block_nums, state, multi_modal_data, encoder_seq_data,
            cross_block_table, prompt_adapter_request, token_chunk_size, num_speculative_tokens
        );
        all.push_back(ret);
        return ret;
    }
}

void RequestManager::free(SequenceData* obj) {
    this->free_seq_data_.push_back(obj);
}

void RequestManager::free(Sequence* obj) {
    this->free_seqs_.push_back(obj);
}

void RequestManager::free(SequenceGroup* obj) {
    this->free_seq_groups_.push_back(obj);
}

void RequestManager::free(SequenceGroupMetadata* obj) {
    this->free_seq_group_metadata_.push_back(obj);
}

SequenceData* PyGetSequenceData(std::deque<int>& inputs) {
    return managed_rm->alloc(inputs);
}

Sequence* PyGetSequence(
    int seq_id, std::deque<int>& prompt_token_ids, std::string& prompt, 
    int block_size, int eos_token_id, bool from_decoder_prompt
) {
    return managed_rm->alloc(seq_id, prompt_token_ids, prompt, block_size, eos_token_id, from_decoder_prompt);
}

SequenceGroup* PyGetSequenceGroup(
    std::string& request_id, std::deque<Sequence*>& seqs, double arrival_time, 
    py::object& sampling_params, py::object& lora_request,
    py::object& embeddings, py::object& pooling_params,
    py::object& encoder_seq, py::object& trace_header,
    py::object& prompt_adapter_request
) {
    return managed_rm->alloc(
        request_id, seqs, arrival_time, sampling_params, lora_request, embeddings, 
        pooling_params, encoder_seq, trace_header, prompt_adapter_request
    );
}

SequenceGroupMetadata* PyGetSequenceGroupMetadata(
    std::string& request_id, bool is_prompt,
    std::unordered_map<int, SequenceData*>& seq_data,
    py::object& sampling_params,
    bool enable_sampling, bool use_beam_search, int best_of,
    std::unordered_map<int, std::deque<int>>& block_tables,
    bool do_sample, py::object& pooling_params, py::object& lora_request,
    std::deque<int>& computed_block_nums, SequenceGroupState& state,
    py::object& multi_modal_data, SequenceData* encoder_seq_data,
    std::deque<int>& cross_block_table, py::object& prompt_adapter_request,
    int token_chunk_size, int num_speculative_tokens
) {
    return managed_rm->alloc(
        request_id, is_prompt, seq_data, sampling_params, enable_sampling,
        use_beam_search, best_of, block_tables, do_sample, pooling_params,
        lora_request, computed_block_nums, state, multi_modal_data, encoder_seq_data,
        cross_block_table, prompt_adapter_request, token_chunk_size, num_speculative_tokens
    );
}