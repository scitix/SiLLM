#ifndef _ALBIREO_SEQUENCE_
#define _ALBIREO_SEQUENCE__
#pragma once

#include <type_traits>

#include <set>
#include <list>
#include <cmath>
#include <deque>
#include <vector>
#include <string>
#include <sstream>
#include <stdexcept>
#include <functional>
#include <unordered_map>
#include <pybind11/stl.h>

#include "util.h"
#include "sampler.h"

namespace py = pybind11;

struct Logprob {
    double logprob;
    int rank;
    std::string decoded_token;

    // static py::object get_pydantic_core_schema(py::object handler) {
    //     auto core_schema = py::module_::import("pydantic_core.core_schema");
    //     auto int_schema = core_schema.attr("int_schema")(py::arg("validation") = py::cpp_function([&](double value) {
    //         return value;
    //     }));
    //     return core_schema.attr("model_schema") (
    //         py::type::of<Logprob>(), int_schema, "value"
    //     );
    // }
};

struct TokenVal {
    bool is_special = false;
    int id = -1;
    std::string token = "";
    std::string text = "";
};
struct RequestMetrics {
    double arrival_time;
    double last_token_time;
    double first_scheduled_time;
    double first_token_time;
    double time_in_queue;
    double finished_time;
    double scheduler_time;
    double model_forward_time;
    double model_execute_time;

    RequestMetrics(
        double arrival_time, 
        double last_token_time, 
        double first_scheduled_time = INVALID_DOUBLE, 
        double first_token_time     = INVALID_DOUBLE, 
        double time_in_queue        = INVALID_DOUBLE, 
        double finished_time        = INVALID_DOUBLE, 
        double scheduler_time       = INVALID_DOUBLE, 
        double model_forward_time   = INVALID_DOUBLE, 
        double model_execute_time   = INVALID_DOUBLE
    ) {
        this->arrival_time          = arrival_time;
        this->last_token_time       = last_token_time;
        this->first_scheduled_time  = first_scheduled_time;
        this->first_token_time      = first_token_time;  
        this->time_in_queue         = time_in_queue;
        this->finished_time         = finished_time;
        this->scheduler_time        = scheduler_time;
        this->model_forward_time    = model_forward_time;
        this->model_execute_time    = model_execute_time;
    }

    void reset() {
        this->arrival_time          = INVALID_DOUBLE;
        this->last_token_time       = INVALID_DOUBLE;
        this->first_scheduled_time  = INVALID_DOUBLE;
        this->first_token_time      = INVALID_DOUBLE;  
        this->time_in_queue         = INVALID_DOUBLE;
        this->finished_time         = INVALID_DOUBLE;
        this->scheduler_time        = INVALID_DOUBLE;
        this->model_forward_time    = INVALID_DOUBLE;
        this->model_execute_time    = INVALID_DOUBLE;
    }
    // std::string to_string();
};

struct CompletionOutput {
public:
    bool finish = false;
    int index = 0;
    std::string finish_reason;
    std::string* text = nullptr;
    std::deque<int>* token_ids = nullptr;
    double* cumulative_logprob = nullptr;
    std::string* stop_reason = nullptr;
    py::object* lora_request = nullptr;

    CompletionOutput(
        std::string* output_text, 
        std::deque<int>* output_token_ids, 
        double* output_cumulative_lobprob,
        std::string* stop_reason,
        py::object* lora_request    
    ): text(output_text), 
       token_ids(output_token_ids), 
       cumulative_logprob(output_cumulative_lobprob), 
       stop_reason(stop_reason), 
       lora_request(lora_request) {}

    bool finished() {
        return finish;
    }

    void reset() {
        finish = false;
        index = -1;
        text = nullptr;
        token_ids = nullptr;
        cumulative_logprob = nullptr;
        finish_reason.clear();
        stop_reason = nullptr;
        lora_request = nullptr;
    }
};

struct RequestOutput {
public:
    std::string* request_id = nullptr;
    std::string* prompt = nullptr;
    std::deque<int>* prompt_token_ids = nullptr;
    std::deque<std::unordered_map<int, Logprob>>* prompt_logprobs = nullptr;
    std::vector<CompletionOutput*> outputs;
    bool finished = false;
    RequestMetrics* metrics = nullptr;
    py::object* lora_request = nullptr;
    std::string encoder_prompt;
    std::deque<int> encoder_prompt_token_ids;

    void reset() {
        // request_id.clear();
        // prompt.clear();
        // prompt_token_ids.clear();
        // prompt_logprobs.clear();
        // outputs.clear();
        // finished = false;
        // metrics = nullptr;
        // lora_request = py::none();
        request_id = nullptr;
        prompt = nullptr;
        prompt_token_ids = nullptr;
        prompt_logprobs = nullptr;
        outputs.clear();
        finished = false;
        metrics = nullptr;
        lora_request = nullptr;
        encoder_prompt.clear();
        encoder_prompt_token_ids.clear();
    }
};

struct SequenceDataDelta {
    int new_num_computed_tokens;
    SequenceStage new_stage;
    double new_cumulative_logprob;
    std::deque<int> new_output_token_ids;

    // std::string to_string();
};

struct SequenceGroupState {
    int num_steps    = 1;
    int current_step = 0;
    int remaining_steps() {
        return num_steps - current_step;
    }
    void reset() {
        num_steps    = 1;
        current_step = 0;
    }
};

struct SequenceData {
public:
    int _num_computed_tokens   = 0;
    SequenceStage _stage       = SequenceStage::PREFILL;
    double _cumulative_logprob = 0;
    std::deque<int> _prompt_token_ids;
    std::deque<int> _output_token_ids;
    std::deque<int> _cached_all_token_ids;
    std::deque<int> _new_appended_tokens;
    py::tuple _prompt_token_ids_tuple;

    int round_scheduling  = 0;
    int round_preparation = 0;
    int scheduled_len_[ASYNC_WINDOW];
    int scheduled_new_[ASYNC_WINDOW];

#ifdef USE_SHM
    int seq_id_                      = -1;
    int* _shm_num_computed_tokens    = nullptr;
    SequenceStage* _shm_stage        = nullptr;
    double* _shm_cumulative_logprob  = nullptr;
    deque_int* _shm_prompt_token_ids = nullptr;
    deque_int* _shm_output_token_ids = nullptr;
    bool readonly_                   = false;
    bip::managed_shared_memory* shm_base_ = nullptr;
#endif

    SequenceData();
    SequenceData(std::deque<int>& inputs);
    void init(std::deque<int>& inputs);

#ifdef USE_SHM
    // If using shared memory, the above constructor is also needed to create the dummy object in profiling memory.
    SequenceData(std::deque<int>& inputs, int seq_id, bip::managed_shared_memory* shm_base);
    SequenceData(int seq_id, bip::managed_shared_memory* shm_base);
    void init(std::deque<int>& inputs, int seq_id, bip::managed_shared_memory* shm_base);
    void init(int seq_id, bip::managed_shared_memory* shm_base);
    void to_shm(int shm_id=-1, bip::managed_shared_memory* shm_base=nullptr);
#endif
    void reset();
    ~SequenceData();

    inline SequenceStage stage()                    { return this->_stage; } 
    inline float cumulative_logprob()               { return this->_cumulative_logprob; }
    inline py::tuple prompt_token_ids()             { return this->_prompt_token_ids_tuple; }
    inline std::deque<int> prompt_token_ids_array() { return this->_prompt_token_ids; }
    inline std::deque<int> output_token_ids_array() { return this->_output_token_ids; }
    inline int get_len()                            { return this->_output_token_ids.size() + this->_prompt_token_ids.size(); }
    inline int get_prompt_len()                     { return this->_prompt_token_ids.size(); }
    inline int get_output_len()                     { return this->_output_token_ids.size(); }
    inline int get_num_computed_tokens()            { return this->_num_computed_tokens; }
    inline int get_num_uncomputed_tokens()          { return this->get_len() - this->get_num_computed_tokens(); }
    inline std::deque<int>& get_token_ids()         { return this->_cached_all_token_ids; }
    inline py::tuple get_prompt_token_ids()         { return this->prompt_token_ids(); }
    inline py::tuple get_output_token_ids()         { return this->_get_output_token_ids(); }

    inline py::tuple _get_output_token_ids() { 
        py::tuple res(this->_output_token_ids.size());
        for (int i = 0; i < (int) this->_output_token_ids.size(); i++) {
            res[i] = this->_output_token_ids[i];
        }
        return res; 
    }

    inline void _set_output_token_ids(std::deque<int>& ids) { 
        this->_output_token_ids.clear(); 
        this->_output_token_ids.insert(this->_output_token_ids.end(), ids.begin(), ids.end());
        this->_update_cached_all_tokens();
    }

    void set_scheduled(int inflight);
    int get_scheduled();
    int get_len_();
    int get_new_();
    void advance();
    
    SequenceDataDelta* get_delta_and_reset();
    void append_token_id(int token_id, double logprob);
    void apply_delta(SequenceDataDelta* delta);
    void _update_cached_all_tokens();
    void update_num_computed_tokens(int num_new_computed_tokens);
    void reset_state_for_recompute();
    int get_last_token_id();
    std::tuple<py::tuple, py::tuple> get_prefix_token_ids();

    std::vector<py::object> to_array() const {
        std::vector<py::object> result;
        return result;
    }

    static SequenceData* from_array(const std::vector<py::object>& array) {
        return new SequenceData();
    }
    
    std::string to_string();
};

struct SequenceGroupMetadataDelta {
    bool is_prompt;
    bool do_sample;
    int token_chunk_size;
    std::string request_id;
    SequenceGroupState state;
    std::unordered_map<int, SequenceDataDelta> seq_data_delta;
    std::unordered_map<int, std::deque<int>> block_tables;
    std::deque<int> computed_block_nums;

    SequenceGroupMetadataDelta() {}
    // std::string to_string();
    SequenceGroupMetadataDelta(
        std::unordered_map<int, SequenceDataDelta>& seq_data_delta,
        std::string& request_id,
        std::unordered_map<int, std::deque<int>>& block_tables,
        bool is_prompt,
        bool do_sample=true,
        int token_chunk_size=1,
        std::deque<int> computed_block_nums = {}
    ) {
        this->seq_data_delta      = seq_data_delta;
        this->request_id          = request_id;
        this->block_tables        = block_tables;
        this->do_sample           = do_sample;
        this->is_prompt           = is_prompt;
        this->token_chunk_size    = token_chunk_size;
        this->computed_block_nums = computed_block_nums;
    }

    std::vector<py::object> to_array() const {
        std::vector<py::object> arr;
        return arr;
    }

    static SequenceGroupMetadataDelta* from_array(const std::vector<py::object>& arr) {
        return new SequenceGroupMetadataDelta();
    }
};

struct SequenceGroupMetadata {
    std::string request_id;
    bool is_prompt;
    bool enable_sampling;
    bool use_beam_search;
    bool do_sample;
    int best_of;
    int token_chunk_size;
    int num_speculative_tokens;
    int _lora_int_id;
    int _prompt_adapter_id;
    SequenceGroupState state;
    SequenceData* encoder_seq_data;
    std::unordered_map<int, SequenceData*> seq_data;
    std::unordered_map<int, std::deque<int>> block_tables;
    std::deque<int> computed_block_nums;
    std::deque<int> cross_block_table;
    py::object multi_modal_data;
    py::object sampling_params;
    py::object pooling_params;
    py::object lora_request;
    py::object prompt_adapter_request;

    SequenceGroupMetadata() {
        reset();
    }

    SequenceGroupMetadata(
        std::string& request_id,
        bool is_prompt,
        std::unordered_map<int, SequenceData*>& seq_data,
        py::object& sampling_params,
        bool enable_sampling,
        bool use_beam_search,
        int best_of,
        std::unordered_map<int, std::deque<int>>& block_tables,
        bool do_sample,
        py::object& pooling_params,
        py::object& lora_request,
        std::deque<int>& computed_block_nums,
        SequenceGroupState& state,
        py::object& multi_modal_data,
        SequenceData* encoder_seq_data,
        std::deque<int>& cross_block_table,
        py::object& prompt_adapter_request,
        int token_chunk_size,
        int num_speculative_tokens
    ) {
        this->init(
        request_id, is_prompt, seq_data, sampling_params, enable_sampling, use_beam_search,
        best_of, block_tables, do_sample, pooling_params, lora_request, computed_block_nums,
        state, multi_modal_data, encoder_seq_data, cross_block_table, prompt_adapter_request, token_chunk_size, num_speculative_tokens
        );
    }

    void init(
        std::string& request_id,
        bool is_prompt,
        std::unordered_map<int, SequenceData*>& seq_data,
        py::object& sampling_params,
        bool enable_sampling,
        bool use_beam_search,
        int best_of,
        std::unordered_map<int, std::deque<int>>& block_tables,
        bool do_sample,
        py::object& pooling_params,
        py::object& lora_request,
        std::deque<int>& computed_block_nums,
        SequenceGroupState& state,
        py::object& multi_modal_data,
        SequenceData* encoder_seq_data,
        std::deque<int>& cross_block_table,
        py::object& prompt_adapter_request,
        int token_chunk_size,
        int num_speculative_tokens
    ) {
        this->request_id             = request_id;
        this->is_prompt              = is_prompt;
        this->seq_data               = seq_data;
        this->sampling_params        = sampling_params;
        this->enable_sampling        = enable_sampling;
        this->use_beam_search        = use_beam_search;
        this->best_of                = best_of;
        this->block_tables           = block_tables;
        this->do_sample              = do_sample;
        this->pooling_params         = pooling_params;
        this->lora_request           = lora_request;
        this->computed_block_nums    = computed_block_nums;
        this->state                  = state;
        this->multi_modal_data       = multi_modal_data;
        this->encoder_seq_data       = encoder_seq_data;
        this->cross_block_table      = cross_block_table;
        this->prompt_adapter_request = prompt_adapter_request;
        this->token_chunk_size       = token_chunk_size;
        this->num_speculative_tokens = num_speculative_tokens;

        this->_lora_int_id           = 0;
        this->_prompt_adapter_id     = 0;
    }

    void reset() {
        this->request_id             = "";
        this->is_prompt              = true;
        this->enable_sampling        = true;
        this->use_beam_search        = false;
        this->do_sample              = true;
        this->best_of                = 1;
        this->token_chunk_size       = 1;
        this->num_speculative_tokens = 0;
        this->_lora_int_id           = 0;
        this-> _prompt_adapter_id    = 0;
        this->state.reset();
        this->encoder_seq_data       = nullptr;
        this->multi_modal_data       = py::none();;
        this->sampling_params        = py::none();;
        this->pooling_params         = py::none();;
        this->lora_request           = py::none();;
        this->prompt_adapter_request = py::none();;
        this->seq_data.clear();
        this->block_tables.clear();
        this->computed_block_nums.clear();
        this->cross_block_table.clear();
    }

    void apply_delta(SequenceGroupMetadataDelta* delta) {
        this->block_tables     = delta->block_tables;
        this->token_chunk_size = delta->token_chunk_size;
        this->do_sample        = delta->do_sample;
        this->is_prompt        = delta->is_prompt;
    }

    void finish_step()  {
        this->state.current_step = this->state.current_step + 1;
    }

    std::vector<py::object> to_array() const {
        std::vector<py::object> arr;
        return arr;
    }

    static SequenceGroupMetadata* from_array(const std::vector<py::object>& array) {
        return new SequenceGroupMetadata();
    }

    // std::string to_string();
};

class Sequence;

class Sequence {
public:
    Sequence(
        int seq_id, 
        std::deque<int>& prompt_token_ids, 
        std::string& prompt, 
        int block_size, 
        int eos_token_id, 
        bool from_decoder_prompt
#ifdef USE_SHM
        , bip::managed_shared_memory* shm_base
#endif
    ) {
        this->init(
            seq_id, prompt_token_ids, prompt, block_size, eos_token_id, from_decoder_prompt
#ifdef USE_SHM
            , shm_base
#endif
        );
    }

    void init(
        int seq_id, 
        std::deque<int>& prompt_token_ids, 
        std::string& prompt, 
        int block_size, 
        int eos_token_id, 
        bool from_decoder_prompt
#ifdef USE_SHM
        , bip::managed_shared_memory* shm_base
#endif
    ) {
        this->seq_id                 = seq_id;
        this->_prompt                = prompt;
        this->_prompt_token_ids      = prompt_token_ids;
        this->block_size             = block_size;
        this->eos_token_id           = eos_token_id;
        this->from_decoder_prompt    = from_decoder_prompt;
        this->inputs                 = nullptr;
        this->lora_request           = py::none();
        this->prompt_adapter_request = py::none();

#ifndef USE_SHM
        this->data                   = new SequenceData(prompt_token_ids);
#else
        this->shm                    = shm_base;
        this->data                   = new SequenceData(prompt_token_ids, this->seq_id, this->shm);
#endif
        this->output_text            = "";
        this->status                 = SequenceStatus::WAITING;
        this->stop_reason            = "";

        this->prefix_offset          = 0;
        this->read_offset            = 0;

        this->_lora_int_id           = 0;
        this->_prompt_adapter_id     = 0;

	    this->_num_last_logprobs     = 0;
        this->output                 = new CompletionOutput(
            &this->output_text, 
            &this->data->_output_token_ids, 
            &this->data->_cumulative_logprob,
            &this->stop_reason, 
            &this->lora_request
        );
    }

    void reset() {
        this->from_decoder_prompt    = false;
        this->seq_id                 = -1;
        this->block_size             = 0;
        this->eos_token_id           = -1;
        this->prefix_offset          = 0;
        this->read_offset            = 0;
        this->_lora_int_id           = 0;
        this->_prompt_adapter_id     = 0;
        this->_num_last_logprobs     = 0;
        this->inputs                 = nullptr;
        this->data->reset();
        this->status                 = SequenceStatus::UNKNOWN;
        this->lora_request           = py::none();
        this->prompt_adapter_request = py::none();
        this->_prompt                = "";
        this->stop_reason            = "";
        this->output_text            = "";
        this->_prompt_token_ids.clear();
        this->output_logprobs.clear();
        this->tokens.clear();
        this->output->reset();

#ifdef USE_SHM 
        this->shm = nullptr;
#endif
    }

    ~Sequence() {
        albireo_delete_ptr(this->data);
    }

    inline int get_len()        { return this->data->get_len(); }
    inline int _get_len()       { return std::max(this->data->get_scheduled(), get_len()); }
    inline int n_blocks()       { return (this->get_len() + this->block_size - 1) / this->block_size; }
    inline int _n_blocks()      { return (_get_len() + this->block_size - 1) / block_size; }
    inline int get_prompt_len() { return this->data->get_prompt_len(); }
    inline int get_output_len() { return this->data->get_output_len(); }
    inline int lora_int_id() { 
        // TODO
        return 0; 
    }
    inline int prompt_adapter_id() { 
        // TODO
        return this->_prompt_adapter_id; 
    }
    inline int hash_of_block(int logical_idx) {
        // TODO
        return 0;
    }
    inline int num_hashed_tokens_of_block(int logical_idx) {
        // TODO
        return 0;
    }
    inline void reset_state_for_recompute() { 
        this->data->reset_state_for_recompute(); 
    }
    inline std::deque<int>& get_token_ids() { return this->data->get_token_ids(); }
    inline py::tuple get_prompt_token_ids() { return this->data->get_prompt_token_ids(); }
    inline int get_last_token_id()          { return this->data->get_last_token_id(); }
    inline py::tuple get_output_token_ids() { return this->data->get_output_token_ids(); }
    inline double get_cumulative_logprob()  { return this->data->cumulative_logprob(); }
    inline double get_beam_search_score(double length_penalty = 1.0, int seq_len =0, int eos_token_id = INVALID_INTEGER) {
        if (seq_len == 0) {
            seq_len = this->get_len();
            if (eos_token_id != INVALID_INTEGER && this->get_last_token_id() == eos_token_id) {
                seq_len--;
            }
        }
        double temp = std::pow(seq_len, length_penalty);
        return this->get_cumulative_logprob() / temp;
    }
    void append_token_id(int token_id, std::unordered_map<int, Logprob>& logprobs);
    std::string get_output_text_to_return(int buffer_length);
    Sequence* fork();

    inline int get_num_new_tokens() {
        if (this->data->stage() == SequenceStage::DECODE)
            return 1;
        return this->data->get_num_uncomputed_tokens();
    }
    inline bool is_prefill()  { return this->data->stage() == SequenceStage::PREFILL; }
    inline bool is_finished() { return status >= SequenceStatus::FINISHED_STOPPED; }
    inline int num_logprobs() { return _num_last_logprobs; }
    std::unordered_map<int, Logprob>& get_last_logprobs() { return output_logprobs[output_logprobs.size() - 1]; }

    std::string to_string();

public:
    bool from_decoder_prompt;
    int seq_id;           // virtual length, used in the async scheduling
    int block_size;
    int eos_token_id;
    int prefix_offset = 0;
    int read_offset = 0;
    int _lora_int_id;
    int _prompt_adapter_id;
    int _num_last_logprobs;
    void* inputs;
    SequenceData* data;
    SequenceStatus status;
    py::object lora_request;
    py::object prompt_adapter_request;
    std::string _prompt;
    std::string stop_reason;
    std::string output_text;
    std::deque<int> _prompt_token_ids;
    std::deque<std::unordered_map<int, Logprob>> output_logprobs;
    /**
     * @brief Avoid using `std::string` here, as it introduces two performance issues:  
     *        1. Frequent creation of numerous string objects in the output processor.  
     *        2. Inability to utilize an \( O(1) \) search algorithm in the output processor, limiting the search to \( O(\log n) \).
     * 
     */
    std::deque<TokenVal*> tokens;

#ifdef USE_SHM 
    bip::managed_shared_memory* shm;
#endif
    CompletionOutput* output;
};

class SequenceGroup {
public:
    SequenceGroup();
    SequenceGroup(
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
    );

    void init(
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
    );
    void reset();

    ~SequenceGroup();

    inline void init_multi_step(int num_scheduler_steps=1) {
        this->state.num_steps    = num_scheduler_steps;
        this->state.current_step = 0;
    }
    double get_last_latency(double now);
    void maybe_set_first_token_time(double now);
    void maybe_set_first_scheduled_time(double now);
    void set_finished_time(double now);
    void set_scheduled(int inflight);

    void add(Sequence* seq) {
        if (this->seqs.size() == 0) {
            this->prompt           = seq->_prompt;
            this->prompt_token_ids = seq->_prompt_token_ids;
        }
        this->seqs.push_back(seq);
        this->seqs_dict[seq->seq_id] = seq;
    }

    void remove(int seq_id) {
        auto it = this->seqs_dict.find(seq_id);
        if (it != this->seqs_dict.end()) {
            this->seqs_dict.erase(it);
        }
        for (std::deque<Sequence*>::iterator it = seqs.begin(); it != seqs.end(); ++it) {
            if ((*it)->seq_id == seq_id) {
                seqs.erase(it);
                break;
            }
        }
    }

    std::deque<Sequence*> get_seqs(SequenceStatus status = SequenceStatus::UNKNOWN);
    // std::deque<Sequence*> get_seqs();

    inline bool is_encoder_decoder() { return false; }
    inline py::object get_encoder_seq() { return encoder_seq; }

    Sequence* find(int seq_id) {
        return this->seqs_dict[seq_id];
    }

    // int num_seqs() {
    //     return this->seqs.size();
    // }
    int num_seqs(SequenceStatus status = SequenceStatus::UNKNOWN) {
        if (status == SequenceStatus::UNKNOWN) {
            return this->seqs.size();
        }
        return this->get_seqs(status).size();
    }
    std::deque<Sequence*> get_unfinished_seqs() {
        std::deque<Sequence*> ret;
        for (auto& seq : this->seqs) {
            if (!seq->is_finished()) {
                ret.push_back(seq);
            }
        }
        return ret;
    }
    std::deque<Sequence*> get_finished_seqs() {
        std::deque<Sequence*> ret;
        for (auto& seq : this->seqs) {
            if (seq->is_finished()) {
                ret.push_back(seq);
            }
        }
        return ret;
    }
    void update_num_computed_tokens(int num_new_computed_tokens) {
        for (auto& seq : this->seqs) {
            if (seq->is_finished() == false) {
                seq->data->update_num_computed_tokens(num_new_computed_tokens);
            }
        }
    }
    int get_num_uncomputed_tokens() {
        int num_uncomputed_tokens = 0;
        for (auto& seq : this->seqs) {
            if (seq->is_finished() == false) {
                num_uncomputed_tokens += seq->data->get_num_uncomputed_tokens();
            }
        }
        return num_uncomputed_tokens;
    }
    int num_unfinished_seqs() {
        return get_unfinished_seqs().size();
    }
    int num_finished_seqs() {
        return get_finished_seqs().size();
    }
    int get_max_num_running_seqs();
    bool is_finished() { 
        if (this->seqs.size() == 1) {
            return this->seqs[0]->is_finished();
        }
        for (auto seq : this->seqs) {
            if (seq->is_finished() == false) {
                return false;
            }
        }
        return true;
    }
    inline bool is_prefill() { return seqs[0]->is_prefill(); }
    
    std::string to_string();

public:
    int output_tokens[1];
    int step_exec;
    int _lora_int_id;
    int _prompt_adapter_id;
    double arrival_time;
    RequestMetrics* metrics;
    std::string request_id;
    SequenceGroupState state;
    std::string prompt;
    std::deque<int> prompt_token_ids;
    std::deque<Sequence*> seqs;
    std::deque<std::unordered_map<int, Logprob>> prompt_logprobs;
    std::unordered_map<int, Sequence*> seqs_dict;
    // A copy of the SamplingParams in python
    SamplingParamsBackend* sp_backend;
    py::object sampling_params;
    py::object lora_request;
    py::object prompt_adapter_request;
    py::object embeddings;
    py::object pooling_params;
    py::object encoder_seq;
    py::object trace_header;
    py::object _encoder_prompt;
    py::object _multi_modal_data;

#ifdef USE_SHM
    bip::managed_shared_memory* shm;
#endif
    RequestOutput* output;
};

/**
 * Used to manage various data types related to requests, including sequence data, sequence, etc.
 */
class RequestManager {
public:
    RequestManager(
#ifdef USE_SHM
        bip::managed_shared_memory* shm_base
#endif
    );
    ~RequestManager();

    /**
     * @brief Allocate a SequenceData.
     * If it exists in the free pool, return a cached object directly, otherwise create a new one.
     * 
     */
    SequenceData* alloc(std::deque<int>& inputs);

    /**
     * @brief Allocate a Sequence.
     * If it exists in the free pool, return a cached object directly, otherwise create a new one.
     * 
     */
    Sequence* alloc(
        int seq_id, std::deque<int>& prompt_token_ids, std::string& prompt, 
        int block_size, int eos_token_id, bool from_decoder_prompt
    );

    /**
     * @brief Allocate a SequenceGroup.
     * If it exists in the free pool, return a cached object directly, otherwise create a new one.
     * 
     */
    SequenceGroup* alloc(
        std::string& request_id, std::deque<Sequence*>& seqs, double arrival_time, 
        py::object& sampling_params, py::object& lora_request,
        py::object& embeddings, py::object& pooling_params,
        py::object& encoder_seq, py::object& trace_header,
        py::object& prompt_adapter_request
    );

    /**
     * @brief Allocate a SequenceGroupMetadata.
     * If it exists in the free pool, return a cached object directly, otherwise create a new one.
     * 
     */
    SequenceGroupMetadata* alloc(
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
    );

    void free(SequenceData* obj);
    void free(Sequence* obj);
    void free(SequenceGroup* obj);
    void free(SequenceGroupMetadata* obj);

private:
    size_t reserved_;
    std::deque<Sequence*>              free_seqs_;
    std::deque<SequenceGroup*>         free_seq_groups_;
    std::deque<SequenceData*>          free_seq_data_;
    std::deque<SequenceGroupMetadata*> free_seq_group_metadata_;
    std::deque<Sequence*>              all_seqs_;
    std::deque<SequenceGroup*>         all_seq_groups_;
    std::deque<SequenceData*>          all_seq_data_;
    std::deque<SequenceGroupMetadata*> all_seq_group_metadata_;
#ifdef USE_SHM
    bip::managed_shared_memory*        shm_base_;
#endif
};


/************************************************************************************************************/
/********************************************* GLOBAL VARIABLES *********************************************/
// extern std::shared_ptr<RequestManager> managed_rm;
extern RequestManager* managed_rm;
/************************************************************************************************************/



/************************************************************************************************************/
/********************************************* PYTHON INTERFACE *********************************************/
SequenceData* PyGetSequenceData(std::deque<int>& inputs);

Sequence* PyGetSequence(
    int seq_id, std::deque<int>& prompt_token_ids, std::string& prompt, 
    int block_size, int eos_token_id, bool from_decoder_prompt
);

SequenceGroup* PyGetSequenceGroup(
    std::string& request_id, std::deque<Sequence*>& seqs, double arrival_time, 
    py::object& sampling_params, py::object& lora_request,
    py::object& embeddings, py::object& pooling_params,
    py::object& encoder_seq, py::object& trace_header,
    py::object& prompt_adapter_request
);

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
);
/************************************************************************************************************/

#endif
