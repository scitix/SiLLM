#pragma once
#ifndef _AlBIREO_SAMPLER_
#define _ALBIREO_SAMPLER_

#include <string>
#include <mutex>
#include <functional>

#include "util.h"

/**
 * @brief Simplified representation of SamplingParams in shared memory
 * 
 */
struct SamplingParamsShm {
    bool use_beam_search          = false;
    bool ignore_eos               = false;
    int shm_id                    = -1;
    int n                         = 1;
    int best_of                   = -1;
    int top_k                     = -1;
    int seed                      = -1;
    int max_tokens                = 16;
    int min_tokens                = 0;
    int logprobs                  = -1;
    int prompt_logprobs           = -1;
    int output_text_buffer_length = 0;
    double presence_penalty       = 0.0;
    double frequency_penalty      = 0.0;
    double repetition_penalty     = 1.0;
    double temperature            = 1.0;
    double top_p                  = 1.0;
    double min_p                  = 0.0;
    double length_penalty         = 1.0;
    deque_int stop_token_ids;

    SamplingParamsShm(const allocator_int& alloc): stop_token_ids(alloc) {}

    void set_stop_token_ids(const std::set<int>& ids) {
        this->stop_token_ids.insert(this->stop_token_ids.end(), ids.begin(), ids.end());
    }
    std::set<int> get_stop_token_ids() {
        std::set<int> ids(this->stop_token_ids.begin(), this->stop_token_ids.end());
        return ids;
    }

    void reset() {
        this->use_beam_search          = false;
        this->n                         = 1;
        this->best_of                   = -1;
        this->top_k                     = -1;
        this->seed                      = -1;
        this->min_tokens                = 0;
        this->logprobs                  = -1;
        this->prompt_logprobs           = -1;
        this->output_text_buffer_length = 0;
        this->presence_penalty          = 0.0;
        this->frequency_penalty         = 0.0;
        this->repetition_penalty        = 1.0;
        this->temperature               = 1.0;
        this->top_p                     = 1.0;
        this->min_p                     = 0.0;
        this->length_penalty            = 1.0;
        this->stop_token_ids.clear();
    }

    std::string to_string() {
        std::stringstream ss;
        ss << "SamplingParamsShm("
           << this->use_beam_search           << ", "
           << this->shm_id                    << ", "
           << this->n                         << ", "
           << this->best_of                   << ", "
           << this->top_k                     << ", "
           << this->seed                      << ", "
           << this->min_tokens                << ", "
           << this->logprobs                  << ", "
           << this->prompt_logprobs           << ", "
           << this->output_text_buffer_length << ", "
           << this->presence_penalty          << ", "
           << this->frequency_penalty         << ", "
           << this->repetition_penalty        << ", "
           << this->temperature               << ", "
           << this->top_p                     << ", "
           << this->min_p                     << ", "
           << this->length_penalty            << ", "
           << "len_stop="                     << this->stop_token_ids.size() 
           << ")";
        return ss.str();
    }
};

/**
 * @brief Sampling Parameters reside in the host Memory.
 *        https://platform.openai.com/docs/api-reference/completions/create
 * 
 */
struct SamplingParamsBackend {
    // Whether to use beam search instead of sampling.
    bool use_beam_search               = false;
    //  Whether to ignore the EOS token and continue generating tokens after the EOS token is generated.
    bool ignore_eos                    = false;
    // Whether to detokenize the output.
    bool detokenize                    = true;
    // Whether to skip special tokens in the output.
    bool skip_special_tokens           = true;
    // Whether to add spaces between special tokens in the output.
    bool spaces_between_special_tokens = true;
    // Whether to include the stop strings in output text.
    bool include_stop_str_in_output    = true;
    // Whether the instance is initialized or not
    bool initialized                   = false;
    // Number of output sequences to return for the given prompt.
    int n                              = 1;         
    // Number of output sequences that are generated from the prompt.
    // From these `best_of` sequences, the top `n` sequences are returned.
    // `best_of` must be greater than or equal to `n`. This is treated as
    // the beam width when `use_beam_search` is True. By default, `best_of`
    // is set to `n`.
    int best_of                        = INVALID_INTEGER;
    // Integer that controls the number of top tokens to consider. Set to -1 to consider all tokens.
    int top_k                          = -1;
    // Random seed to use for the generation.
    int seed                           = INVALID_INTEGER;
    // Maximum number of tokens to generate per output sequence.
    int max_tokens                     = 16;
    // Minimum number of tokens to generate per output sequence before EOS or stop_token_ids can be generated
    int min_tokens                     = 0;
    // Number of log probabilities to return per output token.
    // When set to INVALID_INTEGER, no probability is returned. If set to a non-INVALID_INTEGER
    // value, the result includes the log probabilities of the specified
    // number of most likely tokens, as well as the chosen tokens.
    // Note that the implementation follows the OpenAI API: The API will
    // always return the log probability of the sampled token, so there
    // may be up to `logprobs+1` elements in the response.
    int logprobs                       = INVALID_INTEGER;
    // Number of log probabilities to return per prompt token.
    int prompt_logprobs                = INVALID_INTEGER;
    int output_text_buffer_length      = 0;
    // If set to an integer k, will use only the last k
    // tokens from the prompt (i.e., left truncation). Defaults to None
    // (i.e., no truncation).
    int truncate_prompt_tokens         = INVALID_INTEGER;

    // Float that penalizes new tokens based on whether they
    // appear in the generated text so far. Values > 0 encourage the model
    // to use new tokens, while values < 0 encourage the model to repeat
    // tokens.
    double presence_penalty            = 0.0;
    // Float that penalizes new tokens based on their
    // frequency in the generated text so far. Values > 0 encourage the
    // model to use new tokens, while values < 0 encourage the model to
    // repeat tokens.
    double frequency_penalty           = 0.0;
    // Float that penalizes new tokens based on whether
    // they appear in the prompt and the generated text so far. Values > 1
    // encourage the model to use new tokens, while values < 1 encourage
    // the model to repeat tokens.
    double repetition_penalty          = 1.0;
    // Float that controls the randomness of the sampling. Lower
    // values make the model more deterministic, while higher values make
    // the model more random. Zero means greedy sampling.
    double temperature                 = 1.0;
    // Float that controls the cumulative probability of the top tokens to consider. Must be in (0, 1]. Set to 1 to consider all tokens.
    double top_p                       = 1.0;
    // Float that represents the minimum probability for a token to be
    // considered, relative to the probability of the most likely token.
    // Must be in [0, 1]. Set to 0 to disable this.
    double min_p                       = 0.0;
    // Float that penalizes sequences based on their length. Used in beam search.
    double length_penalty              = 1.0;

    // Unique identifier
    int id;
    // Reference counter
    int ref;
    // id(SamplingParams) in python
    uint64_t obj_id;

    // Controls the stopping condition for beam search. It
    // accepts the following values: EarlyStoppingType::TRUE, where the generation stops as
    // soon as there are `best_of` complete candidates; EarlyStoppingType::FALSE, where an
    // heuristic is applied and the generation stops when is it very
    // unlikely to find better candidates; EarlyStoppingType::NEVER, where the beam search
    // procedure only stops when there cannot be better candidates
    // (canonical beam search algorithm).
    EarlyStoppingType early_stopping = EarlyStoppingType::FALSE;
    // List of strings that stop the generation when they are generated.
    // The returned output will not contain the stop strings.
    std::vector<std::string> stop;
    // List of tokens that stop the generation when they are
    // generated. The returned output will contain the stop tokens unless
    // the stop tokens are special tokens.
    std::set<int> stop_token_ids;

    std::set<int> all_stop_token_ids;
    // List of functions that modify logits based on
    // previously generated tokens, and optionally prompt tokens as
    // a first argument.
    std::function<void()> logits_processors;

    // Here, we create a backend in shared memory for each SamplingParamsBackend, 
    // so that the SamplingParamsBackend can be efficiently shared between different processes, 
    // reducing communication/serialization/deserialization overhead.
    SamplingParamsShm* shm_backend = nullptr;
    // Have been dumped or not
    bool shm_dumped = false;

    /**
     * @brief Construct a new Sampling Params Mem object
     * 
     * @param identifier 
     */
    SamplingParamsBackend(int identifier);

    /**
     * @brief Construct a new Sampling Params Backend object on a non-root rank
     * 
     * @param other 
     */
    SamplingParamsBackend(SamplingParamsShm* other);

    /**
     * @brief Initialize the object from the python side with this function
     * 
     */
    void init(
        bool use_beam_search,
        bool ignore_eos,
        bool detokenize,
        bool skip_special_tokens,
        bool spaces_between_special_tokens,
        bool include_stop_str_in_output,
        int n,
        int best_of,
        int top_k,
        int seed,
        int max_tokens,
        int min_tokens,
        int logprobs,
        int prompt_logprobs,
        int output_text_buffer_length,
        int truncate_prompt_tokens,
        double presence_penalty,
        double frequency_penalty,
        double repetition_penalty,
        double temperature,
        double top_p,
        double min_p,
        double length_penalty,
        int early_stopping,
        const std::vector<std::string>& stop,
        const std::set<int>& stop_token_ids,
        const std::set<int>& all_stop_token_ids
    );

    /**
     * @brief Reset to initial state
     * 
     */
    void reset();

    /**
     * @brief Dump to the shared memory
     * 
     */
    void to_shm();

    /**
     * @brief Get the representation of an object
     * 
     * @return std::string 
     */
    std::string to_string();
};

class SamplingParamsManager {
public:
    /**
     * @brief Constructor for SamplingParamsManager.
     */
    SamplingParamsManager(bip::managed_shared_memory* shm_base);

    /**
     * @brief Destructor for SamplingParamsManager. Frees all unmanaged resources.
     */
    ~SamplingParamsManager();

    /**
     * @brief Allocates a new SamplingParamsBackend instance with a unique ID.
     * 
     * @return Pointer to the newly allocated SamplingParamsBackend instance.
     */
    SamplingParamsBackend* alloc(uint64_t obj_id, const std::string& request_id);

    /**
     * @brief Allocate a shm-based backend for a SamplingParamsBackend
     * 
     * @param id id of an existing SamplingParamsBackend instance
     * @return SamplingParamsShm* 
     */
    SamplingParamsShm* alloc(int id);

    /**
     * @brief Finds and retrieves a SamplingParamsBackend instance by its ID.
     * 
     * @param id The ID of the instance to find. 
     * @return Pointer to the found SamplingParamsBackend instance or `nullptr` if not found.
     */
    SamplingParamsBackend* find(int id);

    /**
     * @brief Finds and retrieves a SamplingParamsBackend instance by request ID.
     * 
     * @param id The ID of a sequence group to find. 
     * @return Pointer to the found SamplingParamsBackend instance or `nullptr` if not found.
     */
    SamplingParamsBackend* find(const std::string& id);

    /**
     * @brief Free a SamplingParamsBackend instance for later reuse.
     * 
     * The instance is stored in an internal pool and can be reused via alloc().
     * 
     * @param request_id Identifier of a sequence group
     */
    void free(const std::string& request_id);

    /**
     * @brief Dump the SamplingParamsBackend instance with the id of `id` into the shared memory
     * 
     * @param id id of an existing SamplingParamsBackend instance
     */
    void to_shm(int id);

private:
    // The next unique ID to assign to a new SamplingParamsBackend.
    int next_id_; 
    // Pool of freed SamplingParamsBackend instances.
    std::unordered_map<int, SamplingParamsBackend*> free_;
    // Pool of all allocated SamplingParamsBackend instances.
    std::unordered_map<int, SamplingParamsBackend*> all_;
    // Mapping between id of python object and SamplingParamsBackend instance
    std::unordered_map<uint64_t, SamplingParamsBackend*> py2sp_;
    // Mapping between request id and SamplingParamsBackend instance
    std::unordered_map<std::string, SamplingParamsBackend*> sg2sp_;
    std::mutex mtx_;
    bip::managed_shared_memory* shm_base_;
};


/************************************************************************************************************/
/********************************************* GLOBAL VARIABLES *********************************************/
extern SamplingParamsManager* managed_sp;
/************************************************************************************************************/



/************************************************************************************************************/
/********************************************* PYTHON INTERFACE *********************************************/
SamplingParamsBackend* PyGetSamplingParamsBackend(uint64_t obj_id, std::string request_id);
SamplingParamsBackend* PyNewSamplingParamsBackend(int shm_id);
/************************************************************************************************************/

#endif // _ALBIREO_SAMPLER_