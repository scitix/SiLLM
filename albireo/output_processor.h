#pragma once

#ifndef _ALBIREO_OUTPUT_PROCESSOR_
#define _ALBIREO_OUTPUT_PROCESSOR_

#include "util.h"
#include <set>
#include <list>
#include <deque>
#include <thread>
#include <vector>
#include <string>
#include <sstream>
#include <utility>
#include <functional>
#include <unordered_map>
#include <pybind11/stl.h>

#include "block_manager.h"
#include "sequence.h"
#include "scheduler.h"

namespace py = pybind11;

class Tokenizer {
public:
    /**
     * @brief Constructor that initializes the tokenizer from a Python object.
     * 
     * @param other A Python tokenizer object that provides required data and methods.
     */
    explicit Tokenizer(py::object& other);
    ~Tokenizer();

    /**
     * Converts a list of tokens to a single string representation.
     * @return The combined string representation of the tokens.
     */
    std::string convert_tokens_to_string();

    /**
     * Converts an ID to its corresponding token.
     * @param id The ID to be converted.
     * @param skip_special_token Whether skip special tokens in decoding
     * @return The corresponding token as a string.
     *         Returns an empty string if the ID is not found.
     */
    std::string convert_id_to_token(int id, bool skip_special_token);

    /**
     * @brief Converts a single integer ID to its string representation
     * 
     * @param id token id
     * @param skip_special_token Whether skip special tokens in decoding
     * @return The string representation of the decoded token
     */
    std::string convert_id_to_string(int id, bool skip_special_toke);

    /**
     * @brief Converts a vector of integer IDs to a single concatenated string representation
     * 
     * @param ids token ids
     * @param skip_special_token Whether skip special tokens in decoding
     * @return The string representation of the decoded token
     */
    std::string convert_ids_to_string(std::deque<int>& ids, bool skip_special_token);

    std::string convert_token_to_string(std::string& token, bool skip_special_token);
    /**
     * Provides access to all special tokens.
     * @return A reference to the set of special tokens.
     */
    std::set<std::string>& all_special_tokens();

    /**
     * Provides access to the list of added vocabulary tokens.
     * @return A reference to the list of added vocabulary tokens.
     */
    std::unordered_map<std::string, int>& get_added_vocab();

    TokenVal* find(int id);

    /**
     * Indicates whether the tokenizer is a "fast" implementation.
     * @return True if the tokenizer is fast; otherwise, false.
     */
    bool is_fast();

    std::vector<std::string> convert_ids_to_tokens(std::deque<int>& ids, int start, int end, bool skip_special_token);

    std::string convert_tokens_to_string(std::deque<std::string>& tokens, int start, int end);
    std::string convert_tokens_to_string(std::deque<TokenVal*>& tokens, int start, int end);

    /**
     * @brief Get the representation of an object
     * 
     * @return std::string 
     */
    std::string to_string();

private:
    std::set<std::string> all_special_tokens_;
    std::set<int> all_special_token_ids_;
    std::unordered_map<std::string, int> added_vocab_;
    std::unordered_map<int, std::string> id2token_;
    std::unordered_map<std::string, std::string> token2str_;
    std::unordered_map<int, std::string> id2str_;

    std::vector<TokenVal> hash_id2special_;
    std::vector<TokenVal> hash_id2token_;
  
    bool is_fast_;
    py::object tokenizer_;
    py::object convert_tokens_to_string_fn_;
};


class OutputProcessor;

struct OutputArgs {
    int begin = 0;
    int end = 0;
    SchedulerOutputs* outputs = nullptr;
    SamplingParamsBackend* sp = nullptr;
    std::vector<int>* output_tokens = nullptr;
    std::vector<std::unordered_map<int, Logprob>>* logprobs = nullptr;

    std::vector<bool>* before;
    std::vector<bool>* now;

    OutputProcessor* processor = nullptr;
};

class OutputProcessor {
public:
    OutputProcessor(py::object& tokenizer);
    ~OutputProcessor();

    void detokenize(
        std::vector<int>& output_tokens, 
        std::vector<std::unordered_map<int, Logprob>>& logprobs,
        std::vector<std::deque<std::unordered_map<int, Logprob>>>& prompt_logprobs
    );

    void set_sampled_tokens(
        std::vector<int>& output_tokens, 
        std::vector<std::unordered_map<int, Logprob>>& logprobs
    );
    void detokenize_async(
        std::vector<std::deque<std::unordered_map<int, Logprob>>>& prompt_logprobs
    );

    /**
     * @brief Convert a token id to a string with the specified tokenizer
     * 
     * @param token_id Token id
     * @param lora_id If lora_id == -1, use the base_tokenizer_; 
     *                Otherwise, use lora_tokenizer_[lora_id]
     * @param skip_special_token Whether skip special tokens in decoding
     * @return std::string 
     */
    std::string decode(int token_id, int lora_id = -1, bool skip_special_token = true);

    /**
     * @brief Convert a token id list to a string with the specified tokenizer
     * 
     * @param token_ids list of token ids
     * @param lora_id If lora_id == -1, use the base_tokenizer_; 
     *                Otherwise, use lora_tokenizer_[lora_id]
     * @param skip_special_token Whether skip special tokens in decoding
     * @return std::string 
     */
    std::string decode(std::deque<int>& token_ids, int lora_id = -1, bool skip_special_token = true);

    /**
     * @brief Process prompt logprobs associated with the SequenceGroupOutput
     * 
     * @param groups Sequence group metadata from the scheduler
     * @param outputs Scheduling outputs from the scheduler
     * @param sp C++ copy of the sampling parameters
     * @param logprobs All logprobs of this iteration
     */
    void process_prompt(
        std::deque<SequenceGroupMetadata*>& groups, 
        SchedulerOutputs* outputs, 
        SamplingParamsBackend* sp,
        std::vector<std::deque<std::unordered_map<int, Logprob>>>& logprobs
    );

    /**
     * @brief Perform decoding and generate the output
     * 
     * @param groups Sequence group metadata from the scheduler
     * @param outputs Scheduling outputs from the scheduler
     * @param sp C++ copy of the sampling parameters
     */
    void process_output(
        std::deque<SequenceGroupMetadata*>& groups, 
        SchedulerOutputs* outputs, 
        SamplingParamsBackend* sp,
        std::vector<int>& output_tokens, 
        std::vector<std::unordered_map<int, Logprob>>& logprobs
    );

    void process_output(
        std::deque<SequenceGroupMetadata*>& groups, 
        SchedulerOutputs* outputs, 
        SamplingParamsBackend* sp
    );

    void process_output_mt(
        std::deque<SequenceGroupMetadata*>& groups, 
        SchedulerOutputs* outputs, 
        SamplingParamsBackend* sp,
        std::vector<int>& output_tokens, 
        std::vector<std::unordered_map<int, Logprob>>& logprobs
    );


    /**
     * @brief Detokenizes the input ids incrementally and returns the new tokens and the new text.
     * If `prev_tokens` is None, this function will convert the input ids to 
     * tokens and return the tokens and the new text. Otherwise, it will return the
     * new tokens and the new text.
     * 
     * This function will also return the new prefix offset and the new read
     * offset to be used in the next iteration.
     * The offsets are necessary to defeat cleanup algorithms in the decode which
     * decide to add a space or not depending on the surrounding ids.
     * 
     * @param all_input_ids The input ids. The last id is the new token id.
     * @param token_position Right ids_boundary of the all_input_ids.
     * @param prev_tokens The previous tokens. If None, this function will convert the input ids to tokens and return the tokens and the new text.
     * @param prefix_offset The prefix offset.
     * @param read_offset The read offset.
     * @param skip_special_token Whether to skip special tokens.
     * @param space_between_special_tokens hether to add spaces between special tokens
     * @return std::tuple<std::deque<std::string>, std::string, int, int> 
     */
    // std::tuple<std::deque<std::string>, std::string, int, int>
    // detokenize_incrementally(
    //     std::deque<int>& all_input_ids,
    //     int token_position,
    //     std::deque<std::string>& prev_tokens,
    //     int prefix_offset,
    //     int read_offset,
    //     bool skip_special_token,
    //     bool space_between_special_tokens
    // );

    /**
     * @brief Decodes the logprobs for the prompt of a sequence group
     * 
     * @param seq_group The sequence group to decode
     * @param prompt_logprobs The logprobs to decode
     * @param position_offset Offset of the first index of the logprobs relative to the start of the sequence (for chunked prefill)
     * @param sp C++ copy of the sampling parameters
     */
    void decode_prompt_logprobs_inplace(
        SequenceGroup* seq_group,
        std::deque<std::unordered_map<int, Logprob>>& prompt_logprobs,
        size_t position_offset,
        SamplingParamsBackend* sp
    );

    std::pair<int, int>
    convert_prompt_ids_to_tokens(
        std::deque<int>& prompt_ids,
        std::deque<TokenVal*>& prev_tokens,
        int ids_boundary,
        bool skip_special_tokens
    );

    std::pair<int, int>
    detokenize_incrementally(
        std::deque<int>& all_input_ids,
        std::deque<TokenVal*>& prev_tokens,
        int ids_boundary,
        int& tokens_boundary,
        int prefix_offset,
        int read_offset,
        bool skip_special_tokens,
        bool space_between_special_tokens
    );

    int decode_sequence_inplace(Sequence* seq, SamplingParamsBackend* sp);
    /**
     * @brief Stop the finished sequence
     *        This checks things such as: whether the eos token was emitted,
     *        whether the max_tokens has been consumed, whether a stop string has been
     *        emitted, or if we have exceeded the max model len.
     * 
     * @param seq Sequence to be checked
     * @param sp Sampling Parameters
     */
    void maybe_stop_sequence(Sequence* seq, SamplingParamsBackend* sp, int new_char_count);

    /**
     * @brief Check if any stop strings are matched and truncate sequence output text accordingly.
     * 
     * @param seq Sequence to be checked
     * @param sp Sampling Parameters
     * @return Returns the stop string if matched or else None.
     */
    std::string check_stop_string(Sequence* seq, SamplingParamsBackend* sp);

    std::deque<int> finished_before;
    std::deque<int> finished_now;
    
private:
    Tokenizer* base_tokenizer_;
    std::vector<Tokenizer*> lora_tokenizer_;
    std::mutex mtx_;
    std::vector<OutputArgs> output_args_;
    std::string prefix_text;
    std::string new_text;
};



/************************************************************************************************************/
/********************************************* GLOBAL VARIABLES *********************************************/
extern OutputProcessor* managed_op;
/************************************************************************************************************/



/************************************************************************************************************/
/********************************************* PYTHON INTERFACE *********************************************/
OutputProcessor* PyGetOutputProcessor(py::object& tokenizer);
/************************************************************************************************************/

#endif