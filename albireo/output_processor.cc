#include "output_processor.h"
#include "comm.h"

Tokenizer::Tokenizer(py::object& other) {
    printf("Initializing Tokenizer ...\n");
    // Initialize "is_fast" from the Python tokenizer object
    is_fast_ = other.attr("is_fast").cast<bool>();

    // Extract all special tokens from the Python tokenizer object
    auto py_special_tokens = other.attr("all_special_tokens").cast<std::set<std::string>>();
    all_special_tokens_ = std::set<std::string>(py_special_tokens.begin(), py_special_tokens.end());

    // Extract added vocabulary from the Python tokenizer object
    added_vocab_ = other.attr("get_added_vocab")().cast<std::unordered_map<std::string, int>>();

    int max_id = 0;
    if (all_special_tokens_.size() > 0) {
        py::list special_tokens;
        for (auto& st: all_special_tokens_) {
            special_tokens.append(st);
        }
        auto special_ids = other.attr("convert_tokens_to_ids")(special_tokens).cast<std::vector<int>>();
        for (auto& st: special_ids) {
            all_special_token_ids_.insert(st);
            max_id = std::max(max_id, st);
        }
    }
    
    // Populate ID-to-token and token-to-string mappings
    auto py_vocab = other.attr("get_vocab")().cast<std::unordered_map<std::string, int>>();
    for (const auto& [token, id] : py_vocab) {
        max_id = std::max(max_id, id);
        id2token_[id] = token;
        // Create a Python list containing the current token
        py::list single_token_list;
        single_token_list.append(token);
        // Use the Python `convert_tokens_to_string` method to get the string representation
        std::string token_str = other.attr("convert_tokens_to_string")(single_token_list).cast<std::string>();
        token2str_[token] = token_str;
        id2str_[id] = token_str;
#ifdef ENABLE_DEBUG
        py::list single_id_list;
        single_id_list.append(id);
        std::string token_temp = other.attr("convert_ids_to_tokens")(single_id_list).cast<std::vector<std::string>>()[0];
        if (token != token_temp) {
            std::string err_msg = "Token ID: " + std::to_string(id) + ", " + token + " VS " + token_temp;
            throw std::runtime_error(err_msg);
        }

        // if (token != token_str) {
        //     printf("ID=%d token=%s string=%s\n", id, token.c_str(), token_str.c_str());
        // }
#endif
    }
    this->tokenizer_ = other;
    this->hash_id2token_.resize(max_id+1+10086);
    for (auto it = id2token_.begin(); it != id2token_.end(); it++) {
        auto& elem = this->hash_id2token_[it->first];
        elem.id    = it->first;
        elem.token = it->second;
        elem.text  = token2str_[it->second];
    }
    convert_tokens_to_string_fn_ = tokenizer_.attr("convert_tokens_to_string");
    printf("%s\n", this->to_string().c_str());
    for (int id: all_special_token_ids_) {
        py::list single_id_list;
        single_id_list.append(id);
        std::string token_temp = other.attr("convert_ids_to_tokens")(single_id_list).cast<std::vector<std::string>>()[0];

        py::list single_token_list;
        single_token_list.append(token_temp);
        std::string token_str = other.attr("convert_tokens_to_string")(single_token_list).cast<std::string>();

        auto& elem = this->hash_id2token_[id];
        elem.id = id;
        elem.is_special = true;
        elem.token = token_temp;
        elem.text  = token_str;

        printf("Special Token: id=%d token=%-30s text=%s\n", elem.id, elem.token.c_str(), elem.text.c_str());
    }

#ifdef ENABLE_DEBUG
    if (all_special_tokens_.size() > 0) {
        printf("Special Tokens: ");
        for (auto& st: all_special_tokens_) {
            printf("%s  ", st.c_str());
        }
        printf("\n");

        printf("Special Token Table:\n");
        for (auto& st: all_special_token_ids_) {
            printf("ID=%d, TOKEN=%s\n", st, id2token_[st].c_str());
        }
    }
    std::vector<int> test_ids = {27597, 19392, 16939, 19253};
    py::list test_token_ids;
    for (auto id: test_ids) {
        test_token_ids.append(id);
    }
    py::list test_tokens = other.attr("convert_ids_to_tokens")(test_token_ids);
    std::string test_str = other.attr("convert_tokens_to_string")(test_tokens).cast<std::string>();
    printf("TEST: %s\n", test_str.c_str());
#endif
}

Tokenizer::~Tokenizer() {
    printf("Freeing Tokenizer ...\n");
}

TokenVal* Tokenizer::find(int id) {
    return &hash_id2token_[id];
}

std::string Tokenizer::convert_tokens_to_string() {
    // Concatenate tokens into a single string using the Python tokenizer method
    // auto py_result = py::module::import("pybind11").attr("convert_tokens_to_string")();
    // return py_result.cast<std::string>();
    return "";
}

std::string Tokenizer::convert_id_to_token(int id, bool skip_special_token) {
    if (skip_special_token == true && 
        this->all_special_token_ids_.find(id) != this->all_special_token_ids_.end()) {
        return "";
    }
    // Check if the ID exists in the id2token_ mapping
    auto it = id2token_.find(id);
    if (it != id2token_.end()) {
        return it->second;
    }

    /** If not found, return an empty string or a placeholder
     * The Sampler's vocabulary size is aligned to 128, which may exceed the actual vocabulary size. 
     * As a result, there is a small chance that the sampled token falls outside the valid vocabulary.
     * 
     * https://github.com/QwenLM/Qwen2.5/issues/147
     */
    return "";
}

std::string Tokenizer::convert_token_to_string(std::string& token, bool skip_special_token) {
    if (token == "") {
        return "";
    }
    if (skip_special_token == true && 
        this->all_special_tokens_.find(token) != this->all_special_tokens_.end()) {
        return "";
    }
    auto it = token2str_.find(token);
    if (it != token2str_.end()) {
        return it->second;
    }
    return "";
}

std::vector<std::string> Tokenizer::convert_ids_to_tokens(std::deque<int>& ids, int start, int end, bool skip_special_token) {
    // py::list py_ids;
    // for (int idx = start; idx < end; idx++) {
    //     py_ids.append(ids[idx]);
    // }
    // return tokenizer_.attr("convert_ids_to_tokens")(py_ids, skip_special_token=skip_special_token).cast<std::vector<std::string>>();

    std::vector<std::string> ret;
    for (int idx = start; idx < end; idx++) {
        if (skip_special_token == true && 
            this->all_special_token_ids_.find(ids[idx]) != this->all_special_token_ids_.end()) {
            continue;
        }
        ret.emplace_back(this->convert_id_to_token(ids[idx], skip_special_token));
    }
    return ret;
}

std::string Tokenizer::convert_tokens_to_string(std::deque<std::string>& tokens, int start, int end) {
    py::list py_tokens_;
    for (int idx = start; idx < end; idx++) {
        py_tokens_.append(tokens[idx]);
    }
    return tokenizer_.attr("convert_tokens_to_string")(py_tokens_).cast<std::string>();
}

std::string Tokenizer::convert_tokens_to_string(std::deque<TokenVal*>& tokens, int start, int end) {
    py::list py_tokens_;
    for (int idx = start; idx < end; idx++) {
        py_tokens_.append(tokens[idx]->token);
    }
    // return tokenizer_.attr("convert_tokens_to_string")(py_tokens_).cast<std::string>();
    // py::str ret = convert_tokens_to_string_fn_(py_tokens_);
    // return ret;
    return convert_tokens_to_string_fn_(py_tokens_).cast<std::string>();
}

std::string Tokenizer::convert_id_to_string(int id, bool skip_special_token) {
    if (skip_special_token == true && 
        this->all_special_token_ids_.find(id) != this->all_special_token_ids_.end()) {
        return "";
    }
    auto it = id2str_.find(id);
    if (it != id2str_.end()) {
        return it->second;
    }
    return "";
}

std::string Tokenizer::convert_ids_to_string(std::deque<int>& ids, bool skip_special_token) {
    std::ostringstream oss;
    // oss << convert_id_to_string(ids[0]);
    for (size_t i = 0; i < ids.size(); i++) {
        oss << convert_id_to_string(ids[i], skip_special_token);
    }
    return oss.str();
}

std::set<std::string>& Tokenizer::all_special_tokens() {
    // Return reference to the set of all special tokens
    return all_special_tokens_;
}

std::unordered_map<std::string, int>& Tokenizer::get_added_vocab() {
    // Return reference to the list of added vocabulary
    return added_vocab_;
}

bool Tokenizer::is_fast() {
    // Return the "is_fast" flag
    return is_fast_;
}

std::string Tokenizer::to_string() {
    std::ostringstream oss;
    oss << "Tokenizer: is_fast="      << std::boolalpha << is_fast_ << ", "
        << "all_special_tokens.size=" << all_special_tokens_.size() << ", " 
        << "added_vocab.size="        << added_vocab_.size()        << ", "
        << "id2token.size="           << id2token_.size()           << ", "
        << "token2str="               << token2str_.size();
    return oss.str();
}



OutputProcessor::OutputProcessor(py::object& tokenizer) {
    printf("Initializing OutputProcessor ...\n");
    base_tokenizer_ = new Tokenizer(tokenizer);
    output_args_.resize(32);

    printf("%s\n", base_tokenizer_->to_string().c_str());
}

OutputProcessor::~OutputProcessor() {
    printf("Freeing OutputProcessor ...\n");
    albireo_delete_ptr(base_tokenizer_);
}

std::string OutputProcessor::decode(int token_id, int lora_id, bool skip_special_token) {
    if (lora_id == -1) {
        return this->base_tokenizer_->convert_id_to_string(token_id, skip_special_token);
    } else {
        // TODO
    }
    return "";
}

std::string OutputProcessor::decode(std::deque<int>& token_ids, int lora_id, bool skip_special_token) {
    if (lora_id == -1) {
        return this->base_tokenizer_->convert_ids_to_string(token_ids, skip_special_token);
    } else {
        // TODO
    }
    return "";
}

std::pair<int, int>
OutputProcessor::convert_prompt_ids_to_tokens(
    std::deque<int>& prompt_ids,
    std::deque<TokenVal*>& prev_tokens,
    int ids_boundary,
    bool skip_special_tokens
) {
    int prefix_offset = std::max(0, ids_boundary - 2 - INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET);
    for (int i = prefix_offset; i < ids_boundary; i++) {
        TokenVal* new_token = this->base_tokenizer_->find(prompt_ids[i]);
        if (skip_special_tokens == true && new_token->is_special == true) {
            continue;
        }
        prev_tokens.push_back(new_token);
    }
    int read_offset = (int) prev_tokens.size();
    prefix_offset = std::max(0, read_offset - INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET);
    return std::make_pair(prefix_offset, read_offset);
}

std::pair<int, int>
OutputProcessor::detokenize_incrementally(
    std::deque<int>& all_input_ids,
    std::deque<TokenVal*>& prev_tokens,
    int ids_boundary,
    int& tokens_boundary,
    int prefix_offset,
    int read_offset,
    bool skip_special_tokens,
    bool space_between_special_tokens
) {
    bool is_first_iter = prev_tokens.size() == 0;
    if (is_first_iter) {
        auto ret = this->convert_prompt_ids_to_tokens(
            all_input_ids, prev_tokens, ids_boundary-1, skip_special_tokens
        );
        prefix_offset = ret.first;
        read_offset = ret.second;
        tokens_boundary = (int) prev_tokens.size();
    }

    auto new_token = this->base_tokenizer_->find(all_input_ids[ids_boundary-1]);

    if (tokens_boundary == (int) prev_tokens.size()) {
        prev_tokens.emplace_back(new_token);
    } else {
        prev_tokens.back() = new_token;
    }

    prefix_text.clear();
    new_text.clear();
    if (read_offset == prefix_offset) {
    } else if (read_offset == prefix_offset + 1) {
        if (!(skip_special_tokens == true && prev_tokens[prefix_offset]->is_special == true)) {
            prefix_text = prev_tokens[prefix_offset]->text;
        }
    } else {
        prefix_text = this->base_tokenizer_->convert_tokens_to_string(prev_tokens, prefix_offset, read_offset);
    }
    if (prefix_offset + 1 == (int) prev_tokens.size()) {
        if (!(skip_special_tokens == true && prev_tokens[prefix_offset]->is_special == true)) {
            new_text = prev_tokens[prefix_offset]->text;
        }
    } else {
        new_text = this->base_tokenizer_->convert_tokens_to_string(prev_tokens, prefix_offset, (int) prev_tokens.size());
    }

    if (new_text.size() <= prefix_text.size() || is_utf8_replacement_char(new_text) == true) {
        new_text.clear();
        return std::make_pair(prefix_offset, read_offset);
    }
    // new_text = new_text.substr(prefix_text.size());
    new_text.erase(0, prefix_text.size());
    return std::make_pair(read_offset, (int) prev_tokens.size());
}

void OutputProcessor::decode_prompt_logprobs_inplace(
    SequenceGroup* seq_group,
    std::deque<std::unordered_map<int, Logprob>>& prompt_logprobs,
    size_t position_offset,
    SamplingParamsBackend* sp
) {
    auto seq = seq_group->get_seqs()[0];        
    auto all_token_ids = seq->get_token_ids(); // prompt + output
    int prefix_offset = -1;
    int read_offset = 0;
    int next_iter_prefix_offset = 0;
    int next_iter_read_offset = 0;
    TokenVal* next_iter_token = nullptr;
    std::deque<TokenVal*> prev_tokens;
    
    for (size_t token_position_in_logprob = 0; token_position_in_logprob < prompt_logprobs.size(); token_position_in_logprob++) {
        auto& prompt_logprobs_for_token = prompt_logprobs[token_position_in_logprob];
        int token_position = (int) (position_offset + token_position_in_logprob);
        if (prompt_logprobs_for_token.size() == 0) {
            continue;
        }
        int tokens_boundary = (int) prev_tokens.size();

        int curr_token_id = all_token_ids[token_position];
        for (auto iter = prompt_logprobs_for_token.begin(); iter != prompt_logprobs_for_token.end(); iter++) {
            auto& token_id       = iter->first;
            auto& sample_logprob = iter->second;

            if (sample_logprob.decoded_token.empty() == true && token_id != INVALID_TOKEN_ID) {
                // construct a prompt ids array with sampled token
                all_token_ids[token_position] = token_id;
                
                auto ret = detokenize_incrementally(
                    all_token_ids, 
                    prev_tokens, 
                    token_position+1, 
                    tokens_boundary,
                    prefix_offset, 
                    read_offset, 
                    sp->skip_special_tokens,
                    sp->spaces_between_special_tokens
                );

                auto& new_prefix_offset = ret.first;
                auto& new_read_offset   = ret.second;

                // auto new_text = this->decode(token_id, -1, sp->skip_special_tokens);

                sample_logprob.decoded_token = new_text;

                // Use the offsets & prev tokens corresponding to
                // real tokens to ensure detokenization is consistent
                // actual with prompt.
                if (token_id == curr_token_id) {
                    next_iter_prefix_offset = new_prefix_offset;
                    next_iter_read_offset = new_read_offset;
                    next_iter_token = prev_tokens.back();
                }
            }
        }
        // Advance to the next token position.
        prefix_offset = next_iter_prefix_offset;
        read_offset = next_iter_read_offset;
        prev_tokens.back() = next_iter_token;

        all_token_ids[token_position] = curr_token_id;
    }
}

void OutputProcessor::process_prompt(
    std::deque<SequenceGroupMetadata*>& groups, 
    SchedulerOutputs* outputs, 
    SamplingParamsBackend* sp,
    std::vector<std::deque<std::unordered_map<int, Logprob>>>& logprobs
) {
    finished_before.clear();
    finished_now.clear();

    std::unordered_map<int, Logprob> logprobs_none;
    for (int i = 0; i < (int) groups.size(); i++) {
        // auto& group = groups[i];
        auto& scheduled_seq_group = outputs->scheduled_seq_groups[i];
        auto& seq_group = scheduled_seq_group.sg;

        if (seq_group->prompt_logprobs.size() == 0) {
            seq_group->prompt_logprobs.emplace_back(logprobs_none);
            seq_group->prompt_logprobs.insert(
                seq_group->prompt_logprobs.end(),
                logprobs[i].begin(),
                logprobs[i].end()
            );
            auto& prompt_logprobs = seq_group->prompt_logprobs;
            if (sp->detokenize == true) {
                this->decode_prompt_logprobs_inplace(
                    seq_group, 
                    prompt_logprobs,
                    0,
                    sp
                );
            }
        } else {
            auto& prompt_logprobs = logprobs[i];
            if (sp->detokenize == true) {
                this->decode_prompt_logprobs_inplace(
                    seq_group, 
                    prompt_logprobs,
                    seq_group->prompt_logprobs.size(),
                    sp
                );
            }
            seq_group->prompt_logprobs.insert(
                seq_group->prompt_logprobs.end(),
                logprobs[i].begin(),
                logprobs[i].end()
            );
        }
    }
}

int OutputProcessor::decode_sequence_inplace(Sequence* seq, SamplingParamsBackend* sp) {
    auto& all_input_ids = seq->get_token_ids();
    int token_id_generated_this_iteration = all_input_ids.back();
    int new_char_count = 0;
    
    if (unlikely(seq->tokens.size() == 0)) {
        auto ret = convert_prompt_ids_to_tokens(
            all_input_ids,
            seq->tokens,
            (int) all_input_ids.size() - 1,
            sp->skip_special_tokens
        );
        seq->prefix_offset = ret.first;
        seq->read_offset = ret.second;
    }

    int tokens_boundary = (int) seq->tokens.size();
    auto& logprobs = seq->output_logprobs.back();
    if (logprobs.size() > 0) {
        size_t num_ids = all_input_ids.size();
        for (auto it = logprobs.begin(); it != logprobs.end(); it++) {
            auto& token_id = it->first;
            auto& sample_logprob = it->second;

            if (sample_logprob.decoded_token.empty() == true && token_id != INVALID_TOKEN_ID) {
                all_input_ids[num_ids-1] = token_id;

                auto ret = detokenize_incrementally(
                    all_input_ids, 
                    seq->tokens, 
                    (int) num_ids, 
                    tokens_boundary,
                    seq->prefix_offset, 
                    seq->read_offset, 
                    sp->skip_special_tokens,
                    sp->spaces_between_special_tokens
                );

                auto& prefix_offset     = ret.first;
                auto& read_offset       = ret.second;
                sample_logprob.decoded_token = new_text;
                if (token_id == token_id_generated_this_iteration) {
                    // sample_logprob.decoded_token = new_decoded_token_text;
                    seq->prefix_offset = prefix_offset;
                    seq->read_offset = read_offset;
                    seq->output_text += new_text;
                    new_char_count = (int) new_text.size();
                }
            }
        }
        all_input_ids[num_ids-1] = token_id_generated_this_iteration;
    }

    return new_char_count;
}

void OutputProcessor::process_output(
    std::deque<SequenceGroupMetadata*>& groups, 
    SchedulerOutputs* outputs, 
    SamplingParamsBackend* sp,
    std::vector<int>& output_tokens, 
    std::vector<std::unordered_map<int, Logprob>>& logprobs
) {
    if (sp->best_of > 1 || sp->use_beam_search == true) {
        return;
    }

    finished_before.clear();
    finished_now.clear();

    for (int i = 0; i < (int) groups.size(); i++) {
        // auto& group = groups[i];
        auto& scheduled_seq_group = outputs->scheduled_seq_groups[i];
        auto& seq_group = scheduled_seq_group.sg;

        if (unlikely(seq_group->is_finished() == true)) {
            finished_before.push_back(i);
            continue;
        }

        // seq_group->update_num_computed_tokens(scheduled_seq_group.token_chunk_size);
        auto& seq = seq_group->seqs[0];
        seq->append_token_id(output_tokens[i], logprobs[i]);
        seq->data->update_num_computed_tokens(scheduled_seq_group.token_chunk_size);

        int new_char_count = decode_sequence_inplace(seq, sp);
        // auto& output_logprobs = seq->output_logprobs[seq->output_logprobs.size()-1];
        // auto& last_token_id = output_tokens[i];
        // auto& all_input_ids = seq->get_token_ids();
        // // size_t len_tokens = 0;

        // for (auto it = output_logprobs.begin(); it != output_logprobs.end(); it++) {
        //     if (seq->tokens.size() == 0) {
        //         // Convert prompt ids to tokens
        //         for (int i = 0; i < (int) all_input_ids.size() - 1; i++) {
        //             seq->tokens.emplace_back(this->decode(all_input_ids[i], -1, sp->skip_special_tokens));
        //         }
        //     }
        //     it->second.decoded_token = this->decode(it->first, -1, sp->skip_special_tokens);
        //     if (it->first == last_token_id) {
        //         seq->tokens.push_back(it->second.decoded_token);
        //         // len_tokens = it->second.decoded_token.size();
        //         // seq->output_text += " " + it->second.decoded_token;
        //     }
        // }
        // seq->prefix_offset = seq->read_offset;
        // seq->read_offset = seq->read_offset + 1;

        maybe_stop_sequence(seq, sp, new_char_count);

        if (unlikely(seq->is_finished() == true)) {
            managed_scheduler->free_seq(seq);
        }

        if (unlikely(seq_group->is_finished() == true)) {
            finished_now.push_back(i);
        }
    }
    if (finished_now.size() > 0) {
#ifdef ENABLE_DEBUG
        printf("%lu sequence groups are finished now (%lu finished before)\n", finished_now.size(), finished_before.size());
#endif
        managed_scheduler->free_finished_seq_groups();
    }
}

void OutputProcessor::process_output(
    std::deque<SequenceGroupMetadata*>& groups, 
    SchedulerOutputs* outputs, 
    SamplingParamsBackend* sp
    // std::vector<int>& output_tokens, 
    // std::vector<std::unordered_map<int, Logprob>>& logprobs
) {
    if (sp->best_of > 1 || sp->use_beam_search == true) {
        return;
    }

    finished_before.clear();
    finished_now.clear();

    for (int i = 0; i < (int) groups.size(); i++) {
        // auto& group = groups[i];
        auto& scheduled_seq_group = outputs->scheduled_seq_groups[i];
        auto& seq_group = scheduled_seq_group.sg;

        if (unlikely(seq_group->is_finished() == true)) {
            seq_group->output->finished = true;
            finished_before.push_back(i);
            continue;
        }

        // seq_group->update_num_computed_tokens(scheduled_seq_group.token_chunk_size);
        auto& seq = seq_group->seqs[0];
        // seq->append_token_id(output_tokens[i], logprobs[i]);
        // seq->data->update_num_computed_tokens(scheduled_seq_group.token_chunk_size);

        int new_char_count = decode_sequence_inplace(seq, sp);

        maybe_stop_sequence(seq, sp, new_char_count);

        if (unlikely(seq->is_finished() == true)) {
            seq->output->finish = true;
            managed_scheduler->free_seq(seq);
        }

        if (unlikely(seq_group->is_finished() == true)) {
            seq_group->output->finished = true;
            finished_now.push_back(i);
        }
    }
    if (finished_now.size() > 0) {
#ifdef ENABLE_DEBUG
        printf("%lu sequence groups are finished now (%lu finished before)\n", finished_now.size(), finished_before.size());
#endif
        managed_scheduler->free_finished_seq_groups();
    }
}

void process_output_mt_(void* output_arg) {
    OutputArgs* arg = (OutputArgs*)  output_arg;

    for (int i = arg->begin; i < arg->end; i++) {
        auto& scheduled_seq_group = arg->outputs->scheduled_seq_groups[i];
        auto& seq_group = scheduled_seq_group.sg;

        if (seq_group->is_finished() == true) {
            arg->before->operator[](i) = true;
            return;
        }

        seq_group->update_num_computed_tokens(scheduled_seq_group.token_chunk_size);
        auto& seq = seq_group->seqs[0];
        seq->append_token_id(arg->output_tokens->operator[](i), arg->logprobs->operator[](i));
        int new_char_count = arg->processor->decode_sequence_inplace(seq, arg->sp);

        arg->processor->maybe_stop_sequence(seq, arg->sp, new_char_count);

        if (seq_group->is_finished() == true) {
            arg->now->operator[](i) = true;
        }
    }
}

void OutputProcessor::process_output_mt(
    std::deque<SequenceGroupMetadata*>& groups, 
    SchedulerOutputs* outputs, 
    SamplingParamsBackend* sp,
    std::vector<int>& output_tokens, 
    std::vector<std::unordered_map<int, Logprob>>& logprobs
) {
    if (sp->best_of > 1 || sp->use_beam_search == true) {
        return;
    }

    int NUM_PER_TASK = 16;
    output_args_.resize((groups.size() - 1) / NUM_PER_TASK + 1);
    std::vector<bool> before(groups.size(), false);
    std::vector<bool> now(groups.size(), false);
    std::list<std::future<void>> futures;

    for (int i = 0; i < (int) output_args_.size(); i++) {
        auto& arg = output_args_[i];
        arg.begin = i * NUM_PER_TASK;
        arg.end = std::min(i * NUM_PER_TASK + NUM_PER_TASK, (int) groups.size());

        arg.output_tokens = &output_tokens;
        arg.logprobs = &logprobs;
        arg.before = &before;
        arg.now = &now;
        
        arg.outputs = outputs;
        arg.sp = sp;

        arg.processor = this;

        futures.push_back(managed_tp->enqueue(process_output_mt_, &arg));
    }

    finished_before.clear();
    finished_now.clear();

    for (auto& future: futures) {
        future.wait();
    }

    for (int i = 0; i < (int) groups.size(); i++) {
        if (before[i] == true) {
            finished_before.push_back(i);
            continue;
        }
        auto& scheduled_seq_group = outputs->scheduled_seq_groups[i];
        auto& seq_group = scheduled_seq_group.sg;
        auto& seq = seq_group->seqs[0];
        if (seq->is_finished() == true) {
            managed_scheduler->free_seq(seq);
        }
        if (now[i] == true) {
            finished_now.push_back(i);
        }
    }
    if (finished_now.size() > 0) {
#ifdef ENABLE_DEBUG
        printf("%lu sequence groups are finished now (%lu finished before)\n", finished_now.size(), finished_before.size());
#endif
        managed_scheduler->free_finished_seq_groups();
    }
}

void OutputProcessor::detokenize(
    std::vector<int>& output_tokens, 
    std::vector<std::unordered_map<int, Logprob>>& logprobs,
    std::vector<std::deque<std::unordered_map<int, Logprob>>>& prompt_logprobs
) {
    // Retrieve the scheduling result for the current round, ensuring that the data in `output_tokens` 
    // and `logprobs` aligns one-to-one with the elements in the scheduled sequence groups.
    std::tuple<std::deque<SequenceGroupMetadata*>, SchedulerOutputs*, bool> ret = managed_scheduler->pull_exec();

    auto& groups  = std::get<0>(ret);
    auto& outputs = std::get<1>(ret);
    // auto is_async = std::get<2>(ret);

    int start = 0;
    int end   = (int) groups.size();

    if (start == end) {
        return;
    }
#ifdef ENABLE_DEBUG
    if (output_tokens.size() != logprobs.size() || output_tokens.size() != groups.size()) {
        std::string err_msg = std::to_string(groups.size()) + " sequence groups are scheduled, but get" +
                       std::to_string(output_tokens.size()) + " output tokens and" + 
                       std::to_string(logprobs.size()) + " logprobs";
        throw std::runtime_error(err_msg);
    }
#endif

    auto sampling_params = outputs->scheduled_seq_groups[0].sg->sp_backend;
    if (sampling_params == nullptr) {
        throw std::runtime_error("Sampling Parameter is nullptr, sampling is not enabled\n");
    }

    if (outputs->in_prefill_mode == true && prompt_logprobs.size() == groups.size()) {
        process_prompt(groups, outputs, sampling_params, prompt_logprobs);
    }

    process_output(groups, outputs, sampling_params, output_tokens, logprobs);
}

void OutputProcessor::set_sampled_tokens(
    std::vector<int>& output_tokens, 
    std::vector<std::unordered_map<int, Logprob>>& logprobs
) {
    // Retrieve the scheduling result for the current round, ensuring that the data in `output_tokens` 
    // and `logprobs` aligns one-to-one with the elements in the scheduled sequence groups.
    std::tuple<std::deque<SequenceGroupMetadata*>, SchedulerOutputs*, bool> ret = managed_scheduler->pull_exec();

    auto& groups  = std::get<0>(ret);
    auto& outputs = std::get<1>(ret);
    // auto is_async = std::get<2>(ret);

    int start = 0;
    int end   = (int) groups.size();

    if (start == end) {
        return;
    }

    auto sp = outputs->scheduled_seq_groups[0].sg->sp_backend;
    if (sp == nullptr) {
        throw std::runtime_error("Sampling Parameter is nullptr, sampling is not enabled\n");
    }

    if (sp->best_of > 1 || sp->use_beam_search == true) {
        return;
    }

    for (int i = 0; i < (int) groups.size(); i++) {
        // auto& group = groups[i];
        auto& scheduled_seq_group = outputs->scheduled_seq_groups[i];
        auto& seq_group = scheduled_seq_group.sg;

        // seq_group->update_num_computed_tokens(scheduled_seq_group.token_chunk_size);
        auto& seq = seq_group->seqs[0];
        seq->append_token_id(output_tokens[i], logprobs[i]);
        seq->data->update_num_computed_tokens(scheduled_seq_group.token_chunk_size);
    }
}

void OutputProcessor::detokenize_async(
    std::vector<std::deque<std::unordered_map<int, Logprob>>>& prompt_logprobs
) {
    // Retrieve the scheduling result for the current round, ensuring that the data in `output_tokens` 
    // and `logprobs` aligns one-to-one with the elements in the scheduled sequence groups.
    std::tuple<std::deque<SequenceGroupMetadata*>, SchedulerOutputs*, bool> ret = managed_scheduler->pull_exec();

    auto& groups  = std::get<0>(ret);
    auto& outputs = std::get<1>(ret);
    // auto is_async = std::get<2>(ret);

    int start = 0;
    int end   = (int) groups.size();

    if (start == end) {
        return;
    }

    auto sampling_params = outputs->scheduled_seq_groups[0].sg->sp_backend;
    if (sampling_params == nullptr) {
        throw std::runtime_error("Sampling Parameter is nullptr, sampling is not enabled\n");
    }

    if (outputs->in_prefill_mode == true && prompt_logprobs.size() == groups.size()) {
        process_prompt(groups, outputs, sampling_params, prompt_logprobs);
    }

    process_output(groups, outputs, sampling_params);
}

void OutputProcessor::maybe_stop_sequence(Sequence* seq, SamplingParamsBackend* sp, int new_char_count) {
    if (seq->get_output_len() < sp->min_tokens) {
        return;
    }
    
    int last_token_id = seq->get_last_token_id();
    if (sp->ignore_eos == false && last_token_id == seq->eos_token_id) {
        if (new_char_count > 0 && sp->include_stop_str_in_output == false) {
            seq->output_text = seq->output_text.substr(0, seq->output_text.size() - new_char_count);
        }
        seq->status = SequenceStatus::FINISHED_STOPPED;
        return;
    }

    if (sp->stop_token_ids.find(last_token_id) != sp->stop_token_ids.end()) {
        if (new_char_count > 0 && sp->include_stop_str_in_output == false) {
            seq->output_text = seq->output_text.substr(0, seq->output_text.size() - new_char_count);
        }
        seq->status = SequenceStatus::FINISHED_STOPPED;
        seq->stop_reason = seq->tokens[seq->tokens.size()-1]->token;
        return;
    }

    auto stop_str = check_stop_string(seq, sp);
    if (stop_str.size() > 0) {
        seq->status = SequenceStatus::FINISHED_STOPPED;
        seq->stop_reason = stop_str;
        return;
    }

    if (seq->get_len() >= managed_scheduler->max_model_len()) {
        seq->status = SequenceStatus::FINISHED_LENGTH_CAPPED;
    }
    if (seq->get_output_len() >= sp->max_tokens) {
        seq->status = SequenceStatus::FINISHED_LENGTH_CAPPED;
    }
}

std::string OutputProcessor::check_stop_string(Sequence* seq, SamplingParamsBackend* sp) {
    if (seq->tokens.size() == 0) {
        return "";
    }
    auto& token_str = seq->tokens[seq->tokens.size() - 1]->token;
    if (token_str.size() == 0) {
        return "";
    }

    for (auto& stop_str: sp->stop) {
        int stop_string_len = (int) stop_str.size();
        int pos = (int) (seq->output_text.size() - token_str.size());
        pos = std::max(pos - stop_string_len, 0);
        size_t found = seq->output_text.find(stop_str, (size_t) pos);
        if (found == std::string::npos) {
            continue;
        }

        if (sp->include_stop_str_in_output == true) {
            found += stop_string_len;
            if (found >= seq->output_text.size()) {
                return stop_str;
            }
        }
        seq->output_text = seq->output_text.substr(0, found);
        return stop_str;
    }
    return "";
}

OutputProcessor* PyGetOutputProcessor(py::object& tokenizer) {
    if (managed_op == nullptr) {
        // will be freed in the deconstructor of tracker
        managed_op = new OutputProcessor(tokenizer);
    } 
    return managed_op;
}