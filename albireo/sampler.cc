#include "sampler.h"

SamplingParamsBackend::SamplingParamsBackend(int identifier) {
    this->id          = identifier;
    this->ref         = 0;
    this->obj_id      = 0;
    this->shm_backend = nullptr;
    this->shm_dumped  = false;
}

SamplingParamsBackend::SamplingParamsBackend(SamplingParamsShm* other) {
    this->shm_dumped                = false;
    this->ref                       = 0;
    this->obj_id                    = 0;
    this->shm_backend               = other;
    this->use_beam_search           = other->use_beam_search;
    this->ignore_eos                = other->ignore_eos;
    this->id                        = other->shm_id;
    this->n                         = other->n;
    this->best_of                   = other->best_of;
    this->top_k                     = other->top_k;
    this->seed                      = other->seed;
    this->max_tokens                = other->max_tokens;
    this->min_tokens                = other->min_tokens;
    this->logprobs                  = other->logprobs;
    this->prompt_logprobs           = other->prompt_logprobs;
    this->output_text_buffer_length = other->output_text_buffer_length;
    this->presence_penalty          = other->presence_penalty;
    this->frequency_penalty         = other->frequency_penalty;
    this->repetition_penalty        = other->repetition_penalty;
    this->temperature               = other->temperature;
    this->top_p                     = other->top_p;
    this->min_p                     = other->min_p;
    this->length_penalty            = other->length_penalty;
    for (auto id: other->stop_token_ids) {
        this->stop_token_ids.insert(id);
    }
    // this->stop_token_ids.insert(this->stop_token_ids.end(), other->stop_token_ids.begin(), other->stop_token_ids.end());
}

void SamplingParamsBackend::init(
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
) {
    this->use_beam_search               = use_beam_search;
    this->ignore_eos                    = ignore_eos;
    this->detokenize                    = detokenize;
    this->skip_special_tokens           = skip_special_tokens;
    this->spaces_between_special_tokens = spaces_between_special_tokens;
    this->include_stop_str_in_output    = include_stop_str_in_output;
    this->n                             = n;
    this->best_of                       = best_of;
    this->top_k                         = top_k;
    this->seed                          = seed;
    this->max_tokens                    = max_tokens;
    this->min_tokens                    = min_tokens;
    this->logprobs                      = logprobs;
    this->prompt_logprobs               = prompt_logprobs;
    this->output_text_buffer_length     = output_text_buffer_length;
    this->truncate_prompt_tokens        = truncate_prompt_tokens;
    this->presence_penalty              = presence_penalty;
    this->frequency_penalty             = frequency_penalty;
    this->repetition_penalty            = repetition_penalty;
    this->temperature                   = temperature;
    this->top_p                         = top_p;
    this->min_p                         = min_p;
    this->length_penalty                = length_penalty;
    switch (early_stopping) {
        case 1:
            this->early_stopping        = EarlyStoppingType::TRUE;
            break;
        case 2:
            this->early_stopping        = EarlyStoppingType::FALSE;
            break;
        case 3:
            this->early_stopping        = EarlyStoppingType::NEVER;
            break;
        default:
            this->early_stopping        = EarlyStoppingType::FALSE;
    }
    this->stop                          = stop;
    this->stop_token_ids                = stop_token_ids;
    this->all_stop_token_ids            = all_stop_token_ids;
    // TODO: set logits processors
    this->logits_processors             = logits_processors; 
}

void SamplingParamsBackend::reset() {
    use_beam_search               = false;
    ignore_eos                    = false;
    detokenize                    = true;
    skip_special_tokens           = true;
    spaces_between_special_tokens = true;
    include_stop_str_in_output    = true;
    initialized                   = false;
    n                             = 1;
    best_of                       = INVALID_INTEGER;
    top_k                         = -1;
    seed                          = INVALID_INTEGER;
    max_tokens                    = 16;
    min_tokens                    = 0;
    logprobs                      = INVALID_INTEGER;
    prompt_logprobs               = INVALID_INTEGER;
    output_text_buffer_length     = 0;
    truncate_prompt_tokens        = INVALID_INTEGER;
    presence_penalty              = 0.0;
    frequency_penalty             = 0.0;
    repetition_penalty            = 1.0;
    temperature                   = 1.0;
    top_p                         = 1.0;
    min_p                         = 0.0;
    length_penalty                = 1.0;
    // ref                        = 0;
    early_stopping                = EarlyStoppingType::FALSE;
    stop.clear();
    stop_token_ids.clear();
    all_stop_token_ids.clear();
    logits_processors             = nullptr;
    shm_dumped                    = false;
    if (shm_backend != nullptr) {
        shm_backend->reset();
    }
}

void SamplingParamsBackend::to_shm() {
    if (shm_backend == nullptr) {
        std::string err_msg = "Cannot dump SamplingParamsBackend " + std::to_string(id) + " to shared memory";
        throw std::runtime_error(err_msg.c_str());
    }

    if (shm_dumped == false) {
        this->shm_backend->use_beam_search           = this->use_beam_search;
        this->shm_backend->ignore_eos                = this->ignore_eos;
        this->shm_backend->n                         = this->n;
        this->shm_backend->best_of                   = this->best_of;
        this->shm_backend->top_k                     = this->top_k;
        this->shm_backend->seed                      = this->seed;
        this->shm_backend->max_tokens                = this->max_tokens;
        this->shm_backend->min_tokens                = this->min_tokens;
        this->shm_backend->logprobs                  = this->logprobs;
        this->shm_backend->prompt_logprobs           = this->prompt_logprobs;
        this->shm_backend->output_text_buffer_length = this->output_text_buffer_length;
        this->shm_backend->presence_penalty          = this->presence_penalty;
        this->shm_backend->frequency_penalty         = this->frequency_penalty;
        this->shm_backend->repetition_penalty        = this->repetition_penalty;
        this->shm_backend->temperature               = this->temperature;
        this->shm_backend->top_p                     = this->top_p;
        this->shm_backend->min_p                     = this->min_p;
        this->shm_backend->length_penalty            = this->length_penalty;
        this->shm_backend->set_stop_token_ids(this->stop_token_ids);
        this->shm_dumped = true;
    }
}

std::string SamplingParamsBackend::to_string() {
    std::ostringstream oss;
    oss << "SamplingParamsBackend "          << id  << "(ref=" << ref                         << ") : "
        << "initialzed: "                    << initialized                                   << ", "
        << "use_beam_search: "               << std::boolalpha << use_beam_search             << ", "
        << "ignore_eos: "                    << ignore_eos                                    << ", "
        << "detokenize: "                    << detokenize                                    << ", "
        << "skip_special_tokens: "           << skip_special_tokens                           << ", "
        << "spaces_between_special_tokens: " << spaces_between_special_tokens                 << ", "
        << "include_stop_str_in_output: "    << include_stop_str_in_output                    << ", "
        << "n: "                             << n                                             << ", "
        << "best_of: "                       << best_of                                       << ", "
        << "top_k: "                         << top_k                                         << ", "
        << "seed: "                          << seed                                          << ", "
        << "max_tokens: "                    << max_tokens                                    << ", "
        << "min_tokens: "                    << min_tokens                                    << ", "
        << "logprobs: "                      << logprobs                                      << ", "
        << "prompt_logprobs: "               << prompt_logprobs                               << ", "
        << "output_text_buffer_length: "     << output_text_buffer_length                     << ", "
        << "truncate_prompt_tokens: "        << truncate_prompt_tokens                        << ", "
        << "presence_penalty: "              << presence_penalty                              << ", "
        << "frequency_penalty: "             << frequency_penalty                             << ", "
        << "repetition_penalty: "            << repetition_penalty                            << ", "
        << "temperature: "                   << temperature                                   << ", "
        << "top_p: "                         << top_p                                         << ", "
        << "min_p: "                         << min_p                                         << ", "
        << "length_penalty: "                << length_penalty                                << ", "
        << "early_stopping: "                << early_stopping_type_to_string(early_stopping) << ", "
        << "stop: [";
    for (const auto &s : stop) {
        oss << "\"" << s << "\", ";
    }
    if (!stop.empty()) oss.seekp(-2, oss.cur); // Remove trailing ", "
    oss << "], "
        << "stop_token_ids: [";
    for (const auto &id : stop_token_ids) {
        oss << id << ", ";
    }
    if (!stop_token_ids.empty()) oss.seekp(-2, oss.cur); // Remove trailing ", "
    oss << "]";
    return oss.str();
}



SamplingParamsManager::SamplingParamsManager(bip::managed_shared_memory* shm_base) : next_id_(0) {
    printf("Initializing SamplingParamsManager ...\n");
    this->shm_base_ = shm_base;
}

SamplingParamsManager::~SamplingParamsManager() {
    printf("Freeing SamplingParamsManager ...\n");
    printf("    SamplingParamsManager: %d instances are allocated, %lu are released\n", next_id_, free_.size());
    // Clean up all freed SamplingParamsBackend instances.
    for (auto& pair : all_) {
        auto shm_backend = pair.second->shm_backend;
        albireo_delete_ptr(pair.second);
        if (shm_backend != nullptr) {
            std::string name = "sp_" + std::to_string(shm_backend->shm_id);
            this->shm_base_->destroy<SamplingParamsShm>(name.c_str());
        }
    }
    free_.clear();
}

SamplingParamsShm* SamplingParamsManager::alloc(int id) {
    allocator_int alloc(this->shm_base_->get_segment_manager());
    // auto ret = new SamplingParams(alloc);
    std::string name = "sp_" + std::to_string(id);
    auto ret = this->shm_base_->construct<SamplingParamsShm>(name.c_str())(alloc);
    ret->shm_id = id;
    return ret;
}

SamplingParamsBackend* SamplingParamsManager::alloc(uint64_t obj_id, const std::string& request_id) {
    std::lock_guard<std::mutex> lock(this->mtx_);

    SamplingParamsBackend* sp = nullptr;
    auto it_1 = py2sp_.find(obj_id);
    if (it_1 != py2sp_.end()) {
        sp = it_1->second;
        if (sg2sp_.find(request_id) == sg2sp_.end()) {
            sg2sp_[request_id] = sp;
            sp->ref++;
        } else {
            printf(
                "May add a duplicated sequence group: request_id=%s, sp_id=%d (ref=%d)\n", 
                request_id.c_str(), sp->id, sp->ref
            );
        }
        return sp;
    }

    if (free_.size() > 0) {
        auto it = free_.begin();
        sp = it->second;
        sp->reset();
        free_.erase(it);
    } else {
        // Allocate a new SamplingParamsBackend with the next unique ID.
        sp = new SamplingParamsBackend(next_id_);
        auto shm_backend = alloc(sp->id);
        sp->shm_backend  = shm_backend;
        all_[next_id_++] = sp;
    }

#ifdef ENABLE_DEBUG
    if (sp->ref != 0) {
        std::string err_msg = "Reference counter of SamplingParamsBackend " + std::to_string(sp->id) + " is " + std::to_string(sp->ref);
        throw std::runtime_error(err_msg);
    }
#endif

    py2sp_[obj_id] = sp;
    sg2sp_[request_id] = sp;
    sp->ref++;
    sp->obj_id = obj_id;
    
    return sp;
}

SamplingParamsBackend* SamplingParamsManager::find(int id) {
    std::lock_guard<std::mutex> lock(this->mtx_);
    // Check if the requested ID exists in the free pool.
    auto it = all_.find(id);
    if (it != all_.end()) {
        SamplingParamsBackend* sp = it->second;
        return sp;
    }

    // Return nullptr if the requested ID is not found.
    return nullptr;
}

void SamplingParamsManager::to_shm(int id) {
    auto sp = this->find(id);
    if (sp == nullptr) {
        std::string err_msg = "Cannot find SamplingParamsBackend " + std::to_string(id);
        throw std::runtime_error(err_msg.c_str());
    }
    
    sp->to_shm();
}

SamplingParamsBackend* SamplingParamsManager::find(const std::string& id) {
    std::lock_guard<std::mutex> lock(this->mtx_);
    // Check if the requested ID exists in the free pool.
    auto it = sg2sp_.find(id);
    if (it != sg2sp_.end()) {
        SamplingParamsBackend* sp = it->second;
        return sp;
    }
    return nullptr;
}

void SamplingParamsManager::free(const std::string& request_id) {
    std::lock_guard<std::mutex> lock(this->mtx_);

    SamplingParamsBackend* sp = nullptr;

    auto it = sg2sp_.find(request_id);
    if (unlikely(it == sg2sp_.end())) {
#ifdef ENABLE_DEBUG
        std::string err_msg = "Cannot find the SamplingParamsBackend for sequence group " + request_id;
        throw std::runtime_error(err_msg);
#else
        return;
#endif
    }
    
    sp = it->second;
    sg2sp_.erase(it);
    sp->ref--;

    if (sp->ref == 0) {
        auto it_1 = py2sp_.find(sp->obj_id);
        if (it_1 != py2sp_.end()) {
            py2sp_.erase(it_1);
        } else {
#ifdef ENABLE_DEBUG
            std::string err_msg = "Key " + std::to_string(sp->obj_id) + "does not exist in py2sp_ (sp_id=" + std::to_string(sp->id) + ")";
            throw std::runtime_error(err_msg);
#endif
        }
        free_[sp->id] = sp;
    }
}

SamplingParamsBackend* PyGetSamplingParamsBackend(uint64_t obj_id, std::string request_id) {
    return managed_sp->alloc(obj_id, request_id);
}

SamplingParamsBackend* PyNewSamplingParamsBackend(int shm_id) {
    auto shm = shm_open_only(SHM_NAME_BOOST);
    std::string name = "sp_" + std::to_string(shm_id);
    auto temp = shm.find<SamplingParamsShm>(name.c_str()).first;
    auto ret = new SamplingParamsBackend(temp);
    return ret;
}