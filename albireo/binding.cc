#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdint.h>

#include <string>
#include "sequence.h"
#include "scheduler.h"
#include "tracker.h"
#include <pybind11/stl.h>

#include "comm.h"
#include "plugin.h"

namespace py = pybind11;



PYBIND11_MODULE(albireo, m) {
    m.def("init",    &init);
    m.def("stop",    &stop);
    m.def("init",    &albireo_init);
    m.def("gather",  &gather);
    m.def("exit",    &albireo_exit);

    py::enum_<Device>(m, "Device")
        .value("GPU",                                       Device::GPU)
        .value("CPU",                                       Device::CPU)
        .export_values();

    py::enum_<SequenceStage>(m, "SequenceStage")
        .value("PREFILL",                                   SequenceStage::PREFILL)
        .value("DECODE",                                    SequenceStage::DECODE)
        .export_values();

    py::enum_<SequenceStatus>(m, "SequenceStatus")
        .value("WAITING",                                   SequenceStatus::WAITING)
        .value("RUNNING",                                   SequenceStatus::RUNNING)
        .value("SWAPPED",                                   SequenceStatus::SWAPPED)
        .value("FINISHED_STOPPED",                          SequenceStatus::FINISHED_STOPPED)
        .value("FINISHED_LENGTH_CAPPED",                    SequenceStatus::FINISHED_LENGTH_CAPPED)
        .value("FINISHED_ABORTED",                          SequenceStatus::FINISHED_ABORTED)
        .value("FINISHED_IGNORED",                          SequenceStatus::FINISHED_IGNORED)
        .export_values();

    py::class_<SamplingParamsBackend>(m, "SamplingParamsBackend")
        .def("__repr__",                                   &SamplingParamsBackend::to_string)
        .def("init",                                       &SamplingParamsBackend::init)
        .def("reset",                                      &SamplingParamsBackend::reset)
        .def_readwrite("stop_token_ids",                   &SamplingParamsBackend::stop_token_ids)
        .def_readwrite("use_beam_search",                  &SamplingParamsBackend::use_beam_search)
        .def_readwrite("ignore_eos",                       &SamplingParamsBackend::ignore_eos)
        .def_readwrite("n",                                &SamplingParamsBackend::n)
        .def_readwrite("best_of",                          &SamplingParamsBackend::best_of)
        .def_readwrite("top_k",                            &SamplingParamsBackend::top_k)
        .def_readwrite("seed",                             &SamplingParamsBackend::seed)
        .def_readwrite("max_tokens",                       &SamplingParamsBackend::max_tokens)
        .def_readwrite("min_tokens",                       &SamplingParamsBackend::min_tokens)
        .def_readwrite("logprobs",                         &SamplingParamsBackend::logprobs)
        .def_readwrite("prompt_logprobs",                  &SamplingParamsBackend::prompt_logprobs)
        .def_readwrite("output_text_buffer_length",        &SamplingParamsBackend::output_text_buffer_length)
        .def_readwrite("presence_penalty",                 &SamplingParamsBackend::presence_penalty)
        .def_readwrite("frequency_penalty",                &SamplingParamsBackend::frequency_penalty)
        .def_readwrite("repetition_penalty",               &SamplingParamsBackend::repetition_penalty)
        .def_readwrite("temperature",                      &SamplingParamsBackend::temperature)
        .def_readwrite("top_p",                            &SamplingParamsBackend::top_p)
        .def_readwrite("min_p",                            &SamplingParamsBackend::min_p)
        .def_readwrite("length_penalty",                   &SamplingParamsBackend::length_penalty)
        .def_readwrite("initialized",                      &SamplingParamsBackend::initialized)
	    .def_readwrite("id",                               &SamplingParamsBackend::id);
    // Return an instance managed by C++
    m.def("GetSamplingParamsBackend",                      &PyGetSamplingParamsBackend, py::return_value_policy::reference);
    m.def("NewSamplingParamsBackend",                      &PyNewSamplingParamsBackend);

    py::class_<CompletionOutput>(m, "CompletionOutput")
        .def("finished",                                   &CompletionOutput::finished)
        .def_readwrite("index",                            &CompletionOutput::index)
        .def_readwrite("text",                             &CompletionOutput::text)
        .def_readwrite("token_ids",                        &CompletionOutput::token_ids)
        .def_readwrite("cumulative_logprob",               &CompletionOutput::cumulative_logprob)
        .def_readwrite("finish_reason",                    &CompletionOutput::finish_reason)
        .def_readwrite("stop_reason",                      &CompletionOutput::stop_reason)
        .def_readwrite("lora_request",                     &CompletionOutput::lora_request);

    py::class_<RequestOutput>(m, "RequestOutput")
        .def_readwrite("request_id",                       &RequestOutput::request_id)
        .def_readwrite("prompt",                           &RequestOutput::prompt)
        .def_readwrite("prompt_token_ids",                 &RequestOutput::prompt_token_ids)
        .def_readwrite("prompt_logprobs",                  &RequestOutput::prompt_logprobs)
        .def_readwrite("outputs",                          &RequestOutput::outputs)
        .def_readwrite("finished",                         &RequestOutput::finished)
        .def_readwrite("metrics",                          &RequestOutput::metrics)
        .def_readwrite("lora_request",                     &RequestOutput::lora_request)
        .def_readwrite("encoder_prompt",                   &RequestOutput::encoder_prompt)
        .def_readwrite("encoder_prompt_token_ids",         &RequestOutput::encoder_prompt_token_ids);
    
    py::class_<OutputProcessor>(m, "OutputProcessor")
        .def("detokenize",                                 &OutputProcessor::detokenize)
        .def("detokenize_async",                           &OutputProcessor::detokenize_async)
        .def("set_sampled_tokens",                         &OutputProcessor::set_sampled_tokens)
        .def_readwrite("finished_before",                  &OutputProcessor::finished_before)
        .def_readwrite("finished_now",                     &OutputProcessor::finished_now);
    m.def("GetOutputProcessor",                            &PyGetOutputProcessor, py::return_value_policy::reference);

#ifdef USE_SHM
    py::class_<SequenceGroupToSample>(m, "SequenceGroupToSample")
        .def("__repr__",                                   &SequenceGroupToSample::to_string)
        .def_readwrite("prompt_logprob_indices",           &SequenceGroupToSample::prompt_logprob_indices)
        .def_readwrite("sample_indices",                   &SequenceGroupToSample::sample_indices)
        .def_readwrite("seq_ids",                          &SequenceGroupToSample::seq_ids)
        .def_readwrite("is_prompt",                        &SequenceGroupToSample::is_prompt)
        .def_readwrite("seq_len",                          &SequenceGroupToSample::seq_len)
        .def_readwrite("query_len",                        &SequenceGroupToSample::query_len)
        .def_readwrite("sp_id",                            &SequenceGroupToSample::sp_id);
#endif

    py::class_<Logprob>(m, "Logprob")
        .def(py::init<double, int, std::string>(),
             py::arg("logprob")                             = INVALID_DOUBLE,
             py::arg("rank")                                = INVALID_INTEGER,
             py::arg("decoded_token")                       = "")
        // .def_static("__get_pydantic_core_schema__",&Logprob::get_pydantic_core_schema)
        .def_readwrite("logprob",                           &Logprob::logprob)
        .def_readwrite("rank",                              &Logprob::rank)
        .def_readwrite("decoded_token",                     &Logprob::decoded_token);

    py::class_<RequestMetrics>(m, "RequestMetrics")
        .def_readwrite("arrival_time",                      &RequestMetrics::arrival_time)
        .def_readwrite("last_token_time",                   &RequestMetrics::last_token_time)
        .def_readwrite("first_scheduled_time",              &RequestMetrics::first_scheduled_time)
        .def_readwrite("first_token_time",                  &RequestMetrics::first_token_time)
        .def_readwrite("time_in_queue",                     &RequestMetrics::time_in_queue)
        .def_readwrite("finished_time",                     &RequestMetrics::finished_time)
        .def_readwrite("scheduler_time",                    &RequestMetrics::scheduler_time)
        .def_readwrite("model_forward_time",                &RequestMetrics::model_forward_time)
        .def_readwrite("model_execute_time",                &RequestMetrics::model_execute_time);

    py::class_<SequenceDataDelta>(m, "SequenceDataDelta")
        .def(py::init<>())
        .def_readwrite("new_num_computed_tokens",           &SequenceDataDelta::new_num_computed_tokens)
        .def_readwrite("new_stage",                         &SequenceDataDelta::new_stage)
        .def_readwrite("new_cumulative_logprob",            &SequenceDataDelta::new_cumulative_logprob)
        .def_readwrite("new_output_token_ids",              &SequenceDataDelta::new_output_token_ids);

    py::class_<SequenceData>(m, "SequenceData")
        .def(py::init<>())
        .def(py::init<std::deque<int>&>())
        .def("__repr__",                                    &SequenceData::to_string)
        .def("output_token_ids",                            &SequenceData::_get_output_token_ids)
        .def("output_token_ids",                            &SequenceData::_set_output_token_ids)
        .def("append_token_id",                             &SequenceData::append_token_id)
        .def("get_len",                                     &SequenceData::get_len)
        .def("get_len_",                                    &SequenceData::get_len_)
        .def("get_new_",                                    &SequenceData::get_new_)
        .def("advance",                                     &SequenceData::advance)
        .def("get_prompt_len",                              &SequenceData::get_prompt_len)
        .def("get_output_len",                              &SequenceData::get_output_len)
        .def("get_token_ids",                               &SequenceData::get_token_ids,             py::return_value_policy::reference)
        .def("get_prefix_token_ids",                        &SequenceData::get_prefix_token_ids)
        .def("get_num_computed_tokens",                     &SequenceData::get_num_computed_tokens)
        .def("update_num_computed_tokens",                  &SequenceData::update_num_computed_tokens)
        .def("reset_state_for_recompute",                   &SequenceData::reset_state_for_recompute)
        .def("get_num_uncomputed_tokens",                   &SequenceData::get_num_uncomputed_tokens)
        .def("get_last_token_id",                           &SequenceData::get_last_token_id)
        .def("get_prompt_token_ids",                        &SequenceData::get_prompt_token_ids)
        .def("get_output_token_ids",                        &SequenceData::get_output_token_ids)
        .def("get_delta_and_reset",                         &SequenceData::get_delta_and_reset)
        .def("apply_delta",                                 &SequenceData::apply_delta)
        .def("to_array",                                    &SequenceData::to_array)
        .def_static("from_array",                           &SequenceData::from_array)
        .def_readwrite("prompt_token_ids",                  &SequenceData::_prompt_token_ids)
        .def_readwrite("prompt_token_ids_array",            &SequenceData::_prompt_token_ids)
        .def_readwrite("output_token_ids_array",            &SequenceData::_output_token_ids)
        .def_readwrite("_output_token_ids",                 &SequenceData::_output_token_ids)
        .def_readwrite("stage",                             &SequenceData::_stage)
        .def_readwrite("cumulative_logprob",                &SequenceData::_cumulative_logprob);
    m.def("GetSequenceData",                                &PyGetSequenceData, py::return_value_policy::reference);

    py::class_<Sequence>(m, "Sequence")
#ifndef USE_SHM
        .def(py::init<int, std::deque<int>&, std::string&, int, int, bool>())
#endif
        .def("__repr__",                                    &Sequence::to_string)
        .def("n_blocks",                                    &Sequence::n_blocks)
        .def("get_output_text_to_return",                   &Sequence::get_output_text_to_return)
        .def("hash_of_block",                               &Sequence::hash_of_block)
        .def("num_hashed_tokens_of_block",                  &Sequence::num_hashed_tokens_of_block)
        .def("reset_state_for_recompute",                   &Sequence::reset_state_for_recompute)
        .def("append_token_id",                             &Sequence::append_token_id)
        .def("get_len",                                     &Sequence::get_len)
        .def("get_prompt_len",                              &Sequence::get_prompt_len)
        .def("get_output_len",                              &Sequence::get_output_len)
        .def("get_token_ids",                               &Sequence::get_token_ids)
        .def("get_prompt_token_ids",                        &Sequence::get_prompt_token_ids)
        .def("get_last_token_id",                           &Sequence::get_last_token_id)
        .def("get_output_token_ids",                        &Sequence::get_output_token_ids)
        .def("get_cumulative_logprob",                      &Sequence::get_cumulative_logprob)
        .def("get_beam_search_score",                       &Sequence::get_beam_search_score)
        .def("is_finished",                                 &Sequence::is_finished)
        .def("fork",                                        &Sequence::fork)
        .def("get_num_new_tokens",                          &Sequence::get_num_new_tokens)
        .def("is_prefill",                                  &Sequence::is_prefill)
        .def("get_last_logprobs",                           &Sequence::get_last_logprobs)
        .def_readwrite("lora_request",                      &Sequence::lora_request)
        .def_readwrite("prompt_adapter_request",            &Sequence::prompt_adapter_request)
        .def_readwrite("prompt",                            &Sequence::_prompt)
        .def_readwrite("prompt_token_ids",                  &Sequence::_prompt_token_ids)
        .def_readwrite("lora_int_id",                       &Sequence::_lora_int_id)
        .def_readwrite("prompt_adapter_id",                 &Sequence::_prompt_adapter_id)
        .def_readwrite("from_decoder_prompt",               &Sequence::from_decoder_prompt)
        .def_readwrite("seq_id",                            &Sequence::seq_id)
        .def_readwrite("data",                              &Sequence::data)
        .def_readwrite("output_logprobs",                   &Sequence::output_logprobs)
        .def_readwrite("output_text",                       &Sequence::output_text)
        .def_readwrite("stop_reason",                       &Sequence::stop_reason)
        .def_readwrite("prefix_offset",                     &Sequence::prefix_offset)
        .def_readwrite("read_offset",                       &Sequence::read_offset)
        .def_readwrite("tokens",                            &Sequence::tokens)
        .def_readwrite("block_size",                        &Sequence::block_size)
        .def_readwrite("eos_token_id",                      &Sequence::eos_token_id)
    	.def_readwrite("num_logprobs",                      &Sequence::_num_last_logprobs)
        .def_readwrite("status",                            &Sequence::status);
    m.def("GetSequence",                                    &PyGetSequence, py::return_value_policy::reference);

    py::class_<SequenceGroupState>(m, "SequenceGroupState")
        .def(py::init<>())
        .def("remaining_steps",                             &SequenceGroupState::remaining_steps)
        .def_readwrite("num_steps",                         &SequenceGroupState::num_steps)
        .def_readwrite("current_step",                      &SequenceGroupState::current_step);

    py::class_<SequenceGroupMetadataDelta>(m, "SequenceGroupMetadataDelta")
        .def(py::init<>())
        .def("to_array",                                    &SequenceGroupMetadataDelta::to_array)
        .def_static("from_array",                           &SequenceGroupMetadataDelta::from_array)
        .def_readwrite("is_prompt",                         &SequenceGroupMetadataDelta::is_prompt)
        .def_readwrite("do_sample",                         &SequenceGroupMetadataDelta::do_sample)
        .def_readwrite("token_chunk_size",                  &SequenceGroupMetadataDelta::token_chunk_size)
        .def_readwrite("request_id",                        &SequenceGroupMetadataDelta::request_id)
        .def_readwrite("state",                             &SequenceGroupMetadataDelta::state)
        .def_readwrite("seq_data_delta",                    &SequenceGroupMetadataDelta::seq_data_delta)
        .def_readwrite("block_tables",                      &SequenceGroupMetadataDelta::block_tables)
        .def_readwrite("computed_block_nums",               &SequenceGroupMetadataDelta::computed_block_nums);

    py::class_<SequenceGroupMetadata>(m, "SequenceGroupMetadata")
        .def("to_array",                                    &SequenceGroupMetadata::to_array)
        .def("apply_delta",                                 &SequenceGroupMetadata::apply_delta)
        .def("finish_step",                                 &SequenceGroupMetadata::finish_step)
        .def_static("from_array",                           &SequenceGroupMetadata::from_array)
        .def_readwrite("lora_int_id",                       &SequenceGroupMetadata::_lora_int_id)
        .def_readwrite("prompt_adapter_id",                 &SequenceGroupMetadata::_prompt_adapter_id)
        .def_readwrite("prompt_adapter_num_virtual_tokens", &SequenceGroupMetadata::_prompt_adapter_id)
        .def_readwrite("sampling_params",                   &SequenceGroupMetadata::sampling_params)
        .def_readwrite("request_id",                        &SequenceGroupMetadata::request_id)
        .def_readwrite("is_prompt",                         &SequenceGroupMetadata::is_prompt)
        .def_readwrite("seq_data",                          &SequenceGroupMetadata::seq_data)
        .def_readwrite("enable_sampling",                   &SequenceGroupMetadata::enable_sampling)
        .def_readwrite("use_beam_search",                   &SequenceGroupMetadata::use_beam_search)
        .def_readwrite("best_of",                           &SequenceGroupMetadata::best_of)
        .def_readwrite("block_tables",                      &SequenceGroupMetadata::block_tables)
        .def_readwrite("do_sample",                         &SequenceGroupMetadata::do_sample)
        .def_readwrite("pooling_params",                    &SequenceGroupMetadata::pooling_params)
        .def_readwrite("lora_request",                      &SequenceGroupMetadata::lora_request)
        .def_readwrite("computed_block_nums",               &SequenceGroupMetadata::computed_block_nums)
        .def_readwrite("state",                             &SequenceGroupMetadata::state)
        .def_readwrite("multi_modal_data",                  &SequenceGroupMetadata::multi_modal_data)
        .def_readwrite("encoder_seq_data",                  &SequenceGroupMetadata::encoder_seq_data)
        .def_readwrite("cross_block_table",                 &SequenceGroupMetadata::cross_block_table)
        .def_readwrite("prompt_adapter_request",            &SequenceGroupMetadata::prompt_adapter_request)
        .def_readwrite("token_chunk_size",                  &SequenceGroupMetadata::token_chunk_size)
        .def_readwrite("num_speculative_tokens",            &SequenceGroupMetadata::num_speculative_tokens);
    m.def("GetSequenceGroupMetadata",                       &PyGetSequenceGroupMetadata, py::return_value_policy::reference);

    py::class_<SequenceGroup>(m, "SequenceGroup")
        .def("__repr__",                                    &SequenceGroup::to_string)
        .def("init_multi_step",                             &SequenceGroup::init_multi_step,
            py::arg("num_scheduler_steps") = 1)
        .def("get_last_latency",                            &SequenceGroup::get_last_latency)
        .def("maybe_set_first_token_time",                  &SequenceGroup::maybe_set_first_token_time)
        .def("maybe_set_first_scheduled_time",              &SequenceGroup::maybe_set_first_scheduled_time)
        .def("set_finished_time",                           &SequenceGroup::set_finished_time)
        .def("get_max_num_running_seqs",                    &SequenceGroup::get_max_num_running_seqs)
        .def("get_seqs",                                    &SequenceGroup::get_seqs,
            py::arg("status") = SequenceStatus::UNKNOWN,    py::return_value_policy::reference)
        .def("is_encoder_decoder",                          &SequenceGroup::is_encoder_decoder)
        .def("get_encoder_seq",                             &SequenceGroup::get_encoder_seq,       py::return_value_policy::reference)
        .def("get_unfinished_seqs",                         &SequenceGroup::get_unfinished_seqs,   py::return_value_policy::reference)
        .def("get_finished_seqs",                           &SequenceGroup::get_finished_seqs,     py::return_value_policy::reference)
        .def("update_num_computed_tokens",                  &SequenceGroup::update_num_computed_tokens)
        .def("get_num_uncomputed_tokens",                   &SequenceGroup::get_num_uncomputed_tokens)
        .def("num_seqs",                                    &SequenceGroup::num_seqs,
            py::arg("status") = SequenceStatus::UNKNOWN)
        .def("num_unfinished_seqs",                         &SequenceGroup::num_unfinished_seqs)
        .def("num_finished_seqs",                           &SequenceGroup::num_finished_seqs)
        .def("find",                                        &SequenceGroup::find,                  py::return_value_policy::reference)
        .def("add",                                         &SequenceGroup::add)
        .def("remove",                                      &SequenceGroup::remove)
        .def("is_finished",                                 &SequenceGroup::is_finished)
        .def("is_prefill",                                  &SequenceGroup::is_prefill)
        .def_readwrite("prompt",                            &SequenceGroup::prompt)
        .def_readwrite("prompt_token_ids",                  &SequenceGroup::prompt_token_ids)
        .def_readwrite("sampling_params",                   &SequenceGroup::sampling_params)
        .def_readwrite("request_id",                        &SequenceGroup::request_id)
        .def_readwrite("encoder_prompt",                    &SequenceGroup::_encoder_prompt)
        .def_readwrite("encoder_prompt_token_ids",          &SequenceGroup::_encoder_prompt)
        .def_readwrite("multi_modal_data",                  &SequenceGroup::_multi_modal_data)
        .def_readwrite("lora_int_id",                       &SequenceGroup::_lora_int_id)
        .def_readwrite("prompt_adapter_id",                 &SequenceGroup::_prompt_adapter_id)
        .def_readwrite("lora_request",                      &SequenceGroup::lora_request)
        .def_readwrite("prompt_adapter_request",            &SequenceGroup::prompt_adapter_request)
        .def_readwrite("arrival_time",                      &SequenceGroup::arrival_time)
        .def_readwrite("seqs",                              &SequenceGroup::seqs)
        .def_readwrite("prompt_logprobs",                   &SequenceGroup::prompt_logprobs)
        .def_readwrite("seqs_dict",                         &SequenceGroup::seqs_dict)
        .def_readwrite("metrics",                           &SequenceGroup::metrics)
        .def_readwrite("embeddings",                        &SequenceGroup::embeddings)
        .def_readwrite("pooling_params",                    &SequenceGroup::pooling_params)
        .def_readwrite("encoder_seq",                       &SequenceGroup::encoder_seq)
        .def_readwrite("trace_header",                      &SequenceGroup::trace_header)
        .def_readwrite("state",                             &SequenceGroup::state)
        .def_readwrite("output",                            &SequenceGroup::output)
        .def_readwrite("prompt_adapter_num_virtual_tokens", &SequenceGroup::_prompt_adapter_id);
    m.def("GetSequenceGroup",                               &PyGetSequenceGroup, py::return_value_policy::reference);

    py::class_<ScheduledSequenceGroup>(m, "ScheduledSequenceGroup")
        .def(py::init<>())
        .def_readwrite("seq_group",                         &ScheduledSequenceGroup::sg)
        .def_readwrite("token_chunk_size",                  &ScheduledSequenceGroup::token_chunk_size);

    py::class_<SchedulerOutputs>(m, "SchedulerOutputs")
        .def(py::init<>())
        .def("is_empty",                                    &SchedulerOutputs::is_empty)
        .def_readwrite("scheduled_seq_groups",              &SchedulerOutputs::scheduled_seq_groups)
        .def_readwrite("ignored_seq_groups",                &SchedulerOutputs::ignored_seq_groups)
        .def_readwrite("blocks_to_swap_in",                 &SchedulerOutputs::blocks_to_swap_in)
        .def_readwrite("blocks_to_swap_out",                &SchedulerOutputs::blocks_to_swap_out)
        .def_readwrite("blocks_to_copy",                    &SchedulerOutputs::blocks_to_copy)
        .def_readwrite("num_prefill_groups",                &SchedulerOutputs::num_prefill_groups)
        .def_readwrite("num_batched_tokens",                &SchedulerOutputs::num_batched_tokens)
        .def_readwrite("running_queue_size",                &SchedulerOutputs::running_queue_size)
        .def_readwrite("preempted",                         &SchedulerOutputs::preempted)
        .def_readwrite("in_prefill_mode",                   &SchedulerOutputs::in_prefill_mode)
        .def_readwrite("idx_input_tokens",                  &SchedulerOutputs::idx_input_tokens)
        .def_readwrite("scheduled_size_with_padding",       &SchedulerOutputs::scheduled_size_with_padding)
        .def_readwrite("num_lookahead_slots",               &SchedulerOutputs::num_lookahead_slots);

    py::class_<Scheduler>(m, "Scheduler")
        // .def("__repr__",                                    &Scheduler::to_string)
        .def("advance",                                     &Scheduler::advance)
        .def("scheduled",                                   &Scheduler::scheduled)
        .def("add_seq_group",                               &Scheduler::add_seq_group)
        .def("abort_seq_group",                             &Scheduler::abort_seq_group)
        // .def("abort_seq_group",                             py::overload_cast<std::string&>(&Scheduler::abort_seq_group), py::is_method())
        // .def("abort_seq_group",                             py::overload_cast<std::vector<std::string>&>(&Scheduler::abort_seq_group), py::is_method())
        .def("has_unfinished_seqs",                         &Scheduler::has_unfinished_seqs)
        .def("get_num_unfinished_seq_groups",               &Scheduler::get_num_unfinished_seq_groups)
        .def("get_prefix_hit_rate",                         &Scheduler::get_prefix_hit_rate)
        .def("get_and_reset_finished_requests_ids",         &Scheduler::get_and_reset_finished_requests_ids, py::return_value_policy::reference)
        .def("fork_seq",                                    &Scheduler::fork_seq, py::return_value_policy::reference)
        .def("free_seq",                                    &Scheduler::free_seq)
        .def("free_finished_seq_groups",                    &Scheduler::free_finished_seq_groups)
        .def("get_last_token_ids",                          &Scheduler::get_last_token_ids)
        .def("schedule",                                    &Scheduler::schedule, py::return_value_policy::reference)
        .def("push_step",                                   &Scheduler::push_step);
    m.def("GetScheduler",                                   &PyGetScheduler, py::return_value_policy::reference);

#ifdef USE_SHM
    m.def("SequenceGroupToSampleToShm",                     &SequenceGroupToSampleToShm, py::call_guard<py::gil_scoped_acquire>());
    m.def("SequenceGroupToSampleFromShm",                   &SequenceGroupToSampleFromShm);
#endif

    m.def("is_finished",                                    &is_finished);
    m.def("start_scheduler",                                &start_scheduler);
    m.def("get_finished_reason",                            &get_finished_reason);
    m.def("pull",                                           &pull,                  py::return_value_policy::reference, py::call_guard<py::gil_scoped_acquire>());
    m.def("scheduled",                                      &scheduled);
    m.def("RegisterInputCache",                             &PyRegisterInputCache);
}
