from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.core.sched.output import (CachedRequestData, NewRequestData,
                                       SchedulerOutput)
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.engine import (EngineCoreEventType, EngineCoreOutput,
                            EngineCoreOutputs)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.logger import init_logger

logger = init_logger(__name__)


def gen_output(
    scheduler,
    scheduler_output: SchedulerOutput,
    model_runner_output: ModelRunnerOutput,
) -> EngineCoreOutputs:
    sampled_token_ids = model_runner_output.sampled_token_ids
    spec_token_ids = model_runner_output.spec_token_ids
    logprobs = model_runner_output.logprobs
    prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
    num_scheduled_tokens = scheduler_output.num_scheduled_tokens

    new_running: list[Request] = []
    outputs: list[EngineCoreOutput] = []

    # NOTE(woosuk): As len(self.running) can be up to 1K or more, the below
    # loop can be a performance bottleneck. We should do our best to avoid
    # expensive operations inside the loop.
    index = 0
    for request in scheduler.running:
        req_id = request.request_id
        num_tokens_scheduled = num_scheduled_tokens.get(req_id, 0)
        if num_tokens_scheduled == 0:
            # The request was not scheduled in this step.
            new_running.append(request)
            continue
        if req_id not in model_runner_output.req_ids:
            new_running.append(request)
            continue

        req_index = -1
        generated_token_ids = sampled_token_ids[index]
        index = index + 1
        if req_id not in scheduler_output.scheduled_spec_decode_tokens:
            # When the request's num_computed_tokens catches up
            # its num_tokens, the request generates output tokens.
            # Otherwise, we ignore the sampler output for the request.
            request.num_computed_tokens += num_tokens_scheduled
            assert request.num_computed_tokens <= request.num_tokens

        stopped = False
        new_logprobs = None
        new_token_ids: list[int] = []

        if request.num_computed_tokens >= request.num_tokens:
            for output_token_id in generated_token_ids:
                request.append_output_token_ids(output_token_id)
                new_token_ids.append(output_token_id)

                # Check for stop and update request state.
                # This must be called before we make the EngineCoreOutput.
                stopped = check_stop(request, scheduler.max_model_len)
                if stopped:
                    scheduler._free_request(request)
                    break

            # Extract sample logprobs if needed.
            if request.sampling_params.logprobs is not None:
                assert logprobs is not None
                # NOTE: once we support N tokens per step (spec decode),
                # the outer lists can be of length > 1.
                new_logprobs = logprobs.slice(req_index, req_index + 1)

        if new_token_ids and request.use_structured_output:
            # NOTE: structured_output_request
            # should not be None if use_structured_output, we have
            # check above, so safe to ignore type warning
            request.structured_output_request.grammar.accept_tokens(  # type: ignore[union-attr]
                request.request_id,
                new_token_ids,
            )

        # Get prompt logprobs for this request.
        prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
        # Transmit partial if chunked prefill & prompt logprobs is enabled
        if new_token_ids or prompt_logprobs_tensors is not None:
            # Add EngineCoreOutput for this Request.
            outputs.append(
                EngineCoreOutput(
                    request_id=req_id,
                    new_token_ids=new_token_ids,
                    finish_reason=request.get_finished_reason(),
                    new_logprobs=new_logprobs,
                    new_prompt_logprobs_tensors=prompt_logprobs_tensors,
                    stop_reason=request.stop_reason,
                    events=request.take_events()))

        scheduler.scheduled_req_ids.remove(request.request_id)
        if not stopped:
            new_running.append(request)

    scheduler.running = new_running
    return EngineCoreOutputs(
        outputs=outputs,
        scheduler_stats=scheduler.make_stats(),
    )
