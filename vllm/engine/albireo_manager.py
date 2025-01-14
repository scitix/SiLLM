import asyncio
import threading
import albireo
import time
import torch
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import (TYPE_CHECKING, Any, ClassVar, Deque, Dict, Iterable, List,
                    Mapping, Optional)
from typing import Sequence as GenericSequence
from typing import Set, Tuple, Type, Union

from vllm.sampling_params import SamplingParams
from vllm.sequence import (EmbeddingSequenceGroupOutput, ExecuteModelRequest,
                           Sequence, SequenceGroup, SequenceGroupMetadata,
                           GetSequence, GetSequenceGroup, GetSequenceGroupMetadata,
                           SequenceStatus)
from vllm.worker.worker_base import (WorkerInput)
from vllm.worker.model_runner_base import (ModelRunnerInputBase)
from vllm.model_executor.sampling_metadata import SequenceGroupToSample
from vllm.engine.output_processor.util import create_output_by_sequence_group
from vllm.outputs import (EmbeddingRequestOutput, RequestOutput,
                          RequestOutputFactory)
from vllm.model_executor.layers.sampler import SamplerOutput
from vllm.core.scheduler import (ScheduledSequenceGroup, Scheduler,
                                 SchedulerOutputs)

albireo_lock = threading.Lock()

@dataclass
class SchedulerContext:
    output_queue: Deque[Tuple[Optional[List[SamplerOutput]],
                              List[SequenceGroupMetadata], SchedulerOutputs,
                              bool,
                              bool]] = field(default_factory=lambda: deque())
    request_outputs: List[Union[RequestOutput,
                                EmbeddingRequestOutput]] = field(
                                    default_factory=lambda: [])
    outputs_queue: Deque[List[Union[RequestOutput,
                                EmbeddingRequestOutput]]] = field(default_factory=lambda: deque())
    seq_group_metadata_list: Optional[List[SequenceGroupMetadata]] = None
    scheduler_outputs: Optional[SchedulerOutputs] = None

def seq_group_to_sample_to_shm(sgs_list: List[SequenceGroupToSample], shm_id_begin: int = 0):
    shm_id = shm_id_begin
    with albireo_lock:
        for sgs in sgs_list:
            if sgs.sampling_params.shm_id is None:
                # At startup, the system performs several rounds of profiling runs, 
                # during which a `SamplingParams` object is temporarily created. 
                # We need to create a C++ backend to support this functionality.
                spb = albireo.GetSamplingParamsBackend(id(sgs.sampling_params), "profile_id")
                sgs.sampling_params.shm_id = spb.id
            albireo.SequenceGroupToSampleToShm(
                shm_id,
                sgs.sampling_params.shm_id,
                sgs.seq_len if sgs.seq_len is not None else -1,
                sgs.query_len if sgs.query_len is not None else -1,
                sgs.is_prompt,
                sgs.seq_ids,
                sgs.prompt_logprob_indices,
                sgs.sample_indices,
                sgs.seq_data
            )
            shm_id = shm_id + 1

def seq_group_to_sample_from_shm(shm_id_begin: int, shm_id_end: int): # [shm_id_begin, shm_id_end)
    id2sp = {}
    sgs_list, sd_list = albireo.SequenceGroupToSampleFromShm(shm_id_begin, shm_id_end)
    seq_group_list = []
    for idx in range(len(sgs_list)):
        sgs = sgs_list[idx]
        sd  = sd_list[idx]
        if sgs.sp_id in id2sp.keys():
            sp = id2sp[sgs.sp_id]
        else:
            sp  = SamplingParams.from_shm(sgs.sp_id)
            id2sp[sgs.sp_id] = sp
        seq_group = SequenceGroupToSample(
            seq_ids=sgs.seq_ids,
            sampling_params=sp,
            seq_data=sd,
            seq_len=sgs.seq_len if sgs.seq_len >= 0 else None,
            query_len=sgs.query_len if sgs.query_len >= 0 else None,
            generator=None,
            is_prompt=sgs.is_prompt,
            prompt_logprob_indices=sgs.prompt_logprob_indices,
            sample_indices=sgs.sample_indices
        )
        seq_group_list.append(seq_group)
    return seq_group_list

class AlbireoMetadataManager:
    def __init__(self, scheduler, worker, ctx, output_proc, step_return_finished_only, process_request_outputs_callback=None, batch_size=512):
        self.execute_model_req = None
        self.worker_input_even = None
        self.model_input_even  = None 
        self.model_req_even    = None
        self.worker_input_odd  = None
        self.model_input_odd   = None 
        self.model_req_odd     = None
        
        self.sgm_even          = None
        self.so_even           = None
        self.aaop_even         = False
        
        self.sgm_odd           = None
        self.so_odd            = None
        self.aaop_odd          = False
        
        self.stop_event        = asyncio.Event()
        self.worker            = worker
        self.cnt_pub           = 0
        self.cnt_sub           = -1
        
        # Request ID to Sampling Parameters
        self.req2sp            = {}
        # Request ID to Pooling Parameters
        self.req2pp            = {}
        self.thread            = None
        self.thread_op         = None
        
        self.input_tokens_cache= []
        self.init_input_tokens_cache(batch_size)
        self.process_request_outputs_callback = process_request_outputs_callback
        self.ctx               = ctx
        self.output_proc       = output_proc
        self.step_return_finished_only = step_return_finished_only
        self.scheduler         = scheduler
        self.step_idx          = 0
        self.produce_condition = threading.Condition()
        self.consume_condition = threading.Condition()
        self.schedule_condition = threading.Condition()
        self.ctx_condition     = threading.Condition()
        self.done_condition    = threading.Condition()
        self.engine_step       = 0
        self.engine_done       = 0
        
    def __del__(self):
        if self.stop_event.is_set() == False:
            self.stop()
        del self.input_tokens_cache
    
    def init_input_tokens_cache(self, batch_size):
        copy_per_batch = 4
        for i in range(batch_size):
            for _ in range(copy_per_batch):
                self.input_tokens_cache.append(torch.zeros(i+1, dtype=torch.int32, pin_memory=True))
        ptr = []
        for t in self.input_tokens_cache:
            ptr.append(t.data_ptr())
            
        albireo.RegisterInputCache(ptr, batch_size, copy_per_batch)
        
    def get_input_tokens(self, idx):
        return self.input_tokens_cache[idx]

    # If multiple Sequence Groups share SamplingParams objects that are deep-copied from a common parent, 
    # we only need to create a single SamplingParamsBackend object in C++ for these Sequence Groups. 
    # To achieve this, we use the `id()` of the parent SamplingParams to identify them 
    # and maintain a mapping between the parent SamplingParams and the SamplingParamsBackend object.
    def register_sp(self, sp_id, sg_id, sp):
        spb = albireo.GetSamplingParamsBackend(sp_id, sg_id)
        if spb.initialized == False:
            early_stopping = 1
            if sp.early_stopping == True:
                early_stopping = 1
            elif sp.early_stopping == False:
                early_stopping = 2
            else:
                early_stopping = 3
            spb.init(
                sp.use_beam_search,
                sp.ignore_eos,
                sp.detokenize,
                sp.skip_special_tokens,
                sp.spaces_between_special_tokens,
                sp.include_stop_str_in_output,
                sp.n,
                sp.best_of,
                sp.top_k,
                sp.seed if sp.seed is not None else -1,
                sp.max_tokens,
                sp.min_tokens,
                sp.logprobs if sp.logprobs is not None else -1,
                sp.prompt_logprobs if sp.prompt_logprobs is not None else -1,
                sp.output_text_buffer_length,
                sp.truncate_prompt_tokens if sp.truncate_prompt_tokens is not None else -1,
                sp.presence_penalty,
                sp.frequency_penalty,
                sp.repetition_penalty,
                sp.temperature,
                sp.top_p,
                sp.min_p,
                sp.length_penalty,
                early_stopping,
                sp.stop,
                set(sp.stop_token_ids),
                sp._all_stop_token_ids
            )
            spb.initialized = True
        sp.shm_id = spb.id
        self.req2sp[sg_id] = sp
        self.req2pp[sg_id] = None
            
    def register_pp(self, pp_id, sg_id, pp):
        self.req2sp[sg_id] = None
        self.req2pp[sg_id] = pp
        # TODO: PoolingParamsBackend
        
    def unregister_req(self, id):
        if id in self.req2sp:
            del self.req2sp[id]
        if id in self.req2pp:
            del self.req2pp[id]

    def pub(self, seq_group_metadata_list, scheduler_outputs, allow_async_output_proc):
        # while self.cnt_pub > self.cnt_sub + 1:
        #     time.sleep(0.0005)
        with self.schedule_condition:
            self.schedule_condition.wait_for(lambda: self.cnt_pub <= self.cnt_sub + 1)
        for sgm in seq_group_metadata_list:
            sgm.sampling_params = self.req2sp[sgm.request_id]
            sgm.pooling_params = self.req2pp[sgm.request_id]
        
        if self.cnt_pub % 2 == 0:
            self.sgm_even  = seq_group_metadata_list
            self.so_even   = scheduler_outputs
            self.aaop_even = allow_async_output_proc
            self.model_req_even = ExecuteModelRequest(
                seq_group_metadata_list=seq_group_metadata_list,
                blocks_to_swap_in=scheduler_outputs.blocks_to_swap_in,
                blocks_to_swap_out=scheduler_outputs.blocks_to_swap_out,
                blocks_to_copy=scheduler_outputs.blocks_to_copy,
                virtual_engine=0,
                num_lookahead_slots=scheduler_outputs.num_lookahead_slots,
                running_queue_size=scheduler_outputs.running_queue_size
            )
            self.worker_input_even: WorkerInput = self.worker.prepare_worker_input(
                execute_model_req=self.model_req_even)
            self.model_input_even: ModelRunnerInputBase = (
                self.worker.model_runner.prepare_model_input(
                    self.model_req_even.seq_group_metadata_list,
                    self.model_req_even.virtual_engine,
                    self.model_req_even.finished_requests_ids
                )
            )
            self.model_req_even.worker_input = self.worker_input_even
            self.model_req_even.model_input  = self.model_input_even
            # self.model_req_even = ExecuteModelRequest(
            #     seq_group_metadata_list=seq_group_metadata_list,
            #     blocks_to_swap_in=scheduler_outputs.blocks_to_swap_in,
            #     blocks_to_swap_out=scheduler_outputs.blocks_to_swap_out,
            #     blocks_to_copy=scheduler_outputs.blocks_to_copy,
            #     num_lookahead_slots=scheduler_outputs.num_lookahead_slots,
            #     running_queue_size=scheduler_outputs.running_queue_size,
            #     worker_input=self.worker_input_even
            # )
        else:
            self.sgm_odd   = seq_group_metadata_list
            self.so_odd    = scheduler_outputs
            self.aaop_odd  = allow_async_output_proc
            self.model_req_odd = ExecuteModelRequest(
                seq_group_metadata_list=seq_group_metadata_list,
                blocks_to_swap_in=scheduler_outputs.blocks_to_swap_in,
                blocks_to_swap_out=scheduler_outputs.blocks_to_swap_out,
                blocks_to_copy=scheduler_outputs.blocks_to_copy,
                virtual_engine=0,
                num_lookahead_slots=scheduler_outputs.num_lookahead_slots,
                running_queue_size=scheduler_outputs.running_queue_size
            )
            self.worker_input_odd: WorkerInput = self.worker.prepare_worker_input(
                execute_model_req=self.model_req_odd)
            self.model_input_odd: ModelRunnerInputBase = (
                self.worker.model_runner.prepare_model_input(
                    self.model_req_odd.seq_group_metadata_list,
                    self.model_req_odd.virtual_engine,
                    self.model_req_odd.finished_requests_ids
                )
            )
            self.model_req_odd.worker_input = self.worker_input_odd
            self.model_req_odd.model_input  = self.model_input_odd
            # self.model_req_odd = ExecuteModelRequest(
            #     seq_group_metadata_list=seq_group_metadata_list,
            #     blocks_to_swap_in=scheduler_outputs.blocks_to_swap_in,
            #     blocks_to_swap_out=scheduler_outputs.blocks_to_swap_out,
            #     blocks_to_copy=scheduler_outputs.blocks_to_copy,
            #     num_lookahead_slots=scheduler_outputs.num_lookahead_slots,
            #     running_queue_size=scheduler_outputs.running_queue_size,
            #     worker_input=self.worker_input_odd
            # )
        # print("pub_idx=%d" % self.cnt_pub)
        with self.schedule_condition:
            self.cnt_pub += 1
            self.schedule_condition.notify()
        
    def sub(self):
        with self.schedule_condition:
            self.cnt_sub += 1
            self.schedule_condition.notify()
            self.schedule_condition.wait_for(lambda: self.cnt_sub < self.cnt_pub)
        # while self.cnt_sub == self.cnt_pub:
        #     time.sleep(0.0005)
        # print("sub_idx=%d" % self.cnt_sub)
        if self.cnt_sub % 2 == 0:
            return (self.sgm_even, self.so_even, self.aaop_even)
        else:
            return (self.sgm_odd, self.so_odd, self.aaop_odd)
    
    def model_req(self):
        if self.cnt_sub % 2 == 0:
            return self.model_req_even
        else:
            return self.model_req_odd
        
    def start(self, is_serving=False):
        if is_serving == False:
            self.thread = threading.Thread(target=self.daemon_sync)
            self.thread.start()
        else:
            albireo.start_scheduler()
            self.thread = threading.Thread(target=self.daemon_async)
            self.thread.start()
        self.thread_op = threading.Thread(target=self.daemon_op)
        self.thread_op.start()

    def stop(self):
        self.stop_event.set()
        self.fetched(self.engine_step+1000)
        if self.thread is not None:
            # self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            self.thread_op.join()

    def daemon_sync(self):
        first_iter = True
        while self.stop_event.is_set() == False:
        # if len(self.ctx.output_queue) == 0:
            if first_iter == True or albireo.scheduled():
                with albireo_lock:
                    (seq_group_metadata_list, scheduler_outputs, allow_async_output_proc) = albireo.pull()
                    self.pub(seq_group_metadata_list, scheduler_outputs, allow_async_output_proc)
                    first_iter = False
                time.sleep(0.001)
            else:
                time.sleep(0.001)
            # else:
            #     self._process_model_outputs_parallel(self.ctx)

    def daemon_async(self):
        while self.stop_event.is_set() == False:
            if albireo.scheduled():
                with albireo_lock:
                    (seq_group_metadata_list, scheduler_outputs, allow_async_output_proc) = albireo.pull()
                    self.pub(seq_group_metadata_list, scheduler_outputs, allow_async_output_proc)
                time.sleep(0.001)
            else:
                time.sleep(0.001)
                
            # self._process_model_outputs_parallel(self.ctx)
    
    def fetch(self, step_idx):
        with self.produce_condition:
            self.produce_condition.wait_for(lambda: step_idx == self.step_idx)
    def fetched(self, engine_step):
        with self.consume_condition:
            self.engine_step = engine_step
            self.consume_condition.notify()
    
    def wait(self, step_idx):
        with self.done_condition:
            self.done_condition.wait_for(lambda: self.engine_done >= step_idx)
    
    def trigger_op(self):
        with self.ctx_condition:
            self.ctx_condition.notify()

    def daemon_op(self):
        while self.stop_event.is_set() == False:
            with self.ctx_condition:
                self.ctx_condition.wait_for(lambda: len(self.ctx.output_queue) > 0, timeout=1)
            self._process_model_outputs_parallel(self.ctx)
            if self.engine_step > self.step_idx + 100:
                break

    def set_process_outputs_callback(self, callback):
        self.process_request_outputs_callback = callback
        
    def _process_model_outputs_parallel(self, ctx: SchedulerContext) -> None:
        if len(ctx.output_queue) == 0:
            return None

        (outputs, seq_group_metadata_list, scheduler_outputs, is_async,
         is_last_step) = ctx.output_queue.popleft()
        if len(seq_group_metadata_list) == 0:
            self.step_idx = self.step_idx + 1
            self.scheduler.advance()
            self.engine_done = self.step_idx
            with self.done_condition:
                self.done_condition.notify()
            return

        # Organize outputs by [step][sequence group] instead of
        # [sequence group][step].
        if len(outputs) > 1:
            outputs_by_sequence_group = create_output_by_sequence_group(
                outputs, num_seq_groups=len(seq_group_metadata_list))
        else:
            outputs_by_sequence_group = outputs
        logprobs = []
        output_tokens = []
        prompt_logprobs = []
        for i in range(len(seq_group_metadata_list)):
            # seq_group = scheduler_outputs.scheduled_seq_groups[i].seq_group

            if len(outputs) > 1:
                output = outputs_by_sequence_group[i][0]
            else:
                output = outputs_by_sequence_group[0][i]
                
            # if self.model_config.embedding_mode:
            #     pass # TODO
            # else:
            #     self.output_processor.process_prompt_logprob(seq_group, [output])

            logprobs.append(output.samples[0].logprobs)
            output_tokens.append(output.samples[0].output_token) 

        self.output_proc.set_sampled_tokens(output_tokens, logprobs)
        if scheduler_outputs.scheduled_size_with_padding % 8 != 0:
            with self.produce_condition:
                self.step_idx = self.step_idx + 1
                self.produce_condition.notify()
        else:
            self.step_idx = self.step_idx + 1
            
        if scheduler_outputs.in_prefill_mode:
            if outputs_by_sequence_group[0][0].prompt_logprobs != None:
                for i in range(len(seq_group_metadata_list)):
                    output = outputs_by_sequence_group[0][i]
                    prompt_logprobs.append(output.prompt_logprobs)

        if scheduler_outputs.scheduled_size_with_padding % 8 != 0:
            with self.consume_condition:
                self.consume_condition.wait_for(lambda: self.engine_step >= self.step_idx)
            time.sleep(0.001)
        else:
            time.sleep(0.001)
        # self.output_proc.detokenize(output_tokens, logprobs, prompt_logprobs)
        self.output_proc.detokenize_async(prompt_logprobs)
            
        request_outputs = []
        # Generate outputs for the requests that finished this iteration
        for i in self.output_proc.finished_now:
            scheduled_seq_group = scheduler_outputs.scheduled_seq_groups[i]

            seq_group = scheduled_seq_group.seq_group
            # request_output = RequestOutputFactory.create(seq_group)
            # request_outputs.append(request_output)
            request_outputs.append(seq_group.output)

        if self.step_return_finished_only == False:
            finished_before = self.output_proc.finished_before
            finished_now    = self.output_proc.finished_now
            for i, scheduled_seq_group in enumerate(scheduler_outputs.scheduled_seq_groups):
                if i in finished_before or i in finished_now:
                    continue  

                seq_group = scheduled_seq_group.seq_group

                if seq_group.is_finished() == False:
                    # request_output = RequestOutputFactory.create(seq_group)
                    # request_outputs.append(request_output)
                    request_outputs.append(seq_group.output)

        for seq_group in scheduler_outputs.ignored_seq_groups:
            # request_output = RequestOutputFactory.create(seq_group)
            # request_outputs.append(request_output)
            request_outputs.append(seq_group.output)

        # Immediately process request outputs here (if callback is given)
        if (request_outputs
                and self.process_request_outputs_callback is not None):
            self.process_request_outputs_callback(request_outputs)
            
        if len(request_outputs) > 0:
            ctx.outputs_queue.append(request_outputs)
            
        self.scheduler.advance()
        self.engine_done = self.step_idx
        with self.done_condition:
            self.done_condition.notify()

        return None
# class AlbireoPuller:
#     def __init__(self):
#         self.thread = None
#         # self.loop = asyncio.new_event_loop()
        
#     def start(self, channel):
#         self.thread = threading.Thread(target=daemon, args=(channel,))
#         self.thread.start()

#     def stop(self):
#         if self.thread is not None:
#             # self.loop.call_soon_threadsafe(self.loop.stop)
#             self.thread.join()