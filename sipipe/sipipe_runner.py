# SPDX-License-Identifier: Apache-2.0

import gc
import os
import ray
import copy
import threading
import queue
import vllm.sipipe_config as sipipe
import vllm.sipipe_sampler as sipipe_sampler
from vllm.sipipe_input_batch import SiPipeRequestManager, ScaledTensor
from vllm.sipipe_comm import BICI
from vllm.sipipe_comm import BICL
from vllm.sipipe_comm import BICOClient
from vllm.sipipe_comm import SAT
from vllm.sipipe_profiler import Profiler
from vllm.sipipe_lp import SiPipeLogitsProcessor
from vllm.distributed.kv_transfer import (get_kv_transfer_group,
                                          has_kv_transfer_group)
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.model_loader.utils import get_model_architecture
from vllm.model_executor.layers.sampler import SamplerOutput, get_sampler
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.mixtral import MixtralForCausalLM
from vllm.model_executor.models.deepseek_v2 import DeepseekV2ForCausalLM, DeepseekV3ForCausalLM
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE, ParallelLMHead, VocabParallelEmbedding)
import time
import weakref
from typing import TYPE_CHECKING, Optional, Union

import numpy as np
import torch
import torch.distributed
import torch.nn as nn

from vllm.attention import AttentionType, get_attn_backend
from vllm.attention.layer import Attention
from vllm.config import CompilationLevel, VllmConfig
from vllm.distributed.parallel_state import get_pp_group, graph_capture
from vllm.forward_context import set_forward_context
from vllm.inputs import INPUT_REGISTRY
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding
from vllm.model_executor.model_loader import get_model
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalKwargs
from vllm.multimodal.utils import group_mm_inputs_by_modality
from vllm.sampling_params import SamplingType
from vllm.sequence import IntermediateTensors
from vllm.utils import (STR_DTYPE_TO_TORCH_DTYPE, DeviceMemoryProfiler,
                        LayerBlockType, LazyLoader, cdiv,
                        is_pin_memory_available)
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.v1.core.encoder_cache_manager import compute_encoder_budget
from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheConfig,
                                        KVCacheSpec)
from vllm.v1.outputs import (EMPTY_MODEL_RUNNER_OUTPUT, LogprobsTensors,
                             ModelRunnerOutput)
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.spec_decode.utils import is_spec_decode_supported
from vllm.v1.utils import bind_kv_cache
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

if TYPE_CHECKING:
    import xgrammar as xgr

    from vllm.v1.core.sched.output import SchedulerOutput
else:
    xgr = LazyLoader("xgr", globals(), "xgrammar")

logger   = init_logger(__name__)
CO_GREEN = "\033[32m"
CO_RESET = "\033[0m"

class SiPipeRunner(GPUModelRunner):
    # Flag to skip base class initialization on the first construction
    _constructed_once = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        self._init_worker_pre(vllm_config, device)
        if device.type == "cpu":
            return
        super().__init__(vllm_config, device)
        self._init_worker_post(vllm_config, device)

    def load_model(self) -> None:
        if self.device.type == "cpu":
            self.sampler, self.logits_processor, self.lm_head = sipipe_sampler.load_sampler(self.vllm_config, sipipe.row_wise_sampling)
            return
        super().load_model()

    @torch.inference_mode()
    def _dummy_sampler_run(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # This function is disabled because sampling on the GPU is not needed.
        return None

    def capture_model(self) -> None:
        if not self.use_cuda_graph:
            logger.warning(
                "Skipping CUDA graph capture. Please add "
                "-O %s to use CUDA graphs.", CompilationLevel.PIECEWISE)
            return

        start_time = time.perf_counter()
        start_free_gpu_memory = torch.cuda.mem_get_info()[0]

        if get_pp_group().is_first_rank == False:
            if self.intermediate_tensors is None:
                self.intermediate_tensors = (
                    self.model.make_empty_intermediate_tensors(
                        batch_size=self.max_num_tokens,
                        dtype=self.model_config.dtype,
                        device=self.device))
        self.intermediates_  = [self.intermediate_tensors, copy.deepcopy(self.intermediate_tensors)]
        
        for idx in range(self.input_ids_.get_scale()):
            self.input_ids = self.input_ids_.get_tensor(idx)
            self.positions = self.positions_.get_tensor(idx)
            _, _, self.input_batch = self.request_manager.lookup(None, None, None, idx)
            self.intermediate_tensors = self.intermediates_[idx % 2]
            # Trigger CUDA graph capture for specific shapes.
            # Capture the large shapes first so that the smaller shapes
            # can reuse the memory pool allocated for the large shapes.
            sipipe.cudagraph_capture_stage = idx
            with graph_capture(device=self.device):
                skip_attn = not self.vllm_config.compilation_config.full_cuda_graph
                for num_tokens in reversed(self.cudagraph_batch_sizes):
                    for _ in range(self.vllm_config.compilation_config.
                                cudagraph_num_of_warmups):
                        self._dummy_run(num_tokens, skip_attn=skip_attn)
                    self._dummy_run(num_tokens, skip_attn=skip_attn)

        end_time = time.perf_counter()
        end_free_gpu_memory = torch.cuda.mem_get_info()[0]
        elapsed_time = end_time - start_time
        cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
        sipipe.cudagraph_capture_stage = 2
        # This usually takes 5~20 seconds.
        logger.info("Graph capturing finished in %.0f secs, took %.2f GiB",
                    elapsed_time, cuda_graph_size / (1 << 30))

    def _init_worker_pre(self, vllm_config, device):
        self.vllm_config            = vllm_config
        self.model_config           = vllm_config.model_config
        self.cache_config           = vllm_config.cache_config
        self.lora_config            = vllm_config.lora_config
        self.load_config            = vllm_config.load_config
        self.parallel_config        = vllm_config.parallel_config
        self.scheduler_config       = vllm_config.scheduler_config
        self.speculative_config     = vllm_config.speculative_config
        self.prompt_adapter_config  = vllm_config.prompt_adapter_config
        self.observability_config   = vllm_config.observability_config
        self.max_model_len          = self.model_config.max_model_len
        self.max_num_tokens         = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs           = self.scheduler_config.max_num_seqs
        self.block_size             = self.cache_config.block_size
        self.hidden_size            = self.model_config.get_hidden_size()
        self.device                 = device
        model_config                = self.model_config
        
        self.max_concurrent_batches = vllm_config.parallel_config.pipeline_parallel_size + sipipe.extra_stage
        ring_head = False
        if sipipe.rank == -1:
            # else the rank and size have already been initialized in sipipe worker's init_device_worker()
            sipipe.rank = get_pp_group().rank
            sipipe.size = vllm_config.parallel_config.world_size
            # In multi-node inference, the scheduler process on the first node acts as the producer.
            # It synchronizes the produced data to the local_rank=0 processes on other nodes
            # (which serve as fake producers to forward the data).
            ring_head = True if get_pp_group().rank > 0 and get_pp_group().local_rank == 0 else False
            # Only GPU runner has SAT instance
            self.comm = SAT(get_pp_group().device_group, get_pp_group().cpu_group, sipipe.rank, self.hidden_size, True)
        self.ring = BICI(
            sipipe.shm_name, 
            max(vllm_config.parallel_config.pipeline_parallel_size * 4, 8),
            sipipe.shm_slot,
            sipipe.shm_lock,
            ring_head,
        )
        if self.ring.ring_head == True:
            logger.info(f"{CO_GREEN}[{sipipe.rank}] creates a BIC-I ({self.ring.ring_name}, {self.ring.ring_size}x{self.ring.slot_size} bytes){CO_RESET}")
        else:
            logger.info(f"{CO_GREEN}[{sipipe.rank}] joins a BIC-I ({self.ring.ring_name}, {self.ring.ring_size}x{self.ring.slot_size} bytes){CO_RESET}")
        self.profiler = Profiler("rank_" + str(sipipe.rank))
        # sipipe.bind_process_to_cpu(vllm_config.parallel_config.world_size)
        # sampler workers
        self.request_manager = SiPipeRequestManager(
            self.max_concurrent_batches, 
            vllm_config.model_config.max_model_len,
            self.max_concurrent_batches,
            self.max_num_reqs,
            self.max_model_len,
            self.max_num_tokens,
            device,
            True if device.type != "cpu" else False,
            model_config.get_vocab_size(),
            self.cache_config,
        )
        if device.type == "cpu":
            sipipe.is_sampler = True
            self.pin_memory = False
            logger.info(f"{CO_GREEN}Skipping the initialization for the CPU sampler.{CO_RESET}")

            self.requests: dict[str, CachedRequestState] = {}
            self.input_batch = None
            self.uses_mrope = model_config.uses_mrope
            self.use_spec_decode = False
            self.done_batch = queue.Queue()
            self.size_batch = queue.Queue()
            self.output     = queue.Queue()
            self.cond_scheduler = threading.Condition()
            self.cond_executor = threading.Condition()
            self.ci = -1
            self.gi = -1
            self.gatekeeper = threading.Thread(target=self._tsem_trigger)
            self.gatekeeper.start()
            # self.input_batch.init_ring(self.parallel_config.pipeline_parallel_size + 4)
            self.ring.set_group(None, -1, -1, sipipe.rank)
            self.logits = BICL(
                self.ring.ring_size,
                vllm_config.scheduler_config.max_num_seqs,
                vllm_config.model_config.get_vocab_size(),
                sipipe.shm_lock,
                False,
                sipipe.rank - vllm_config.parallel_config.world_size,
                sipipe.size - vllm_config.parallel_config.world_size,
                vllm_config.parallel_config.tensor_parallel_size,
                sipipe.sampler_per_gpu,
                sipipe.row_wise_sampling
            )
            logger.info(f"${CO_GREEN}[{sipipe.rank}] {self.logits}{CO_RESET}")
            self.client = BICOClient(sipipe.bico_ip, sipipe.bico_port)
            return
        else:
            pred_rank = get_pp_group().rank - torch.cuda.device_count() if get_pp_group().local_rank == 0 else -1
            succ_rank = get_pp_group().rank + torch.cuda.device_count() if get_pp_group().local_rank == 0 else -1
            pred_rank = pred_rank if pred_rank >= 0 else -1
            succ_rank = succ_rank if succ_rank < self.parallel_config.world_size else -1
            self.ring.set_group(get_pp_group().cpu_group, pred_rank, succ_rank, get_pp_group().rank)
            if self.ring.is_forwarder == True:
                logger.info(f"{CO_GREEN}[rank={get_pp_group().rank}, local={get_pp_group().local_rank}] is forwarder, pred_rank={pred_rank}, succ_rank={succ_rank}{CO_RESET}")
            if get_pp_group().is_last_rank:
                self.logits = BICL(
                    self.ring.ring_size,
                    vllm_config.scheduler_config.max_num_seqs,
                    vllm_config.model_config.get_vocab_size(),
                    sipipe.shm_lock,
                    True,
                    get_tp_group().local_rank % vllm_config.parallel_config.tensor_parallel_size,
                    vllm_config.parallel_config.tensor_parallel_size,
                    vllm_config.parallel_config.tensor_parallel_size,
                    sipipe.sampler_per_gpu,
                    sipipe.row_wise_sampling
                )
                logger.info(f"{CO_GREEN}[{sipipe.rank}] {self.logits}{CO_RESET}")
            else:
                self.logits = None
    
    def _init_worker_post(self, vllm_config, device):
        if device.type == "cpu":
            return
        _, _, self.input_batch = self.request_manager.lookup(None, None, None, 0)
        # scale = self.max_concurrent_batches
        scale = 2
        self.input_ids_           = ScaledTensor(self.input_ids, scale)
        self.positions_           = ScaledTensor(self.positions, scale)
        self.query_start_loc_     = ScaledTensor(self.query_start_loc, scale)
        self.seq_lens_            = ScaledTensor(self.seq_lens, scale)
        self.slot_mapping_        = ScaledTensor(self.slot_mapping, scale)
        self.input_ids_cpu_       = ScaledTensor(self.input_ids_cpu, scale)
        self.positions_cpu_       = ScaledTensor(self.positions_cpu, scale)
        self.query_start_loc_cpu_ = ScaledTensor(self.query_start_loc_cpu, scale)
        self.seq_lens_cpu_        = ScaledTensor(self.seq_lens_cpu, scale)
        
        self.done_batch       = queue.Queue()
        self.size_batch       = queue.Queue()
        self.cond_scheduler   = threading.Condition()
        self.cond_executor    = threading.Condition()
        self.ci   = -1
        self.gi    = -1
        self.gatekeeper       = threading.Thread(target=self._tsem_trigger)
        self.gatekeeper.start()
        # self.input_batch.init_ring(self.parallel_config.pipeline_parallel_size + 4)
        
    def bench_lmhead(self, lm_head):
        h = torch.randn((256, 4096), device=self.device)
        start = time.perf_counter()
        for i in range(10):
            l = self.lm_head.quant_method.apply(self.lm_head, h, bias=None)
        end = time.perf_counter()
        logger.info(f">>>>>>>>>>>>>>>>>>>>> lmhead: {(end - start) * 1000} ms")

    def daemon(self):
        if self.device.type == "cpu":
            logger.info(f"{CO_GREEN}[{sipipe.rank}] Executing Sampling ...{CO_RESET}")
            while True:
                ret = self.execute_sampling(None)
                if ret == EMPTY_MODEL_RUNNER_OUTPUT:
                    break
            logger.info(f"{CO_GREEN}[{sipipe.rank}] Sampling Done.{CO_RESET}")
        else:
            if sipipe.row_wise_sampling == False:
                logger.info(f"{CO_GREEN}[{sipipe.rank}] Replace LogitsProcessor with SiPipeLogitsProcessor{CO_RESET}")
                self.model.logits_processor = SiPipeLogitsProcessor(self.model.config.vocab_size)
            self.encoder_cache["tmp"] = None
            logger.info(f"{CO_GREEN}[{sipipe.rank}] Executing Model ...{CO_RESET}")
            while True:
                ret = self.execute_model(None, None)
                if ret == EMPTY_MODEL_RUNNER_OUTPUT:
                    break
            logger.info(f"{CO_GREEN}[{sipipe.rank}] Model Done.{CO_RESET}")

    def _update_states(self, scheduler_output: "SchedulerOutput") -> None:
        if len(scheduler_output.finished_req_ids) > 0:
            self.request_manager.remove(scheduler_output.finished_req_ids)
        idx, self.requests, self.input_batch = self.request_manager.lookup(
            scheduler_output.finished_req_ids, 
            scheduler_output.scheduled_new_reqs, 
            scheduler_output.scheduled_cached_reqs, 
            self.ci
        )
        
        removed_req_indices: list[int] = []
        for req_id in scheduler_output.finished_req_ids:
            req_index = self.input_batch.remove_request(req_id)
            if req_index is not None:
                removed_req_indices.append(req_index)

        scheduled_req_ids = scheduler_output.num_scheduled_tokens.keys()
        cached_req_ids = self.input_batch.req_id_to_index.keys()
        unscheduled_req_ids = cached_req_ids - scheduled_req_ids

        for req_id in unscheduled_req_ids:
            req_index = self.input_batch.remove_request(req_id)
            assert req_index is not None
            removed_req_indices.append(req_index)

        req_ids_to_add: list[str] = []
        # Add new requests to the cached states.
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id
            sampling_params = new_req_data.sampling_params
            if sampling_params.sampling_type == SamplingType.RANDOM_SEED:
                generator = torch.Generator(device=self.device)
                generator.manual_seed(sampling_params.seed)
            else:
                generator = None

            self.requests[req_id] = CachedRequestState(
                req_id=req_id,
                prompt_token_ids=new_req_data.prompt_token_ids,
                mm_inputs=new_req_data.mm_inputs,
                mm_positions=new_req_data.mm_positions,
                sampling_params=sampling_params,
                generator=generator,
                block_ids=new_req_data.block_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                output_token_ids=[],
                lora_request=new_req_data.lora_request,
            )

            # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
            if self.uses_mrope:
                image_grid_thw = [] 
                video_grid_thw = [] 
                second_per_grid_ts = [] 
                audio_feature_lengths = [] 
                use_audio_in_video = False
                for mm_input in self.requests[req_id].mm_inputs:
                    if mm_input.get("image_grid_thw") is not None:
                        image_grid_thw.extend(
                            mm_input["image_grid_thw"].tolist())
                    if mm_input.get("video_grid_thw") is not None:
                        video_grid_thw.extend(
                            mm_input["video_grid_thw"].tolist())
                    if mm_input.get("second_per_grid_ts") is not None:
                        second_per_grid_ts.extend(
                            mm_input["second_per_grid_ts"])
                    if mm_input.get("audio_feature_lengths") is not None:
                        audio_feature_lengths.extend(
                            mm_input["audio_feature_lengths"])
                    if mm_input.get("use_audio_in_video") is True:
                        use_audio_in_video = True 

                hf_config = self.model_config.hf_config

                self.requests[req_id].mrope_positions, \
                    self.requests[req_id].mrope_position_delta = \
                    MRotaryEmbedding.get_input_positions_tensor(
                        self.requests[req_id].prompt_token_ids,
                        hf_config=hf_config,
                        image_grid_thw=image_grid_thw,
                        video_grid_thw=video_grid_thw,
                        second_per_grid_ts=second_per_grid_ts,
                        audio_feature_lengths=audio_feature_lengths,
                        use_audio_in_video=use_audio_in_video,
                    )

            req_ids_to_add.append(req_id)

        # Update the states of the running/resumed requests.
        for req_data in scheduler_output.scheduled_cached_reqs:
            req_id = req_data.req_id
            req_state = self.requests[req_id]

            # Update the cached states.
            num_computed_tokens = req_data.num_computed_tokens
            req_state.num_computed_tokens = num_computed_tokens
            # Add the sampled token(s) from the previous step (if any).
            # This doesn't include "unverified" tokens like spec decode tokens.
            num_new_tokens = (num_computed_tokens +
                              len(req_data.new_token_ids) -
                              req_state.num_tokens)
            if num_new_tokens == 1:
                # Avoid slicing list in most common case.
                req_state.output_token_ids.append(req_data.new_token_ids[-1])
            elif num_new_tokens > 0:
                req_state.output_token_ids.extend(
                    req_data.new_token_ids[-num_new_tokens:])
            # Update the block IDs.
            if not req_data.resumed_from_preemption:
                # Append the new blocks to the existing block IDs.
                for block_ids, new_block_ids in zip(  # type: ignore[call-overload]
                        req_state.block_ids,
                        req_data.new_block_ids,
                        strict=True):
                    block_ids.extend(new_block_ids)
            else:
                # The request is resumed from preemption.
                # Replace the existing block IDs with the new ones.
                req_state.block_ids = req_data.new_block_ids

            req_index = self.input_batch.req_id_to_index.get(req_id)
            if req_index is None:
                # The request is not in the persistent batch.
                # The request was either preempted and resumed later, or was not
                # scheduled in the previous step and needs to be added again.
                req_ids_to_add.append(req_id)
                continue

            # Update the persistent batch.
            self.input_batch.num_computed_tokens_cpu[req_index] = (
                num_computed_tokens)
            self.input_batch.block_table.append_row(req_data.new_block_ids,
                                                    req_index)
            # Add new_token_ids to token_ids_cpu.
            start_token_index = num_computed_tokens
            end_token_index = num_computed_tokens + len(req_data.new_token_ids)
            self.input_batch.token_ids_cpu[
                req_index,
                start_token_index:end_token_index] = req_data.new_token_ids
            self.input_batch.num_tokens_no_spec[req_index] = end_token_index

            # NOTE(woosuk): `num_tokens` here may include spec decode tokens.
            self.input_batch.num_tokens[req_index] = end_token_index

        # Check if the batch has changed. If not, we can skip copying the
        # sampling metadata from CPU to GPU.
        batch_changed = len(removed_req_indices) > 0 or len(req_ids_to_add) > 0

        # Add the new or resumed requests to the persistent batch.
        # The smaller empty indices are filled first.
        removed_req_indices = sorted(removed_req_indices, reverse=True)
        for req_id in req_ids_to_add:
            req_state = self.requests[req_id]
            if removed_req_indices:
                # Fill the empty index.
                req_index = removed_req_indices.pop()
            else:
                # Append to the end.
                req_index = None
            self.input_batch.add_request(req_state, req_index)
        if sipipe.is_sampler == True and sipipe.row_wise_sampling == False:
            if len(self.sampler.sm_cache) == 0:
                sp = sipipe.sampling_params
                self.sampler.init_cache(sp.repetition_penalty, sp.frequency_penalty, sp.presence_penalty, self.max_concurrent_batches)

        # Condense the batched states if there are empty indices.
        if removed_req_indices:
            self.input_batch.condense(removed_req_indices)

        batch_reordered = self._may_reorder_batch(scheduler_output) if sipipe.is_sampler == False else False
        if batch_reordered:
            logger.info(f"{CO_GREEN}Batch is reordered!!!!!!{CO_RESET}")

        if sipipe.is_sampler == True:
            if batch_changed or batch_reordered:
                self.input_batch.refresh_sampling_metadata()
            else:
                self.input_batch.refresh_output_token_ids()
            if sipipe.row_wise_sampling == False:
                output_view, smcache = self.sampler.get_cache(self.ci)
                output_token_ids = smcache[0]
                batch_size = len(scheduler_output.num_scheduled_tokens)
                if batch_changed or batch_reordered:
                    output_view = sipipe_sampler.make_col_tensor_with_pad(
                        self.input_batch.req_output_token_ids,
                        pad=self.input_batch.vocab_size,
                        device="cpu",
                        dtype=torch.int64,
                        pin_memory=False,
                    )
                    # output_view = output_token_ids[:temp.numel()].reshape(temp.shape)
                    # output_view.copy_(temp)
                    self.sampler.set_curr(self.ci, output_view, True)
                    self.input_batch.sampling_metadata.prompt_token_ids = self.input_batch.sampling_metadata.prompt_token_ids.transpose(0, 1)
                else:
                    output_view = sipipe_sampler.make_last_elem_tensor(
                        self.input_batch.req_output_token_ids,
                        pad=self.input_batch.vocab_size,
                        device="cpu",
                        dtype=torch.int64,
                        pin_memory=False,
                    )
                    self.sampler.set_curr(self.ci, output_view.reshape(1, batch_size), False)

    def _tsem_trigger(self):
        '''
        Prepare the inputs, such as attention metadata and logits indices, in a separate background thread.
        '''
        while True:
            scheduler_output = self.ring.load()
            self.size_batch.put(scheduler_output.total_num_scheduled_tokens)
                
            with self.cond_executor:
                self.cond_executor.wait_for(lambda: self.gi >= self.ci)
            self.ci = self.ci + 1
            
            # if sipipe.rank == 0:
            #     logger.info(f"{CO_GREEN}[ci={self.ci}]{scheduler_output.num_scheduled_tokens}{CO_RESET}")
            
            if sipipe.is_sampler == False and get_pp_group().is_first_rank == False and self.gi >= 0:
                self.comm.recv_start(scheduler_output.total_num_scheduled_tokens)
            
            self._update_states(scheduler_output)
            if not scheduler_output.total_num_scheduled_tokens:
                self.done_batch.put(None)
                if not has_kv_transfer_group():
                    # Return empty ModelRunnerOutput if there's no work to do.
                    return EMPTY_MODEL_RUNNER_OUTPUT
                return self.kv_connector_no_forward(scheduler_output)
            
            if sipipe.enable_cpu_sampling == True and sipipe.is_sampler == True:
                self.done_batch.put(scheduler_output)
                # self.input_batch.set_sampling_metadata(int(self.ci // self.max_concurrent_batches))
                continue

            self.intermediate_tensors = self.intermediates_[self.ci % 2]
            self.input_ids           = self.input_ids_.get_tensor(self.ci)
            self.positions           = self.positions_.get_tensor(self.ci)
            self.input_ids_cpu       = self.input_ids_cpu_.get_tensor(self.ci)
            self.positions_cpu       = self.positions_cpu_.get_tensor(self.ci)
            self.input_ids_np        = self.input_ids_cpu_.get_numpy(self.ci)
            self.positions_np        = self.positions_cpu_.get_numpy(self.ci)
            
            self.slot_mapping        = self.slot_mapping_.get_tensor(self.ci)
            # self.slot_mapping_cpu  = self.slot_mapping_.get_tensor(self.ci)
            # self.slot_mapping_np   = self.slot_mapping_.get_numpy(self.ci)
            self.query_start_loc     = self.query_start_loc_.get_tensor(self.ci)
            self.query_start_loc_cpu = self.query_start_loc_cpu_.get_tensor(self.ci)
            self.query_start_loc_np  = self.query_start_loc_cpu_.get_numpy(self.ci)
            self.seq_lens            = self.seq_lens_.get_tensor(self.ci)
            self.seq_lens_cpu        = self.seq_lens_cpu_.get_tensor(self.ci)
            self.seq_lens_np         = self.seq_lens_cpu_.get_numpy(self.ci)
            
            if self.is_multimodal_model:
                self._execute_encoder(scheduler_output)
                encoder_outputs = self._gather_encoder_outputs(scheduler_output)
            else:
                encoder_outputs = []

            for i in range(len(self.kv_cache_config.kv_cache_groups)):
                self.attn_metadata_builders[i].block_table = self.input_batch.block_table.block_tables[i]

            attn_metadata, logits_indices, spec_decode_metadata = (self._prepare_inputs(scheduler_output))
            num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
            if (self.use_cuda_graph
                    and num_scheduled_tokens <= self.cudagraph_batch_sizes[-1]):
                # Use piecewise CUDA graphs.
                # Add padding to the batch size.
                num_input_tokens = self.vllm_config.pad_for_cudagraph(
                    num_scheduled_tokens)
            else:
                # Eager mode.
                # Pad tokens to multiple of tensor_parallel_size when
                # enabled collective fusion for SP
                tp_size = self.vllm_config.parallel_config.tensor_parallel_size
                if self.vllm_config.compilation_config.pass_config. \
                    enable_sequence_parallelism and tp_size > 1:
                    from vllm.utils import round_up
                    num_input_tokens = round_up(num_scheduled_tokens, tp_size)
                else:
                    num_input_tokens = num_scheduled_tokens

            # Padding for DP
            num_pad, num_tokens_across_dp = self.get_dp_padding(num_input_tokens)
            num_input_tokens += num_pad

            # _prepare_inputs may reorder the batch, so we must gather multi
            # modal outputs after that to ensure the correct order
            if self.is_multimodal_model:
                # Run the multimodal encoder if any.
                self._execute_mm_encoder(scheduler_output)
                mm_embeds = self._gather_mm_embeddings(scheduler_output)
            else:
                mm_embeds = []

            if self.is_multimodal_model and get_pp_group().is_first_rank:
                # NOTE(woosuk): To unify token ids and soft tokens (vision
                # embeddings), we always use embeddings (rather than token ids)
                # as input to the multimodal model, even when the input is text.
                input_ids = self.input_ids[:num_scheduled_tokens]
                if mm_embeds:
                    inputs_embeds = self.model.get_input_embeddings(
                        input_ids, mm_embeds)
                else:
                    inputs_embeds = self.model.get_input_embeddings(input_ids)
                # TODO(woosuk): Avoid the copy. Optimize.
                self.inputs_embeds[:num_scheduled_tokens].copy_(inputs_embeds)
                inputs_embeds = self.inputs_embeds[:num_input_tokens]
                input_ids = None
            else:
                # For text-only models, we use token ids as input.
                # While it is possible to use embeddings as input just like the
                # multimodal models, it is not desirable for performance since
                # then the embedding layer is not included in the CUDA graph.
                input_ids = self.input_ids[:num_input_tokens]
                inputs_embeds = None
            if self.uses_mrope:
                positions = self.mrope_positions[:, :num_input_tokens]
            else:
                positions = self.positions[:num_input_tokens]
            
            done = (scheduler_output, input_ids, positions, inputs_embeds, num_input_tokens, attn_metadata, logits_indices, num_scheduled_tokens, spec_decode_metadata)
            self.done_batch.put(done)
            # self.input_batch.set_sampling_metadata(int(self.ci // self.max_concurrent_batches))
            
    def gi_advance(self):
        with self.cond_executor:
            self.gi = self.gi + 1
            self.cond_executor.notify_all()

    def execute_sampling(self, logits: torch.Tensor = None):
        self.profiler.reset()
        gi = self.gi + 1
        inputs = self.done_batch.get()
        # self.profiler.lap()
        if inputs is None:
            return EMPTY_MODEL_RUNNER_OUTPUT
        scheduler_output = inputs
        spec_decode_metadata = None
        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens

        if sipipe.async_step > 0:
            self.gi_advance()

        logits, sipipe.logits_start, sipipe.logits_end = self.logits.load()
        # self.profiler.debug(f"iter={self.gi} [{sipipe.logits_start}:{sipipe.logits_end}]")
        # if logits is None:
        #     self.profiler.debug(f"{logits}")
        # else:
        #     self.profiler.debug(f"{logits.shape} {logits}")
        # tp = self.vllm_config.parallel_config.tensor_parallel_size
        # sz = self.vllm_config.parallel_config.world_size
        # logits, sipipe.logits_start, sipipe.logits_end = sipipe.split_output_into_views(logits, sipipe.num_cpu_sampler(tp), 16, get_tp_group().rank)
        self.profiler.lap()
        if logits is None:
            self.profiler.lap()
            self.client.send(None)
            self.profiler.lap()
            self.profiler.dump()
            if sipipe.async_step == 0:
                self.gi_advance()
            if sipipe.row_wise_sampling == False:
                self.sampler.advance()
            return None


        input_batch = self.request_manager.get_input_batch(gi)
        # Sample the next token and get logprobs if needed.
        sampling_metadata = input_batch.sampling_metadata

        if spec_decode_metadata is None:
            sampler_output = self.sampler(
                logits=logits,
                sampling_metadata=sampling_metadata,
            )
        else:
            # TODO(woosuk): Optimize the memory usage.
            bonus_logits = logits[spec_decode_metadata.bonus_logits_indices]
            sampler_output = self.model.sample(
                logits=bonus_logits,
                sampling_metadata=sampling_metadata,
            )
            bonus_token_ids = sampler_output.sampled_token_ids

            # TODO(woosuk): Optimize the memory usage.
            target_logits = logits[spec_decode_metadata.target_logits_indices]
            output_token_ids = self.rejection_sampler(
                spec_decode_metadata,
                None,  # draft_probs
                target_logits,
                bonus_token_ids,
                sampling_metadata,
            )
            sampler_output.sampled_token_ids = output_token_ids

        # TODO(woosuk): The following loop can be slow since it iterates over
        # the requests one by one. Optimize.
        req_ids = input_batch.req_ids
        for i, generator in input_batch.generators.items():
            req_id = req_ids[i]
            req_state = self.requests[req_id]
            seq_len = (req_state.num_computed_tokens +
                       scheduler_output.num_scheduled_tokens[req_id])
            if seq_len < req_state.num_tokens:
                # Ignore the sampled token for partial prefills.
                # Rewind the generator state as if the token was not sampled.
                # This relies on cuda-specific torch-internal impl details
                generator.set_offset(generator.get_offset() - 4)

        # NOTE: GPU -> CPU Sync happens here.
        # Move as many CPU operations as possible before this sync point.
        logprobs_tensors = sampler_output.logprobs_tensors
        logprobs_lists = logprobs_tensors.tolists() \
            if logprobs_tensors is not None else None

        # # Compute prompt logprobs if needed.
        # prompt_logprobs_dict = self._get_prompt_logprobs_dict(
        #     hidden_states,
        #     scheduler_output,
        # )

        # Get the valid generated tokens.
        sampled_token_ids = sampler_output.sampled_token_ids
        max_gen_len = sampled_token_ids.shape[-1]
        if max_gen_len == 1:
            # No spec decode tokens.
            valid_sampled_token_ids = sampled_token_ids.tolist()
        else:
            # Includes spec decode tokens.
            valid_sampled_token_ids = self.rejection_sampler.parse_output(
                sampled_token_ids, input_batch.vocab_size)

        # self.profiler.debug(f"{self.input_batch.req_ids}")
        # self.profiler.debug(f"{self.input_batch.req_id_to_index}")
        # self.profiler.debug(f"{valid_sampled_token_ids}")
        output = ModelRunnerOutput(
            req_ids=input_batch.req_ids[sipipe.logits_start:sipipe.logits_end],
            req_id_to_index=input_batch.req_id_to_index,
            sampled_token_ids=valid_sampled_token_ids,
            spec_token_ids=None,
            logprobs=logprobs_lists,
            prompt_logprobs_dict={},
        )
        self.profiler.lap()
        self.client.send(output)
        self.profiler.lap()
        self.profiler.dump()
        if sipipe.async_step == 0:
                self.gi_advance()
        return None
    
    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
        intermediate_tensors: Optional[IntermediateTensors] = None,
    ) -> Union[ModelRunnerOutput, torch.Tensor]:
        self.profiler.reset()
        inputs = self.done_batch.get()
        if inputs is None:
            return EMPTY_MODEL_RUNNER_OUTPUT
        scheduler_output, input_ids, positions, inputs_embeds, num_input_tokens, attn_metadata, logits_indices, num_scheduled_tokens, spec_decode_metadata = inputs

        batch_size = self.size_batch.get()
        # batch_size = scheduler_output.total_num_scheduled_tokens
        if not get_pp_group().is_first_rank:
            # Method 1:
            tensors = self.comm.recv_do(batch_size)
            # # Method 2:
            # tensors = self.comm.recv_tensor_dict()
            intermediate_tensors = IntermediateTensors(tensors)
        self.profiler.lap()
        
        if get_pp_group().is_first_rank:
            intermediate_tensors = None
        else:
            intermediate_tensors = self.sync_and_slice_intermediate_tensors(
                num_input_tokens, intermediate_tensors, True)
            
        if sipipe.async_step > 0:
            self.gi_advance()

        # Run the decoder.
        # Use persistent buffers for CUDA graphs.
        # self.profiler.debug(f"iter={self.gi}")
        # self.profiler.debug(f"{len(scheduler_output.num_scheduled_tokens)} {scheduler_output.num_scheduled_tokens}")
        # self.profiler.debug(f"{input_ids.shape} {input_ids}")
        # self.profiler.debug(f"{positions.shape} {positions}")
        # shapes = [val.shape for val in intermediate_tensors.tensors.values()] if intermediate_tensors is not None else None
        # self.profiler.debug(f"{shapes} {intermediate_tensors}")
        # self.profiler.debug(f"{inputs_embeds}")
        # self.profiler.debug(f"attn={attn_metadata}")
        with set_forward_context(attn_metadata,
                                 self.vllm_config,
                                 num_tokens=num_input_tokens,
                                 num_tokens_across_dp=None):
            self.maybe_setup_kv_connector(scheduler_output)

            model_output = self.model(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
            )

            self.maybe_wait_for_kv_save()
            finished_sending, finished_recving = (
                self.get_finished_kv_transfers(scheduler_output))

        if self.use_aux_hidden_state_outputs:
            hidden_states, aux_hidden_states = model_output
        else:
            hidden_states = model_output
        self.profiler.lap()
        # Broadcast PP output for external_launcher (torchrun)
        # to make sure we are synced across pp ranks
        # TODO: Support overlapping mirco-batches
        # https://github.com/vllm-project/vllm/issues/18019
        broadcast_pp_output = \
            self.parallel_config.distributed_executor_backend \
            == "external_launcher" and len(get_pp_group().ranks) > 0
        if not get_pp_group().is_last_rank:
            # Method 1:
            self.comm.send_tensors(hidden_states.tensors, batch_size)
            # # Method 2:
            # self.comm.send_tensor_dict(hidden_states.tensors)
            # self.profiler.debug(f"{hidden_states}")
            self.profiler.lap()
            self.profiler.dump()
            if sipipe.async_step == 0:
                self.gi_advance()
            # For mid-pipeline stages, return the hidden states.
            if not broadcast_pp_output:
                return hidden_states
            assert isinstance(hidden_states, IntermediateTensors)
            get_pp_group().send_tensor_dict(hidden_states.tensors,
                                            all_gather_group=get_tp_group())
            logits = None
        else:
            sample_hidden_states = hidden_states[logits_indices]
            logits = self.model.compute_logits(sample_hidden_states, None)
            
        # self.profiler.debug(f"{logits.shape} {logits}")
        if sipipe.enable_cpu_sampling == True:
            self.logits.dump(logits)
            self.profiler.lap()
            self.profiler.dump()
            if sipipe.async_step == 0:
                self.gi_advance()
            return None