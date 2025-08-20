# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A GPU worker class."""
import gc
import os
import time
import vllm.sipipe_config as sipipe
from vllm.sipipe_runner import SiPipeRunner
from typing import TYPE_CHECKING, Optional

import torch
import torch.distributed
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.device_allocator.cumem import CuMemAllocator
from vllm.distributed import (ensure_model_parallel_initialized,
                              init_distributed_environment,
                              set_custom_all_reduce)
from vllm.distributed.kv_transfer import ensure_kv_transfer_initialized
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.model_executor import set_random_seed
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils import GiB_bytes, MemorySnapshot, memory_profiling
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.utils import report_usage_stats
from vllm.v1.worker.worker_base import WorkerBase
from vllm.v1.worker.gpu_worker import Worker

logger   = init_logger(__name__)
CO_GREEN = "\033[32m"
CO_RESET = "\033[0m"

if TYPE_CHECKING:
    from vllm.model_executor.model_loader.tensorizer import TensorizerConfig
    from vllm.v1.core.sched.output import SchedulerOutput

def init_distributed_sampler(rank, size, backend="gloo"):
    from vllm.distributed.device_communicators.cpu_communicator import CpuCommunicator
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.distributed import parallel_state
    init_method = "tcp://127.0.0.1:54321"
    torch.distributed.init_process_group(
        backend=backend,
        init_method=init_method,
        world_size=size,
        rank=rank)

    # global _TP
    ranks = [i for i in range(size)]
    parallel_state._TP= GroupCoordinator(
        group_ranks=[ranks],
        local_rank=rank,
        torch_distributed_backend=backend,
        use_device_communicator=False,
        use_message_queue_broadcaster=True,
        group_name="tp_sampler",
    )
    
    parallel_state._TP.device = torch.device("cpu")
    parallel_state._TP.device_communicator = CpuCommunicator(
        cpu_group=parallel_state._TP.cpu_group,
        device=parallel_state._TP.device,
        device_group=parallel_state._TP.device_group,
        unique_name=parallel_state._TP.unique_name,
    )
    logger.info(f"{CO_GREEN}[Sampler] Initialized Tensor Parallel with rank {rank} and size {size}{CO_RESET}")
    
def init_device_worker(worker_rank, vllm_config, model_config, ModelRunner):
    sipipe.rank = worker_rank
    sipipe.size = vllm_config.parallel_config.world_size
    if sipipe.enable_cpu_sampling == True:
        sipipe.size = sipipe.size + sipipe.num_cpu_sampler(vllm_config.parallel_config.tensor_parallel_size)

    from vllm.platforms import current_platform
    if sipipe.rank >= vllm_config.parallel_config.world_size:
        device = torch.device("cpu")
        os.environ["TORCH_NCCL_AVOID_RECORD_STREAMS"] = "1"
        os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)

        current_platform.seed_everything(model_config.seed)
        
        sampler_world_size = sipipe.num_cpu_sampler(vllm_config.parallel_config.tensor_parallel_size)
        sampler_world_rank = (worker_rank - vllm_config.parallel_config.world_size) % sampler_world_size
        init_distributed_sampler(sampler_world_rank, sampler_world_size)
        model_runner = ModelRunner(vllm_config, device)
        return device, model_runner
    
class SiPipeWorker(Worker):
    def init_device(self):
        if self.rank >= self.vllm_config.parallel_config.world_size:
            self.device, self.model_runner = init_device_worker(self.rank, self.vllm_config, self.model_config, SiPipeRunner)
            return
        super().init_device()
        self.model_runner = SiPipeRunner(self.vllm_config, self.device)

    def load_model(self) -> None:
        if self.rank >= self.vllm_config.parallel_config.world_size:
            return self.model_runner.load_model()
        return super().load_model()

    def compile_or_warm_up_model(self) -> None:
        # warm up sizes that are not in cudagraph capture sizes,
        # but users still want to compile for better performance,
        # e.g. for the max-num-batched token size in chunked prefill.
        warmup_sizes = self.vllm_config.compilation_config.compile_sizes.copy()
        if not self.model_config.enforce_eager:
            warmup_sizes = [
                x for x in warmup_sizes if x not in
                self.vllm_config.compilation_config.cudagraph_capture_sizes
            ]
        for size in sorted(warmup_sizes, reverse=True):
            logger.info("Compile and warming up model for size %d", size)
            self.model_runner._dummy_run(size)
        if not self.model_config.enforce_eager:
            self.model_runner.capture_model()

        # Warm up sampler and preallocate memory buffer for logits and other
        # sampling related tensors of max possible shape to avoid memory
        # fragmentation issue.
        # NOTE: This is called after `capture_model` on purpose to prevent
        # memory buffers from being cleared by `torch.cuda.empty_cache`.
        if get_pp_group().is_last_rank:
            max_num_reqs = min(self.scheduler_config.max_num_seqs,
                               self.scheduler_config.max_num_batched_tokens)
            if sipipe.enable_cpu_sampling == True:
                self.model_runner._dummy_run(num_tokens=max_num_reqs)
            else:
                self.model_runner._dummy_sampler_run(
                    hidden_states=self.model_runner._dummy_run(
                        num_tokens=max_num_reqs))

        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        set_random_seed(self.model_config.seed)

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> Optional[ModelRunnerOutput]:
        return self.model_runner.daemon()