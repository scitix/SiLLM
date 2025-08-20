# SPDX-License-Identifier: Apache-2.0
import vllm.sipipe_config as sipipe
import vllm.sipipe_comm as sipipe_comm
import vllm.sipipe_scheduler as sipipe_sche
import vllm.sipipe_executor as sipipe_executor
import queue
from typing import Any, Callable, Optional, TypeVar, Union

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.abstract import Executor

logger   = init_logger(__name__)
CO_GREEN = "\033[32m"
CO_RESET = "\033[0m"

class SiPipeEngineCore(EngineCore):
    def __init__(self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        executor_fail_callback: Optional[Callable] = None
    ):
        # The BICOServer must be started before calling the parent class __init__,
        # because the parent initializer creates the executor, which in turn initializes a BICOClient.
        if sipipe_comm.get_local_ip() != sipipe.bico_ip:
            raise ValueError(
                f"The IP address in the config file is {sipipe.tcp_ip}, but the local IP is {sipipe_comm.get_local_ip()}.\n"
                f"Please either update the config manually, or use bench.sh to launch the task (it will update the IP automatically)."
            )
        self.server = sipipe_comm.BICOServer(
            sipipe.bico_ip, 
            sipipe.bico_port, 
            sipipe.num_cpu_sampler(vllm_config.parallel_config.tensor_parallel_size)
        )
        executor_class = sipipe_executor.SiPipeRayDistributedExecutor # Only ray executor is supported
        
        super().__init__(vllm_config, executor_class, log_stats, executor_fail_callback)
        
        self.batch_queue_size = sipipe.extra_stage + vllm_config.parallel_config.pipeline_parallel_size
        self.num_cpu_sampler = sipipe.num_cpu_sampler(vllm_config.parallel_config.tensor_parallel_size)
        sipipe_executor.run_daemon(self.model_executor.workers + self.model_executor.sampling_workers)
        if self.batch_queue_size > 1:
            logger.info("Batch queue is enabled with size %d", self.batch_queue_size)
            self.batch_queue = queue.Queue(self.batch_queue_size)
            
    def step_with_batch_queue(self):
        engine_core_outputs = None
        scheduler_output = None
        # If there are unscheduled requests and the job queue
        # is not full, schedule a new batch. Note that this is not blocking.
        if not self.batch_queue.full():
            scheduler_output = self.scheduler.schedule()
            if scheduler_output.total_num_scheduled_tokens > 0:
                self.model_executor.emit(scheduler_output)
                self.batch_queue.put_nowait((scheduler_output))

        scheduled_batch = (scheduler_output is not None
                           and scheduler_output.total_num_scheduled_tokens > 0)

        # If no more requests can be scheduled and the job queue is not empty,
        # block until the first batch in the job queue is finished.
        if not scheduled_batch and not self.batch_queue.empty():
            scheduler_output = self.batch_queue.get_nowait()
            self.batch_queue.task_done()
            model_output = None
            for counter in range(self.num_cpu_sampler):
                # Blocking until the first result is available.
                model_output_ = self.server.pull(counter)
                if model_output_ is None:
                    continue
                if model_output is None:
                    model_output = model_output_
                else:
                    model_output.req_ids += model_output_.req_ids
                    model_output.sampled_token_ids += model_output_.sampled_token_ids
            engine_core_outputs = (self.scheduler.update_from_output(
                scheduler_output, model_output))

        return engine_core_outputs, scheduled_batch
            
