# SPDX-License-Identifier: Apache-2.0
import os
import time
import math
import asyncio
from collections import deque
import contextlib
from dataclasses import dataclass
import enum
import threading
from typing import List, Optional, Tuple
import numpy as np
import torch
import random
import copy
from functools import partial

from vllm.config import RequestTransferConfig, CacheConfig
from vllm.utils import send_message, recv_message, proxy_generate, start_service, output_exception_to_logger, ipc_dict_get, handle_connection_break
# from vllm.distributed.device_communicators.pynccl_wrapper import (NCCLLibrary, ncclUniqueId)
from vllm.v1.worker.gpu_model_runner import RunnerMethod
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.worker.transfer import TransmitMethod


from vllm.logger import init_logger
from vllm.v1.request import Request, TransferStatus
from vllm.v1.core.kv_cache_manager import KVCacheManager

logger = init_logger(__name__)
log_wrapper = output_exception_to_logger(logger)

class TransferPart(enum.Enum):
    FIRST = 1
    MIDDLE = 2
    LAST = 3
    FORWARD = 4
    CANCEL = 5

class BackendMethod(enum.Enum):
    CONTROL = 0
    TRANSFER = 1
    DETECT = 2

class ConnectionType(enum.Enum):
    FORWARD = 0
    BACKWARD = 1
    INTERNAL = 2

def get_prefill_compute(model_size_in_tokens, computed_len, total_len):
    uncomputed_len = total_len - computed_len
    # return (model_size_in_tokens + computed_len + uncomputed_len//2) * uncomputed_len
    return uncomputed_len

@dataclass
class EngineLoad:
    num_request: int
    num_running_request: int
    required_memory: int # in bytes 
    prefill_compute: int
    allocated_memory: int # == required_memory + transferring_memory
    total_memory: int # in bytes

    # @property
    # def throughput(self):
    #     return self.num_request / self.required_memory

    # def throughput_change(self, delta_num_request, delta_required_memory):
    #     future_load = EngineLoad(
    #         num_request=self.num_request+delta_num_request, 
    #         required_memory=self.required_memory+delta_required_memory,
    #         total_memory=self.total_memory,
    #     )
    #     return future_load.throughput - self.throughput


@dataclass
class EngineConnection:
    engine_id: int
    address: Tuple[str, int]
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    # TODO frontend_reader/writer
    # uid: ncclUniqueId
    lock: asyncio.Lock
    load: EngineLoad
    load_detect_task: asyncio.Task
    transferring: int
    transmit_method: TransmitMethod
    transfer_trigger_len: int
    last_calculate_time: float
    type: ConnectionType


class KVCacheTransferer:
    def __init__(self, 
        scheduler, 
        kv_cache_manager: KVCacheManager, 
        transfer_config: RequestTransferConfig, 
        cache_config: CacheConfig, 
        kv_cache_specs: List[KVCacheSpec],
        num_wokers: int,
        max_model_len: int, 
    ):
        self.next_engine = deque()
        self.prev_engine = []
        self.next_engine_dict = {}
        self.prev_engine_dict = {}

        self.scheduler = scheduler
        self.kv_cache_manager = kv_cache_manager
        self.transfer_config = transfer_config

        self.frontend_address = None # ipc_dict_get(self.transfer_config.ipc_address_dict, 0)
        self.frontend_socket = None
        self.frontend_socket_lock = asyncio.Lock()
        self.worker_address = None # [ipc_dict_get(self.transfer_config.ipc_address_dict, i+2) for i in range(num_wokers)]
        self.worker_socket_pool = None
        self.num_wokers = num_wokers

        self.block_size = kv_cache_manager.block_size
        self.engine_id = transfer_config.engine_id

        assert self.block_size <= self.transfer_config.max_tokens_to_stop_transfer

        # ctx = zmq.asyncio.Context()
        # # Address of the generate proxy that works in the front-end process of current engine
        # self.proxy_socket = make_zmq_socket(ctx, self.frontend_address, zmq.constants.PUSH)

        self.schedule_lock = asyncio.Lock()

        # NOTE: total_gpu_memory, num_layers and block_size_bytes are all for a single GPU in the engine
        _, total_gpu_memory = torch.cuda.mem_get_info()
        # refer to get_kv_cache_configs()
        num_layers = max(len(kv_cache_spec) for kv_cache_spec in kv_cache_specs)
        per_layer_block_size_bytes = list(kv_cache_specs[0].values())[0].page_size_bytes

        self.token_size_bytes = per_layer_block_size_bytes * num_layers // self.block_size
        self.kv_cache_memory = self.kv_cache_manager.num_gpu_blocks * self.kv_cache_manager.block_size * self.token_size_bytes
        self.non_kv_cache_memory = int(total_gpu_memory * cache_config.gpu_memory_utilization - self.kv_cache_memory)
        self.transferring_memory = 0
        self.load = self._create_load(0, 0, 0, 0)
        self.request_load = []
        # self.prev_load = self.load
        # self.load_change_factor = 0.05
        # self.load_update_interval = 0.0
        # self.prev_load_update_time = 0.0
        
        self.load_change_condition = asyncio.Condition()
        # self.transfer_trigger_lens = None
        # self.reverse_transfer_trigger_lens = None
        # H100: prefill_decode_factor, model_factor = 6,3
        # H20: prefill_decode_factor, model_factor = 13,0.5
        self.prefill_decode_factor = transfer_config.P # 7.0 # In fact, setting this to 0 is OK
        self.batch_factor = transfer_config.B # 4000 # 0 # In fact, setting this to 0 is OK
        self.model_factor = transfer_config.M
        self.max_model_len = max_model_len
        # self.round_robin_index = 0 
        self.minimal_jct_change = 0 
        self.load_balance_threshold = 0.75 # smaller / bigger
        self.imbalance_start_time = None
        self.imbalance_duration = 1.0

        # average_decode_time_per_prompt_token: the additional time that a prompt token brings in each decode iteration
        
        # average_prefill_time_per_output_token: = 1 / average_prefill_throughput

        # JCT_sum = num_requests * (average_decode_time + total_prefill_time) 
        #         = num_requests * (average_output_len/2 * average_decode_iter_time + total_prompt_len / prefill_throughput)
        #         = (average_output_len/2 * average_decode_iter_time/average_decode_mem_read_size_in_tokens) * 
        #           num_request * (average_decode_mem_read_size_in_tokens + (total_prompt_len / prefill_throughput) / (average_output_len/2 * average_decode_iter_time/average_decode_mem_read_size_in_tokens))
        #         = C * num_request * (average_decode_mem_read_size_in_tokens + total_prompt_len * K)

        # C = average_output_len/2 * average_decode_iter_time/average_decode_mem_read_size_in_tokens

        # K = (1 / average_prefill_throughput) / C 
        #   = (2*average_decode_mem_read_size_in_tokens) / (average_prefill_throughput*average_output_len*average_decode_iter_time)

        # for sharegpt and Qwen2.5-7b
        # K = (2 * (50GB/57344B) / (30000tps * 450 * 0.0193s))
        #   = 6.94
        
        logger.info(f"Initialize KVCacheTransferer with per-GPU token_size={self.token_size_bytes}B, \
kv_cache_memory={self.kv_cache_memory/1024**3:.2f}GiB, \
non_kv_cache_memory={self.non_kv_cache_memory/1024**3:.2f}GiB")
        lb_method = "static" if self.transfer_config.static_split else "dynamic"
        logger.info(f"Load balancing method: {lb_method}")

        self.tmp_futures = deque()
        self.release_future = None

        # self.nccl = NCCLLibrary()

        # def handle_exception(loop, context):
        #     exception = context.get('exception')
        #     if exception:
        #         logger.error(f"Caught an exception: {exception}")
        #     else:
        #         logger.error(f"An error occurred: {context['message']}")

        self.daemon_loop = asyncio.new_event_loop()
        # self.daemon_loop.set_exception_handler(handle_exception)

        def start_loop():
            asyncio.set_event_loop(self.daemon_loop)
            self.daemon_loop.run_forever()

        self.daemon_thread = threading.Thread(target=start_loop)
        self.daemon_thread.start()
        
        self.daemon_future = asyncio.run_coroutine_threadsafe(
            log_wrapper(self._start_backend_daemon)(), 
            self.daemon_loop)
        # self.load_notify_future = asyncio.run_coroutine_threadsafe(
        #     log_wrapper(self._load_notify_daemon)(),
        #     self.daemon_loop)
        self.log_load_future = asyncio.run_coroutine_threadsafe(
            log_wrapper(self._log_load)(),
            self.daemon_loop)
        # for address in transfer_config.default_next_engine_address:
        #     asyncio.run(self.add_next_engine(address))

    @contextlib.contextmanager
    def get_schedule_lock(self):
        async def acquire_schedule_lock():
            await self.schedule_lock.acquire()

        async def release_schedule_lock():
            self.schedule_lock.release()

        if self.release_future is not None:
            _ = self.release_future.result()

        future = asyncio.run_coroutine_threadsafe(acquire_schedule_lock(), self.daemon_loop)
        _ = future.result()

        yield

        self.release_future = asyncio.run_coroutine_threadsafe(release_schedule_lock(), self.daemon_loop)
        _ = self.release_future.result()

    # called by engine
    def can_transfer(self, request: Request) -> None:
        """""" # TODO
        return True
    
    # called by engine
    def start_transfer(self, request: Request, engine_id: int) -> None:
        """""" # TODO
        # We shoule keep a reference to future to avoid the coroutine from being canceled
        while len(self.tmp_futures) > 0:
            future = self.tmp_futures.popleft()
            if future.done():
                assert not future.cancelled()
            else:
                self.tmp_futures.append(future)
                break

        original_num_tokens = request.num_tokens
        engine_conn = self.next_engine_dict[engine_id]
        engine_conn.transferring += 1 # add this immediately, instead of adding it in _transfer_out_async()
        future = asyncio.run_coroutine_threadsafe(log_wrapper(self._transfer_out_async)(request, engine_id), self.daemon_loop)

        def on_done(fut):
            engine_conn.transferring -= 1

        future.add_done_callback(on_done)
        self.tmp_futures.append(future)

    # called by engine
    def start_forward(self, request: Request, engine_id: int) -> None:
        """""" # TODO
        # We shoule keep a reference to future to avoid the coroutine from being canceled
        while len(self.tmp_futures) > 0:
            future = self.tmp_futures.popleft()
            if future.done():
                assert not future.cancelled()
            else:
                self.tmp_futures.append(future)
                break

        # since forward does not transmit kv cache, we don't need to add engine_conn.transferring
        future = asyncio.run_coroutine_threadsafe(log_wrapper(self._forward_async)(request, engine_id), self.daemon_loop)
        self.tmp_futures.append(future)

    async def _worker_rpc(self, reader, writer, method: RunnerMethod, args: Tuple):
        await send_message(writer, (method, args))
        ret = await recv_message(reader)
        return ret

    async def _worker_collective_rpc(self, method: RunnerMethod, args: Tuple):
        if self.worker_address is None:
            self.worker_address = [ipc_dict_get(self.transfer_config.ipc_address_dict, i+2) for i in range(self.num_wokers)]
            self.worker_socket_pool = asyncio.Queue(maxsize=self.transfer_config.max_transfers) 
            for _ in range(self.transfer_config.max_transfers):
                worker_socket = [await asyncio.open_connection(*address) for address in self.worker_address] 
                self.worker_socket_pool.put_nowait(worker_socket)
            
        worker_socket = await self.worker_socket_pool.get()

        tasks = []
        for reader, writer in worker_socket:
            task = asyncio.create_task(log_wrapper(self._worker_rpc)(reader, writer, method, args))
            tasks.append(task)
        ret = await asyncio.gather(*tasks)

        self.worker_socket_pool.put_nowait(worker_socket)

        return ret

    async def _get_immediate_load(self):
        async with self.schedule_lock:
            num_running_request = len(self.scheduler.running)
            request_load = [[request.num_tokens, request.num_computed_tokens] for request in self.scheduler.running] + \
                [[request.num_tokens, request.num_computed_tokens] for request in self.scheduler.waiting]

        num_tokens, num_computed_tokens = 0, 0
        if len(request_load) > 0:
            num_tokens, num_computed_tokens = np.sum(request_load, axis=0)

        load = self._create_load(len(request_load), num_running_request, num_tokens-num_computed_tokens, num_tokens)
        return load, request_load

    async def _update_load(self):
        load, request_load = await self._get_immediate_load()
        async with self.load_change_condition:
            self.load = load
            self.request_load = request_load
            self.load_change_condition.notify_all()

    async def _get_new_load(self):
        async with self.load_change_condition:
            await self.load_change_condition.wait()
            load = self.load
            request_load = self.request_load
        return load, request_load

    @handle_connection_break
    async def _detect_load(self, address, engine_id):
        reader, writer = await asyncio.open_connection(*address)
        await send_message(writer, BackendMethod.DETECT)
        await send_message(writer, self.engine_id)
        assert engine_id in self.next_engine_dict
        engine_conn = self.next_engine_dict[engine_id]
        last_transfer_trigger_len = engine_conn.transfer_trigger_len
        last_calculate_time = time.time()

        remote_load, remote_request_load, has_reverse = await recv_message(reader)
        await self._update_load()
        local_load, local_request_load = self.load, self.request_load
        # local_load, local_request_load = await self._get_new_load()

        local_task = asyncio.create_task(self._get_new_load())
        remote_task = asyncio.create_task(recv_message(reader))

        while True:
            # local_max = max([request[0] for request in local_request_load] + [0])
            # remote_min = min([request[0] for request in remote_request_load] + [float("inf")])
            # logger.warning(f"engine {engine_id}, local max {local_max}, remote min {remote_min}")
            transfer_trigger_len = self._calculate_transfer_len_v2(local_request_load, local_load.num_running_request, remote_request_load, remote_load.num_running_request, has_reverse, last_transfer_trigger_len)

            cur_time = time.time()
            delta_t = cur_time - last_calculate_time
            last_calculate_time = cur_time

            alpha = 1 - np.exp(-np.log(2) / self.transfer_config.ema_halflife * delta_t)
            transfer_trigger_len = 2 ** (alpha * np.log2(transfer_trigger_len+1) + (1 - alpha) * np.log2(last_transfer_trigger_len+1)) - 1
            last_transfer_trigger_len = transfer_trigger_len

            await send_message(writer, (transfer_trigger_len, local_load))

            async with self.schedule_lock:
                engine_conn.transfer_trigger_len = transfer_trigger_len
                # self.load = local_load
                engine_conn.load = remote_load
            # self._reset_transfer_trigger_lens()
            
            done, pending = await asyncio.wait([local_task, remote_task], timeout=1, return_when=asyncio.FIRST_COMPLETED)
            for done_task in done:
                if done_task == local_task:
                    local_load, local_request_load = local_task.result()
                    local_task = asyncio.create_task(self._get_new_load())
                elif done_task == remote_task:
                    remote_load, remote_request_load, has_reverse = remote_task.result()
                    remote_task = asyncio.create_task(recv_message(reader))

    @handle_connection_break
    async def _handle_detect(self, reader, writer): 
        engine_id = await recv_message(reader)
        assert engine_id in self.prev_engine_dict
        await self._update_load()
        local_load, local_request_load = self.load, self.request_load
        has_reverse = engine_id in self.next_engine_dict
        await send_message(writer, (local_load, local_request_load, has_reverse)) 
        transfer_trigger_len, remote_load = await recv_message(reader)

        local_task = asyncio.create_task(self._get_new_load())
        remote_task = asyncio.create_task(recv_message(reader))
        update_transfer_trigger_len = True
        while True:
            if update_transfer_trigger_len:
                update_transfer_trigger_len = False
                self.prev_engine_dict[engine_id].transfer_trigger_len = transfer_trigger_len
                self.prev_engine_dict[engine_id].load = remote_load
                if engine_id in self.next_engine_dict: # for reverse transfer
                    async with self.schedule_lock:
                        self.next_engine_dict[engine_id].transfer_trigger_len = transfer_trigger_len
                        self.next_engine_dict[engine_id].load = remote_load
                    # self._reset_transfer_trigger_lens()

            # await asyncio.sleep(self.load_update_interval)
            done, pending = await asyncio.wait([local_task, remote_task], timeout=1, return_when=asyncio.FIRST_COMPLETED)
            for done_task in done:
                if done_task == local_task:
                    local_load, local_request_load = local_task.result()
                    has_reverse = engine_id in self.next_engine_dict
                    await send_message(writer, (local_load, local_request_load, has_reverse)) 
                    local_task = asyncio.create_task(self._get_new_load())
                elif done_task == remote_task:
                    transfer_trigger_len, remote_load = remote_task.result()
                    remote_task = asyncio.create_task(recv_message(reader))
                    update_transfer_trigger_len = True

    async def _log_load(self):
        while True:
            logger.info(f"local load: engine_id={self.engine_id}, \
num_requests={self.load.num_request}, \
required_memory={self.load.required_memory/1024**3:.2f}GiB, \
allocated_memory={self.load.allocated_memory/1024**3:.2f}GiB, \
prefill_compute={self.load.prefill_compute}, forwarding={len(self.scheduler.forward)}")

            for engine in self.next_engine:
                num_request, required_memory, prefill_compute, allocated_memory = None, None, None, None
                if engine.load is not None:
                    num_request, required_memory, prefill_compute, allocated_memory = engine.load.num_request, engine.load.required_memory, engine.load.prefill_compute, engine.load.allocated_memory
                    required_memory = f"{engine.load.required_memory/1024**3:.2f}GiB"
                    allocated_memory = f"{engine.load.allocated_memory/1024**3:.2f}GiB"
                
                transfer_trigger_len = None
                if engine.transfer_trigger_len is not None:
                    transfer_trigger_len = int(engine.transfer_trigger_len)

                logger.info(f"next-engine load: type={engine.type.name}, engine_id={engine.engine_id}, \
num_requests={num_request}, \
required_memory={required_memory}, \
allocated_memory={allocated_memory}, \
prefill_compute={prefill_compute}, \
transfer_trigger_len={transfer_trigger_len}")

            for engine in self.prev_engine:
                num_request, required_memory, prefill_compute, allocated_memory = None, None, None, None
                if engine.load is not None:
                    num_request, required_memory, prefill_compute, allocated_memory = engine.load.num_request, engine.load.required_memory, engine.load.prefill_compute, engine.load.allocated_memory
                    required_memory = f"{engine.load.required_memory/1024**3:.2f}GiB"
                    allocated_memory = f"{engine.load.allocated_memory/1024**3:.2f}GiB"
                
                transfer_trigger_len = None
                if engine.transfer_trigger_len is not None:
                    transfer_trigger_len = int(engine.transfer_trigger_len)

                logger.info(f"previous-engine load: engine_id={engine.engine_id}, \
num_requests={num_request}, \
required_memory={required_memory}, \
allocated_memory={allocated_memory}, \
prefill_compute={prefill_compute}, \
transfer_trigger_len={transfer_trigger_len}")

            await asyncio.sleep(1)

    def _create_load(self, num_request, num_running_request, prefill_compute, num_required_tokens):
        required_kv_cache_memory = num_required_tokens * self.token_size_bytes
        required_memory = self.non_kv_cache_memory + required_kv_cache_memory
        total_memory = self.non_kv_cache_memory + self.kv_cache_memory
        return EngineLoad(num_request=num_request, num_running_request=num_running_request, required_memory=required_memory, prefill_compute=prefill_compute, allocated_memory=required_memory+self.transferring_memory, total_memory=total_memory)

    # def _calculate_required_memory(self, num_tokens):
    #     required_kv_cache_memory = num_tokens * self.token_size_bytes
    #     required_memory = self.non_kv_cache_memory + required_kv_cache_memory
    #     return required_memory

    # TODO: rename jct to latency
    def _calculate_jct(self, num_request, num_tokens, num_computed_tokens, log: bool = False):
        num_uncomputed_tokens = num_tokens - num_computed_tokens

        # required_memory = self._calculate_required_memory(num_tokens)
        model_time = self.non_kv_cache_memory / self.token_size_bytes * self.model_factor
        batch_time = num_request * self.batch_factor
        attn_time = num_tokens
        decode_time = model_time + batch_time + attn_time
        prefill_time = num_uncomputed_tokens * self.prefill_decode_factor
        if log:
            logger.warning(f"model_time={model_time}, attn_time={attn_time}, batch_time={batch_time}, prefill_time={prefill_time}")
        jct = num_request * (decode_time + prefill_time) # avg_jvt transform: x**0.5: bad, x**0.1:bad, log(x):bad, 
        return jct

    # Runtime request-level load balancing: very bad
    # def _calculate_transfer_len_naive(self, request_load1, request_load2, has_reverse: bool, last_transfer_trigger_len) -> int:
    #     request_load = request_load1 + request_load2
    #     if len(request_load) < 2:
    #         return last_transfer_trigger_len
    #     else:
    #         request_load.sort(key=lambda x: x[0]) 
    #         selected_position = len(request_load) // 2 - 1
    #         return (request_load[selected_position][0] + request_load[selected_position+1][0]) // 2

    def _calculate_transfer_len_v2(self, request_load1, num_running1, request_load2, num_running2, has_reverse: bool, last_transfer_trigger_len) -> int:
        # In fact, this "if" and "else" branch has no difference on performance, will remove the "else" branch later
        if has_reverse:
            request_load = request_load1 + request_load2
            if len(request_load) < 2:
                logger.info(f"freeze transfer_trigger_len to {last_transfer_trigger_len}")
                return last_transfer_trigger_len
            request_load.sort(key=lambda x: x[0]) # sort by num_tokens
            cumsum_load = np.cumsum(request_load, axis=0)
            sum_load = cumsum_load[-1]
            num_request = len(request_load1) + len(request_load2)
        else:
            load1_max_len = max([request[0] for request in request_load1] + [0])
            load2_filtered = [request for request in request_load2 if request[0] >= load1_max_len]
            load2_remained = [request for request in request_load2 if request[0] < load1_max_len]
            request_load = request_load1 + load2_filtered
            if len(request_load) < 2:
                logger.info(f"freeze transfer_trigger_len to {last_transfer_trigger_len}")
                return last_transfer_trigger_len
            request_load.sort(key=lambda x: x[0])
            cumsum_load = np.cumsum(request_load, axis=0)
            sum_load = cumsum_load[-1]
            if len(load2_remained) > 0:
                sum_load = sum_load + np.sum(load2_remained, axis=0) # WARNING: do not use +=, which will modify cumsum_load!!!
            num_request = len(request_load1) + len(request_load2)
        # request_load = request_load1 + request_load2
        # if len(request_load) < 2:
        #     logger.info(f"freeze transfer_trigger_len to {last_transfer_trigger_len}")
        #     return last_transfer_trigger_len
        # request_load.sort(key=lambda x: x[0]) # sort by num_tokens
        # cumsum_load = np.cumsum(request_load, axis=0)
        # sum_load = cumsum_load[-1]
        # num_request = len(request_load1) + len(request_load2)

        if self.transfer_config.exp_split_mode is None:
            min_jct = None
            selected_position = None
            last_jct = self._calculate_jct(num_request, sum_load[0], sum_load[1]) # all requests in one engine
            for i in range(len(request_load)):
                local_num_request = i + 1
                remote_num_request = num_request - local_num_request
                local_load = cumsum_load[i]
                remote_load = sum_load - local_load
                local_jct = self._calculate_jct(local_num_request, local_load[0], local_load[1])
                remote_jct = self._calculate_jct(remote_num_request, remote_load[0], remote_load[1])
                total_jct = local_jct + remote_jct
                if request_load[i][0] <= last_transfer_trigger_len:
                    last_jct = total_jct
                if min_jct is None or total_jct < min_jct:
                    min_jct = total_jct
                    selected_position = i
            if min_jct > (1 - self.minimal_jct_change) * last_jct:
                logger.info(f"freeze transfer_trigger_len to {last_transfer_trigger_len}")
                return last_transfer_trigger_len
            # logger.info(f"{last_transfer_trigger_len} -> {transfer_trigger_len}: {min_jct/last_jct:.4f}")
        elif self.transfer_config.exp_split_mode == "num":
            selected_position = (len(request_load) - 1) // 2 # 2->0, 3->1, 4->1, ...
        elif self.transfer_config.exp_split_mode == "mem":
            total_tokens = sum_load[0]
            selected_position = 0
            for i in range(len(request_load)):
                local_load = cumsum_load[i]
                num_tokens = local_load[0]
                if num_tokens * 2 <= total_tokens:
                    selected_position = i # find the last that matches this
        else:
            raise NotImplementedError()

        if selected_position == len(request_load) - 1:
            # if has_reverse or normal_case:
            #     transfer_trigger_len = self.max_model_len
            # else:
            #     transfer_trigger_len = request_load[-1][0]
            transfer_trigger_len = self.max_model_len
        else:
            transfer_trigger_len = (request_load[selected_position][0] + request_load[selected_position+1][0]) // 2
        
        # for logging
        # local_num_request = selected_position + 1
        # remote_num_request = num_request - local_num_request
        # local_load = cumsum_load[selected_position]
        # remote_load = sum_load - local_load
        # local_jct = self._calculate_jct(local_num_request, local_load[0], local_load[1], log=True)
        # remote_jct = self._calculate_jct(remote_num_request, remote_load[0], remote_load[1], log=True)

#         transfer_trigger_len = self._calculate_transfer_len(local_num_request, local_load, remote_num_request, remote_load)
#         assert request_load[selected_position][0] <= transfer_trigger_len and transfer_trigger_len <= request_load[selected_position+1][0], \
#             f'''{transfer_trigger_len} not in [{request_load[selected_position][0]}, {request_load[selected_position+1][0]}]
# local_num_request={local_num_request}, local_load={local_load},
# remote_num_request={remote_num_request}, remote_load={remote_load},
# '''

        return transfer_trigger_len

    # def _calculate_transfer_len(self, num_request1, load1, num_request2, load2):
    #     jct1 = self._calculate_jct(load1)
    #     jct2 = self._calculate_jct(load2)

    #     # Throughput solution (greedy)
    #     # X = load2.num_request + 1
    #     # Y = load1.num_request - 1
    #     # Z = load2.num_request / time2 + load1.num_request / time1
    #     # a = Z
    #     # b = -X + Y + Z*(time2-time1)
    #     # c = X*time1 + Y*time2 - Z*time1*time2
    #     # xs = np.roots([a, b, c])
    #     # x1 = np.min(xs)
    #     # x2 = np.max(xs)
    #     # transfer_trigger_len = x2
    #     # if np.iscomplexobj(transfer_trigger_len):
    #     #     transfer_trigger_len = -b/(2*a)

    #     # JCT solution (not greedy)
    #     # (load1.num_request - 1) * (time1 - x) + (load2.num_request + 1) * (time2 + x) < load1.num_request * time1 + load2.num_request * time2
    #     # NOTE: if need prefill, change x into (1+K)*x
    #     # -> (2 + load2.num_request - load1.num_request) * x < time1 - time2
    #     # NOTE: if (2 + load2.num_request - load1.num_request) >= 0, we disable transfer
    #     # -> x > (time2 - time1) / (load1.num_request - load2.num_request - 2)
    #     # NOTE: if we enable reversed transfer, then 
    #     # -> x < (time1 - time2) / (load2.num_request - load1.num_request + 2)
        
    #     A = jct2 - jct1
    #     B = num_request1 - num_request2 - 2
    #     if B == 0:
    #         transfer_trigger_len = 0 if A < 0 else float("inf")
    #     else:
    #         transfer_trigger_len = A/B if B > 0 else float("inf")
        
    #     transfer_trigger_len = max(0, transfer_trigger_len)
    #     transfer_trigger_len = min(self.max_model_len, transfer_trigger_len)
    #     return transfer_trigger_len

    # def _calculate_transfer_len(self, engine):

    #     load1 = self.load
    #     load2 = engine.load
    #     reverse = engine.reverse

    #     time1 = load1.required_memory / self.token_size_bytes + self.prefill_decode_factor * load1.prefill_compute
    #     time2 = load2.required_memory / self.token_size_bytes + self.prefill_decode_factor * load2.prefill_compute

    #     # Throughput solution (greedy)
    #     # X = load2.num_request + 1
    #     # Y = load1.num_request - 1
    #     # Z = load2.num_request / time2 + load1.num_request / time1
    #     # a = Z
    #     # b = -X + Y + Z*(time2-time1)
    #     # c = X*time1 + Y*time2 - Z*time1*time2
    #     # xs = np.roots([a, b, c])
    #     # x1 = np.min(xs)
    #     # x2 = np.max(xs)
    #     # transfer_trigger_len = x2
    #     # if np.iscomplexobj(transfer_trigger_len):
    #     #     transfer_trigger_len = -b/(2*a)

    #     # JCT solution (not greedy)
    #     # (load1.num_request - 1) * (time1 - x) + (load2.num_request + 1) * (time2 + x) < load1.num_request * time1 + load2.num_request * time2
    #     # NOTE: if need prefill, change x into (1+K)*x
    #     # -> (2 + load2.num_request - load1.num_request) * x < time1 - time2
    #     # NOTE: if (2 + load2.num_request - load1.num_request) >= 0, we disable transfer
    #     # -> x > (time2 - time1) / (load1.num_request - load2.num_request - 2)
    #     # NOTE: if we enable reversed transfer, then 
    #     # -> x < (time1 - time2) / (load2.num_request - load1.num_request + 2)
        
    #     A = time2 - time1
    #     B = load1.num_request - load2.num_request - 2
    #     if B == 0:
    #         if reverse:
    #             transfer_trigger_len = float("inf") if A < 0 else 0
    #         else:
    #             transfer_trigger_len = 0 if A < 0 else float("inf")
    #     else:
    #         if reverse:
    #             transfer_trigger_len = A/B if B < 0 else 0
    #         else:
    #             transfer_trigger_len = A/B if B > 0 else float("inf")
        
        
    #     transfer_trigger_len = max(0, transfer_trigger_len)
    #     transfer_trigger_len = min(self.max_model_len*(1+self.prefill_decode_factor), transfer_trigger_len)
        
    #     # transfer_trigger_len = max(0, transfer_trigger_len)

    #     # # transfer_trigger_len /= self.token_size_bytes

    #     if self.transfer_config.ema_halflife == 0:
    #         engine.transfer_trigger_len = transfer_trigger_len
    #     else:
    #         cur_time = time.time()
    #         delta_t = cur_time - engine.last_calculate_time
    #         engine.last_calculate_time = cur_time

    #         alpha = 1 - np.exp(-np.log(2) / self.transfer_config.ema_halflife * delta_t)
    #         engine.transfer_trigger_len = alpha * transfer_trigger_len + (1 - alpha) * engine.transfer_trigger_len

    #     # max_transfer_trigger_len = max(engine.transfer_trigger_len * 2**min(10, delta_t/self.transfer_config.ema_halflife), 1000)
    #     # min_transfer_trigger_len = engine.transfer_trigger_len * 2**(-delta_t/self.transfer_config.ema_halflife)
    #     # engine.transfer_trigger_len = max(min(transfer_trigger_len, max_transfer_trigger_len), min_transfer_trigger_len)

    #     # engine.transfer_trigger_len = transfer_trigger_len

    #     # logger.warning(f"local: decode prompt tokens {load1.required_memory / self.token_size_bytes}, prefill output tokens {load1.prefill_compute}")
    #     # logger.warning(f"remote: decode prompt tokens {load2.required_memory / self.token_size_bytes}, prefill output tokens {load2.prefill_compute}")
    #     # logger.warning(f"local: num_request={load1.num_request}, required_memory={load1.required_memory/1024**3:.2f}, prefill_compute={load1.prefill_compute}")
    #     # logger.warning(f"remote: num_request={load2.num_request}, required_memory={load2.required_memory/1024**3:.2f}, prefill_compute={load2.prefill_compute}")
    #     # logger.warning(f"target_transfer_trigger_len={transfer_trigger_len}, using_transfer_trigger_len={engine.transfer_trigger_len}")

    #     # final_transfer_trigger_len = time_weighted_ema(engine.trigger_len_window, )

    #     # if x2 < load1.required_memory: # [0, load1.required_memory]
    #     #     logger.warning(f"[{max(0, x2)/self.token_size_bytes}, {load1.required_memory/self.token_size_bytes}]")
    #     # if x1 > 0: 
    #     #     logger.warning(f"[0, {min(x1/self.token_size_bytes, load1.required_memory/self.token_size_bytes)}]") 
    #     # engine.transfer_trigger_len = int(final_transfer_trigger_len / self.token_size_bytes)
        

    #     # logger.warning(f"expect transfer length = {/self.token_size_bytes)}")
    #     # (load2.num_request + 1) / (load2.required_memory + x) + (load1.num_request - 1) / (load1.required_memory - x) > \
    #     #     load2.num_request / load2.required_memory + load1.num_request / load1.required_memory

    #     # (load2.num_request + 1) * (load1.required_memory - x) + (load1.num_request - 1) * (load2.required_memory + x) > \
    #     #     (load2.num_request / load2.required_memory + load1.num_request / load1.required_memory) * (load1.required_memory - x) * (load2.required_memory + x)

    #     # X * (load1.required_memory - x) + Y * (load2.required_memory + x) - Z * (load1.required_memory - x) * (load2.required_memory + x) > 0

    #     # Z * x^2 + (-X+Y+Z*(-load1.required_memory+load2.required_memory)) * x + X*load1.required_memory+Y*load2.required_memory-Z*load1.required_memory*load2.required_memory > 0

    # async def _update_transfer_trigger_lens(self):
    #     for engine in self.next_engine:
    #         self._calculate_transfer_len(engine)
    #         logger.info(f"transfer_trigger_len[{engine.engine_id}]={engine.transfer_trigger_len}")
    #     self._reset_transfer_trigger_lens()

    # async def _update_load(self):
    #     # TODO: may be we don't need this lock
    #     async with self.schedule_lock:
    #         num_request = len(self.scheduler.running) + len(self.scheduler.waiting)
    #         num_running_required_tokens = sum(req.num_tokens for req in self.scheduler.running)
    #         num_waiting_required_tokens = sum(req.num_tokens for req in self.scheduler.waiting)
    #         num_required_tokens = num_running_required_tokens + num_waiting_required_tokens
    #         prefill_compute = sum(get_prefill_compute(self.non_kv_cache_memory//self.token_size_bytes, req.num_computed_tokens, req.num_tokens) for req in self.scheduler.waiting + deque(self.scheduler.running))
    #         # running_prefill_compute = sum(get_prefill_compute(self.non_kv_cache_memory//self.token_size_bytes, req.num_computed_tokens, req.num_tokens) for req in self.scheduler.running)
    #         expect_usage = num_running_required_tokens//self.block_size / self.kv_cache_manager.num_gpu_blocks
    #         if abs(expect_usage - self.kv_cache_manager.usage) > 0.05:
    #             logger.warning(f"There might be a memory leak during kv cache transfer, expect_usage={expect_usage:.2f}, real_usage={self.kv_cache_manager.usage:.2f}")
    #         self.load = self._create_load(num_request, prefill_compute, num_required_tokens)

    #     if self._load_changes(self.prev_load, self.load, self.load_change_factor):
    #         logger.info("notify load changes")

    #         await self._update_transfer_trigger_lens()

    #         self.prev_load = copy.copy(self.load)
    #         async with self.load_change_condition:
    #             self.load_change_condition.notify_all()

    # called by engine
    def update_load(self):
        future = asyncio.run_coroutine_threadsafe(log_wrapper(self._update_load)(), self.daemon_loop)
        self.tmp_futures.append(future)

    # @staticmethod
    # def _load_changes(old_load, new_load, load_change_factor):
    #     def value_changed(old, new, delta):
    #         return new!=0 if old==0 else abs((new-old)/old) > delta

    #     return value_changed(old_load.num_request, new_load.num_request, load_change_factor) or \
    #         value_changed(old_load.required_memory, new_load.required_memory, load_change_factor) or \
    #         value_changed(old_load.prefill_compute, new_load.prefill_compute, load_change_factor)

#     async def _load_notify_daemon(self):
#         logger.warning("_load_notify_daemon() is deprecated")
# #         while True:
# #             await self._update_load()
# #             await self._update_transfer_trigger_lens()
# #             logger.info(f"local load: num_requests={self.load.num_request}, \
# # required_memory={self.load.required_memory/1024**3:.2f}GiB, \
# # prefill_compute={self.load.prefill_compute}, \
# # JCT_factor={self.load.num_request*(self.load.required_memory + self.prefill_decode_factor*self.load.prefill_compute):.3g}")
# #             await asyncio.sleep(self.load_update_interval)
            

    # called by RPC
    async def add_next_engine(self, address, conn_type: ConnectionType):
        logger.info(f"Add next engine {address}")
        assert address not in [engine.address for engine in self.next_engine]
        reader, writer = await asyncio.open_connection(*address)
        # TODO: set the socket as a long connection
        await send_message(writer, BackendMethod.TRANSFER)

        await send_message(writer, (self.engine_id, os.uname().nodename))

        # uid, transmit_method, mem_handle, conn_handle = await recv_message(reader)
        engine_id, handle, transmit_method = await recv_message(reader)

        logger.info(f"Using {transmit_method.name} as transmission method to engine {engine_id}")

        lock = asyncio.Lock()

        transfer_trigger_len = self.transfer_config.init_transfer_trigger_len if self.transfer_config.init_transfer_trigger_len is not None else self.max_model_len

        engine_conn = EngineConnection(
            engine_id=engine_id,
            address=address,
            reader=reader,
            writer=writer,
            # uid=uid,
            lock=lock,
            load=None,
            load_detect_task=None,
            transferring=0,
            transmit_method=transmit_method,
            transfer_trigger_len=transfer_trigger_len, # used as initial value
            last_calculate_time=0.0,
            type=conn_type,
        )

        is_sender = True
        # _ = await self._worker_collective_rpc(RunnerMethod.ADD, (engine_id, is_sender, uid, transmit_method, mem_handle, conn_handle))
        _ = await self._worker_collective_rpc(RunnerMethod.ADD, (handle, engine_id, is_sender))
        

        self.next_engine.append(engine_conn)
        self.next_engine_dict[engine_id] = engine_conn
        # self._reset_transfer_trigger_lens()

        if conn_type != ConnectionType.BACKWARD:
            engine_conn.load_detect_task = asyncio.create_task(log_wrapper(self._detect_load)(address, engine_id))
        
        # do not close the connection
        # writer.close()
        # await writer.wait_closed()


    # called by RPC
    async def delete_next_engine(self, address):
        # TODO: notify self._serve_transfer_out() to stop
        pass

    async def _add_prev_engine(self, reader, writer):
        engine_id, nodename  = await recv_message(reader)
        if os.uname().nodename == nodename: # TODO: This is unreliable, switch to other methods
            transmit_method = TransmitMethod.P2P
        else:
            transmit_method = TransmitMethod.NCCL
            # transmit_method = TransmitMethod.GDR

        logger.info(f"Using {transmit_method.name} as transmission method to engine {engine_id}")

        # uid = [self.nccl.ncclGetUniqueId() for _ in range(len(self.transfer_config.worker_address))]
        handle = await self._worker_collective_rpc(RunnerMethod.GET_HANDLE, (transmit_method, ))
        # conn_handle = await self._worker_collective_rpc(RunnerMethod.GET_CONN_HANDLE, ())
        
        engine_conn = EngineConnection(
            engine_id=engine_id,
            address=None,
            reader=reader,
            writer=writer,
            # uid=uid,
            lock=None,
            load=None,
            load_detect_task=None,
            transferring=None,
            transmit_method=transmit_method,
            transfer_trigger_len=None,
            last_calculate_time=0.0,
            type=None,
        )

        self.prev_engine.append(engine_conn)
        self.prev_engine_dict[engine_id] = engine_conn

        await send_message(writer, (self.engine_id, handle, transmit_method))

        is_sender = False
        # _ = await self._worker_collective_rpc(RunnerMethod.ADD, (engine_id, is_sender, uid, transmit_method, None, None))
        _ = await self._worker_collective_rpc(RunnerMethod.ADD, (handle, engine_id, is_sender))

        await self._serve_transfer_in(engine_conn)

    # def _throughput_gain_from_transfer(self, num_tokens, engine_index):
    #     local_load = self.load
    #     remote_load = self.next_engine[engine_index].load
    #     current_throughput = local_load.throughput + remote_load.throughput

    #     request_size_bytes = num_tokens * self.token_size_bytes
    #     future_local_load = EngineLoad(num_request=local_load.num_request-1, 
    #         required_memory=local_load.required_memory-request_size_bytes, total_memory=0)
    #     future_remote_load = EngineLoad(num_request=remote_load.num_request+1, 
    #         required_memory=remote_load.required_memory+request_size_bytes, total_memory=0)
    #     future_throughput = future_local_load.throughput + future_remote_load.throughput

    #     return future_throughput - current_throughput

    # def _get_transfer_trigger_lens(self):
    #     if self.transfer_trigger_lens is None:
    #         self.transfer_trigger_lens = list((engine.transfer_trigger_len, i) for i, engine in enumerate(self.next_engine) if not engine.reverse)
    #         self.transfer_trigger_lens.sort(key=lambda x: x[0]) # TODO: maybe optimize this into a balanced tree?
    #     return self.transfer_trigger_lens

    # def _get_reverse_transfer_trigger_lens(self):
    #     if self.reverse_transfer_trigger_lens is None:
    #         self.reverse_transfer_trigger_lens = list((engine.transfer_trigger_len, i) for i, engine in enumerate(self.next_engine) if engine.reverse)
    #         self.reverse_transfer_trigger_lens.sort(key=lambda x: x[0], reverse=True) # TODO: maybe optimize this into a balanced tree?
    #     return self.reverse_transfer_trigger_lens

    # def _reset_transfer_trigger_lens(self):
    #     logger.warning("_reset_transfer_trigger_lens() is deprecated")
    #     self.transfer_trigger_lens = None
    #     self.reverse_transfer_trigger_lens = None

    def get_transfer_trigger_len_limit(self):
        if self.transfer_config.static_split:
            return (self.transfer_config.static_split, 0)

        transfer_trigger_len_limit = min(list(engine.transfer_trigger_len for engine in self.next_engine if engine.type == ConnectionType.FORWARD) + [self.max_model_len])
        reverse_transfer_trigger_len_limit = max(list(engine.transfer_trigger_len for engine in self.next_engine if engine.type == ConnectionType.BACKWARD) + [0])
        return (transfer_trigger_len_limit, reverse_transfer_trigger_len_limit)

    def select_load_balance_engine(self) -> Tuple[int, int, int]: # engine_id, expected_req_len, allow_transfer # TODO: limit max_transfers (in scheduler)
        direction_filtered_idx = [idx for idx in range(len(self.next_engine)) if self.next_engine[idx].type == ConnectionType.INTERNAL]
        num_transfer = sum([self.next_engine[idx].transferring for idx in direction_filtered_idx])
        min_allocated_memory, min_engine_idx = min(((self.next_engine[idx].load.allocated_memory, idx) for idx in direction_filtered_idx if self.next_engine[idx].load is not None), default=(None, None))
        if min_engine_idx is None:
            self.imbalance_start_time = None
            return None, None, None
        assert self.load is not None
        # allocated_memory = required_memory + transferring_memory
        if min_allocated_memory / self.load.required_memory > self.load_balance_threshold: 
            self.imbalance_start_time = None
            return None, None, None
        if self.imbalance_start_time is None:
            self.imbalance_start_time = time.time() # log when the load start to be imbalance
        if time.time() - self.imbalance_start_time < self.imbalance_duration:
            return None, None, None
        self.imbalance_start_time = time.time()
        allow_transfer = not self.next_engine[min_engine_idx].transferring and num_transfer < self.transfer_config.max_transfers
        return self.next_engine[min_engine_idx].engine_id, int((self.load.required_memory - min_allocated_memory) / 2 / self.token_size_bytes), allow_transfer

    # called by engine
    def select_engine(self, request: Request, is_forward: bool, reverse: bool) -> Optional[int]:
        # let the next stage engines push their load to me (e.g., when load changes > 10%), however the connection is initiated by current engine
        if len(self.next_engine) == 0:
            return None

        if self.transfer_config.static_split:
            if reverse:
                return None
            if request.num_tokens > self.transfer_config.static_split or self.transfer_config.prefill_only:
                engine = self.next_engine.popleft()
                self.next_engine.append(engine)
                return engine.engine_id
            else:
                return None
        
        # Typically, reverse transfer is disabled in our test
        if reverse:
            direction_filtered_idx = [idx for idx in range(len(self.next_engine)) if self.next_engine[idx].type == ConnectionType.BACKWARD]
        else:
            direction_filtered_idx = [idx for idx in range(len(self.next_engine)) if self.next_engine[idx].type == ConnectionType.FORWARD]
        if len(direction_filtered_idx) == 0:
            return None

        # selected_index = None
        transferring = 0
        length_filtered_idx = []
        if is_forward:
            if reverse:
                length_filtered_idx = [idx for idx in direction_filtered_idx if request.num_tokens < self.next_engine[idx].transfer_trigger_len and self.next_engine[idx].load is not None]
            else:
                length_filtered_idx = [idx for idx in direction_filtered_idx if request.num_tokens > self.next_engine[idx].transfer_trigger_len and self.next_engine[idx].load is not None]
        else:
            for idx in direction_filtered_idx:
                engine = self.next_engine[idx]
                if engine.transferring != 0:
                    transferring += engine.transferring
                    continue
                if engine.load is None or engine.load.total_memory - engine.load.required_memory < request.num_tokens * self.token_size_bytes:
                    continue
                if self.transfer_config.prefill_only:
                    length_filtered_idx.append(idx)
                elif (reverse and request.num_tokens < engine.transfer_trigger_len) or (not reverse and request.num_tokens > engine.transfer_trigger_len):
                    length_filtered_idx.append(idx)

                # if self.transfer_config.prefill_only:
                #     selected_index = index
                # else:
                #     if reverse:
                #         selected_index = index if request.num_tokens < trigger_len else None
                #     else:
                #         selected_index = index if request.num_tokens > trigger_len else None
                # break
        
        # selected_index = None if len(selected_engine_index)==0 else selected_engine_index[0]
        # selected_index = None if len(selected_engine_index)==0 else selected_engine_index[random.randint(0, len(selected_engine_index)-1)]

        if not is_forward and transferring >= self.transfer_config.max_transfers:
            return None

        if len(length_filtered_idx) == 0: 
            return None

        # if len(selected_engine_index) != len(transfer_trigger_lens): 
        #     return None
        if len(length_filtered_idx) < len(direction_filtered_idx) // 2: # Whether half engines vote to transfer. Is this better???
            return None

        # Compared with selecting engines in length_filtered_idx, selecting engines by load can reduce tail latency by 50%+, while slightly increase average latency by ~5%

        # engine = self.next_engine[length_filtered_idx[0]]
        # self.next_engine.remove(engine)
        # self.next_engine.append(engine)
        # return engine.engine_id
        if self.transfer_config.exp_rr_load_balancing:
            selected_idx = direction_filtered_idx[0]
            engine = self.next_engine[selected_idx]
            prev_idx = selected_idx
            for idx in direction_filtered_idx[1:]:
                self.next_engine[prev_idx] = self.next_engine[idx]
                prev_idx = idx
            self.next_engine[prev_idx] = engine
            return engine.engine_id

        del length_filtered_idx

        # 1000 is used to ignore very small prefill_compute
        max_prefill_compute = 1 + 1000*self.prefill_decode_factor + max(self.next_engine[idx].load.prefill_compute for idx in direction_filtered_idx) # Note here we use direction_filtered_engine
        max_required_memory = max(self.next_engine[idx].load.required_memory for idx in direction_filtered_idx)
        load_score = [(self.next_engine[idx].load.prefill_compute/max_prefill_compute + self.next_engine[idx].load.required_memory/max_required_memory, idx) for idx in direction_filtered_idx]
        load_score.sort(key=lambda x: x[0])

        num_selected_engines = max(1, len(direction_filtered_idx)//2)
        selected_idx_list = [idx for ls, idx in load_score[:num_selected_engines]]
        selected_idx_list.sort()
        selected_idx = selected_idx_list[0]

        engine = self.next_engine[selected_idx]

        prev_idx = selected_idx
        for idx in selected_idx_list[1:]:
            self.next_engine[prev_idx] = self.next_engine[idx]
            prev_idx = idx
        self.next_engine[prev_idx] = engine

        # Original Load Balancing
        # self.next_engine.remove(engine)
        # self.next_engine.append(engine)

        return engine.engine_id

    async def _reject(self, request):
        async with self.schedule_lock:
            if request.transfer_status == TransferStatus.CANCELING:
                request.transfer_status = TransferStatus.CANCELED
            else:
                # request.transfer_status = TransferStatus.TRANSFER_LATER
                request.transfer_status = TransferStatus.NOT_TRANSFERRED

    async def _transfer_out_async(self, request, engine_id):
        logger.info(f"daemon start transfer out request {request.request_id}")
        if engine_id not in self.next_engine_dict:
            logger.warning(f"transfer out: engine_id {engine_id} not in next_engine_dict, rejected")
            await self._reject(request)
            return
        try:
            # only one coroutine can access a connection at a time, yet there can be multiple concurrent connections 
            selected_engine = self.next_engine_dict[engine_id]
            async with selected_engine.lock: 
                # engine_id = selected_engine.engine_id
                reader = selected_engine.reader
                writer = selected_engine.writer
                num_transferred_tokens = 0
                transmit_kv_cache = self.transfer_config.transfer_method == "transmit"
                request_id = None
                num_reserved_tokens = int((request.num_tokens+1)*1.1)
                full_remote_block_ids = None
                msn = 0 # message sequence number, for debug
                while True:
                    local_block_ids = None
                    remote_block_ids = None
                    is_last_iter = False
                    message = None
                    tokens_allocated = None
                    async with self.schedule_lock: # lock when accessing requests # ######################################### relock
                        request_id = request.request_id
                        # NOTE: num_computed_tokens is the number of tokens that HAS KV CACHE, this does not include newly generated ones.
                        if request.transfer_status == TransferStatus.CANCELING:
                            request.transfer_status = TransferStatus.CANCELED
                            if msn == 0: # The transfer has not been started
                                logger.info(f"transfer out: cancel request {request_id} before transfer")
                                break
                            message = (request_id, msn, TransferPart.CANCEL, ())
                            is_last_iter = True
                        elif msn == 0:
                            max_length = request.num_prompt_tokens + request.max_tokens
                            message = (request_id, msn, TransferPart.FIRST, \
                                (request.sampling_params, max_length, num_reserved_tokens, transmit_kv_cache))
                        elif request.num_computed_tokens - num_transferred_tokens > self.transfer_config.max_tokens_to_stop_transfer:
                            # only reserved tokens can be directly transferred
                            if transmit_kv_cache and request.num_computed_tokens <= num_reserved_tokens:
                                block_start_idx = num_transferred_tokens // self.block_size
                                local_block_ids = self.kv_cache_manager._get_new_full_kv_block_ids(request, num_transferred_tokens)
                                remote_block_ids = full_remote_block_ids[block_start_idx:block_start_idx+len(local_block_ids)]
                                new_num_transferred_tokens = num_transferred_tokens + len(local_block_ids) * self.block_size
                                assert new_num_transferred_tokens <= request.num_computed_tokens
                                tokens_allocated = True
                            else:
                                new_num_transferred_tokens = request.num_computed_tokens + 1
                                tokens_allocated = False
                            message = (request_id, msn, TransferPart.MIDDLE, (request._all_token_ids[num_transferred_tokens:new_num_transferred_tokens], tokens_allocated))
                            num_transferred_tokens = new_num_transferred_tokens # update after get_new_kv_block_ids()
                        else:
                            # maybe this should be a warning, not an assertion
                            assert request.num_tokens - request.num_computed_tokens <= self.transfer_config.max_tokens_to_stop_transfer, "Remain too many uncomputed tokens"
                            message = (request_id, msn, TransferPart.LAST, (request._all_token_ids[num_transferred_tokens:], )) # include the newly generated one
                            # since we set status to FINISHED, we cannot directly transfer kv cache for this request
                            request.transfer_status = TransferStatus.FINISHED 
                            is_last_iter = True

                    # t1 = time.time()
                    await send_message(writer, message)
                    # logger.info(f"time on send {time.time() - t1:.6f}")
                    _, _, part_type, data = message

                    if part_type in [TransferPart.CANCEL, TransferPart.FIRST]: 
                        logger.info(f"transfer out: engine_id={engine_id}, request={request_id}, progress={part_type}")
                    else:
                        log_num_tokens = len(data[0]) 
                        transfer_method = "transmit" if part_type == TransferPart.MIDDLE and tokens_allocated else "recompute"
                        logger.info(f"transfer out: engine_id={engine_id}, request={request_id}, progress={part_type}, num_tokens={log_num_tokens}, method={transfer_method}")

                    # t1 = time.time()
                    if part_type == TransferPart.FIRST: 
                        remote_allow_transfer, full_remote_block_ids = await recv_message(reader)
                        if not remote_allow_transfer:
                            await self._reject(request)
                            logger.info(f"transfer out: remote {engine_id} reject request {request_id} due to memory shortage")
                            is_last_iter = True
                    elif part_type == TransferPart.MIDDLE: 
                        if tokens_allocated:
                            if self.transfer_config.exp_log_transfer:
                                logger.info(f"TRANSFER {time.time():.6f} TRANS {engine_id} {request_id} {len(local_block_ids)}")
                            await self._worker_collective_rpc(RunnerMethod.TRANSFER, (engine_id, True, local_block_ids, remote_block_ids))
                            if self.transfer_config.exp_log_transfer:
                                logger.info(f"TRANSFER {time.time():.6f} TRANS_END")
                        else:
                            _ = await recv_message(reader) 
                    # logger.info(f"time on recv/transmit {time.time() - t1:.6f}")

                    msn += 1

                    if is_last_iter: # break on status [FINISHED, CANCELED, TRANSFER_LATER]
                        break

        except BaseException as e:
            logger.error(f"Captured {type(e)}: {e}")
            raise

    async def _forward_async(self, request, engine_id):
        try:
            logger.info(f"daemon start forward request {request.request_id}")
            if engine_id not in self.next_engine_dict:
                logger.warning(f"forward: engine_id {engine_id} not in next_engine_dict, rejected")
                await self._reject(request)
                return
            logger.info(f"forward: engine_id={engine_id}, request={request.request_id}, num_tokens={request.num_tokens}")
            selected_engine = self.next_engine_dict[engine_id]
            async with selected_engine.lock: 
                writer = selected_engine.writer
                async with self.schedule_lock: # lock when accessing requests
                    message = (request.request_id, 0, TransferPart.FORWARD, (request._all_token_ids, request.sampling_params))
                    request.transfer_status = TransferStatus.FINISHED 
                await send_message(writer, message)

        except BaseException as e:
            logger.error(f"Captured {type(e)}: {e}")
            raise

    async def _proxy_generate(self, prompt, sampling_params, request_id, log, log_arrival, blocking, has_transferred_kv_cache):
        # Do init only once
        if self.frontend_address is None: 
            async with self.frontend_socket_lock:
                if self.frontend_address is None: 
                    self.frontend_address = ipc_dict_get(self.transfer_config.ipc_address_dict, 0)
                    self.frontend_socket = await asyncio.open_connection(*self.frontend_address)
        
        if blocking == True: 
            # Use dynamic connection since this returns slow, and multiple coroutine may call receive concurrently
            await proxy_generate(self.frontend_address, None, prompt, sampling_params, request_id, log, log_arrival, blocking, has_transferred_kv_cache)
        else: 
            # Use static connection since this does not need receiving
            async with self.frontend_socket_lock:
                await proxy_generate(None, self.frontend_socket, prompt, sampling_params, request_id, log, log_arrival, blocking, has_transferred_kv_cache)

    async def _serve_transfer_in(self, engine_conn):
        # TODO: may be let token-based transfer bypass this function
        try:
            engine_id = engine_conn.engine_id
            reader = engine_conn.reader
            writer = engine_conn.writer
            addr = writer.get_extra_info('peername')
            logger.info(f"Remote {addr} called transfer in")
            # assert only one request can be transferred on a connection at a time
            prev_request_id = None
            prev_msn = 0
            prev_transfer_finished = True
            prev_transfer_rejected = False
            request_id = None
            sampling_params = None
            max_len = None
            kv_blocks = None
            transmit_kv_cache = None
            block_start_idx = None
            block_stop_idx = None
            transferring_memory = 0
            while True:
                try:
                    request_id, msn, part_type, data = await recv_message(reader)
                    
                    # unpack
                    if part_type == TransferPart.FIRST:
                        (sampling_params, max_len, num_reserved_tokens, transmit_kv_cache) = data
                    elif part_type == TransferPart.MIDDLE:
                        (token_ids, tokens_allocated) = data
                    elif part_type == TransferPart.LAST:
                        (token_ids, ) = data
                    elif part_type == TransferPart.FORWARD:
                        (token_ids, sampling_params) = data

                    # log
                    if part_type in [TransferPart.CANCEL, TransferPart.FIRST]: 
                        logger.info(f"transfer in: engine_id={engine_id}, request={request_id}, progress={part_type}")
                    else:
                        transfer_method = "transmit" if part_type == TransferPart.MIDDLE and tokens_allocated else "recompute"
                        logger.info(f"transfer in: engine_id={engine_id}, request={request_id}, progress={part_type}, num_tokens={len(token_ids)}, method={transfer_method}")

                    # check
                    if prev_transfer_finished:
                        # if not prev_transfer_rejected:
                        #     assert request_id != prev_request_id # if rejected, current request_id may be equal to prev_request_id
                        assert msn == 0
                        assert part_type in [TransferPart.FIRST, TransferPart.FORWARD]
                    else:
                        assert request_id == prev_request_id
                        assert msn == prev_msn + 1
                        assert part_type in [TransferPart.MIDDLE, TransferPart.LAST, TransferPart.CANCEL]
                    
                    prev_request_id = request_id
                    prev_msn = msn
                    prev_transfer_finished = part_type in [TransferPart.FORWARD, TransferPart.LAST, TransferPart.CANCEL]
                    prev_transfer_rejected = False

                    if part_type == TransferPart.FIRST:
                        required_blocks = num_reserved_tokens//self.block_size + 1
                        kv_blocks = None
                        accept = True
                        block_start_idx = 0
                        block_stop_idx = 0
                        async with self.schedule_lock:
                            num_free_blocks = self.kv_cache_manager.free_block_queue.num_free_blocks
                            num_blocks_for_waiting = sum(request.num_tokens for request in self.scheduler.waiting) // self.block_size # important when requests arrive fast
                            if required_blocks + num_blocks_for_waiting > num_free_blocks:
                                accept = False
                                logger.info(f"transfer in: reject request {request_id} due to memory shortage")
                            else:
                                if transmit_kv_cache:
                                    transferring_memory = required_blocks * self.block_size * self.token_size_bytes
                                    self.transferring_memory += transferring_memory
                                    kv_blocks = self.kv_cache_manager._get_new_blocks(required_blocks)
                                    # logger.warning(f"alloc {len(kv_blocks)} blocks")

                        kv_block_ids = None if kv_blocks is None else [block.block_id for block in kv_blocks]
                        await send_message(writer, (accept, kv_block_ids))

                        if not accept:
                            prev_transfer_finished = True
                            prev_transfer_rejected = True
                            continue

                        # transfer_cnt = 0

                        virtual_request = Request.make_empty()
                        virtual_request.request_id = request_id
                            
                    elif part_type == TransferPart.MIDDLE:
                        virtual_request._all_token_ids.extend(token_ids)

                        if tokens_allocated:
                            assert transmit_kv_cache
                            assert num_reserved_tokens >= len(virtual_request._all_token_ids)
                            assert len(virtual_request._all_token_ids) % self.block_size == 0
                            assert len(token_ids) % self.block_size == 0

                            block_start_idx = (len(virtual_request._all_token_ids)-len(token_ids)) // self.block_size
                            block_stop_idx = len(virtual_request._all_token_ids) // self.block_size

                            current_kv_blocks = kv_blocks[block_start_idx:block_stop_idx]
                            current_kv_block_ids = [block.block_id for block in current_kv_blocks]
                            prev_block = None if block_start_idx==0 else kv_blocks[block_start_idx-1]

                            await self._worker_collective_rpc(RunnerMethod.TRANSFER, (engine_id, False, current_kv_block_ids, None))

                            async with self.schedule_lock:
                                # don't use this, this increases ref_cnt, use _cache_full_blocks instead
                                # self.kv_cache_manager.allocate_slots(virtual_request, 0, current_kv_blocks, no_new_tokens=True) 
                                self.kv_cache_manager._cache_full_blocks(virtual_request, block_start_idx, current_kv_blocks, prev_block)
                            virtual_request.num_computed_tokens += len(token_ids)
                        else:
                            sampling_params.max_tokens = 1
                            await self._proxy_generate(virtual_request._all_token_ids, sampling_params, request_id, log=False, log_arrival=False, blocking=True, has_transferred_kv_cache=True)
                            await send_message(writer, None) # completion signal
                            # transfer_cnt += 1

                    elif part_type == TransferPart.LAST:
                        virtual_request._all_token_ids.extend(token_ids)
                        if transmit_kv_cache:
                            async with self.schedule_lock:
                                self.kv_cache_manager.req_to_blocks[request_id] = kv_blocks # for free() 
                                # logger.warning(f"free {len(self.kv_cache_manager.req_to_blocks[request_id])} blocks")
                                # for blk in self.kv_cache_manager.req_to_blocks[request_id]:
                                #     if blk.ref_cnt != 1:
                                #         logger.error(f"ref_cnt of request {request_id} is not 1 but {blk.ref_cnt}")
                                self.kv_cache_manager.free(virtual_request)
                                self.kv_cache_manager.free_block_hashes(virtual_request) 

                        sampling_params.max_tokens = max_len - len(virtual_request._all_token_ids)
                        assert sampling_params.max_tokens > 0
                        await self._proxy_generate(virtual_request._all_token_ids, sampling_params, request_id, log=True, log_arrival=False, blocking=False, has_transferred_kv_cache=True)

                        self.transferring_memory -= transferring_memory
                        transferring_memory = 0
                        # break

                    elif part_type == TransferPart.FORWARD:
                        # no reject
                        await self._proxy_generate(token_ids, sampling_params, request_id, log=True, log_arrival=False, blocking=False, has_transferred_kv_cache=False)

                    elif part_type == TransferPart.CANCEL:
                        if transmit_kv_cache:
                            async with self.schedule_lock:
                                self.kv_cache_manager.req_to_blocks[request_id] = kv_blocks # for free() 
                                self.kv_cache_manager.free(virtual_request)
                                self.kv_cache_manager.free_block_hashes(virtual_request) 
                                
                        # break

                    else:
                        raise Exception("Invalid part_type")
                        
                except EOFError:
                    logger.warning(f"Connection closed by {addr}")
                    break
            writer.close()
            await writer.wait_closed()
        except asyncio.CancelledError:
            logger.warning("Connection terminated (task was cancelled)")
        except BaseException as e:
            logger.error(e)
            raise
        finally:
            writer.close()
            await writer.wait_closed()
    
    async def _handle_transfer_in(self, reader, writer):
        # TODO: set the socket as a long connection
        await self._add_prev_engine(reader, writer)

    async def ping(self):
        return None

    async def _handle_control(self, reader, writer):
        addr = writer.get_extra_info('peername')
        method, args = await recv_message(reader)
        logger.info(f"Remote {addr} called {method}")
        method_exec = getattr(self, method)
        ret = await method_exec(*args)
        await send_message(writer, ret)

        writer.close()
        await writer.wait_closed()

    async def _backend_handle(self, reader, writer):
        conn_type = await recv_message(reader)
        if conn_type == BackendMethod.CONTROL:
            await self._handle_control(reader, writer) # request-response style
        elif conn_type == BackendMethod.TRANSFER:
            await self._handle_transfer_in(reader, writer) # stream style
        elif conn_type == BackendMethod.DETECT:
            await self._handle_detect(reader, writer) # stream style
        else:
            raise Exception("Invalid BackendMethod")
        if not writer.is_closing():
            writer.close()
            await writer.wait_closed()

    async def _start_backend_daemon(self):
        async def report_address(addr):
            self.transfer_config.ipc_address_dict[1] = addr
            reader, writer = await asyncio.open_connection(*self.transfer_config.controller_address)
            await send_message(writer, (self.transfer_config.engine_id, addr))
            writer.close()
            await writer.wait_closed()

        await start_service(log_wrapper(self._backend_handle), (self.transfer_config.control_ip, 0), name="Backend daemon", addr_callback=report_address)

