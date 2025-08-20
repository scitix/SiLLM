import os
import time
import copy
import torch
import queue
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, cast
import numpy as np
from multiprocessing import shared_memory
import vllm.sipipe_config as sipipe
from vllm.v1.sample.metadata import SamplingMetadata

from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.lora.request import LoRARequest
from vllm.multimodal import MultiModalKwargs
from vllm.sampling_params import SamplingParams, SamplingType
from vllm.utils import swap_dict_values
from vllm.v1.utils import copy_slice
from vllm.v1.worker.block_table import BlockTable


def convert_to_shm(in_tensor: torch.Tensor, shm: shared_memory.SharedMemory, offset: int):
    """
    Copies a CPU tensor into shared memory at the given offset.
    
    Args:
        in_tensor (np.ndarray): Input tensor to copy (must be on CPU).
        shm (shared_memory.SharedMemory): Shared memory object.
        offset (int): Byte offset in shared memory to place the tensor.
    
    Returns:
        out_tensor (np.ndarray): A NumPy array backed by shared memory.
        size_in_bytes (int): Number of bytes used by the tensor.
    """
    # Compute the number of bytes required for the tensor
    size_in_bytes = in_tensor.nbytes
    # Ensure input is on CPU and convert to numpy dtype
    np_dtype = np.dtype(torch._utils._type_to_dtype[in_tensor.dtype])
    # Create a memoryview into the shared memory at the specified offset
    shm_buf = shm.buf[offset : offset + size_in_bytes]

    # Compute expected size in bytes
    numel = in_tensor.numel()
    expected_nbytes = numel * np_dtype.itemsize
    assert size_in_bytes == expected_nbytes, "Tensor size does not match expected size"
    assert shm.size >= expected_nbytes, "Shared memory size is smaller than tensor size"

    # Wrap the shared memory with a NumPy array
    np_array = np.ndarray(
        shape=tuple(in_tensor.shape),
        dtype=np_dtype,
        buffer=shm_buf
    )

    # Convert NumPy array to PyTorch tensor using from_numpy (shares memory)
    shm_tensor = torch.from_numpy(np_array)

    return shm_tensor, size_in_bytes

def create_shm(name: str, size: int, prod: bool):
    shm_path = f"/dev/shm/{name}"

    if prod:
        # Producer process: Try to attach to an existing shared memory
        try:
            shm = shared_memory.SharedMemory(name=name)
            if shm.size == size:
                return shm
            else:
                shm.close()
                shm.unlink()
                shm = shared_memory.SharedMemory(name=name, create=True, size=size)
        except FileNotFoundError:
            shm = shared_memory.SharedMemory(name=name, create=True, size=size)
        except Exception as e:
            raise f"[Producer] Error checking existing shm: {e}"
        return shm
    else:
        # Consumer process: Wait until the shared memory is created by producer
        while True:
            if os.path.exists(shm_path):
                try:
                    shm = shared_memory.SharedMemory(name=name)
                    if shm.size == size:
                        return shm
                    else:
                        shm.close()
                except Exception as e:
                    time.sleep(0.1)
            time.sleep(0.5)
            
class ShmStatesPool:
    def __init__(self, name, prod, ring_size, slot_size):
        self.ring_size = ring_size
        self.slot_size = slot_size
        self.size = ring_size * slot_size * 4
        self.shm = create_shm(name, self.size, prod)
        self.pool = np.ndarray((ring_size, slot_size), dtype=np.int32, buffer=self.shm.buf)
        self.free_idx = queue.Queue()
        for i in range(ring_size):
            self.free_idx.put(i)
        
    def get(self):
        idx = self.free_idx.get()
        return idx, self.pool[idx]
    
    def put(self, idx):
        self.free_idx.put(idx)
    

class ScaledTensor:
    def __init__(self, ten: torch.Tensor, scale: int):
        # Ensure the input tensor is 1D
        if ten.dim() != 1:
            raise ValueError("Input tensor 'ten' must be 1D.")
        # Ensure scale is a positive integer
        if not isinstance(scale, int) or scale <= 0:
            raise ValueError("Scale must be a positive integer.")

        self.scale = scale
        self.original_len = ten.size(0)
        self.total_len = self.original_len * scale

        # Repeat the tensor 'scale' times to expand it
        self.expanded = ten.repeat(scale)

        # Split the expanded tensor into 'scale' equal views
        self.views = self.expanded.view(scale, self.original_len)
        if ten.device.type == "cpu":
            self.views_np = [v.numpy() for v in self.views]
        else:
            self.views_np = [None for v in self.views]

    def get_tensor(self, i: int):
        # Return the (i % scale)-th view
        return self.views[i % self.scale]
    
    def get_numpy(self, i: int):
        return self.views_np[i % self.scale]

    def get_scale(self):
        return self.scale

    def get(self):
        return self.expanded

class SiPipeInputBatch(InputBatch):
    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_num_batched_tokens: int,
        device: torch.device,
        pin_memory: bool,
        vocab_size: int,
        block_sizes
    ):
        super().__init__(
            max_num_reqs, 
            max_model_len, 
            max_num_batched_tokens, 
            device, 
            pin_memory, 
            vocab_size, 
            block_sizes
        )
        
        self.sampling_metadata_indicator = 0
        self.sampling_metadata_copies = []
        self.num_microbatch: int = 0
        self._req_ids_ring: list[list[Optional[str]]] = []
        self.req_id_to_index_ring: list[dict[str, int]] = []
        self.req_output_token_ids_ring = []
        self.sampling_metadata_ring = []
        self.bad_words_token_ids_ring = []
    
    # def init_ring(self, num_microbatch):
    #     self.num_microbatch = num_microbatch
    #     self.iter = -1
    #     self._req_ids_ring = [[] for _ in range(num_microbatch)]
    #     self.req_id_to_index_ring = [{} for _ in range(num_microbatch)]
    #     self.sampling_metadata_ring = [self.sampling_metadata for _ in range(num_microbatch)]
    #     self.bad_words_token_ids_ring = [{} for _ in range(num_microbatch)]
    #     self.req_output_token_ids_ring = [[] for _ in range(num_microbatch)]
        
    #     self.duplicate_sampling_tensors()
        
    # def duplicate_sampling_tensors(self):
    #     self.sampling_metadata_copies.append(
    #         (
    #             self.temperature,
    #             self.top_p, self.top_k, self.min_p,
    #             self.frequency_penalties,
    #             self.presence_penalties,
    #             self.repetition_penalties,
    #             self.allowed_token_ids_mask
    #         )
    #     )
    #     for i in range(1, self.num_microbatch):
    #         self.sampling_metadata_copies.append(copy.deepcopy(self.sampling_metadata_copies[0]))
        
    # def switch_sampling_metadata(self):
    #     # self.sampling_metadata_indicator = 1 ^ self.sampling_metadata_indicator
    #     self.sampling_metadata_indicator = (1 + self.sampling_metadata_indicator) % self.num_microbatch
        
    #     sampling_metadata = self.sampling_metadata_copies[self.sampling_metadata_indicator]
    #     self.temperature  = sampling_metadata[0]
    #     self.top_p        = sampling_metadata[1]
    #     self.top_k        = sampling_metadata[2]
    #     self.min_p        = sampling_metadata[3]
    #     # self.generators   = sampling_metadata.generators
    #     self.frequency_penalties    = sampling_metadata[4]
    #     self.presence_penalties     = sampling_metadata[5]
    #     self.repetition_penalties   = sampling_metadata[6]
    #     self.allowed_token_ids_mask = sampling_metadata[7]

    # def advance(self, iter_scheduler):
    #     prev = (iter_scheduler+self.num_microbatch-1) % self.num_microbatch
    #     curr = iter_scheduler % self.num_microbatch
        
    #     self._req_ids_ring[curr] = copy.deepcopy(self._req_ids_ring[prev])
    #     self.req_id_to_index_ring[curr] = copy.deepcopy(self.req_id_to_index_ring[prev])
    #     self.bad_words_token_ids_ring[curr] = copy.deepcopy(self.bad_words_token_ids_ring[prev])
    #     self.req_output_token_ids_ring[curr] = copy.deepcopy(self.req_output_token_ids_ring[prev])
    #     self._req_ids = self._req_ids_ring[curr]
    #     self.req_id_to_index = self.req_id_to_index_ring[curr]
    #     self.bad_words_token_ids = self.bad_words_token_ids_ring[curr]
    #     self.req_output_token_ids = self.req_output_token_ids_ring[curr]

    # def update_iter(self, req_id: str):
    #     curr = self.iter % self.num_microbatch
        
    #     # for idx in range(self.num_microbatch):
    #     #     if idx == curr:
    #     #         continue
    #     #     req_index = self.req_id_to_index_ring[curr].pop(req_id, None)
    #     #     if req_index is not None:
    #     #         self._req_ids_ring[curr][req_index] = None
    
    # def get_req_id_to_index(self, iter_executor):
    #     curr = iter_executor % self.num_microbatch
    #     return self.req_id_to_index_ring[curr]
                
    # def get_req_ids(self, iter_executor) -> list[str]:
    #     curr = iter_executor % self.num_microbatch
    #     # None elements should only be present transiently
    #     # while performing state updates to the batch.
    #     return cast(list[str], self._req_ids_ring[curr])
    
    # def set_sampling_metadata(self, iter_scheduler):
    #     curr = iter_scheduler % self.num_microbatch
    #     self.sampling_metadata_ring[curr] = self.sampling_metadata
    
    # def get_sampling_metadata(self, iter_executor):
    #     curr = iter_executor % self.num_microbatch
    #     return self.sampling_metadata_ring[curr]
    
    def add_request(
        self,
        request: "CachedRequestState",
        req_index: Optional[int] = None,
    ) -> None:
        '''
        Here, we make a simplifying assumption that all requests use the same sampling parameters. 
        While this holds for the majority of online service scenarios and benchmarks 
        (including both online serving and custom tests), it restricts the ability to 
        customize sampling parameters on a per-user basis.

        **TODO:** When moving to production, each sampling parameters object should 
        be assigned a unique ID to differentiate the sampling process across requests.
        '''
        if sipipe.sampling_params is None:
            sipipe.sampling_params = copy.deepcopy(request.sampling_params)

        return super().add_request(request, req_index)

    # def remove_request(self, req_id: str) -> Optional[int]:
    #     """This method must always be followed by a call to condense()."""

    #     self.update_iter(req_id)
    #     return super().remove_request(req_id)
    def refresh_output_token_ids(self):
        self.sampling_metadata.output_token_ids = cast(list[list[int]], self.req_output_token_ids)
        
    def refresh_sampling_metadata(self):
        if sipipe.enable_cpu_sampling == True and sipipe.is_sampler == False:
            return
        # self.switch_sampling_metadata()
        self.sampling_metadata = self._make_sampling_metadata()
    
    
class SiPipeRequestManager:
    def __init__(
        self, 
        num_groups, 
        num_cached_requests, 
        max_concurrent_batches, 
        max_num_reqs, 
        max_model_len, 
        max_num_batched_tokens, 
        device, 
        pin_memory, 
        vocab_size, 
        cache_config
    ):
        self.num_groups = num_groups
        self.num_cached_requests = num_cached_requests
        self.max_concurrent_batches = max_concurrent_batches
        
        assert self.num_groups >= self.max_concurrent_batches
        assert self.num_cached_requests >= self.num_groups
        
        self.cached_reqs = [(-1, None) for _ in range(self.num_cached_requests)]
        self.cached_free = queue.Queue()
        for i in range(len(self.cached_reqs)):
            self.cached_free.put(i)

        self.requests: dict[str, CachedRequestState] = {}
        self.requests_microbatch = [{} for _ in range(self.num_groups)]
        
        self.input_batches = [
            SiPipeInputBatch(
                max_num_reqs=max_num_reqs,
                max_model_len=max_model_len,
                max_num_batched_tokens=max_num_batched_tokens,
                device=device,
                pin_memory=pin_memory,
                vocab_size=vocab_size,
                block_sizes=[cache_config.block_size]
            ) for _ in range(self.num_groups)
        ]
        if self.num_groups <= 1:
            return

        bt_0 = self.input_batches[0].block_table
        bt_1 = self.input_batches[1].block_table
        for i in range(1, self.num_groups):
            ib = self.input_batches[i]
            for j in range(len(ib.block_table.block_tables)):
                ib.block_table.block_tables[j].block_table_cpu    = bt_0.block_tables[j].block_table_cpu
                ib.block_table.block_tables[j].block_table_np     = bt_0.block_tables[j].block_table_np
                ib.block_table.block_tables[j].slot_mapping_cpu   = bt_0.block_tables[j].slot_mapping_cpu
                ib.block_table.block_tables[j].slot_mapping_np    = bt_0.block_tables[j].slot_mapping_np
                ib.block_table.block_tables[j].num_blocks_per_row = bt_0.block_tables[j].num_blocks_per_row
            
        for i, ib in enumerate(self.input_batches):
            for j in range(len(ib.block_table.block_tables)):
                if i % 2 == 0:
                    ib.block_table.block_tables[j].block_table  = bt_0.block_tables[j].block_table
                    ib.block_table.block_tables[j].slot_mapping = bt_0.block_tables[j].slot_mapping
                else:
                    ib.block_table.block_tables[j].block_table  = bt_1.block_tables[j].block_table
                    ib.block_table.block_tables[j].slot_mapping = bt_1.block_tables[j].slot_mapping

        # for i in range(self.num_groups):
        #     self.input_batches[i].init_ring(1)
            
    def remove(self, finished_req_ids):
        for req_id in finished_req_ids:
            self.requests.pop(req_id, None)
            # for i in range(len(self.requests_microbatch)):
            #     self.requests_microbatch[i].pop(req_id, None)
    
    def lookup(self, finished_reqs, new_reqs, cached_reqs, iter_scheduler):
        # TODO: This is a bit of a hack, but it works
        #       In the future, we should probably use a 
        #       majority voting system to determine which requests to keep
        idx = iter_scheduler % self.max_concurrent_batches
        # return idx, self.requests_microbatch[idx], self.input_batches[idx]
        return idx, self.requests, self.input_batches[idx]
    
    def get_input_batch(self, iter_executor):
        return self.input_batches[iter_executor % self.max_concurrent_batches]
    
    def get_req(self):
        if self.cached_free.qsize() > 0:
            idx = self.cached_free.get()
            return idx
        
    def set_req(self, idx, req):
        self.cached_reqs[idx] = (idx, req)
    
    def put_req(self, idx):
        self.cached_free.put(idx)
        self.cached_reqs[idx] = (-1, None)