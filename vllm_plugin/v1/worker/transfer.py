import enum
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass
import ctypes
from ctypes import c_void_p, c_int, c_bool, c_size_t, c_char, POINTER
import time
import torch
from torch import Tensor
from vllm.distributed.device_communicators.pynccl_wrapper import ncclDataTypeEnum, cudaStream_t, ncclComm_t
from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary, cudaIpcMemHandle_t
from vllm.utils import logical_to_physical_device, physical_to_logical_device
from vllm.logger import init_logger

logger = init_logger(__name__)

current_file = Path(__file__).resolve()
root_path = current_file.parents[3]
so_file_path = root_path / "csrc" / "transfer" / "transfer.so"

lib = ctypes.CDLL(so_file_path) # NOTE: This automatically releases GIL

# cuda = CudaRTLibrary()

class TransmitMethod(enum.IntEnum):
    NCCL = 0
    P2P = 1
    GDR = 2
    SLEEP = 3
    NULL = 4


num_layers = None
block_size_bytes = None


c_init = lib.init
c_init.argtypes = (POINTER(c_void_p), c_size_t, c_size_t, c_size_t, cudaStream_t)
c_init.restype = None

c_create_handle = lib.create_handle
c_create_handle.argtypes = (c_int, POINTER(c_size_t), c_int)
c_create_handle.restype = POINTER(c_char)

c_free_handle = lib.free_handle
c_free_handle.argtypes = (POINTER(c_char),)
c_free_handle.restype = None

c_open_handle = lib.open_handle
c_open_handle.argtypes = (POINTER(c_char), c_size_t, c_int, c_bool, c_int)
c_open_handle.restype = None

c_transfer = lib.transfer
c_transfer.argtypes = (c_int, c_bool, POINTER(c_int), POINTER(c_int), c_size_t)
c_transfer.restype = None

def init_transfer(kv_cache_list):
    global num_layers
    global block_size_bytes

    element_size = kv_cache_list[0].element_size()
    local_kv_size_bytes = kv_cache_list[0][0].numel() * element_size
    block_size_bytes = kv_cache_list[0][0][0].numel() * element_size
    logger.info(f"Transfer message size = {block_size_bytes} bytes")
    local_ptr_type = c_void_p * len(kv_cache_list)
    local_ptr = local_ptr_type(*[tensor.data_ptr() for tensor in kv_cache_list])
    num_layers = len(kv_cache_list)
    torch_stream = torch.cuda.current_stream()
    cuda_stream = cudaStream_t(torch_stream.cuda_stream)
    c_init(local_ptr, num_layers, local_kv_size_bytes, block_size_bytes, cuda_stream)

def create_handle(rank: int, transmit_method: TransmitMethod) -> bytes:
    size = c_size_t()
    ptr = c_create_handle(rank, ctypes.byref(size), transmit_method)
    handle = ctypes.string_at(ptr, size.value)
    c_free_handle(ptr)
    return handle

def open_handle(handle: bytes, engine_id: int, is_sender: bool, rank: int):
    ptr = ctypes.create_string_buffer(handle)
    c_open_handle(ptr, len(handle), engine_id, is_sender, rank)

def transfer(
    engine_id: int,
    is_sender: bool, 
    local_block_id: List[int], remote_block_id: Optional[List[int]], 
):
    num_blocks = len(local_block_id)

    block_id_type = c_int * len(local_block_id)
    local_block_id_ptr = block_id_type(*local_block_id)

    remote_block_id_ptr = POINTER(c_int)()
    if remote_block_id is not None:
        remote_block_id_ptr = block_id_type(*remote_block_id)
    
    logger.info(f"transmit start: num_blocks={num_blocks}")
    t1 = time.perf_counter()
    c_transfer(
        engine_id,
        is_sender, 
        local_block_id_ptr, remote_block_id_ptr, num_blocks, 
    )
    dt = time.perf_counter()-t1
    throughput = num_layers*2*num_blocks*block_size_bytes/dt
    logger.info(f"transmit end: num_blocks={num_blocks}, time={dt:.2f}s, throughput={throughput*1e-9:.2f}GB/s")