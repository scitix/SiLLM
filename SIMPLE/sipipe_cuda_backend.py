# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import vllm.sipipe_config as sipipe

import copy
import dataclasses
from contextlib import ExitStack
from typing import Any, Callable, Optional
from unittest.mock import patch

import torch.fx as fx

from vllm.compilation.backends import VllmBackend
from vllm.compilation.cuda_piecewise_backend import CUDAPiecewiseBackend 
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils import weak_ref_tensors

from vllm.distributed.parallel_state import get_pp_group

logger = init_logger(__name__)
CO_GREEN = "\033[32m"
CO_RESET = "\033[0m"

class SiPipeCUDAPiecewiseBackend(CUDAPiecewiseBackend):
    def __init__(self, graph: fx.GraphModule, vllm_config: VllmConfig,
                 graph_pool: Any, piecewise_compile_index: int,
                 total_piecewise_compiles: int, sym_shape_indices: list[int],
                 compiled_graph_for_general_shape: Callable,
                 vllm_backend: VllmBackend):

        super().__init__(
            graph, 
            vllm_config, 
            graph_pool, 
            piecewise_compile_index, 
            total_piecewise_compiles, 
            sym_shape_indices, 
            compiled_graph_for_general_shape,
            vllm_backend
        )
        self.concrete_size_entries_arr = []
        self.concrete_size_entries_arr.append(self.concrete_size_entries)
        self.concrete_size_entries_arr.append(copy.deepcopy(self.concrete_size_entries))
        if piecewise_compile_index == 0:
            logger.info(f"{CO_GREEN}Using SiPipeCUDAPiecewiseBackend (total_piecewise={total_piecewise_compiles}){CO_RESET}")

        self.gi = 1
        # self.gi = (1 + self.pp_stage_idx) % 2
        if get_pp_group().is_last_rank:
            self.gi = 0
            

    def _rng(self, t):
        st = t.untyped_storage(); base = st.data_ptr()
        off = t.storage_offset() * t.element_size()
        nb  = t.numel() * t.element_size()
        return (base + off, base + off + nb - 1)
        
        # return (tuple(t.size()), tuple(t.stride()))

    def capture(self, *args) -> Any:
        self.concrete_size_entries = self.concrete_size_entries_arr[sipipe.cudagraph_capture_stage]
        entry_old, entry_new = None, None
        runtime_shape = args[self.sym_shape_indices[0]]
        if runtime_shape in self.concrete_size_entries:
            entry_old = self.concrete_size_entries[runtime_shape].cudagraph == None
            
            
        output = super().__call__(*args)

        # if runtime_shape in self.concrete_size_entries:
        #     entry_new = self.concrete_size_entries[runtime_shape].cudagraph == None
        #     # If the graph has been captured, flip the index for double buffering
        #     if entry_new != entry_old:
        #         if sipipe.rank == 0:
        #             logger.info(f"{CO_GREEN}[ID={id(self)}] Capturing CUDA graph: index=[indicator={sipipe.cudagraph_capture_stage}, shape={runtime_shape}]{CO_RESET}")
        return output

    def __call__(self, *args) -> Any:
        if sipipe.cudagraph_capture_stage == 2:
            self.gi = 1 - self.gi
            # self.gi = 0
            self.concrete_size_entries = self.concrete_size_entries_arr[self.gi]
            return super().__call__(*args)
        else:
            return self.capture(*args)
