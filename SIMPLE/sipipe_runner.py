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
from vllm.sipipe_comm import BICL, BICT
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
from vllm.distributed import tensor_model_parallel_all_reduce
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

import random

if TYPE_CHECKING:
    import xgrammar as xgr

    from vllm.v1.core.sched.output import SchedulerOutput
else:
    xgr = LazyLoader("xgr", globals(), "xgrammar")

logger   = init_logger(__name__)
CO_GREEN = "\033[32m"
CO_RESET = "\033[0m"

hit = 0
total_sampled = 0

from typing import Optional, Tuple, Dict, Any

def topk_probs(
    logits: torch.Tensor,                 # [B,V] / [V,B] / [V] / [1,V] / [V,1]
    hot_vocab: Optional[torch.Tensor] = None,  # [V]：局部→全局 id（可选）
    k: int = 5,
    return_tensor: bool = False,
    print_result: bool = True,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """
    自适应判断 logits 的 batch 维与 vocab 维（B≪V）：
      - 若是一维 => 视作 [1,V]
      - 若是二维 => 选择 “较大的一维”为 vocab 维，“较小的一维”为 batch 维
      - 也支持 [1,V] / [V,1] 情况
    在 vocab 维做 softmax 与 top-k；返回/打印每个 batch 的 top-k (id, prob)。
    当 hot_vocab 提供时，会把局部 id 映射为全局 id。
    返回 (ids, probs) 形状均为 [B,k]（当 return_tensor=True 时）。
    """
    # --- 规范形状并确定 vocab 维 ---
    if logits.dim() == 1:
        # [V] -> [1,V]
        logits = logits.unsqueeze(0)
        dim_vocab = 1
    elif logits.dim() == 2:
        s0, s1 = logits.shape
        if s0 == 1 and s1 >= 1:                # [1,V]
            dim_vocab = 1
        elif s1 == 1 and s0 >= 1:              # [V,1]
            dim_vocab = 0
        else:
            # 选择更大的维度作为 vocab 维（B≪V 的假设）
            dim_vocab = 0 if s0 >= s1 else 1
    else:
        raise ValueError("logits must be 1-D or 2-D")

    # 计算 B、V
    B = logits.shape[1 - dim_vocab]
    V = logits.shape[dim_vocab]
    k = min(k, V)

    # --- softmax（在 vocab 维） ---
    probs = torch.softmax(logits.float(), dim=dim_vocab)

    # --- top-k（在 vocab 维） ---
    top_p, top_idx = torch.topk(probs, k=k, dim=dim_vocab)  # 形状：将 vocab 维替换为 k

    # 统一输出为 [B,k]
    if dim_vocab == 1:
        # 输入形如 [B,V]，现在 top_* 形如 [B,k]
        ids_local = top_idx
        probs_top = top_p
    else:
        # 输入形如 [V,B]，现在 top_* 形如 [k,B] -> 转为 [B,k]
        ids_local = top_idx.transpose(0, 1).contiguous()
        probs_top = top_p.transpose(0, 1).contiguous()

    # --- 映射到全局 id（若提供） ---
    if hot_vocab is not None:
        if hot_vocab.dim() != 1 or hot_vocab.numel() != V:
            raise ValueError(f"hot_vocab must be 1-D with length==V ({V}), got {tuple(hot_vocab.shape)}")
        # ids_local 的每个元素是 vocab 维上的局部下标
        ids_global = hot_vocab.to(ids_local.device)[ids_local]
    else:
        ids_global = ids_local  # 直接返回局部 id

    # --- 打印 ---
    if print_result:
        for b in range(B):
            print(f"Batch {b}:")
            for r in range(k):
                loc = int(ids_local[b, r].item())
                gid = int(ids_global[b, r].item())
                p   = float(probs_top[b, r].item())
                if hot_vocab is None:
                    print(f"  {r+1}. id={loc:<8d} prob={p:.6f}")
                else:
                    print(f"  {r+1}. local={loc:<6d} → global={gid:<8d} prob={p:.6f}")

    return (ids_global, probs_top) if return_tensor else None

class SimpleMeter:
    """基于1D序列重合的累计计数器（pred/gold均无重复，允许空张量）。"""
    def __init__(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0

    @torch.no_grad()
    def update(self, predict: torch.Tensor, gold: torch.Tensor):
        # 扁平化并转long，支持空张量
        p = predict.reshape(-1).to(dtype=torch.long)
        g = gold.reshape(-1).to(dtype=torch.long)

        # TP: 预测中被命中的元素个数
        tp = int(torch.isin(p, g).sum().item()) if p.numel() and g.numel() else 0
        fp = int(p.numel() - tp)
        fn = int(g.numel() - tp)

        self.tp += tp
        self.fp += fp
        self.fn += fn

    def report(self):
        prec_den = self.tp + self.fp
        rec_den  = self.tp + self.fn
        accuracy = (self.tp / prec_den) if prec_den > 0 else 0.0  # = precision
        recall   = (self.tp / rec_den)  if rec_den  > 0 else 0.0
        print({
            "accuracy": accuracy,   # 这里的“准确率”=precision
            "recall": recall,
            "tp": self.tp, "fp": self.fp, "fn": self.fn
        })

    def reset(self):
        self.tp = self.fp = self.fn = 0
        

def eval_hot_sampling(
    hot_tokens:  torch.Tensor,        # [N]  或 [N,1]
    full_tokens: torch.Tensor,        # [N]  或 [N,1]
    hot_vocab:   torch.Tensor,        # [K]  热词表，全局 id，需在同一 device
    ignore_id:   Optional[int] = -1,  # 忽略占位；若不需忽略写 None
):
    """
    打印：
      • Hot-vs-Full 正确率
      • 错误样本里 full token 落在热词表的占比
      • 前几个错误样本的 (idx, hot, full, in_hot_vocab)
    返回字典方便后续记录
    """
    hot  = hot_tokens.view(-1)
    full = full_tokens.view(-1)
    assert hot.shape == full.shape, "hot/full shape mismatch"

    # ① 有效位置掩码
    mask_valid = torch.ones_like(full, dtype=torch.bool)
    if ignore_id is not None:
        mask_valid &= (hot != ignore_id) & (full != ignore_id)

    # ② 正确 / 错误掩码
    mask_correct = (hot == full) & mask_valid
    mask_wrong   = (~mask_correct) & mask_valid

    correct_cnt = int(mask_correct.sum())
    total_cnt   = int(mask_valid.sum())
    acc = correct_cnt / total_cnt if total_cnt else 0.0

    # ③ 在错误中检查 full token 是否在热词表
    if mask_wrong.any():
        # 用 tensor.isin (PyTorch 2.0+)；若版本较早可用 set/字典
        in_hot = torch.isin(full[mask_wrong], hot_vocab)
        covered_cnt = int(in_hot.sum())
        wrong_cnt   = int(mask_wrong.sum())
        cover_ratio = covered_cnt / wrong_cnt
    else:
        covered_cnt = wrong_cnt = 0
        cover_ratio = 0.0

    # ④ 打印概要
    # print(f"Hot-vs-Full accuracy       : {acc:.4%} ({correct_cnt}/{total_cnt})")
    # print(f"Wrong cases covered by H   : {cover_ratio:.4%} ({covered_cnt}/{wrong_cnt})")
    
    global total_sampled, hit
    total_sampled += total_cnt
    hit += correct_cnt

    # print(f"Hot-vs-Full accuracy: {acc:.4%}  ({correct_cnt}/{total_cnt})")
    print(f"Hot-vs-Full overall accuracy: {hit/total_sampled:.4%}  ({hit}/{total_sampled})")

    # ⑤ 打印前几个错误样本
    if wrong_cnt:
        idx_wrong = torch.nonzero(mask_wrong, as_tuple=False).squeeze(1)
        k = min(10, wrong_cnt)
        sample_idx = idx_wrong[:k]
        sample_inH = torch.isin(full[sample_idx], hot_vocab)
        rows = list(zip(
            sample_idx.tolist(),
            hot[sample_idx].tolist(),
            full[sample_idx].tolist(),
            sample_inH.tolist()))
        print("First mismatches (idx, hot, full, in_hot_vocab):")
        for r in rows:
            print("  ", r)
            
        inH_cnt = sample_inH.sum()
        return wrong_cnt, idx_wrong

    return 0, torch.empty(0) 

import os, re
from pathlib import Path
from typing import List, Tuple, Union

Coord = Union[int, Tuple[int, ...]]     # 支持扁平 idx 或多维坐标

class LogitsDebugger:
    """
    轻量日志器：
      1. save_logits(tensor, step, tag):     保存 logits ->  {tag}_step{step}.pt
      2. diff_logits(tensor, ref_path, idx): 打印 / 返回 指定 idx 的差值
    """

    def __init__(self, dump_dir: str | Path = "/root/logits_dumps"):
        self.dump_dir = Path(dump_dir)
        self.dump_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 1. 保存 ----------
    def save_logits(self,
                    logits: torch.Tensor,
                    step:   int,
                    tag:    str = "hot") -> Path:
        """
        logits: 任意形状 / dtype / device
        step  : 迭代/step 号
        tag   : 描述符，如 "hot" / "full" / "after_penalty"
        """
        tag_clean = re.sub(r"[^\w\-]", "_", tag)      # 防止奇怪字符
        fname = f"{tag_clean}_step{step}.pt"
        path  = self.dump_dir / fname
        torch.save({
            "logits": logits.detach().cpu(),          # 存 CPU fp32 更通用
            "step":   step,
            "tag":    tag,
            "shape":  tuple(logits.shape),
            "dtype":  str(logits.dtype)
        }, path)
        print(f"[LogitsDebugger] saved to {path}")
        return path

    # ---------- 2. 对比 ----------
    def diff_logits(self,
                    logits: torch.Tensor,
                    step: int,
                    tag: Optional[str] = None,
                    atol: float = 1e-6,
                    rtol: float = 1e-5,
                    topk: int = 10,
                    summary_only: bool = False) -> Dict[str, Any]:
        """
        与 dump_dir 中 step 对应的 .pt 做全量对比（自动选基准文件）。
        - tag: 可选，若提供则优先匹配该 tag。
        - atol/rtol: torch.isclose 容差，统计“不一致元素”。
        - topk: 打印/返回最大的 K 个差异。
        - summary_only: 仅打印汇总不列出 topk。
        返回：包含路径、误差统计、前 K 大差异坐标等的字典。
        """
        # ref_path = self._resolve_ref_path(step, logits.shape, tag)
        
        tag_clean = re.sub(r"[^\w\-]", "_", tag)      # 防止奇怪字符
        fname = f"{tag_clean}_step{step}.pt"
        ref_path  = self.dump_dir / fname
        if ref_path is None:
            raise FileNotFoundError(
                f"No dump found for step={step} in {self.dump_dir} "
                f"(tag={tag or 'ANY'})."
            )

        ref_obj = torch.load(ref_path, map_location="cpu")
        ref = ref_obj["logits"]

        cur = logits.detach().cpu().to(torch.float32)
        ref = ref.to(torch.float32)

        if cur.shape != ref.shape:
            # raise ValueError(f"shape mismatch: cur {cur.shape} vs ref {ref.shape} @ {ref_path}")
            print(f"shape mismatch: cur {cur.shape} vs ref {ref.shape} @ {ref_path}")
            return

        diff = cur - ref
        abs_diff = diff.abs().view(-1)
        numel = abs_diff.numel()

        # 统计
        max_abs, max_idx_flat = torch.max(abs_diff, dim=0)
        unraveled = torch.unravel_index(max_idx_flat, cur.shape)
        max_pos = tuple(int(i) for i in unraveled)
        l2 = torch.linalg.vector_norm(diff).item()
        mae = abs_diff.mean().item()

        close_mask = torch.isclose(cur, ref, atol=atol, rtol=rtol, equal_nan=True)
        n_close = int(close_mask.sum().item())
        n_bad = numel - n_close
        bad_ratio = n_bad / numel if numel else 0.0

        # Top-K 差异
        topk = min(topk, numel)
        if topk > 0 and not summary_only:
            top_vals, top_idx = torch.topk(abs_diff, k=topk, largest=True, sorted=True)
            top_coords, top_cur, top_ref, top_d = [], [], [], []
            for i in range(topk):
                idx_flat = int(top_idx[i].item())
                coords = tuple(int(j) for j in torch.unravel_index(torch.tensor(idx_flat), cur.shape))
                top_coords.append(coords)
                top_cur.append(float(cur[coords].item()))
                top_ref.append(float(ref[coords].item()))
                top_d.append(float((cur[coords] - ref[coords]).item()))
        else:
            top_coords = top_cur = top_ref = top_d = []

        # 打印
        print(f"[LogitsDebugger] compare step={step}  file={ref_path.name}")
        print(f"  shape={tuple(cur.shape)}  dtype_cur={logits.dtype}  dtype_ref={ref_obj.get('dtype')}")
        print(f"  max|diff|={max_abs:.6e} at {max_pos}")
        print(f"  L2={l2:.6e}  MAE={mae:.6e}")
        print(f"  not close (rtol={rtol}, atol={atol}): {n_bad}/{numel} ({bad_ratio:.4%})")

        if not summary_only and top_coords:
            print("  Top-K diffs (coord, cur, ref, diff):")
            for c, vc, vr, vd in zip(top_coords, top_cur, top_ref, top_d):
                print(f"    {c}: {vc:+.6e}  {vr:+.6e}  ({vd:+.6e})")

        return {
            "ref_path": str(ref_path),
            "shape": tuple(cur.shape),
            "max_abs": float(max_abs.item()),
            "max_pos": max_pos,
            "l2": l2,
            "mae": mae,
            "not_close": n_bad,
            "total": numel,
            "bad_ratio": bad_ratio,
            "tol": {"rtol": rtol, "atol": atol},
            "top_coords": top_coords,
            "top_cur": top_cur,
            "top_ref": top_ref,
            "top_diff": top_d,
        }

    # ---------- 内部：按 step 解析参考文件 ----------
    def _resolve_ref_path(self, step: int, shape, tag: Optional[str]) -> Optional[Path]:
        """
        在 dump_dir 中解析出给定 step 的参考文件：
          1) 若 tag 给定，先按 tag 精确匹配；
          2) 否则选 shape 匹配的；若仍多于 1 个，选最近修改。
        """
        pattern = f"*step{step}.pt"
        cands = list(self.dump_dir.glob(pattern))
        if not cands:
            return None

        # 1) tag 优先
        if tag is not None:
            tag_clean = re.sub(r"[^\w\-]", "_", tag)
            tagged = [p for p in cands if p.name.startswith(f"{tag_clean}_")]
            if len(tagged) == 1:
                return tagged[0]
            elif len(tagged) > 1:
                # 从多候选中挑 shape 匹配的
                for p in tagged:
                    try:
                        sh = tuple(torch.load(p, map_location="cpu").get("shape", ()))
                        if sh == tuple(shape):
                            return p
                    except Exception:
                        pass
                # 若无 shape 匹配，取最近修改
                return max(tagged, key=lambda p: p.stat().st_mtime)

        # 2) 无 tag 或未挑出：按 shape 过滤
        shape_matched = []
        for p in cands:
            try:
                sh = tuple(torch.load(p, map_location="cpu").get("shape", ()))
                if sh == tuple(shape):
                    shape_matched.append(p)
            except Exception:
                continue

        if len(shape_matched) == 1:
            return shape_matched[0]
        if len(shape_matched) > 1:
            return max(shape_matched, key=lambda p: p.stat().st_mtime)

        # 3) 回退：挑最近修改的
        return max(cands, key=lambda p: p.stat().st_mtime)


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
        self.start = None
        self.end = None
        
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
            
            self.recorder = SimpleMeter()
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
                "sipipe_hidden",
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
            # self.lt = BICT(
            #     "sipipe_transpose",
            #     self.ring.ring_size,
            #     vllm_config.scheduler_config.max_num_seqs,
            #     vllm_config.model_config.get_vocab_size(),
            #     sipipe.shm_lock,
            #     False,
            #     sipipe.rank - vllm_config.parallel_config.world_size,
            #     sipipe.size - vllm_config.parallel_config.world_size,
            #     vllm_config.parallel_config.tensor_parallel_size,
            #     sipipe.sampler_per_gpu,
            #     sipipe.row_wise_sampling
            # )
            self.ex = BICL(
                "sipipe_ex",
                self.ring.ring_size,
                vllm_config.scheduler_config.max_num_seqs,
                vllm_config.model_config.get_vocab_size(),
                sipipe.shm_lock,
                False,
                sipipe.rank - vllm_config.parallel_config.world_size,
                sipipe.size - vllm_config.parallel_config.world_size,
                vllm_config.parallel_config.tensor_parallel_size,
                sipipe.sampler_per_gpu,
                True
            )
            self.lse = BICL(
                "sipipe_lse",
                self.ring.ring_size,
                vllm_config.scheduler_config.max_num_seqs,
                2,
                sipipe.shm_lock,
                False,
                sipipe.rank - vllm_config.parallel_config.world_size,
                sipipe.size - vllm_config.parallel_config.world_size,
                vllm_config.parallel_config.tensor_parallel_size,
                sipipe.sampler_per_gpu,
                True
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
                    "sipipe_hidden",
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
                # self.lt = BICT(
                #     "sipipe_transpose",
                #     self.ring.ring_size,
                #     vllm_config.scheduler_config.max_num_seqs,
                #     vllm_config.model_config.get_vocab_size(),
                #     sipipe.shm_lock,
                #     True,
                #     get_tp_group().local_rank % vllm_config.parallel_config.tensor_parallel_size,
                #     vllm_config.parallel_config.tensor_parallel_size,
                #     vllm_config.parallel_config.tensor_parallel_size,
                #     sipipe.sampler_per_gpu,
                #     sipipe.row_wise_sampling
                # )
                self.ex = BICL(
                    "sipipe_ex",
                    self.ring.ring_size,
                    vllm_config.scheduler_config.max_num_seqs,
                    vllm_config.model_config.get_vocab_size(),
                    sipipe.shm_lock,
                    True,
                    get_tp_group().local_rank % vllm_config.parallel_config.tensor_parallel_size,
                    vllm_config.parallel_config.tensor_parallel_size,
                    vllm_config.parallel_config.tensor_parallel_size,
                    sipipe.sampler_per_gpu,
                    True
                )
                self.lse = BICL(
                    "sipipe_lse",
                    self.ring.ring_size,
                    vllm_config.scheduler_config.max_num_seqs,
                    2,
                    sipipe.shm_lock,
                    True,
                    get_tp_group().local_rank % vllm_config.parallel_config.tensor_parallel_size,
                    vllm_config.parallel_config.tensor_parallel_size,
                    vllm_config.parallel_config.tensor_parallel_size,
                    sipipe.sampler_per_gpu,
                    True
                )
                self.exspace = torch.empty((512, 200000), dtype=torch.float32, device=self.device)
                logger.info(f"{CO_GREEN}[{sipipe.rank}] {self.logits}{CO_RESET}")
            else:
                self.logits = None
                self.ex = None
    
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

        self.sampler.q, _, _ = self.ex.load()
        # self.end = time.perf_counter()
        # if self.start != None:
        #     print("sleep time: ", self.end - self.start)
        logits, sipipe.logits_start, sipipe.logits_end = self.logits.load()
        lse, _, _ = self.lse.load() 
        # self.sampler.lt, _, _ = self.lt.load()
        if lse is not None:
            self.sampler.lse, self.sampler.m = lse.unbind(dim=1) 
        # self.sampler.lt, _, _ = self.lt.load()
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
            sampler_output, logits_hot = self.sampler(
                logits=logits,
                sampling_metadata=sampling_metadata,
            )
            # scorer_output, logits = self.sampler.score(
            #     logits=logits,
            #     sampling_metadata=sampling_metadata,
            # )
            # wrongcnt, wrongidx = eval_hot_sampling(sampler_output.sampled_token_ids, scorer_output.sampled_token_ids, self.sampler.hot_vocab)
            # self.recorder.update(self.sampler.need_full_sample, wrongidx)
            # self.recorder.report()
            
            # sampler_output = scorer_output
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
        # self.start = time.perf_counter()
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
        
        ex = None
        lse = None
        if get_pp_group().is_last_rank: 
            B, V = len(scheduler_output.num_scheduled_tokens), self.model_config.get_vocab_size()
            ex = self.exspace[:B, :V]
            ex.exponential_() 
            if sipipe.enable_cpu_sampling == True:
                with torch.cuda.device(self.device):
                    done = torch.cuda.Event(enable_timing=False)  # 只做栅栏，不计时更轻量
                    torch.cuda.current_stream().record_event(done)
                done.synchronize()
                self.ex.dump(ex)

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
            ex = None
            lse = None
        else:
            sample_hidden_states = hidden_states[logits_indices]
            logits = self.model.compute_logits(sample_hidden_states, None)
            if not sipipe.row_wise_sampling:
                lse = self.zall_allreduce(logits)
            else:
                lse = self.zall_single(logits)
            with torch.cuda.device(self.device):
                done = torch.cuda.Event(enable_timing=False)  # 只做栅栏，不计时更轻量
                torch.cuda.current_stream().record_event(done)
            done.synchronize()
            
            
        # self.profiler.debug(f"{logits.shape} {logits}")
        if sipipe.enable_cpu_sampling == True:
            # self.ex.dump(ex)
            self.logits.dump(logits)
            self.lse.dump(lse)
            self.profiler.lap()
            self.profiler.dump()
            if sipipe.async_step == 0:
                self.gi_advance()
            return None
    
    def zall_allreduce(
        self,
        logits_shard: torch.Tensor, # [V/t, B]
        clamp_min: float = -60.0,
        use_fp32_accum: bool = True):
        """
        logits_shard: [B, V/t] ，每卡本地段（最终 logits：已含温度前处理/惩罚后？→ 建议在“最终 logits”上做）
        tp_group:     张量并行通信 group（None 则用默认全局组）
        return: (Z_all: [B], m: [B], lse: [B])  其中 lse = m + log(Z_all)
        """
        assert logits_shard.dim() == 2

        # 1) 每卡本地最大值（逐样本）
        m_local = logits_shard.max(dim=0).values.contiguous()   # [B]
        if use_fp32_accum:
            m_local = m_local.float()  # 避免 bf16/fp16 的比较边界抖动

        # 2) 全局最大值（逐样本）
        torch.distributed.all_reduce(m_local, op=torch.distributed.ReduceOp.MAX, group=get_tp_group().device_group)
        m = m_local  # [B]

        # 3) 计算稳定化的指数和（仅对本 shard）
        #    注意：不修改 logits_shard，避免污染上游。
        x = logits_shard  - m.unsqueeze(0)                 # [B, V/t]
        if clamp_min is not None:
            x = torch.clamp_min(x, clamp_min)                   # 避免 exp 下溢为 0
        if use_fp32_accum and x.dtype != torch.float32:
            x = x.float()                                       # 以 fp32 累加更稳
        s_local = torch.exp(x).sum(dim=0).contiguous()          # [B]

        # 4) 全局求和得到 Z_all
        Z_all = tensor_model_parallel_all_reduce(s_local)       # [B]
        
        lse = m + torch.log(Z_all)

        return torch.stack([lse, m], dim=1) 
    
    def zall_single(
        self,
        logits: torch.Tensor,          # [B, V]（已是“最终 logits”：温度/惩罚后）
        *,
        use_fp32_accum: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        返回: (Z_all, m, lse)，均为 [B]。其中 lse = logsumexp(logits, dim=1)，Z_all = exp(lse - m)
        """
        assert logits.dim() == 2, f"expect [B,V], got {tuple(logits.shape)}"
        x = logits
        if use_fp32_accum and x.dtype != torch.float32:
            x = x.float()

        # m: 每样本全词最大 logit
        m = x.max(dim=1).values  # [B]

        lse = torch.logsumexp(x, dim=1)                  # [B]
        return torch.stack([lse, m], dim=1)