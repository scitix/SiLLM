# SPDX-License-Identifier: Apache-2.0
"""A layer that samples the next tokens from the model's outputs."""

import time
import ray
import vllm.sipipe_config as sipipe
import vllm.sipipe_cache as sipipe_cache
from vllm.logger import init_logger
import torch
import torch.nn as nn
import numpy as np
import numpy.typing as npt

from vllm.v1.outputs import LogprobsTensors, SamplerOutput
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.ops.bad_words import apply_bad_words
from vllm.v1.sample.ops.penalties import (apply_min_token_penalties)
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler
from typing import (Dict, Optional, TypeVar, Union)
_SAMPLING_EPS = 1e-5

logger   = init_logger(__name__)
CO_GREEN = "\033[32m"
CO_RESET = "\033[0m"

from typing import Tuple, Optional
from vllm.utils import TORCH_DTYPE_TO_NUMPY_DTYPE 


from typing import Optional, Tuple, Dict, Any

T = TypeVar("T")
U = TypeVar("U")

hit = 0
total_sampled = 0

def count_tokens_in_hot(
    token_ids: torch.Tensor,           # [N] 一维，global ids
    hot_vocab: torch.Tensor,           # [K] 一维，global ids
    ignore_id: Optional[int] = None,   # 可选：忽略的 token（如 -1）
    assume_sorted_unique: bool = False,# True 则用 searchsorted 加速
    return_mask: bool = True,          # 是否返回命中布尔掩码
) -> Dict[str, Any]:
    """
    统计 token_ids 中有多少落在 hot_vocab 里，并返回占比与命中索引。
    输出字典字段：
      - count: 命中数量
      - total: 参与统计的 token 数
      - ratio: 命中占比 (count/total)
      - hit_indices: 命中的位置索引（在 token_ids 中的位置）
      - hit_token_ids: 命中的 token 值（与 hit_indices 对齐）
      - mask (可选): [N] 的布尔命中掩码
    """
    # 形状与 dtype 校验
    assert token_ids.dim() == 1, f"token_ids must be 1-D, got {token_ids.shape}"
    assert hot_vocab.dim()  == 1, f"hot_vocab must be 1-D, got {hot_vocab.shape}"
    if token_ids.dtype != torch.long:
        token_ids = token_ids.to(torch.long)
    if hot_vocab.dtype != torch.long:
        hot_vocab = hot_vocab.to(torch.long)

    # 设备对齐
    if hot_vocab.device != token_ids.device:
        hot_vocab = hot_vocab.to(token_ids.device)

    # 忽略 id（如占位 -1）
    if ignore_id is not None:
        valid_mask = (token_ids != ignore_id)
        tokens = token_ids[valid_mask]
    else:
        valid_mask = None
        tokens = token_ids

    # 空输入保护
    if tokens.numel() == 0:
        out = {
            "count": 0, "total": 0, "ratio": 0.0,
            "hit_indices": torch.empty(0, dtype=torch.long),
            "hit_token_ids": torch.empty(0, dtype=torch.long),
        }
        if return_mask:
            mask = torch.zeros_like(token_ids, dtype=torch.bool)
            if valid_mask is not None:
                mask = mask & valid_mask  # 仍返回全 False
            out["mask"] = mask
        return out

    # 命中判定
    if assume_sorted_unique:
        # 要求 hot_vocab 升序且去重；调用方确保或自行先处理：
        # hot_vocab = torch.unique(hot_vocab.sort().values)
        pos = torch.searchsorted(hot_vocab, tokens)
        # pos 可能等于 K，需界限检查后再比较
        in_range = pos < hot_vocab.numel()
        hits = torch.zeros_like(tokens, dtype=torch.bool)
        if in_range.any():
            hits[in_range] = (hot_vocab[pos[in_range]] == tokens[in_range])
    else:
        hits = torch.isin(tokens, hot_vocab)

    count = int(hits.sum().item())
    total = int(tokens.numel())
    ratio = (count / total) if total > 0 else 0.0
    
    global hit,total_sampled
    hit += count
    total_sampled += total

    # 还原到原位置索引
    if valid_mask is not None:
        # 将有效区间中的命中位置映射回原始索引
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(1)  # 位置映射
        hit_indices = valid_idx[hits.nonzero(as_tuple=False).squeeze(1)]
    else:
        hit_indices = hits.nonzero(as_tuple=False).squeeze(1)

    hit_token_ids = token_ids[hit_indices]

    out = {
        "count": count,
        "total": total,
        "ratio": ratio,
        "hit_indices": hit_indices,     # [count]
        "hit_token_ids": hit_token_ids, # [count]
    }

    if return_mask:
        mask_full = torch.zeros_like(token_ids, dtype=torch.bool)
        mask_full[hit_indices] = True
        out["mask"] = mask_full

    # 友好打印（可按需移除）
    print(f"[hot coverage] {count}/{total} = {ratio:.2%} tokens in hot vocab")
    print(f"[hot coverage] {hit}/{total_sampled} = {hit/total_sampled:.2%} tokens in hot vocab totally")

    return out

matrix_cache = None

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
        ref_path = self._resolve_ref_path(step, logits.shape, tag)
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
            raise ValueError(f"shape mismatch: cur {cur.shape} vs ref {ref.shape} @ {ref_path}")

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
    
    
def top5_probs(
    logits: torch.Tensor,               # [V] or [1,V] (B=1)
    hot_vocab: Optional[torch.Tensor] = None,  # [V]  全局 id 列表 (optional)
    return_tensor: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算 softmax，输出 / 返回 top-5 (token_id, prob)。
    • logits       : 任意 dtype/设备；若 2-D 形状应为 [1,V]
    • hot_vocab    : 若给定，则 logits 的索引 -> hot_vocab[idx] (全局 id)
    • return_tensor: True 时返回 (top_ids, top_probs) 张量；否则只打印
    """
    # --- 规范形状 ---
    if logits.dim() == 2:
        assert logits.shape[0] == 1, "batch size must be 1"
        logits = logits.squeeze(0)
    elif logits.dim() != 1:
        raise ValueError("logits must be 1-D or 2-D with batch=1")

    # --- softmax (数值稳定) ---
    probs = torch.softmax(logits.float(), dim=0)          # 转 fp32 计算
    top_p, top_idx = torch.topk(probs, k=5, dim=0)        # 降序

    # --- 映射全局 id（若 hot_vocab 提供） ---
    if hot_vocab is not None:
        assert hot_vocab.numel() == logits.numel(), "hot_vocab size mismatch"
        global_ids = hot_vocab[top_idx]                   # [5]
    else:
        global_ids = top_idx

    # --- 打印 ---
    print("Top-5 tokens (local_id → global_id → prob):")
    for rank, (loc, glob, p) in enumerate(zip(top_idx.tolist(),
                                              global_ids.tolist(),
                                              top_p.tolist()), 1):
        if hot_vocab is not None:
            print(f"  {rank}. {loc:<6d} → {glob:<8d}  {p:.5f}")
        else:
            print(f"  {rank}. {loc:<8d}  {p:.5f}")

    # --- 返回 ---
    if return_tensor:
        return global_ids, top_p          # 均为 1-D [5]
    return ()


def top5_from_probs(
    probs: torch.Tensor,                  # shape [V] 或 [1,V]，要求非负
    hot_vocab: Optional[torch.Tensor] = None,  # 可选 [V] 热词 → 全局 id 映射
    return_tensor: bool = False,
    check_norm: bool = True,                  # 是否检查概率和≈1
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    打印并可返回 prob 张量中概率最高的 5 个 token。
      • probs       : B=1 的概率张量
      • hot_vocab   : 若提供，则把局部 id 映射为 global id
      • return_tensor=True 时返回 (top_global_ids, top_probs)
    """
    # --- 规范形状 ---
    if probs.dim() == 2:
        assert probs.shape[0] == 1, "batch size must be 1"
        probs = probs.squeeze(0)
    elif probs.dim() != 1:
        raise ValueError("probs must be 1-D or 2-D with batch=1")

    if check_norm:
        s = probs.sum().item()
        if abs(s - 1.0) > 1e-3:
            print(f"[warn] probs sum to {s:.6f}, not 1; will renormalize")
            probs = probs / s

    # --- top-k ---
    top_p, top_idx = torch.topk(probs, k=5, dim=0)      # 降序

    # --- id 映射 ---
    if hot_vocab is not None:
        assert hot_vocab.numel() == probs.numel(), "hot_vocab size mismatch"
        global_ids = hot_vocab[top_idx]
    else:
        global_ids = top_idx

    # --- 打印 ---
    print("Top-5 tokens (local_id → global_id → prob):")
    for rank, (loc, glob, p) in enumerate(zip(top_idx.tolist(),
                                              global_ids.tolist(),
                                              top_p.tolist()), 1):
        if hot_vocab is None:
            print(f"  {rank}. {loc:<8d}  {p:.5f}")
        else:
            print(f"  {rank}. {loc:<6d} → {glob:<8d}  {p:.5f}")

    if return_tensor:
        return global_ids, top_p
    return ()


def topk_from_probs(
    probs: torch.Tensor,                 # [B,V] / [1,V] / [V]
    hot_vocab: Optional[torch.Tensor] = None,  # [V]：局部 -> 全局 id 映射（可选）
    k: int = 5,
    return_tensor: bool = False,
    check_norm: bool = False,                  # 是否检查并(必要时)按行重新归一化
    print_result: bool = True,
    tol: float = 1e-3,                         # 归一化容忍度
) -> Tuple[torch.Tensor, torch.Tensor] | None:
    # --- 规范到 [B,V] ---
    if probs.dim() == 1:
        probs = probs.unsqueeze(0)
    elif probs.dim() != 2:
        raise ValueError("probs must be [V] or [B,V]")
    B, V = probs.shape
    k = min(k, V)

    p = probs.float()  # 计算用 fp32 更稳

    # --- 可选：检查并修正每行归一化 ---
    if check_norm:
        row_sum = p.sum(dim=1, keepdim=True)                             # [B,1]
        bad = (row_sum - 1).abs() > tol
        if bad.any():
            rows = torch.nonzero(bad.squeeze(1), as_tuple=False).squeeze(1).tolist()
            print(f"[warn] rows not normalized (>{tol}): {rows}")
            p = p / torch.clamp_min(row_sum, 1e-30)

    # --- Top-k ---
    top_p, top_loc = torch.topk(p, k=k, dim=1)                           # [B,k]

    # --- 局部 id -> 全局 id（若提供热词表） ---
    if hot_vocab is not None:
        assert hot_vocab.numel() == V, f"hot_vocab size {hot_vocab.numel()} != V {V}"
        top_ids = hot_vocab[top_loc]                                      # [B,k]
    else:
        top_ids = top_loc                                                 # [B,k]（局部）

    # --- 打印 ---
    if print_result:
        for b in range(B):
            print(f"Batch {b}:")
            for r in range(k):
                loc = int(top_loc[b, r])
                gid = int(top_ids[b, r])
                pr  = float(top_p[b, r])
                if hot_vocab is None:
                    print(f"  {r+1}. id={loc:<8d} prob={pr:.6f}")
                else:
                    print(f"  {r+1}. local={loc:<6d} → global={gid:<8d} prob={pr:.6f}")

    return (top_ids, top_p) if return_tensor else None

def random_hot_vocab(vocab_size: int,
    K: int,
    seed: int | None = None,
    include: list[int] | None = None,
    exclude: list[int] | None = None,
    sort_result: bool = True) -> np.ndarray:
    
    
    rng = np.random.default_rng(seed)

    include = np.array(sorted(set(include))) if include else np.array([], dtype=int)
    exclude = set(exclude or [])
    # include 中如有越界或与 exclude 冲突，直接报错
    assert np.all((0 <= include) & (include < vocab_size))
    assert not any(x in exclude for x in include)

    # 候选集合：0..vocab_size-1 去掉 exclude 和 include（剩余待填）
    all_ids = np.arange(vocab_size, dtype=int)
    if exclude:
        mask = ~np.isin(all_ids, list(exclude))
        all_ids = all_ids[mask]
    # 去掉已包含的 include
    if include.size > 0:
        mask = ~np.isin(all_ids, include)
        all_ids = all_ids[mask]

    need = K - include.size
    assert need >= 0, "K 小于 include 的大小"
    assert all_ids.size >= need, "候选不够，请减小 K 或减少 exclude"

    picked = rng.choice(all_ids, size=need, replace=False)
    hot = np.concatenate([include, picked])
    if sort_result:
        hot.sort()
        
    torch.save(hot.tolist(), '/root/rand_32768.pt')
    return hot  # np.ndarray[int], 形如 [K]


def random_sample(
    probs: torch.Tensor,
    generators: dict[int, torch.Generator],
) -> torch.Tensor:
    q = torch.empty_like(probs)
    # NOTE(woosuk): To batch-process the requests without their own seeds,
    # which is the common case, we first assume that every request does
    # not have its own seed. Then, we overwrite the values for the requests
    # that have their own seeds.
    if len(generators) != probs.shape[0]:
        q.exponential_()
    if generators:
        # TODO(woosuk): This can be slow because we handle each request
        # one by one. Optimize this.
        for i, generator in generators.items():
            q[i].exponential_(generator=generator)
    return probs.div_(q).argmax(dim=-1).view(-1)


'''
From vLLM
'''
def apply_top_k_only(
    logits: torch.Tensor,
    k: torch.Tensor,
) -> torch.Tensor:
    """
    Apply top-k mask to the logits.

    This implementation doesn't involve sorting the entire vocab.

    The logits tensor may be updated in-place.
    """
    no_top_k_mask = k == logits.shape[1]
    # Set non-top-k rows to 1 so that we can gather.
    k = k.masked_fill(no_top_k_mask, 1)
    max_top_k = k.max()
    # topk.values tensor has shape [batch_size, max_top_k].
    # Convert top k to 0-based index in range [0, max_top_k).
    k_index = k.sub_(1).unsqueeze(1)
    top_k_mask = logits.topk(max_top_k, dim=1).values.gather(1, k_index.long())
    # Handle non-topk rows.
    top_k_mask.masked_fill_(no_top_k_mask.unsqueeze(1), -float("inf"))
    logits.masked_fill_(logits < top_k_mask, -float("inf"))
    return logits
def apply_top_k_top_p(
    logits: torch.Tensor,
    generators: dict[int, torch.Generator],
    k: Optional[torch.Tensor],
    p: Optional[torch.Tensor],
) -> torch.Tensor:
    """Apply top-k and top-p masks to the logits.

    If a top-p is used, this function will sort the logits tensor,
    which can be slow for large batches.

    The logits tensor may be updated in-place.
    """
    if p is None:
        if k is None:
            return logits

        # Avoid sorting vocab for top-k only case.
        return apply_top_k_only(logits, k)

    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)

    if k is not None:
        # Apply top-k.
        top_k_mask = logits_sort.size(1) - k.to(torch.long)  # shape: B
        # Get all the top_k values.
        top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
        top_k_mask = logits_sort < top_k_mask
        logits_sort.masked_fill_(top_k_mask, -float("inf"))

    if p is not None:
        # Apply top-p.
        probs_sort = logits_sort.softmax(dim=-1)
        probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
        top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
        # at least one
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))

    # Re-sort the probabilities.
    logits = logits_sort.scatter(dim=-1, index=logits_idx, src=logits_sort)
    probs = logits.softmax(dim=-1, dtype=torch.float32)
    return random_sample(probs, generators)

def make_col_tensor_with_pad(
    x: list[list[T]],
    pad: T,
    dtype: torch.dtype,
    *,
    max_len: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    pin_memory: bool = False,
) -> torch.Tensor:
    np_dtype = TORCH_DTYPE_TO_NUMPY_DTYPE[dtype]
    if max_len is None:
        max_len = max(map(len, x), default=0)

    padded_x = np.full((max_len, len(x)), pad, dtype=np_dtype)

    for col_idx, row_data in enumerate(x):
        padded_x[:len(row_data), col_idx] = row_data

    tensor = torch.from_numpy(padded_x)
    return tensor

def make_last_elem_tensor(
    x: list[list[T]],
    pad: T,
    dtype: torch.dtype,
    *,
    device: Optional[Union[str, torch.device]] = None,
    pin_memory: bool = False,
) -> torch.Tensor:
    np_dtype = TORCH_DTYPE_TO_NUMPY_DTYPE[dtype]

    last_elems = np.array(
        [row[-1] if len(row) > 0 else pad for row in x],
        dtype=np_dtype
    )

    tensor = torch.from_numpy(last_elems)
    return tensor

class Sampler(nn.Module):

    def __init__(self):
        super().__init__()
        self.topk_topp_sampler = TopKTopPSampler()
        global matrix_cache
        self.max_batch = 512
        self.max_output = 8192
        self.max_vocab = 200000
        if sipipe.is_sampler:
            matrix_cache = sipipe_cache.TensorCache(8*1024*1024*1024, torch.float32)
            self.bin_counts = None
            self.ones = torch.ones(self.max_batch * self.max_output, dtype=torch.int64)
            self.empty = torch.empty(self.max_batch * self.max_vocab, dtype=torch.float32)
            self.bool = None
            self.q = None
        self.use_hot_vocab = False
        
        # K = 32768 # hot vocab size
        # self.hot_vocab = torch.as_tensor(random_hot_vocab(152064, K, 0), dtype=torch.long, device='cpu')
        # self.ori_vocab_size = 152064
        # self.global2hot = torch.full((self.ori_vocab_size+1,), -1, dtype=torch.int32, device='cpu')
        # self.global2hot[self.hot_vocab] = torch.arange(K, dtype=torch.int32, device='cpu')
        # self.use_hot_vocab = True
        
        self.hot_vocab = torch.tensor(torch.load('/root/freq_32768.pt'), dtype=torch.long, device='cpu')
        self.debugger = LogitsDebugger()
        self.step = -1


    '''
    Optimized version of apply_top_k_top_p.
    '''
    def random_sample(self,
        probs: torch.Tensor,
        generators: Dict[int, torch.Generator],
        top_k_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Randomly sample from probabilities, optionally using top-k indices.

        Args:
            probs: Probability tensor (full or top-k).
            generators: Dictionary mapping batch indices to random generators.
            top_k_indices: Optional tensor of top-k indices (shape: batch_size, max_k).

        Returns:
            Tensor of sampled indices (shape: batch_size).
        """
        batch_size = probs.shape[0]
        device = probs.device

        # Allocate q for exponential sampling
        # q = self.empty[:probs.numel()]
        # q = q.reshape(probs.shape)
        # q = matrix_cache.get(probs.shape)
        
        # Default: shared random seed for all batches
        # if len(generators) != batch_size:
        #     q.exponential_()
        
        if self.use_hot_vocab:
            q = torch.gather(self.q, 1, self.hot_vocab.unsqueeze(0).expand(self.q.size(0), -1))
        else:
            q = self.q           
        
        q =  torch.gather(q, 1, top_k_indices)
        
        # Apply custom generators for specified batches
        if generators:
            # Vectorize generator handling
            indices = list(generators.keys())
            batch_indices = torch.tensor(indices, device=device, dtype=torch.long)
            for i in indices:
                q[i].exponential_(generator=generators[i])
        
        # Gumbel-max trick: probs / q -> argmax
        sampled_indices = probs.div(q).argmax(dim=-1)
        print(q)
        
        # Map back to original indices if using top-k
        if top_k_indices is not None:
            sampled_indices = top_k_indices.gather(
                dim=-1, index=sampled_indices.unsqueeze(-1)
            ).squeeze(-1)
        # matrix_cache.put(q)
        
        return sampled_indices.view(-1)

    def apply_top_k_top_p(self,
        logits: torch.Tensor,
        generators: dict[int, torch.Generator],
        k: Optional[torch.Tensor] = None,
        p: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Apply top-k and/or top-p filtering to logits, returning logits and top-k data.

        Returns:
            - logits: Filtered logits with non-selected tokens set to -inf.
            - top_k_probs: Probabilities of top-k tokens (or None if k is None).
            - top_k_indices: Indices of top-k tokens (or None if k is None).
        """
        if k is None and p is None:
            return logits, None, None

        batch_size, vocab_size = logits.shape
        logits = logits.clone()

        if self.bool == None:
            self.bool = torch.ones((self.max_batch, logits.shape[1]), dtype=torch.bool)
        full_mask = self.bool[:logits.shape[0]]
        full_mask.fill_(True)
        top_k_probs = None
        top_k_indices = None

        if k is not None:
            k = k.to(torch.long).clamp(min=1, max=vocab_size)
            max_k = k.max().item()
            values, indices = torch.topk(logits, k=max_k, dim=-1, largest=True)
            
            # Mask tokens beyond each batch's k
            batch_indices = torch.arange(batch_size, device=logits.device)
            col_indices = torch.arange(max_k, device=logits.device)
            k_mask = col_indices[None, :] >= k[:, None]
            values[k_mask] = -float("inf")
            
            # Compute top-k probabilities
            top_k_probs = values.softmax(dim=-1, dtype=torch.float32)
            top_k_indices = indices
            
            # Update full_mask
            full_mask.scatter_(dim=-1, index=indices, value=False)

            if p is not None:
                sorted_probs, sorted_indices = top_k_probs.sort(dim=-1, descending=True)
                cum_probs = sorted_probs.cumsum(dim=-1)
                top_p_mask = cum_probs > p.unsqueeze(-1)
                top_p_mask[:, 0] = False
                
                # Map top-p mask to top-k indices
                selected_indices = indices.gather(dim=-1, index=sorted_indices)
                top_p_mask = top_p_mask.scatter(
                    dim=-1, index=sorted_indices, src=top_p_mask
                )
                full_mask.scatter_(dim=-1, index=selected_indices, src=top_p_mask)

        elif p is not None:
            probs = logits.softmax(dim=-1, dtype=torch.float32)
            sorted_probs, sorted_indices = probs.sort(dim=-1, descending=True)
            cum_probs = sorted_probs.cumsum(dim=-1)
            top_p_mask = cum_probs > p.unsqueeze(-1)
            top_p_mask[:, 0] = False
            full_mask.scatter_(dim=-1, index=sorted_indices, src=top_p_mask)

        logits[full_mask] = -float("inf")
        probs = top_k_probs if top_k_probs is not None else logits.softmax(dim=-1, dtype=torch.float32)
        return self.random_sample(probs, generators, top_k_indices)

    def forward(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> SamplerOutput:
        # NOTE(woosuk): Use the original logits (before any penalties or
        # temperature scaling) for the top-k logprobs.
        # This is different from the V0 sampler, which uses the logits that
        # is used for sampling (after penalties and temperature scaling).
        # TODO(rob): provide option for logprobs post sampling.
        # See https://vllm-dev.slack.com/archives/C07UUL8E61Z/p1735907856007919 # noqa: E501
        
        self.step += 1
        B, V = logits.shape                        
        self.q = torch.empty((B, V), device=logits.device, dtype=torch.float32)
        self.q.exponential_()   
        
        if self.use_hot_vocab:
            logits = torch.gather(logits, 1, self.hot_vocab.unsqueeze(0).expand(logits.size(0), -1))
        
        num_logprobs = sampling_metadata.max_num_logprobs
        if num_logprobs is not None:
            raw_logprobs = self.compute_logprobs(logits)

        # Use float32 for the logits.
        logits = logits.to(torch.float32)
        # Apply allowed token ids.
        logits = self.apply_allowed_token_ids(logits, sampling_metadata)
        # Apply bad words exclusion.
        logits = self.apply_bad_words(logits, sampling_metadata)
        # Apply logits bias.
        logits = self.apply_logits_bias(logits, sampling_metadata)
        # Apply penalties (e.g., min_tokens, freq_penalties).
        logits = self.apply_penalties(logits, sampling_metadata)
        
        # self.debugger.save_logits(logits, self.step, "input")
        
        # Sample the next token.
        sampled = self.sample(logits, sampling_metadata)
        # Convert sampled token ids to int64 (long) type to ensure compatibility
        # with subsequent operations that may use these values as indices.
        # This conversion is necessary because FlashInfer sampling operations
        # return int32 (while PyTorch argmax and topk return int64).
        sampled = sampled.long()

        # Gather the logprobs of the topk and sampled token (if requested).
        # Get logprobs and rank tensors (if requested)
        logprobs_tensors = None if num_logprobs is None else \
            self.gather_logprobs(raw_logprobs, num_logprobs, token_ids=sampled)

        # Use int32 to reduce the tensor size.
        sampled = sampled.to(torch.int32)
        # count_tokens_in_hot(sampled, self.hot_vocab)
        
        if self.use_hot_vocab == True:
            sampled = self.hot_vocab[sampled]
        

        # These are GPU tensors.
        sampler_output = SamplerOutput(
            # The sampled tokens are expanded to 2D tensor with shape
            # [num_requests, 1], where each row represents one generated
            # token per request.
            sampled_token_ids=sampled.unsqueeze(-1),
            logprobs_tensors=logprobs_tensors,
        )
        return sampler_output, logits

    def apply_temperature(
        self,
        logits: torch.Tensor,
        temp: torch.Tensor,
    ) -> torch.Tensor:
        # Use in-place division to avoid creating a new tensor.
        return logits.div_(temp.unsqueeze(dim=1))

    def greedy_sample(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.argmax(dim=-1).view(-1)

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        assert not (sampling_metadata.all_greedy and sampling_metadata.all_random), f"all_greedy={sampling_metadata.all_greedy}, all_random={sampling_metadata.all_random}, num_reqs={len(sampling_metadata.output_token_ids)}"
        if sampling_metadata.all_random:
            greedy_sampled = None
        else:
            greedy_sampled = self.greedy_sample(logits)
            if sampling_metadata.all_greedy:
                return greedy_sampled

        assert sampling_metadata.temperature is not None

        # Apply temperature. 0.9ms~2.5ms
        logits = self.apply_temperature(logits, sampling_metadata.temperature[sipipe.logits_start:sipipe.logits_end])

        # Apply min_p.
        if sampling_metadata.min_p is not None:
            logits = self.apply_min_p(logits, sampling_metadata.min_p[sipipe.logits_start:sipipe.logits_end])

        # Apply top_k and/or top_p. 5ms~7ms
        # random_sampled = apply_top_k_top_p(
        random_sampled = self.apply_top_k_top_p(
            logits,
            sampling_metadata.generators,
            sampling_metadata.top_k[sipipe.logits_start:sipipe.logits_end] if sampling_metadata.top_k is not None else None,
            sampling_metadata.top_p[sipipe.logits_start:sipipe.logits_end] if sampling_metadata.top_p is not None else None,
        )

        if greedy_sampled is None:
            return random_sampled

        sampled = torch.where(
            sampling_metadata.temperature[sipipe.logits_start:sipipe.logits_end] < _SAMPLING_EPS,
            greedy_sampled,
            random_sampled,
            out=greedy_sampled,  # Reuse tensor
        )
        return sampled

    def compute_logprobs(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.log_softmax(dim=-1, dtype=torch.float32)

    def gather_logprobs(
        self,
        logprobs: torch.Tensor,
        num_logprobs: int,
        token_ids: torch.Tensor,
    ) -> LogprobsTensors:
        """
        Gather logprobs for topk and sampled/prompt token.

        Args:
          logits: (num tokens) x (vocab) tensor
          num_logprobs: minimum number of logprobs to
                        retain per token
          token_ids: prompt tokens (if prompt logprobs)
                     or sampled tokens (if sampled
                     logprobs); 1D token ID tensor
                     with (num tokens) elements
                     Must be int64.

        Returns:
          Top-k int indices tensor, (num tokens) x (num_logprobs + 1)
          Top-k float logprobs tensor, (num tokens) x (num_logprobs + 1)
          Sampled token rank tensor, (num tokens)
        """
        assert token_ids.dtype == torch.int64
        # Find the topK values.
        topk_logprobs, topk_indices = torch.topk(logprobs,
                                                 num_logprobs,
                                                 dim=-1)

        # Get with the logprob of the prompt or sampled token.
        token_ids = token_ids.unsqueeze(-1)
        token_logprobs = logprobs.gather(-1, token_ids)

        # Compute the ranks of the actual token.
        token_ranks = (logprobs >= token_logprobs).sum(-1)

        # Concatenate together with the topk.
        indices = torch.cat((token_ids, topk_indices), dim=1)
        logprobs = torch.cat((token_logprobs, topk_logprobs), dim=1)

        # Use int32 to reduce the tensor size.
        indices = indices.to(torch.int32)

        return LogprobsTensors(indices, logprobs, token_ranks)

    def apply_penalties(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        if sampling_metadata.min_tokens:
            apply_min_token_penalties(logits,
                                      sampling_metadata.output_token_ids,
                                      sampling_metadata.min_tokens)
        if not sampling_metadata.no_penalties:
            assert sampling_metadata.prompt_token_ids is not None
            
            _, vocab_size = logits.shape
            # 0.1ms
            output_tokens_t = self.make_tensor_with_pad(
                sampling_metadata.output_token_ids[sipipe.logits_start:sipipe.logits_end],
                # Use the value of vocab_size as a pad since we don't have a
                # token_id of this value.
                pad=vocab_size,
                device=logits.device,
                dtype=torch.int64,
                pin_memory=False,
            )   
            
            prompt_tokens_tensor = sampling_metadata.prompt_token_ids[sipipe.logits_start:sipipe.logits_end]
            output_tokens_tensor = output_tokens_t
            
            num_seqs, vocab_size = logits.shape

            _, prompt_mask = self.get_token_bin_counts_and_mask(prompt_tokens_tensor,
                                                        vocab_size, num_seqs)
            output_bin_counts, output_mask = self.get_token_bin_counts_and_mask(
                output_tokens_tensor, vocab_size, num_seqs)
            

            if sipipe.sampling_params.repetition_penalty != 1.0:
                repetition_penalties = sampling_metadata.repetition_penalties[sipipe.logits_start:sipipe.logits_end]
                repetition_penalties = repetition_penalties.unsqueeze(dim=1).repeat(
                    1, vocab_size)
                penalties = torch.where(prompt_mask | output_mask, repetition_penalties, 1.0)
                scaling = torch.where(logits > 0, 1.0 / penalties, penalties)
                logits *= scaling
            # 0.6ms
            # We follow the definition in OpenAI API.
            # Refer to https://platform.openai.com/docs/api-reference/parameter-details
            # if sipipe.sampling_params.frequency_penalty != 0.0:
            #     frequency_penalties = sampling_metadata.frequency_penalties[sipipe.logits_start:sipipe.logits_end]
            #     logits -= frequency_penalties.unsqueeze(dim=1) * output_bin_counts
            # if sipipe.sampling_params.presence_penalty != 0.0:
            #     presence_penalties = sampling_metadata.presence_penalties[sipipe.logits_start:sipipe.logits_end]
            #     logits -= presence_penalties.unsqueeze(dim=1) * output_mask
    
        return logits

    def make_tensor_with_pad(self,
        x: list[list[T]],
        pad: T,
        dtype: torch.dtype,
        *,
        max_len: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        pin_memory: bool = False,
    ) -> torch.Tensor:
        np_dtype = TORCH_DTYPE_TO_NUMPY_DTYPE[dtype]
        if max_len is None:
            max_len = max(map(len, x), default=0)
        padded_x = np.full((len(x), max_len), pad, dtype=np_dtype)
        for ind, blocktb in enumerate(x):
            if len(blocktb) > len(padded_x):
                blocktb = blocktb[:max_len]
            padded_x[ind, :len(blocktb)] = blocktb

        tensor = torch.from_numpy(padded_x)

        return tensor

    def get_token_bin_counts_and_mask(self,
        tokens: torch.Tensor,
        vocab_size: int,
        num_seqs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Compute the bin counts for the tokens.
        # vocab_size + 1 for padding.
        if self.bin_counts == None:
            self.bin_counts = torch.zeros((self.max_batch, vocab_size + 1),
                                dtype=torch.long,
                                device=tokens.device)
        bin_counts = self.bin_counts[:num_seqs] 
        bin_counts.zero_()
        
        if self.use_hot_vocab == True:
            local = self.global2hot[tokens]
            valid = local >= 0   # 过滤 pad 与非热词
            safe_idx   = local.masked_fill(~valid, 0).long()
            weights    = valid.to(bin_counts.dtype)
            bin_counts.scatter_add_(1, safe_idx, weights)
        else:
            ones = self.ones[:tokens.numel()]
            ones = ones.reshape(tokens.shape)
            bin_counts.scatter_add_(1, tokens, ones)
        bin_counts = bin_counts[:, :vocab_size]
        mask = bin_counts > 0

        return bin_counts, mask

    def apply_min_p(
        self,
        logits: torch.Tensor,
        min_p: torch.Tensor,
    ) -> torch.Tensor:
        """
        Filters logits using adaptive probability thresholding.
        """
        # Convert logits to probability distribution
        probability_values = torch.nn.functional.softmax(logits, dim=-1)
        # Calculate maximum probabilities per sequence
        max_probabilities = torch.amax(probability_values,
                                       dim=-1,
                                       keepdim=True)
        # Reshape min_p for broadcasting
        adjusted_min_p = min_p.unsqueeze(1) * max_probabilities
        # Identify valid tokens using threshold comparison
        valid_token_mask = probability_values >= adjusted_min_p
        # Apply mask using boolean indexing
        logits[~valid_token_mask] = -float('inf')
        return logits

    def apply_logits_bias(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        # TODO(houseroad): this implementation is extremely inefficient.
        # One idea is implement this as a PyTorch C++ op, and we may
        # even optimize the logit_bias layout.
        for i, logit_bias in enumerate(sampling_metadata.logit_bias):
            if logit_bias:
                for token_id, bias in logit_bias.items():
                    logits[i, token_id] += bias
        return logits

    def apply_allowed_token_ids(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        if sampling_metadata.allowed_token_ids_mask is not None:
            logits.masked_fill_(sampling_metadata.allowed_token_ids_mask,
                                float("-inf"))
        return logits

    def apply_bad_words(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        if sampling_metadata.bad_words_token_ids:
            apply_bad_words(
                logits,
                sampling_metadata.bad_words_token_ids,
                sampling_metadata.output_token_ids,
            )
        return logits
    
class SiPipeSampler(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.max_batch  = 512
        self.max_output = 8192
        self.max_vocab  = 200000
        if sipipe.is_sampler:
            self.ones   = torch.ones(self.max_batch * self.max_output, dtype=torch.int64)
            self.empty  = torch.empty(self.max_batch * self.max_vocab, dtype=torch.float32)
            self.bool = torch.ones((self.max_batch, self.max_vocab), dtype=torch.bool)
            self.q = None
        self.step       = -1
        self.sm_cache   = []
        self.sm_view    = []
        self.repetition_penalties = None
        
        self.use_hot_vocab = False
        
        K = 32768 # hot vocab size
        self.hot_vocab = torch.tensor(torch.load('/root/freq_32768.pt'), dtype=torch.long, device='cpu')
        self.hot_vocab = torch.tensor(torch.load('/root/rand_32768.pt'), dtype=torch.long, device='cpu')
        self.hot_vocab = torch.tensor(torch.load('/root/top_32768.pt'), dtype=torch.long, device='cpu')
        self.ori_vocab_size = 152064
        self.global2hot = torch.full((self.ori_vocab_size+1,), -1, dtype=torch.int32, device='cpu')
        self.global2hot[self.hot_vocab] = torch.arange(K, dtype=torch.int32, device='cpu')
        self.use_hot_vocab = True
        
        self.debugger = LogitsDebugger()

    def init_cache(self, repetition, frequency, presence, concurrent_batch, dev="cpu"):
        # Pre-allocate penalty tensors with default values to avoid expensive dynamic memory allocation.
        # In most cases, these cached values can be used directly.
        # For fine-grained control, users can still modify these tensors dynamically in-place.
        self.repetition_penalties = torch.full((1, self.max_batch*self.max_vocab), repetition, dtype=torch.float, device=dev) if repetition != 1.0 else None
        # self.frequency_penalties  = torch.full(self.max_batch*self.max_vocab, frequency,  torch.float, device=dev) if frequency  != 0.0 else None
        # self.presence_penalties   = torch.full(self.max_batch*self.max_vocab, presence,   torch.float, device=dev) if presence   != 0.0 else None

        # concurrent_batch = max(2 * concurrent_batch, 8)
        self.sm_cache = [] # cache for sampling metadata
        for _ in range(concurrent_batch):
            output_token_ids = torch.empty(self.max_batch * self.max_output, device=dev, dtype=torch.int64)
            prompt_bins_buf  = torch.empty(self.max_batch * self.max_vocab,  device=dev, dtype=torch.long)
            output_bins_buf  = torch.empty(self.max_batch * self.max_vocab,  device=dev, dtype=torch.long)
            prompt_mask_buf  = torch.empty(self.max_batch * self.max_vocab,  device=dev, dtype=torch.bool)
            output_mask_buf  = torch.empty(self.max_batch * self.max_vocab,  device=dev, dtype=torch.bool)
            self.sm_cache.append((
                output_token_ids,
                prompt_bins_buf,
                output_bins_buf,
                prompt_mask_buf,
                output_mask_buf,
                None, None, None, None
            ))
            self.sm_view.append((None, False))
            
    def get_cache(self, idx):
        return self.sm_view[idx % len(self.sm_cache)][0], self.sm_cache[idx % len(self.sm_cache)]
    
    def set_curr(self, idx, output_token_ids, changed):
        self.sm_view[idx % len(self.sm_view)] = (output_token_ids, changed)
        
    def advance(self):
        self.step = self.step + 1

    def forward(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> SamplerOutput:
        self.step = self.step + 1
        
        # NOTE(woosuk): Use the original logits (before any penalties or
        # temperature scaling) for the top-k logprobs.
        # This is different from the V0 sampler, which uses the logits that
        # is used for sampling (after penalties and temperature scaling).
        # TODO(rob): provide option for logprobs post sampling.
        # See https://vllm-dev.slack.com/archives/C07UUL8E61Z/p1735907856007919 # noqa: E501
        
        # if logits.shape[1] == 3:
        #     self.debugger.save_logits(logits, self.step, "input")
        
        start = time.perf_counter()
        
        V, B = logits.shape                        
        self.q = torch.empty((B, V), device=logits.device, dtype=torch.float32)
        self.q.exponential_()   
        
        if self.use_hot_vocab == True:
            logits_t = torch.index_select(logits, 0, self.hot_vocab)
        else:
            logits_t = logits
        
        num_logprobs = sampling_metadata.max_num_logprobs
        if num_logprobs is not None:
            raw_logprobs = self.compute_logprobs(logits_t)

        # Use float32 for the logits.
        logits_t = logits_t.to(torch.float32)
        # Apply allowed token ids.
        logits_t = self.apply_allowed_token_ids(logits_t, sampling_metadata)
        # Apply bad words exclusion.
        logits_t = self.apply_bad_words(logits_t, sampling_metadata)
        # Apply logits bias.
        logits_t = self.apply_logits_bias(logits_t, sampling_metadata)
        tt = time.perf_counter()
        # Apply penalties (e.g., min_tokens, freq_penalties).
        logits_t = self.apply_penalties(logits_t, sampling_metadata)
        
        t0 = time.perf_counter()
        
        logits_t = logits_t.transpose(0, 1).contiguous()
        
        t1 = time.perf_counter()
        
        # self.debugger.diff_logits(logits_t, self.step+1, "input")
        
        # Sample the next token.
        sampled = self.sample(logits_t, sampling_metadata)
        
        t2 = time.perf_counter()
        
        # Convert sampled token ids to int64 (long) type to ensure compatibility
        # with subsequent operations that may use these values as indices.
        # This conversion is necessary because FlashInfer sampling operations
        # return int32 (while PyTorch argmax and topk return int64).
        sampled = sampled.long()
        if self.use_hot_vocab == True:
            sampled = self.hot_vocab[sampled]

        # Gather the logprobs of the topk and sampled token (if requested).
        # Get logprobs and rank tensors (if requested)
        logprobs_tensors = None if num_logprobs is None else \
            self.gather_logprobs(raw_logprobs, num_logprobs, token_ids=sampled)

        # Use int32 to reduce the tensor size.
        sampled = sampled.to(torch.int32)
        # count_tokens_in_hot(sampled, self.hot_vocab)

        # These are GPU tensors.
        sampler_output = SamplerOutput(
            # The sampled tokens are expanded to 2D tensor with shape
            # [num_requests, 1], where each row represents one generated
            # token per request.
            sampled_token_ids=sampled.unsqueeze(-1),
            logprobs_tensors=logprobs_tensors,
        )
        
        end = time.perf_counter()
        # print("forward time of sampler: ", t0-start, t1-t0, t2-t1, end-t2, end-start)
        return sampler_output, logits_t
    
    def score(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> SamplerOutput:
        # NOTE(woosuk): Use the original logits (before any penalties or
        # temperature scaling) for the top-k logprobs.
        # This is different from the V0 sampler, which uses the logits that
        # is used for sampling (after penalties and temperature scaling).
        # TODO(rob): provide option for logprobs post sampling.
        # See https://vllm-dev.slack.com/archives/C07UUL8E61Z/p1735907856007919 # noqa: E501
        
        start = time.perf_counter()
        
        self.use_hot_vocab = False # full logits validation
        
        num_logprobs = sampling_metadata.max_num_logprobs
        if num_logprobs is not None:
            raw_logprobs = self.compute_logprobs(logits)

        # Use float32 for the logits.
        logits = logits.to(torch.float32)
        # Apply allowed token ids.
        logits = self.apply_allowed_token_ids(logits, sampling_metadata)
        # Apply bad words exclusion.
        logits = self.apply_bad_words(logits, sampling_metadata)
        # Apply logits bias.
        logits = self.apply_logits_bias(logits, sampling_metadata)
        tt = time.perf_counter()
        # Apply penalties (e.g., min_tokens, freq_penalties).
        logits = self.apply_penalties(logits, sampling_metadata)
        
        t0 = time.perf_counter()
        
        logits = logits.transpose(0, 1).contiguous()
        
        t1 = time.perf_counter()
        
        # Sample the next token.
        sampled = self.sample(logits, sampling_metadata)
        
        t2 = time.perf_counter()
        
        # Convert sampled token ids to int64 (long) type to ensure compatibility
        # with subsequent operations that may use these values as indices.
        # This conversion is necessary because FlashInfer sampling operations
        # return int32 (while PyTorch argmax and topk return int64).
        sampled = sampled.long()

        # Gather the logprobs of the topk and sampled token (if requested).
        # Get logprobs and rank tensors (if requested)
        logprobs_tensors = None if num_logprobs is None else \
            self.gather_logprobs(raw_logprobs, num_logprobs, token_ids=sampled)

        # Use int32 to reduce the tensor size.
        sampled = sampled.to(torch.int32)

        # These are GPU tensors.
        sampler_output = SamplerOutput(
            # The sampled tokens are expanded to 2D tensor with shape
            # [num_requests, 1], where each row represents one generated
            # token per request.
            sampled_token_ids=sampled.unsqueeze(-1),
            logprobs_tensors=logprobs_tensors,
        )
        
        self.use_hot_vocab = True
        
        end = time.perf_counter()
        # print("forward time of scorer: ", t0-start, t1-t0, t2-t1, end-t2, end-start)
        
        return sampler_output, logits

    def apply_temperature(
        self,
        logits: torch.Tensor,
        temp: torch.Tensor,
    ) -> torch.Tensor:
        # Use in-place division to avoid creating a new tensor.
        return logits.div_(temp.unsqueeze(dim=1))

    def greedy_sample(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.argmax(dim=-1).view(-1)

    def apply_top_k_only(self,
        logits: torch.Tensor,  # [vocab_size, batch_size]
        k: torch.Tensor       # [1, batch_size]
    ) -> torch.Tensor:
        """
        Apply top-k mask to the logits.

        logits shape: [vocab_size, batch_size]
        k shape: [1, batch_size], each value is top-k for corresponding batch.

        This implementation avoids sorting the entire vocab.

        logits updated in-place.
        """
        vocab_size, batch_size = logits.shape
        no_top_k_mask = k == vocab_size
        k = k.masked_fill(no_top_k_mask, 1)
        max_top_k = k.max().item()
        topk_vals, _ = logits.topk(max_top_k, dim=0, largest=True)
        k_index = (k - 1).long()
        kth_values = topk_vals.gather(0, k_index.unsqueeze(0))
        kth_values.masked_fill_(no_top_k_mask, float('-inf'))
        mask = logits < kth_values.expand_as(logits)
        logits.masked_fill_(mask, float('-inf'))

        return logits

    def apply_min_p(
        self,
        logits: torch.Tensor,
        min_p: torch.Tensor,
    ) -> torch.Tensor:
        """
        Filters logits using adaptive probability thresholding.
        """
        # Convert logits to probability distribution
        probability_values = torch.nn.functional.softmax(logits, dim=-1)
        # Calculate maximum probabilities per sequence
        max_probabilities = torch.amax(probability_values,
                                       dim=-1,
                                       keepdim=True)
        # Reshape min_p for broadcasting
        adjusted_min_p = min_p.unsqueeze(1) * max_probabilities
        # Identify valid tokens using threshold comparison
        valid_token_mask = probability_values >= adjusted_min_p
        # Apply mask using boolean indexing
        logits[~valid_token_mask] = -float('inf')
        return logits

    '''
    Optimized version of apply_top_k_top_p.
    '''
    def random_sample(self,
        probs: torch.Tensor,
        generators: Dict[int, torch.Generator],
        top_k_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Randomly sample from probabilities, optionally using top-k indices.

        Args:
            probs: Probability tensor (full or top-k).
            generators: Dictionary mapping batch indices to random generators.
            top_k_indices: Optional tensor of top-k indices (shape: batch_size, max_k).

        Returns:
            Tensor of sampled indices (shape: batch_size).
        """
        batch_size = probs.shape[0]
        device = probs.device

        # Allocate q for exponential sampling
        # q = self.empty[:probs.numel()]
        # q = q.reshape(probs.shape)
        
        # Default: shared random seed for all batches
        # if len(generators) != batch_size:
        #     q.exponential_()
        
        # Apply custom generators for specified batches
        # if generators:
        #     # Vectorize generator handling
        #     indices = list(generators.keys())
        #     batch_indices = torch.tensor(indices, device=device, dtype=torch.long)
        #     for i in indices:
        #         q[i].exponential_(generator=generators[i])
                
        if self.use_hot_vocab:
            q = torch.gather(self.q, 1, self.hot_vocab.unsqueeze(0).expand(self.q.size(0), -1))
        else:
            q = self.q           
        
        q =  torch.gather(q, 1, top_k_indices)
        
        # Gumbel-max trick: probs / q -> argmax
        sampled_indices = probs.div(q).argmax(dim=-1)
        
        # Map back to original indices if using top-k
        if top_k_indices is not None:
            sampled_indices = top_k_indices.gather(
                dim=-1, index=sampled_indices.unsqueeze(-1)
            ).squeeze(-1)
        # matrix_cache.put(q)
        
        return sampled_indices.view(-1)

    def apply_top_k_top_p(self,
        logits: torch.Tensor,
        generators: dict[int, torch.Generator],
        k: Optional[torch.Tensor] = None,
        p: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Apply top-k and/or top-p filtering to logits, returning logits and top-k data.

        Returns:
            - logits: Filtered logits with non-selected tokens set to -inf.
            - top_k_probs: Probabilities of top-k tokens (or None if k is None).
            - top_k_indices: Indices of top-k tokens (or None if k is None).
        """
        if k is None and p is None:
            return logits, None, None

        batch_size, vocab_size = logits.shape
        logits = logits.clone()

        full_mask = self.bool[:logits.size(0), :logits.size(1)]
        full_mask.fill_(True)
        top_k_probs = None
        top_k_indices = None

        if k is not None:
            k = k.to(torch.long).clamp(min=1, max=vocab_size)
            max_k = k.max().item()
            values, indices = torch.topk(logits, k=max_k, dim=-1, largest=True)
            
            # Mask tokens beyond each batch's k
            batch_indices = torch.arange(batch_size, device=logits.device)
            col_indices = torch.arange(max_k, device=logits.device)
            k_mask = col_indices[None, :] >= k[:, None]
            values[k_mask] = -float("inf")
            
            # Compute top-k probabilities
            top_k_probs = values.softmax(dim=-1, dtype=torch.float32)
            top_k_indices = indices
            
            # Update full_mask
            full_mask.scatter_(dim=-1, index=indices, value=False)

            if p is not None:
                sorted_probs, sorted_indices = top_k_probs.sort(dim=-1, descending=True)
                cum_probs = sorted_probs.cumsum(dim=-1)
                top_p_mask = cum_probs > p.unsqueeze(-1)
                top_p_mask[:, 0] = False
                
                # Map top-p mask to top-k indices
                selected_indices = indices.gather(dim=-1, index=sorted_indices)
                top_p_mask = top_p_mask.scatter(
                    dim=-1, index=sorted_indices, src=top_p_mask
                )
                full_mask.scatter_(dim=-1, index=selected_indices, src=top_p_mask)

        elif p is not None:
            probs = logits.softmax(dim=-1, dtype=torch.float32)
            sorted_probs, sorted_indices = probs.sort(dim=-1, descending=True)
            cum_probs = sorted_probs.cumsum(dim=-1)
            top_p_mask = cum_probs > p.unsqueeze(-1)
            top_p_mask[:, 0] = False
            full_mask.scatter_(dim=-1, index=sorted_indices, src=top_p_mask)

        logits[full_mask] = -float("inf")
        probs = top_k_probs if top_k_probs is not None else logits.softmax(dim=-1, dtype=torch.float32)
        return self.random_sample(probs, generators, top_k_indices)

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        assert not (sampling_metadata.all_greedy and sampling_metadata.all_random), f"all_greedy={sampling_metadata.all_greedy}, all_random={sampling_metadata.all_random}, num_reqs={len(sampling_metadata.output_token_ids)}"
        if sampling_metadata.all_random:
            greedy_sampled = None
        else:
            greedy_sampled = self.greedy_sample(logits)
            if sampling_metadata.all_greedy:
                return greedy_sampled

        assert sampling_metadata.temperature is not None

        # Apply temperature.
        logits = self.apply_temperature(logits, sampling_metadata.temperature[sipipe.logits_start:sipipe.logits_end])

        # Apply min_p.
        if sampling_metadata.min_p is not None:
            logits = self.apply_min_p(logits, sampling_metadata.min_p[sipipe.logits_start:sipipe.logits_end])

        # Apply top_k and/or top_p.
        # random_sampled = apply_top_k_top_p(
        random_sampled = self.apply_top_k_top_p(
            logits,
            sampling_metadata.generators,
            sampling_metadata.top_k[sipipe.logits_start:sipipe.logits_end] if sampling_metadata.top_k is not None else None,
            sampling_metadata.top_p[sipipe.logits_start:sipipe.logits_end] if sampling_metadata.top_p is not None else None,
        )

        if greedy_sampled is None:
            return random_sampled

        sampled = torch.where(
            sampling_metadata.temperature[sipipe.logits_start:sipipe.logits_end] < _SAMPLING_EPS,
            greedy_sampled,
            random_sampled,
            out=greedy_sampled,  # Reuse tensor
        )
        return sampled

    def compute_logprobs(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.log_softmax(dim=0, dtype=torch.float32)

    def apply_min_token_penalties(self,
            logits: torch.Tensor, output_token_ids: list[list[int]],
            min_tokens: dict[int, tuple[int, set[int]]]) -> None:
        """
        Applies minimum token penalty by setting the logits of the stop tokens
        to -inf. (For logits shape [vocab_size, batch_size])
        """
        min_tokens_logits_to_penalize: list[tuple[int, int]] = []
        for index, (min_token, stop_token_ids) in min_tokens.items():
            if len(output_token_ids[index]) < min_token:
                for stop_token_id in stop_token_ids:
                    min_tokens_logits_to_penalize.append((stop_token_id, index))
        if min_tokens_logits_to_penalize:
            logits[tuple(zip(*min_tokens_logits_to_penalize))] = -float("inf")

    def get_token_bin_counts_and_mask(self,
        bin_counts_buffer, mask_buffer, tokens, bins, mask,
        vocab_size: int, delta_update=False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bins = bin_counts_buffer[:tokens.shape[1] * (vocab_size+1)].reshape(vocab_size+1, -1) 
        mask = mask_buffer[:tokens.shape[1] * vocab_size].reshape(vocab_size, -1) 
        if delta_update == False:
            bins.zero_()
            mask.zero_()
            
        if self.use_hot_vocab == True:
            local = self.global2hot[tokens]
            valid = local >= 0   # 过滤 pad 与非热词
            safe_idx   = local.masked_fill(~valid, 0).long()
            weights    = valid.to(bins.dtype)
            bins.scatter_add_(0, safe_idx, weights)
        else:
            ones = self.ones[:tokens.numel()].reshape(tokens.shape[0], tokens.shape[1])
            bins.scatter_add_(0, tokens, ones)
        bins = bins[:vocab_size, :]
        if delta_update == False:
            mask.masked_fill_(bins>0, True)
        else:
            if self.use_hot_vocab == True:
                rows = self.global2hot[tokens[0]]
                valid0  = (rows >= 0)
                if valid0.any():
                    row_indices = rows[valid0]                      
                    col_indices = torch.arange(rows.shape[0])[valid0]
                    mask[row_indices, col_indices] = True
            else:
                row_indices = tokens[0]
                col_indices = torch.arange(tokens.shape[0])
                mask[row_indices, col_indices] = True
        return bins, mask

    def apply_penalties(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        start = time.perf_counter()
        smc = self.sm_cache[self.step % len(self.sm_cache)]
        smv = self.sm_view[self.step % len(self.sm_view)]
        if sampling_metadata.min_tokens:
            self.apply_min_token_penalties(logits,
                                      smv[0],
                                      sampling_metadata.min_tokens)

        if not sampling_metadata.no_penalties:
            assert sampling_metadata.prompt_token_ids is not None
            
            vocab_size, num_seqs = logits.shape
            prompt_tensor = sampling_metadata.prompt_token_ids[:, sipipe.logits_start:sipipe.logits_end]
            output_tensor = smv[0][:, sipipe.logits_start:sipipe.logits_end]
            
            smc = self.sm_cache[self.step % len(self.sm_cache)]
            prompt_bins_buf = smc[1]
            output_bins_buf = smc[2]
            prompt_mask_buf = smc[3]
            output_mask_buf = smc[4]
            prompt_bins, output_bins, prompt_mask, output_mask = smc[5], smc[6], smc[7], smc[8]
            

            batch_changed = smv[1]
            if batch_changed == True:
                prompt_bins, prompt_mask = self.get_token_bin_counts_and_mask(
                    prompt_bins_buf, prompt_mask_buf, prompt_tensor, 
                    prompt_bins, prompt_mask, vocab_size
                )
                output_bins, output_mask = self.get_token_bin_counts_and_mask(
                    output_bins_buf, output_mask_buf, output_tensor,
                    output_bins, output_mask, vocab_size
                )
            else:
                output_bins, output_mask = self.get_token_bin_counts_and_mask(
                    output_bins_buf, output_mask_buf, output_tensor, 
                    output_bins, output_mask, vocab_size, True
                )
            smc = (smc[0], smc[1], smc[2], smc[3], smc[4], prompt_bins, output_bins, prompt_mask, output_mask)
            self.sm_cache[self.step % len(self.sm_cache)] = smc
            
            if sipipe.sampling_params.repetition_penalty != 1.0:
                repetition_penalties = self.repetition_penalties[:, :logits.numel()].reshape(logits.shape)
                penalties = torch.where(prompt_mask | output_mask, repetition_penalties, 1.0)
                scaling = torch.where(logits > 0, 1.0 / penalties, penalties)
                logits *= scaling

            # We follow the definition in OpenAI API.
            # Refer to https://platform.openai.com/docs/api-reference/parameter-details
            if sipipe.sampling_params.frequency_penalty != 0.0:
                frequency_penalties = sampling_metadata.frequency_penalties[sipipe.logits_start:sipipe.logits_end]
                # print(self.use_hot_vocab, self.step, frequency_penalties.unsqueeze(dim=0).shape, output_bins.shape)
                logits -= frequency_penalties.unsqueeze(dim=0) * output_bins
            if sipipe.sampling_params.presence_penalty != 0.0:
                presence_penalties = sampling_metadata.presence_penalties[sipipe.logits_start:sipipe.logits_end]
                logits -= presence_penalties.unsqueeze(dim=0) * output_mask
                
                
        end = time.perf_counter()

        # print("penalty time of sampler: ", t0-start, t1-t0, t2-t1, end-t2, end-start)
        # print("penalty time of sampler: ", end-start)

        return logits

    def apply_logits_bias(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        # TODO(houseroad): this implementation is extremely inefficient.
        # One idea is implement this as a PyTorch C++ op, and we may
        # even optimize the logit_bias layout.
        for i, logit_bias in enumerate(sampling_metadata.logit_bias):
            if logit_bias:
                for token_id, bias in logit_bias.items():
                    logits[token_id, i] += bias
        return logits

    def apply_allowed_token_ids(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        if sampling_metadata.allowed_token_ids_mask is not None:
            # TODO: implement a row-wise mask for sipipe
            raise RuntimeError("Support for `apply_allow_token_ids` is not yet implemented. This feature will be available in an upcoming release.")
            logits.masked_fill_(sampling_metadata.allowed_token_ids_mask,
                                float("-inf"))
        return logits

    def apply_bad_words(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        if sampling_metadata.bad_words_token_ids:
            # TODO: implement a row-wise mask for sipipe
            raise RuntimeError("Support for `apply_bad_words` is not yet implemented. This feature will be available in an upcoming release.")
            apply_bad_words(
                logits,
                sampling_metadata.bad_words_token_ids,
                sampling_metadata.output_token_ids,
            )
        return logits

def load_sampler(vllm_config, row_wise=True):
    from vllm.model_executor.layers.sampler import get_sampler
    logger.info(f"{CO_GREEN}Loading sampler and logits processor on CPU ...{CO_RESET}")
    sampler = Sampler() if row_wise == True else SiPipeSampler()
    # config = self.vllm_config.model_config.hf_config
    # lora_config = self.vllm_config.lora_config
    # quant_config = self.vllm_config.quant_config
    # self.unpadded_vocab_size = config.vocab_size
    # if self.vllm_config.lora_config is not None:
    #     raise RuntimeError("Please pass lora_extra_vocab_size to the LogitsProcessor")
    # self.logits_processor = LogitsProcessor(config.vocab_size)
    # self.lm_head = None
    model_config = vllm_config.model_config
    # model_class, _ = get_model_architecture(model_config)
    torch.set_default_dtype(model_config.dtype)
    # if hash(model_class) == hash(MixtralForCausalLM):
    #     self.lm_head = ParallelLMHead(
    #         self.unpadded_vocab_size,
    #         config.hidden_size,
    #         org_num_embeddings=config.vocab_size,
    #         padding_size=DEFAULT_VOCAB_PADDING_SIZE
    #         # We need bigger padding if using lora for kernel
    #         # compatibility
    #         if not lora_config else lora_config.lora_vocab_padding_size,
    #         quant_config=quant_config,
    #     )
    #     # self.bench_lmhead(self.lm_head)
    # elif hash(model_class) == hash(DeepseekV2ForCausalLM) or hash(model_class) == hash(DeepseekV3ForCausalLM):
    #     self.lm_head = ParallelLMHead(config.vocab_size,
    #                             config.hidden_size,
    #                             quant_config=quant_config)
    # else:
    #     raise RuntimeError("Model not supported yet")
    return sampler, None, None