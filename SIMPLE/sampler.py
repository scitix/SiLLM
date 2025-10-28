# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A layer that samples the next tokens from the model's outputs."""

import torch
import torch.nn as nn

from vllm.utils import async_tensor_h2d, is_pin_memory_available
from vllm.v1.outputs import LogprobsTensors, SamplerOutput
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.ops.bad_words import apply_bad_words
from vllm.v1.sample.ops.penalties import (apply_all_penalties,
                                          apply_min_token_penalties)
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler

_SAMPLING_EPS = 1e-5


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
                    ref_path: str | Path,
                    indices: List[Coord],
                    print_detail: bool = True):
        """
        logits   : 当前张量（可在 GPU / 半精度）
        ref_path : .pt 文件（save_logits 保存的）
        indices  : 需要对比的位置；可以是
                   • 多维坐标 tuple, e.g. (0, 1234) for [B,V] 形状
                   • 扁平 int  index  (内部 view(-1) 再取)
        """
        ref = torch.load(ref_path)["logits"]
        if logits.shape != ref.shape:
            raise ValueError(f"shape mismatch: cur {logits.shape} vs ref {ref.shape}")

        cur  = logits.detach().cpu().float()
        ref  = ref.float()

        diffs = {}
        for idx in indices:
            if isinstance(idx, int):
                diff = (cur.view(-1)[idx] - ref.view(-1)[idx]).item()
            else:  # tuple 坐标
                diff = (cur[idx] - ref[idx]).item()
            diffs[idx] = diff
            if print_detail:
                print(f"idx={idx}:  cur={cur[idx].item():+.6f}, "
                      f"ref={ref[idx].item():+.6f},  diff={diff:+.6f}")

        if print_detail:
            max_abs = max(abs(v) for v in diffs.values())
            print(f"[LogitsDebugger] max |diff| = {max_abs:.6f}")

        return diffs
    


class Sampler(nn.Module):

    def __init__(self):
        super().__init__()
        self.topk_topp_sampler = TopKTopPSampler()
        self.pin_memory = is_pin_memory_available()
        self.debugger = LogitsDebugger()
        self.step = 0
        # self.hot_vocab = torch.tensor(torch.load('/root/freq_32768.pt'), dtype=torch.long, device='cpu')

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
        
        topk_probs(logits)
        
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

        # These are GPU tensors.
        sampler_output = SamplerOutput(
            # The sampled tokens are expanded to 2D tensor with shape
            # [num_requests, 1], where each row represents one generated
            # token per request.
            sampled_token_ids=sampled.unsqueeze(-1),
            logprobs_tensors=logprobs_tensors,
        )
        return sampler_output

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
        """Sample logits based on sampling metadata.

        The various logits processing functions called in this method
        may update the logits tensor in-place.
        """

        assert not (sampling_metadata.all_greedy
                    and sampling_metadata.all_random)
        if sampling_metadata.all_random:
            greedy_sampled = None
        else:
            greedy_sampled = self.greedy_sample(logits)
            if sampling_metadata.all_greedy:
                return greedy_sampled

        assert sampling_metadata.temperature is not None

        # Apply temperature.
        logits = self.apply_temperature(logits, sampling_metadata.temperature)

        # Apply min_p.
        if sampling_metadata.min_p is not None:
            logits = self.apply_min_p(logits, sampling_metadata.min_p)

        # Apply top_k and/or top_p.
        random_sampled = self.topk_topp_sampler(
            logits,
            sampling_metadata.generators,
            sampling_metadata.top_k,
            sampling_metadata.top_p,
        )

        if greedy_sampled is None:
            return random_sampled

        sampled = torch.where(
            sampling_metadata.temperature < _SAMPLING_EPS,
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
          logprobs: (num tokens) x (vocab) tensor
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
            logits = apply_all_penalties(
                logits,
                sampling_metadata.prompt_token_ids,
                sampling_metadata.presence_penalties,
                sampling_metadata.frequency_penalties,
                sampling_metadata.repetition_penalties,
                sampling_metadata.output_token_ids,
            )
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

    def apply_logits_bias(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        # TODO(houseroad): this implementation is extremely inefficient.
        # One idea is implement this as a PyTorch C++ op, and we may
        # even optimize the logit_bias layout.

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        # Get vocabulary size from logits
        vocab_size = logits.shape[-1]

        for i, logit_bias in enumerate(sampling_metadata.logit_bias):
            if logit_bias:
                for token_id, bias in logit_bias.items():
                    # Check token_id bounds to ensure within vocabulary
                    if token_id < 0 or token_id >= vocab_size:
                        raise ValueError(
                            f"token_id {token_id} in logit_bias contains "
                            f"out-of-vocab token id. Vocabulary size: "
                            f"{vocab_size}")
                    rows.append(i)
                    cols.append(token_id)
                    vals.append(bias)

        if rows:
            indices = async_tensor_h2d([rows, cols], torch.int64,
                                       logits.device, self.pin_memory)
            values = async_tensor_h2d(vals, torch.float, logits.device,
                                      self.pin_memory)
            logits.index_put_(tuple(indices), values=values, accumulate=True)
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
