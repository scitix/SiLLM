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

from typing import Tuple
from vllm.utils import TORCH_DTYPE_TO_NUMPY_DTYPE 


T = TypeVar("T")
U = TypeVar("U")

matrix_cache = None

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
        q = self.empty[:probs.numel()]
        q = q.reshape(probs.shape)
        # q = matrix_cache.get(probs.shape)
        
        # Default: shared random seed for all batches
        if len(generators) != batch_size:
            q.exponential_()
        
        # Apply custom generators for specified batches
        if generators:
            # Vectorize generator handling
            indices = list(generators.keys())
            batch_indices = torch.tensor(indices, device=device, dtype=torch.long)
            for i in indices:
                q[i].exponential_(generator=generators[i])
        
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
                logits[logits > 0] /= torch.where(prompt_mask | output_mask,
                                                repetition_penalties, 1.0)[logits > 0]
                logits[logits <= 0] *= torch.where(prompt_mask | output_mask,
                                                repetition_penalties, 1.0)[logits <= 0]
            # 0.6ms
            # We follow the definition in OpenAI API.
            # Refer to https://platform.openai.com/docs/api-reference/parameter-details
            if sipipe.sampling_params.frequency_penalty != 0.0:
                frequency_penalties = sampling_metadata.frequency_penalties[sipipe.logits_start:sipipe.logits_end]
                logits -= frequency_penalties.unsqueeze(dim=1) * output_bin_counts
            if sipipe.sampling_params.presence_penalty != 0.0:
                presence_penalties = sampling_metadata.presence_penalties[sipipe.logits_start:sipipe.logits_end]
                logits -= presence_penalties.unsqueeze(dim=1) * output_mask
    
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
        self.step       = -1
        self.sm_cache   = []
        self.sm_view    = []
        self.repetition_penalties = None

    def init_cache(self, repetition, frequency, presence, concurrent_batch, dev="cpu"):
        # Pre-allocate penalty tensors with default values to avoid expensive dynamic memory allocation.
        # In most cases, these cached values can be used directly.
        # For fine-grained control, users can still modify these tensors dynamically in-place.
        self.repetition_penalties = torch.full((1, self.max_batch*self.max_vocab), repetition, dtype=torch.float, device=dev) if repetition != 1.0 else None
        # self.frequency_penalties  = torch.full(self.max_batch*self.max_vocab, frequency,  torch.float, device=dev) if frequency  != 0.0 else None
        # self.presence_penalties   = torch.full(self.max_batch*self.max_vocab, presence,   torch.float, device=dev) if presence   != 0.0 else None

        concurrent_batch = max(2 * concurrent_batch, 8)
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
        return logits.div_(temp.unsqueeze(dim=0))

    def greedy_sample(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.argmax(dim=0).view(-1)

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
        probability_values = torch.nn.functional.softmax(logits, dim=0)
        # Calculate maximum probabilities per sequence
        max_probabilities = torch.amax(probability_values,
                                       dim=0,
                                       keepdim=True)
        # Reshape min_p for broadcasting
        adjusted_min_p = min_p * max_probabilities
        # Identify valid tokens using threshold comparison
        valid_token_mask = probability_values >= adjusted_min_p
        # Apply mask using boolean indexing
        logits[~valid_token_mask] = -float('inf')
        return logits

    def apply_top_k_top_p(self,
        logits: torch.Tensor,  # [vocab_size, batch_size]
        generators: dict[int, torch.Generator],
        k: Optional[torch.Tensor],  # [1, batch_size] or None
        p: Optional[torch.Tensor],  # [1, batch_size] or None
    ) -> torch.Tensor:
        """
        Apply top-k and top-p masks to logits.

        logits shape: [vocab_size, batch_size]
        k, p shape: [1, batch_size]

        logits updated in-place.
        """
        vocab_size, batch_size = logits.shape

        if p is None:
            if k is None:
                return logits
            return self.apply_top_k_only(logits, k)

        # Sort logits ascending along vocab dim (dim=0)
        logits_sort, logits_idx = logits.sort(dim=0, descending=False)  # [vocab_size, batch_size]

        if k is not None:
            # top_k_mask: threshold index per batch to mask below this value
            # Convert k from count to zero-based index from the bottom
            top_k_mask_idx = vocab_size - k.to(torch.long)  # [1, batch_size]
            top_k_mask_idx = top_k_mask_idx.view(-1)

            # Gather threshold values for masking, shape [batch_size]
            threshold_values = logits_sort.gather(0, top_k_mask_idx.unsqueeze(0)).squeeze(0)

            # Broadcast threshold_values to vocab dimension for comparison
            mask = logits_sort < threshold_values.unsqueeze(0)
            logits_sort.masked_fill_(mask, float('-inf'))
            
        if p is not None:
            # Compute softmax probabilities over vocab dim
            probs_sort = logits_sort.softmax(dim=0)
            # Cumulative sum along vocab dim
            probs_cumsum = torch.cumsum(probs_sort, dim=0)
            # Create mask where cumulative probs are <= (1 - p)
            top_p_mask = probs_cumsum <= (1 - p).unsqueeze(0)
            # Always keep at least one token
            top_p_mask[-1, :] = False
            logits_sort.masked_fill_(top_p_mask, float('-inf'))

        # Scatter back sorted logits to original positions
        logits = torch.zeros_like(logits).scatter_(0, logits_idx, logits_sort)
        probs = logits.softmax(dim=0, dtype=torch.float32)
        return self.random_sample(probs, generators)
    
    def random_sample(self,
        probs: torch.Tensor,
        generators: dict[int, torch.Generator],
    ) -> torch.Tensor:
        q = torch.empty_like(probs)
        # NOTE(woosuk): To batch-process the requests without their own seeds,
        # which is the common case, we first assume that every request does
        # not have its own seed. Then, we overwrite the values for the requests
        # that have their own seeds.
        if len(generators) != probs.shape[1]:
            q.exponential_()
        if generators:
            # TODO(woosuk): This can be slow because we handle each request
            # one by one. Optimize this.
            for i, generator in generators.items():
                q[:, i].exponential_(generator=generator)
        return probs.div_(q).argmax(dim=0)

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
        ones = self.ones[:tokens.numel()].reshape(tokens.shape[0], tokens.shape[1])
        bins.scatter_add_(0, tokens, ones)
        bins = bins[:vocab_size, :]
        if delta_update == False:
            mask.masked_fill_(bins>0, True)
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
                logits -= frequency_penalties.unsqueeze(dim=0) * output_bins
            if sipipe.sampling_params.presence_penalty != 0.0:
                presence_penalties = sampling_metadata.presence_penalties[sipipe.logits_start:sipipe.logits_end]
                logits -= presence_penalties.unsqueeze(dim=0) * output_mask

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