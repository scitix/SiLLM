import os
import time
import torch
from multiprocessing import Process
import multiprocessing as mp

from vllm.v1.sample.metadata import SamplingMetadata
from vllm.sampling_params import SamplingParams

def verify_softmax_device_difference(shape=(4, 10), dtype=torch.float32):
    torch.manual_seed(0)
    logits_cpu = torch.randn(shape, dtype=dtype)
    probs_cpu = logits_cpu.softmax(dim=-1)

    logits_gpu = logits_cpu.to('cuda')
    probs_gpu = logits_gpu.softmax(dim=-1).to('cpu')

    abs_diff = (probs_cpu - probs_gpu).abs()
    rel_diff = abs_diff / probs_cpu.clamp(min=1e-9)

    print(f"Max absolute diff: {abs_diff.max().item():.2e}")
    print(f"Max relative diff: {rel_diff.max().item():.2e}")

    if torch.equal(probs_cpu, probs_gpu):
        print("✅ CPU and GPU softmax outputs are exactly equal.")
    else:
        print("⚠️  CPU and GPU softmax outputs are not exactly equal.")
        
def get_sp():
    sampling_params = SamplingParams(
        n=1,
        best_of=1,
        temperature=0.5,
        top_p=0.95,
        top_k=10,
        logprobs = None,
        min_p=1e-4,
        # use_beam_search=self.use_beam_search,
        ignore_eos=True,
        frequency_penalty=0.1,
        presence_penalty=0.1,
        repetition_penalty=0.1
    )
    return sampling_params
    
def generate_sampling_metadata(device, num_reqs, hidden, sp, max_len=8192):
    dummy_tensors = lambda v: torch.full((num_reqs, ), v, device=device)

    prompt_len = 50
    prompt_tokens = [
        [6023]+[15588]*prompt_len+[220] for _ in range(num_reqs)
    ]
    padded_tensor = torch.full((num_reqs, max_len), hidden, dtype=torch.int64, device=device)
    for i, tokens in enumerate(prompt_tokens):
        padded_tensor[i, :len(tokens)] = torch.tensor(tokens, dtype=torch.int64)
    
    dummy_metadata = SamplingMetadata(
        temperature=dummy_tensors(sp.temperature),
        all_greedy=False,
        all_random=True,
        top_p=dummy_tensors(sp.top_p),
        top_k=dummy_tensors(sp.top_k),
        min_p=dummy_tensors(sp.min_p),
        generators={},
        max_num_logprobs=None,
        no_penalties=False,
        prompt_token_ids=padded_tensor,
        frequency_penalties=dummy_tensors(sp.frequency_penalty),
        presence_penalties=dummy_tensors(sp.presence_penalty),
        repetition_penalties=dummy_tensors(sp.repetition_penalty),
        output_token_ids=[[] for _ in range(num_reqs)],
        min_tokens={},
        logit_bias=[None for _ in range(num_reqs)],
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
    )
    return dummy_metadata

def test_vllm(batch, hidden, dev, sp, logits):
    from vllm.v1.sample.sampler import Sampler
    
    logits = logits.to(dev)
    sampling_metadata = generate_sampling_metadata(dev, batch, hidden, sp)
    
    sampler = Sampler()
    # print(logits, sampling_metadata)
    output = sampler(logits=logits, sampling_metadata=sampling_metadata,)
    return output

def test_sipipe(batch, hidden, dev, sp, logits):
    import vllm.sipipe_config as sipipe
    from vllm.sipipe_sampler import Sampler
    
    logits = logits.to(dev)
    sampling_metadata = generate_sampling_metadata(dev, batch, hidden, sp)
    
    sipipe.is_sampler = True
    sipipe.logits_start = 0
    sipipe.logits_end   = batch
    sipipe.sampling_params = sp
    
    sampler = Sampler()
    # print(logits, sampling_metadata)
    output = sampler(logits=logits, sampling_metadata=sampling_metadata,)
    return output

def test_sipipe_col(batch, hidden, dev, sp, logits):
    import vllm.sipipe_config as sipipe
    from vllm.sipipe_sampler import SiPipeSampler

    pp = 4
    
    sipipe.is_sampler = True
    sipipe.logits_start = 0
    sipipe.logits_end   = batch
    sipipe.sampling_params = sp
    sampler = SiPipeSampler()

    logits = logits.transpose(0, 1)
    logits = logits.contiguous()
    logits = logits.to(dev)
    sampling_metadata = generate_sampling_metadata(dev, batch, hidden, sp)
    # logits = torch.index_select(logits, 0, sampler.hot_vocab)

    sampler.init_cache(sp.repetition_penalty, sp.frequency_penalty, sp.presence_penalty, pp)
    
    sampling_metadata.prompt_token_ids = sampling_metadata.prompt_token_ids.transpose(0, 1).contiguous()
    sampling_metadata.prompt_token_ids.fill_(100)
    iteration = 0
    output_len = 10
    for _ in range(pp):
        # 0-th iteration for each microbatch
        output_view, smcache = sampler.get_cache(iteration)
        output_token_ids = smcache[0]
        output_view = output_token_ids[:batch*(output_len+iteration//pp)].reshape(-1, batch)
        sampler.set_curr(iteration, output_view, True)
        output = sampler(logits=logits[:, sipipe.logits_start:sipipe.logits_end], sampling_metadata=sampling_metadata,)
        # print(f"Iter={iteration} output={output.sampled_token_ids.reshape(1, -1)}")
        iteration = iteration + 1
        
    start = time.perf_counter()
    for _ in range(10):
        for _ in range(pp):
            output_view, smcache = sampler.get_cache(iteration)
            output_token_ids = smcache[0]
            output_view = output_token_ids[:batch*(output_len+iteration//pp)].reshape(-1, batch)
            sampler.set_curr(iteration, output_view[-1].reshape(1, batch), False)
            output = sampler(logits=logits[:, sipipe.logits_start:sipipe.logits_end], sampling_metadata=sampling_metadata,)
            # print(f"Iter={iteration} output={output.sampled_token_ids.reshape(1, -1)}")
            iteration = iteration + 1
    end = time.perf_counter()
    print("per-iter sampling time: ", (end-start)/10/pp)
    return output

def tensors_equal(t1: torch.Tensor, t2: torch.Tensor) -> bool:
    t1_cpu = t1.cpu()
    t2_cpu = t2.cpu()
    if t1_cpu.shape != t2_cpu.shape:
        return False
    return torch.equal(t1_cpu, t2_cpu)

if __name__ == "__main__":
    # verify_softmax_device_difference()
    batch  = 24
    hidden = 152064
    seed = 42

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    sp = get_sp()
    logits = torch.randn((batch, hidden), device="cpu", generator=gen)

    # o_v = test_vllm(batch, hidden,  "cuda", sp, logits)
    # print()
    # o_s = test_sipipe(batch, hidden, "cpu", sp, logits)
    # # print(o_v)
    # # print(o_s)
    # print(tensors_equal(o_v.sampled_token_ids, o_s.sampled_token_ids))
    
    test_sipipe_col(batch, hidden, "cpu", sp, logits)