import os
import ray
import torch

from itertools import chain
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from vllm.logger import init_logger

logger   = init_logger(__name__)
CO_GREEN = "\033[32m"
CO_RESET = "\033[0m"

###########################################################################################
##################################### Global Settings #####################################
###########################################################################################
# Username is required because some logs will be written to user-specific paths.
# By default, logs will be written to /scratch/username or /volume/username
# Note: Do not manually set the username — it will be automatically updated by bench_sipip.sh at runtime.
username                     = ""
# The scheduler process starts a TCP server (BIC-O) at the address and port specified below.
# All sampler processes will send their CPU sampling results to this server upon completion.
# Note: Do not manually set the IP address — it will be automatically updated by bench_sipip.sh at runtime.
bico_ip                      = ""
bico_port                    = 56743
# Whether to enable CPU-based sampling.
# If enabled:
# - `max_cpu_cores` determines the maximum number of CPU cores to be used for sampling.
# - `min_cpu_samplers` defines the minimum number of sampler processes to launch.
#   Each sampler will be assigned roughly max_cpu_cores / min_cpu_samplers cores.
# - `is_sampler` is set by the worker to indicate whether it is a sampler process.
# - `sampler_per_gpu` and `sampler_per_host` are assigned by the controller to control sampler placement.
enable_cpu_sampling          = True
row_wise_sampling            = False
async_step                   = 1        # 0 or 1
max_cpu_cores                = os.cpu_count() - 32 # Maximum number of CPU cores allocated for sampling
min_cpu_samplers             = 16        # Minimum number of CPU samplers; each gets max_cpu_cores / min_cpu_samplers cores
is_sampler                   = False    # set by worker
sampler_per_gpu              = -1       # set by worker
sampler_per_host             = -1       # set by worker
# Set to True to enable the Structure-Aware Transmission (SAT) mechanism,
# which optimizes communication by leveraging the structure of hidden states
enable_sat                   = False
# 'size' is the total number of GPU workers plus the number of samplers.
# For GPU workers:            0 <= rank < tp * pp
# For sampler processes:      rank >= tp * pp
rank                         = -1       # set by worker
size                         = -1       # set by worker
# In pipeline parallelism (PP), the scheduler typically maintains exactly $p$ (pipeline degree)
# microbatches in-flight, dispatching a new one whenever one finishes to keep the pipeline full.
# The `extra_stage` variable allows scheduling additional microbatches beyond the standard $p$,
# effectively increasing pipeline utilization or enabling more aggressive overlap.
extra_stage                  = 0

shm_name                     = "sipipe_shm"
shm_slot                     = 262144
shm_lock                     = "/tmp/sipipe_lock.lock" # Please do not use DFS
sampling_params              = None
###########################################################################################


###########################################################################################
#################################### Volatile Variables ###################################
###########################################################################################
logits_start                 = -1
logits_end                   = -1
# This flag indicates whether CUDA graph capture is complete.
# Once each GPU worker finishes capturing the CUDA graph, the SiPipe runner sets this to 2.
# After that, SiPipeCUDAPiecewiseBackend enters the inference (execution) phase.
cudagraph_capture_stage      = 0
###########################################################################################

def num_cpu_sampler(tensor_parallel_size):
    assert max_cpu_cores % tensor_parallel_size == 0
    global sampler_per_gpu
    global sampler_per_host
    global min_cpu_samplers
    
    if sampler_per_host != -1:
        return sampler_per_host
    
    # # choice 1
    # x = max_cpu_cores // tensor_parallel_size
    # if x % 32 == 0:
    #     sampler_per_host = (x // 32) * tensor_parallel_size
    # elif x % 16 == 0:
    #     sampler_per_host = (x // 16) * tensor_parallel_size
    # elif x % 8 == 0:
    #     sampler_per_host = (x // 8) * tensor_parallel_size
    # elif x % 4 == 0:
    #     sampler_per_host = (x // 4) * tensor_parallel_size
    # elif x % 2 == 0:
    #     sampler_per_host = (x // 2) * tensor_parallel_size
    # else:
    #     sampler_per_host = x * tensor_parallel_size
    
    # # choice 2
    # sampler_per_host = tensor_parallel_size

    # choice 3
    sampler_per_host = max(min_cpu_samplers, tensor_parallel_size)
    
    sampler_per_gpu = sampler_per_host // tensor_parallel_size
    
    assert sampler_per_host % tensor_parallel_size == 0, f"sampler_per_host {sampler_per_host} is not divisible by tensor_parallel_size {tensor_parallel_size}"
    return sampler_per_host
        
def get_cpu_list(world_size):
    total_cores = os.cpu_count()
    cpu_list = []
    assert total_cores >= world_size + max_cpu_cores, f"Total cores: {total_cores}, world_size: {world_size}, max_cpu_cores: {max_cpu_cores}"
    if rank < world_size:
        s = total_cores - max_cpu_cores - 16 + (rank % 8) * 2
        e = s + 2
        cpu_list = list(range(s, e))
    else:
        s = total_cores-max_cpu_cores + (rank-world_size)*(max_cpu_cores//sampler_per_host)
        e = s + (max_cpu_cores//sampler_per_host)
        cpu_list = list(range(s, e))
    return cpu_list
    
def bind_process_to_cpu(world_size):
    cpu_list = get_cpu_list(world_size)
    pid = os.getpid()
    try:
        os.sched_setaffinity(pid, cpu_list)
        logger.info(f"[{rank}/{size}] bound to CPUs: {cpu_list}")
    except OSError as e:
        logger.info(f"[{rank}] Failed to bind to CPUs: {e}")

def load_sampler(vllm_config):
    from vllm.model_executor.layers.sampler import get_sampler
    logger.info("Loading sampler and logits processor on CPU ...")
    sampler = get_sampler()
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
###########################################################################################

###########################################################################################
######################################### Runner ##########################################
###########################################################################################
def split_output_into_views(output, N, min_limit, rank):
    if output is None:
        return None, 0, 0
    M, _ = output.shape
    min_size = max((M + N - 1)// N, min_limit)
    start = rank * min_size
    end = min(start + min_size, M)
    if start >= end:
        return None, 0, 0
    return output[start:end, :], start, end
###########################################################################################
