from typing import TYPE_CHECKING, Iterator, List, Optional
from dataclasses import dataclass, field
import enum
import albireo
import inspect

# BlockTable = albireo.BlockTable
Device = albireo.Device 

def PhysicalTokenBlock(device, block_number, block_size, block_hash, num_hashed_tokens):
    return albireo.GetPhysicalTokenBlock(device, block_number, block_size, block_hash, num_hashed_tokens) 

def BlockTable(blocks: Optional[List[albireo.PhysicalTokenBlock]] = None):
    if blocks is not None:
        return albireo.GetBlockTable(blocks)
    _blocks = list()
    return albireo.GetBlockTable(_blocks)

@dataclass
class Logprob(albireo.Logprob):
    def __init__(self, logprob: float, rank: int = -1, decoded_token: str = ""):
        super().__init__()
        self.logprob = logprob
        self.rank = rank
        self.decoded_token = decoded_token
        
# Logprob = albireo.Logprob
SequenceStatus             = albireo.SequenceStatus
SequenceStage              = albireo.SequenceStage
RequestMetrics             = albireo.RequestMetrics
SequenceDataDelta          = albireo.SequenceDataDelta
SequenceData               = albireo.SequenceData
SequenceGroupState         = albireo.SequenceGroupState
SequenceGroupMetadataDelta = albireo.SequenceGroupMetadataDelta
SequenceGroupMetadata      = albireo.SequenceGroupMetadata
Sequence                   = albireo.Sequence
SequenceGroup              = albireo.SequenceGroup

def GetRequestMetrics(
    arrival_time: float,
    last_token_time: float,
    first_scheduled_time: Optional[float] = None,
    first_token_time: Optional[float] = None,
    time_in_queue: Optional[float] = None,
    finished_time: Optional[float] = None,
    scheduler_time: Optional[float] = None,
    model_forward_time: Optional[float] = None,
    model_execute_time: Optional[float] = None
):
    return albireo.GetRequestMetrics(arrival_time, last_token_time)

def GetSequenceDataDelta(
    new_output_token_ids: List[int],
    new_cumulative_logprob: float,
    new_num_computed_tokens: int,
    new_stage: SequenceStage
):
    return albireo.GetSequenceDataDelta(
        new_output_token_ids,
        new_cumulative_logprob,
        new_num_computed_tokens,
        new_stage
    )
    
def GetSequenceData(inputs: List[int]):
    return albireo.GetSequenceData(inputs)

# def GetSequenceGroupMetadataDelta(
#     seq_data_delta: Dict[int, albireo.SequenceDataDelta],
#     request_id: str,
#     block_tables: Dict[int, List[int]],
#     is_prompt: bool,
#     do_sample: bool = True,
#     token_chunk_size: Optional[int] = None,
#     computed_block_nums: Optional[List[int]] = None,
#     state: SequenceGroupState = SequenceGroupState()
# ):
#     return albireo.GetSequenceGroupMetadataDelta(
#         seq_data_delta,
#         request_id,
#         block_tables,
#         is_prompt,
#         do_sample,
#         token_chunk_size if token_chunk_size is not None else 1,
#         computed_block_nums if computed_block_nums is not None else [],
#         state
#     )

# def GetSequenceGroupMetadata(
#     request_id: str,
#     is_prompt: bool,
#     seq_data: Dict[int, SequenceData],
#     sampling_params: Optional[SamplingParams],
#     block_tables: Dict[int, List[int]],
#     do_sample: bool = True,
#     pooling_params: Optional[PoolingParams] = None,
#     lora_request: Optional[LoRARequest] = None,
#     computed_block_nums: Optional[List[int]] = None,
#     state: Optional[SequenceGroupState] = SequenceGroupState(),
#     multi_modal_data: Optional[Any] = None,
#     encoder_seq_data: Optional[SequenceData] = None,
#     cross_block_table: Optional[List[int]] = None,
#     prompt_adapter_request: Optional[PromptAdapterRequest] = None,
#     token_chunk_size: Optional[int] = None,
#     num_speculative_tokens: Optional[int] = None
# ):
#     return albireo.GetSequenceGroupMetadata(
#         request_id,
#         is_prompt,
#         seq_data,
#         sampling_params,
#         True if sampling_params is not None else False,
#         sampling_params.use_beam_search if sampling_params is not None else False,
#         sampling_params.best_of if sampling_params is not None else 1,
#         block_tables if block_tables is not None else {},
#         do_sample,
#         None,
#         None,
#         computed_block_nums if computed_block_nums is not None else [],
#         state,
#         None,
#         encoder_seq_data,
#         cross_block_table if cross_block_table is not None else [],
#         None,
#         token_chunk_size if token_chunk_size is not None else 1,
#         num_speculative_tokens if num_speculative_tokens is not None else 0,
#     )

def GetSequence(seq_id: int, 
             prompt_token_ids, prompt,
             block_size: int, 
             eos_token_id: Optional[int] = None, 
             lora_request = None,
             prompt_adapter_request = None,
             from_decoder_prompt: bool = True):
    if eos_token_id is None:
        eos_token_id = -1
    return albireo.GetSequence(seq_id, prompt_token_ids, prompt, block_size, eos_token_id, from_decoder_prompt)

# def GetSequenceGroup(request_id: str,
#                   seqs: List[Sequence],
#                   arrival_time: float,
#                   sampling_params: Optional[SamplingParams] = None,
#                   lora_request: Optional[LoRARequest] = None,
#                   embeddings: Optional[List[float]] = None,
#                   pooling_params: Optional[PoolingParams] = None,
#                   encoder_seq: Optional[Sequence] = None,
#                   trace_headers: Optional[Mapping[str, str]] = None,
#                   prompt_adapter_request: Optional[PromptAdapterRequest] = None):
    
#     return albireo.GetSequenceGroup(
#         request_id, 
#         seqs, 
#         arrival_time, 
#         sampling_params, 
#         lora_request,
#         embeddings,
#         pooling_params,
#         encoder_seq,
#         trace_headers,
#         prompt_adapter_request)

def test_block():
    bt = BlockTable()
    for i in range(10):
        block = PhysicalTokenBlock(Device.CPU, i, 1, 1, 1)
        bt.append(block)
        block.block_hash = 10
    print(bt)
    
def test_seq_data():
    promts = [1, 2, 3, 4, 5]
    seq_data = GetSequenceData(promts)
    print(len(seq_data.prompt_token_ids))

def test_seq():
    seq_id = 1
    promts = [1, 2, 3, 4, 5]
    prompt = ""
    block_size = 16
    
    seq = GetSequence(seq_id, promts, prompt, block_size)

    # seq.len_prompt_token_ids = 100
    # seq.len_output_token_ids = 900 
    # seq.num_computed_tokens  = 500
    # seq.stage = albireo.DECODE
    # seq.seq_id = 1 
    # seq.block_size = 16 
    # seq.status = albireo.RUNNING
    # print(seq.len_prompt_token_ids, seq.len_output_token_ids, seq.num_computed_tokens, seq.stage, seq.seq_id, seq.block_size, seq.status)

    # sg = albireo.GetSequenceGroup()
    # sg.num_steps = 10;
    # sg.current_step = 9;
    # sg.request_id = "xxx"
    # print(sg.num_steps, sg.current_step, sg.request_id)

if __name__ == "__main__":
    # test_block()
    # test_seq_data()
    test_seq()
