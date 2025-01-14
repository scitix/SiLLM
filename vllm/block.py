"""Token blocks."""
from typing import TYPE_CHECKING, Iterator, List, Optional
import albireo

DEFAULT_LAST_ACCESSED_TIME: float = -1

def PhysicalTokenBlock(device, block_number, block_size, block_hash, num_hashed_tokens):
    return albireo.GetPhysicalTokenBlock(device, block_number, block_size, block_hash, num_hashed_tokens)

def BlockTable(blocks: Optional[List[PhysicalTokenBlock]] = None):
    if blocks is not None:
        return albireo.GetBlockTable(blocks)
    _blocks = list()
    return albireo.GetBlockTable(_blocks)

