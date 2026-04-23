from .config import *
from .checkpoint_conversion import *
from .dataloader import *
from .mpu import *
from .train_utils import *
from .metadata import *
from .random import *

cur_chunk_meta: SeqChunkMetaData = None

# {(first_seq_chunk_id, chunk_rank) : {"had_device_in_fwd" : Bool, "fwd_devices": List, "fwd_device_states" :List} }
fwd_states = {}
