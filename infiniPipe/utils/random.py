import torch
import warnings
from torch.utils._pytree import tree_map
from torch.utils.checkpoint import _get_autocast_kwargs, _get_device_module, get_device_states, _infer_device_type
from typing import Callable
from torch import Tensor
from .metadata import SeqChunkMetaData


# copied from PyTorch, record rng_states
def record_fwd_states(input_tensor: Tensor, chunk_meta: SeqChunkMetaData):
    from utils import fwd_states
    assert (chunk_meta.sequence_id, chunk_meta.chunk_rank) not in fwd_states.keys()
    fwd_cpu_state = torch.get_rng_state()
    # Don't eagerly initialize the cuda context by accident.
    # (If the user intends that the context is initialized later, within their
    # run_function, we SHOULD actually stash the cuda state here.  Unfortunately,
    # we have no way to anticipate this will happen before we run the function.)
    fwd_states[(chunk_meta.sequence_id, chunk_meta.chunk_rank)] = {}
    device = _infer_device_type(input_tensor)
    device_autocast_kwargs, cpu_autocast_kwargs = _get_autocast_kwargs(
        device
    )

    had_device_in_fwd = False
    device_module = _get_device_module(device)
    if getattr(device_module, "_initialized", False):
        had_device_in_fwd = True
        fwd_devices, fwd_device_states = get_device_states(input_tensor)

    fwd_states[(chunk_meta.sequence_id, chunk_meta.chunk_rank)]["device"] = device
    fwd_states[(chunk_meta.sequence_id, chunk_meta.chunk_rank)]["device_autocast_kwargs"] = device_autocast_kwargs
    fwd_states[(chunk_meta.sequence_id, chunk_meta.chunk_rank)]["cpu_autocast_kwargs"] = cpu_autocast_kwargs
    fwd_states[(chunk_meta.sequence_id, chunk_meta.chunk_rank)]["had_device_in_fwd"] = had_device_in_fwd
    fwd_states[(chunk_meta.sequence_id, chunk_meta.chunk_rank)]["fwd_devices"] = fwd_devices
    fwd_states[(chunk_meta.sequence_id, chunk_meta.chunk_rank)]["fwd_device_states"] = fwd_device_states
    fwd_states[(chunk_meta.sequence_id, chunk_meta.chunk_rank)]["fwd_cpu_state"] = fwd_cpu_state
