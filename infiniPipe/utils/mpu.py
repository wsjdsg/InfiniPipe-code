import numpy as np
import torch
import random
import argparse
import json
from datetime import timedelta
import torch.distributed
import torch.distributed.fsdp as fsdp
from .arguments import *
import os
from dataclasses import dataclass
from typing import Dict, no_type_check, Optional
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import FullStateDictConfig, StateDictType
from torch.distributed.fsdp.api import ShardingStrategy, CPUOffload, MixedPrecision, BackwardPrefetch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper, CheckpointImpl
from torch.distributed.fsdp.wrap import _recursive_wrap, lambda_auto_wrap_policy
from functools import partial
from torch.distributed.utils import _p_assert
from safetensors.torch import load_file, save_file
from .config import mixed_precision_dtype
from torch.distributed.fsdp._runtime_utils import (
    _post_backward_final_callback,
    _post_backward_hook,
    _unshard,
    _catch_all_reshard
)
from torch.distributed.fsdp._flat_param import FlatParamHandle
from torch.distributed.fsdp._common_utils import (
    HandleTrainingState,
    TrainingState,
    _FSDPState,
)
from .metadata import SeqChunkMetaData, SplitType, ScheduleType
from torch import nn

@dataclass
class ParallelState:
    sp_deg: int = 1
    pp_deg: int = 1
    pp_next_rank: int = None
    pp_prev_rank: int = None
    pp_group: torch.distributed.ProcessGroup = None
    pp_rank: int = 0
    sp_group: torch.distributed.ProcessGroup = None
    sp_rank: int = 0
    seq_data_group: torch.distributed.ProcessGroup = None
    dp_type: str = None
    embed_group: torch.distributed.ProcessGroup = None # for shared weights' gradient reduce

parallel_state = ParallelState()
args = None
anchor_event = torch.cuda.Event(enable_timing=True)
pipe_log_file = None

def set_seed():
    seed = 123
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def parse_args(extra_args_provider):
    parser = argparse.ArgumentParser()
    # Custom arguments.
    if extra_args_provider is not None:
        if isinstance(extra_args_provider, list):
            for extra_args in extra_args_provider:
                parser = extra_args(parser)
        else:
            parser = extra_args_provider(parser)
    args = parser.parse_args()
    return args

def construct_parallelism_groups(args):
    sp_deg = args.sp_deg
    pp_deg = args.pp_deg
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    if world_size % (sp_deg * pp_deg) != 0:
        raise RuntimeError(
            f"world_size={world_size} must be divisible by sp_deg*pp_deg={sp_deg * pp_deg}"
        )

    replica_count = world_size // (sp_deg * pp_deg)
    replica_span = sp_deg * pp_deg

    sp_groups = []
    pp_groups = []
    embed_groups = []
    for replica_idx in range(replica_count):
        replica_base = replica_idx * replica_span
        for pp_rank in range(pp_deg):
            sp_group = list(range(replica_base + pp_rank * sp_deg, replica_base + (pp_rank + 1) * sp_deg))
            sp_groups.append(sp_group)
        for sp_rank in range(sp_deg):
            pp_group = [replica_base + pp_rank * sp_deg + sp_rank for pp_rank in range(pp_deg)]
            pp_groups.append(pp_group)
            if pp_deg > 1:
                embed_groups.append([pp_group[0], pp_group[-1]])

    parallel_state.pp_deg = pp_deg
    parallel_state.sp_deg = sp_deg
    parallel_state.pp_next_rank = None
    parallel_state.pp_prev_rank = None
    parallel_state.pp_group = None
    parallel_state.sp_group = None
    parallel_state.seq_data_group = None
    parallel_state.embed_group = None
    parallel_state.pp_rank = 0
    parallel_state.sp_rank = 0

    for gp in sp_groups:
        spg = torch.distributed.new_group(gp)
        if rank in gp:
            parallel_state.sp_group = parallel_state.seq_data_group = spg
            parallel_state.sp_rank = gp.index(rank)

    for gp in pp_groups:
        ppg = torch.distributed.new_group(gp)
        if rank in gp:
            parallel_state.pp_group = ppg
            parallel_state.pp_rank = gp.index(rank)
            parallel_state.pp_next_rank = gp[gp.index(rank) + 1] if gp.index(rank) + 1 < pp_deg else None
            parallel_state.pp_prev_rank = gp[gp.index(rank) - 1] if gp.index(rank) > 0 else None

    for gp in embed_groups:
        embed_gp = torch.distributed.new_group(gp)
        if rank in gp:
            parallel_state.embed_group = embed_gp

    parallel_state.dp_type = args.dp_type


def initialize_distributed(extra_args_provider=None):
    global args
    arg_providers = [lambda parser: training_args(parser)]
    if extra_args_provider is not None:
        if isinstance(extra_args_provider, list):
            arg_providers.extend(extra_args_provider)
        else:
            arg_providers.append(extra_args_provider)
    args = parse_args(arg_providers)
    device_count = torch.cuda.device_count()
    if torch.distributed.is_initialized():
        if args.rank == 0:
            print(
                "torch distributed is already initialized, "
                "skipping initialization ...",
                flush=True,
            )
        args.rank = torch.distributed.get_rank()
        args.world_size = torch.distributed.get_world_size()
    else:
        args.rank = int(os.getenv('RANK', '0'))
        args.world_size = int(os.getenv("WORLD_SIZE", '1'))
        if args.rank == 0:
            print("> initializing torch distributed ...", flush=True)
        # Manually set the device ids.
        device_id = None
        if device_count > 0:
            device = args.rank % device_count
            if args.local_rank is not None:
                assert (
                    args.local_rank == device
                ), "expected local-rank to be the same as rank % device-count."
            else:
                args.local_rank = device
            torch.cuda.set_device(device)
            device_id = torch.device(f"cuda:{device}")
        # Call the init process
        torch.distributed.init_process_group(
            backend="nccl",
            world_size=args.world_size,
            rank=args.rank,
            device_id=device_id
        )
    # Set the tensor model-parallel, pipeline model-parallel, and
    # data-parallel communicators.
    args.sp_deg = torch.distributed.get_world_size() // args.pp_deg
    if device_count > 0:
        construct_parallelism_groups(args)

    # if args.mixed_precision in ["bf16", "fp16"] and not args.reduce_grad_no_sync:
    if args.mixed_precision in ["bf16", "fp16"]:
        "PyTorch FSDP bugs, multiple consecutive forward passes will disable post_backward_hook"
        fsdp._runtime_utils._register_post_backward_hook = _register_post_backward_hook_mixed_precision
        fsdp._runtime_utils._finalize_params = _finalize_params_mixed_precision
        fsdp._runtime_utils._post_backward_final_callback = _post_backward_final_callback_mixed_precision
        fsdp._exec_order_utils._ExecOrderData.record_post_forward = record_post_forward_mixed_precision
    args.split_type = getattr(SplitType, args.split_type)
    args.schedule_type = getattr(ScheduleType, args.schedule_type)
    return args


def _register_post_backward_hook_mixed_precision(
    state: _FSDPState,
    handle: Optional[FlatParamHandle],
) -> None:
    from utils import cur_chunk_meta
    # If there is no gradient computation, then there is no need for
    # post-backward logic
    if not torch.is_grad_enabled():
        return
    if not handle:
        return
    flat_param = handle.flat_param
    already_registered = hasattr(flat_param, "_post_backward_hook_state")
    # if already_registered or not flat_param.requires_grad:
    #     return
    if not already_registered:
        flat_param._post_backward_hook_state = {}
    # Get the `AccumulateGrad` object
    temp_flat_param = flat_param.expand_as(flat_param)
    _p_assert(
        temp_flat_param.grad_fn is not None,
        "The `grad_fn` is needed to access the `AccumulateGrad` and " "register the post-backward hook",
    )
    acc_grad = temp_flat_param.grad_fn.next_functions[0][0]  # type: ignore[union-attr]
    assert acc_grad is not None
    hook_handle = acc_grad.register_hook(partial(_post_backward_hook, state, handle))
    flat_param._post_backward_hook_state[(cur_chunk_meta.sequence_id, cur_chunk_meta.chunk_rank)] = (acc_grad, hook_handle)
    # flat_param._post_backward_hook_state.append((acc_grad, hook_handle))  # type: ignore[attr-defined]


@no_type_check
def _finalize_params_mixed_precision(
    state: _FSDPState,
) -> None:
    """Finalizes the parameters before the next iteration."""
    from utils import cur_chunk_meta
    handle = state._handle
    if not handle:
        return
    flat_param = handle.flat_param
    if hasattr(flat_param, "_post_backward_hook_state"):
        # post_backward_hook_state_len = len(flat_param._post_backward_hook_state)
        # expected_post_backward_hook_state_len = int(flat_param.requires_grad) + 1
        # _p_assert(
        #     post_backward_hook_state_len == expected_post_backward_hook_state_len,
        #     f"Invalid: ``_post_backward_hook_state``: {flat_param._post_backward_hook_state}",
        # )
        #fixme, pop order must match
        if len(flat_param._post_backward_hook_state) > 0:
            _acc_grad, _hook_handle = \
                flat_param._post_backward_hook_state[(cur_chunk_meta.sequence_id, cur_chunk_meta.chunk_rank)]
            _hook_handle.remove()
            del flat_param._post_backward_hook_state[(cur_chunk_meta.sequence_id, cur_chunk_meta.chunk_rank)]
            # flat_param._post_backward_hook_state[-1][-1].remove()
            # flat_param._post_backward_hook_state.pop(-1)
        # delattr(flat_param, "_post_backward_hook_state")
    if flat_param.requires_grad:
        if not state._sync_gradients:
            # Preserve the gradient accumulation state if not synchronizing
            # gradients: `.grad` remains the unsharded gradient  from prior
            # `no_sync()` iterations, and `_saved_grad_shard` remains the
            # sharded gradient from the last synchronized iteration
            return
        if not handle._has_optim_in_backward:
            handle.prepare_gradient_for_optim()
        _p_assert(
            hasattr(flat_param, "_post_backward_called"),
            "Expects `_post_backward_called` to be set on the `FlatParameter`",
        )
        flat_param._post_backward_called = False


@no_type_check
@torch.no_grad()
def _post_backward_final_callback_mixed_precision(
    state: _FSDPState,
    module: torch.nn.Module,
):
    """
    This waits for the post-backward to finish and performs some final cleanup.
    This runs at the end of the entire backward pass and should only be called
    on the root FSDP instance.
    """
    _p_assert(
        state._is_root,
        "The post-backward callback should only be called on the root FSDP instance",
    )
    root_state = state

    if root_state._sync_gradients:
        current_stream = state._device_handle.current_stream()
        # TODO (rohan-varma): this also waits for the overlapped optimizer step to finish
        # since it currently runs in the post-backward stream. That can be
        # pushed to the next forward if run in a different stream
        current_stream.wait_stream(root_state._post_backward_stream)
        if root_state._all_reduce_stream is not current_stream:  # uses HSDP
            current_stream.wait_stream(root_state._all_reduce_stream)
        if root_state.cpu_offload.offload_params:
            # Wait for non-blocking GPU -> CPU sharded gradient copies from the
            # post-backward hooks to finish explicitly since CPU gradients do
            # not automatically synchronize with the GPU
            state._device_handle.current_stream().synchronize()

    # root_state._exec_order_data.next_iter()
    for fsdp_state in state._all_fsdp_states:
        _catch_all_reshard(fsdp_state)
        _finalize_params_mixed_precision(fsdp_state)
        fsdp_state.training_state = TrainingState.IDLE
        handle = fsdp_state._handle
        if handle:
            handle._ran_pre_backward_hook = False
            handle._needs_pre_backward_unshard = False
            # handle._post_forward_index = None
            handle._training_state = HandleTrainingState.IDLE
            handle._prefetched = False
    # Reset for cases like one forward and multiple backwards
    root_state._post_backward_callback_queued = False


def record_post_forward_mixed_precision(self, handle: Optional[FlatParamHandle]) -> None:
    if not handle:
        return
    # Only record the first usage of a handles key
    if handle._post_forward_index:
        return
    index = len(self.handles_post_forward_order)
    handle._post_forward_index = index
    self.handles_post_forward_order.append(handle)


def _init_module_on_cuda(module, init_std: float = 0.02):
    if getattr(module, "_infini_initialized_on_cuda", False):
        return
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=init_std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        module._infini_initialized_on_cuda = True
        return
    if isinstance(module, nn.RMSNorm):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.zeros_(module.bias)
        module._infini_initialized_on_cuda = True
        return
    if module.__class__.__name__ == "Embedding" and hasattr(module, "weight"):
        nn.init.normal_(module.weight, mean=0.0, std=init_std)
        module._infini_initialized_on_cuda = True


def meta2cuda(module):
    module.to_empty(device=torch.device("cuda"))
    if args is not None and getattr(args, "checkpoint_path", None) is not None:
        return
    for submodule in module.modules():
        _init_module_on_cuda(submodule)


def _project_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _default_checkpoint_root():
    return os.path.join(_project_root(), "saved_checkpoints")


def get_checkpoint_base_dir(args):
    return args.save_dir if args.save_dir is not None else _default_checkpoint_root()


def get_checkpoint_run_dir(args, run_id: str):
    base_dir = get_checkpoint_base_dir(args)
    return os.path.join(
        base_dir,
        f"{run_id}_{args.model_name}_maxlen_{args.seq_length}_gbsz_{args.global_train_batch_size}",
    )


def get_checkpoint_step_dir(args, run_id: str, epoch:int, step: int, loss_value: float):
    loss_str = f"{loss_value:.6f}" if loss_value >= 0 else "na"
    return os.path.join(
        get_checkpoint_run_dir(args, run_id),
        f"epoch_{epoch}_iter_{step}_loss_{loss_str}",
    )


def _rank_checkpoint_file(checkpoint_dir: str, pp_rank: int | None = None, sp_rank: int | None = None):
    stage_rank = parallel_state.pp_rank if pp_rank is None else pp_rank
    seq_rank = parallel_state.sp_rank if sp_rank is None else sp_rank
    return os.path.join(checkpoint_dir, f"pp_{stage_rank:02d}_fsdp_{seq_rank:02d}.safetensors")


def _checkpoint_metadata_file(checkpoint_dir: str):
    return os.path.join(checkpoint_dir, "checkpoint_meta.json")


def _load_checkpoint_metadata(checkpoint_dir: str):
    meta_path = _checkpoint_metadata_file(checkpoint_dir)
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_full_state_dict(model):
    state_dict_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_dict_cfg):
        state_dict = model.state_dict()
    return {key: value.detach().cpu().contiguous() for key, value in state_dict.items()}


def get_full_state_dict(model):
    return _get_full_state_dict(model)


def _iter_fsdp_handles(model):
    for module_name, module in model.named_modules():
        if not isinstance(module, FSDP):
            continue
        if hasattr(module, "_handle") and module._handle is not None:
            key = f"{module_name or '__root__'}::_handle"
            yield key, module._handle
        if hasattr(module, "_handles"):
            for idx, handle in enumerate(module._handles):
                if handle is not None:
                    key = f"{module_name or '__root__'}::_handles::{idx}"
                    yield key, handle


def _get_flat_param_shards(model):
    state = {}
    for key, handle in _iter_fsdp_handles(model):
        flat_param = handle.flat_param
        if flat_param is None:
            continue
        state[key] = flat_param.detach().cpu().contiguous()
    if not state:
        raise RuntimeError("No FSDP flat parameter shards were found to save.")
    return state


@torch.no_grad()
def _load_flat_param_shards(model, state_dict):
    expected_keys = []
    for key, handle in _iter_fsdp_handles(model):
        expected_keys.append(key)
        if key not in state_dict:
            raise KeyError(f"Missing checkpoint tensor for FSDP handle {key}")
        flat_param = handle.flat_param
        loaded = state_dict[key].to(device=flat_param.device, dtype=flat_param.dtype)
        if flat_param.shape != loaded.shape:
            raise RuntimeError(
                f"Shape mismatch for {key}: model expects {tuple(flat_param.shape)}, checkpoint has {tuple(loaded.shape)}"
            )
        flat_param.copy_(loaded)

    unexpected_keys = sorted(set(state_dict.keys()) - set(expected_keys))
    if unexpected_keys:
        raise KeyError(f"Unexpected checkpoint tensors: {unexpected_keys}")


def load_model_checkpoint(model, checkpoint_path: str):
    if checkpoint_path is None:
        return

    resolved_path = checkpoint_path
    if os.path.isdir(resolved_path):
        rank_path = _rank_checkpoint_file(resolved_path)
    else:
        raise ValueError(
            "--checkpoint_path must be a checkpoint directory containing pp_{pp_rank}_fsdp_{sp_rank}.safetensors files."
        )

    if not os.path.exists(rank_path):
        raise FileNotFoundError(
            "Checkpoint shard not found for "
            f"pipeline stage {parallel_state.pp_rank}, fsdp rank {parallel_state.sp_rank}: {rank_path}"
        )

    metadata = _load_checkpoint_metadata(resolved_path)
    if metadata is not None:
        if metadata.get("model_name") != args.model_name:
            raise RuntimeError(
                f"Checkpoint model_name={metadata.get('model_name')} does not match current model_name={args.model_name}"
            )
        if int(metadata.get("pp_deg", -1)) != int(parallel_state.pp_deg):
            raise RuntimeError(
                f"Checkpoint pp_deg={metadata.get('pp_deg')} does not match current pp_deg={parallel_state.pp_deg}"
            )
        if int(metadata.get("sp_deg", -1)) != int(parallel_state.sp_deg):
            raise RuntimeError(
                f"Checkpoint sp_deg={metadata.get('sp_deg')} does not match current sp_deg={parallel_state.sp_deg}"
            )

    state_dict = load_file(rank_path, device="cpu")
    _load_flat_param_shards(model, state_dict)

    torch.distributed.barrier()
    if args.rank == 0:
        print(f"Loaded checkpoint from {checkpoint_path}")


def save_model_checkpoint(model, args, checkpoint_dir: str, step: int, loss_value: float):
    os.makedirs(checkpoint_dir, exist_ok=True)
    torch.distributed.barrier()

    save_file(_get_flat_param_shards(model), _rank_checkpoint_file(checkpoint_dir))

    if args.rank == 0:
        meta = {
            "format": "infiniPipe-safetensors",
            "state_dict_type": "fsdp_flat_param_shard",
            "model_name": args.model_name,
            "pp_deg": parallel_state.pp_deg,
            "sp_deg": parallel_state.sp_deg,
            "step": int(step),
            "loss": None if loss_value < 0 else float(loss_value),
        }
        with open(_checkpoint_metadata_file(checkpoint_dir), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    torch.distributed.barrier()

# def apply_fsdp(model, fsdp_args, wrap_block_name):
#     check_fn=lambda submodule: (any(isinstance(submodule, block) for block in wrap_block_name))
#     _recursive_wrap(
#         module=model,
#         auto_wrap_policy=partial(lambda_auto_wrap_policy, lambda_fn=check_fn),
#         wrapper_cls=FSDP,
#         ignored_modules=set(),
#         ignored_params=set(),
#         only_wrap_children=True,
#         **fsdp_args
#     )
#     print(model)
#     return model

def wrap_data_parallel(model):
    seq_data_group = parallel_state.seq_data_group
    nproc_per_node = min(torch.distributed.get_world_size(), torch.cuda.device_count())
    pp_device = torch.distributed.get_rank() % nproc_per_node
    mixed_precision = mixed_precision_dtype(args.mixed_precision)
    sharding_strategy = {'ddp': ShardingStrategy.NO_SHARD,
                           'zero2': ShardingStrategy.SHARD_GRAD_OP,
                           'zero3': ShardingStrategy.FULL_SHARD}[args.dp_type]
    mixed_precision_policy = MixedPrecision(
        param_dtype=mixed_precision, # Param precision
        reduce_dtype=mixed_precision, # Gradient communication precision
        buffer_dtype=mixed_precision, # Buffer precision
        cast_forward_inputs=False,
        cast_root_forward_inputs=False
    )
    backward_prefetch = BackwardPrefetch.BACKWARD_PRE if args.backward_prefetch else None
    forward_prefetch = args.forward_prefetch

    fsdp_args = dict(process_group=seq_data_group,
                    sharding_strategy=sharding_strategy, 
                    mixed_precision=mixed_precision_policy, 
                    backward_prefetch=backward_prefetch,
                    forward_prefetch=forward_prefetch,
                    device_id=pp_device,
                    param_init_fn=meta2cuda,
                    limit_all_gathers=True)

    if parallel_state.pp_prev_rank == None:
        # wrap vocab embedding on the first pipeline stage
        model.vocab_embed = FSDP(model.vocab_embed, **fsdp_args)
    if parallel_state.pp_next_rank == None:
        # wrap final norm and LM head on the last pipeline stage
        model.final_norm = FSDP(model.final_norm, **fsdp_args)
        model.lm_head = FSDP(model.lm_head, **fsdp_args)
    for i in range(len(model.layers)):
        model.layers[i] = FSDP(model.layers[i], **fsdp_args)
        
    model = FSDP(model, **fsdp_args)
    return model


def register_backward_hook(model: torch.nn.Module):
    for m in model.modules():
        if isinstance(m, FSDP):
            if hasattr(m, "_handle"):
                if m._handle != None:
                    m._handle._needs_pre_backward_unshard = True

# def enter_no_sync_context(model):
#     if isinstance(model, FSDP):
#         model.no_sync_context = model.no_sync()
#         model.no_sync_context.__enter__()

# def exit_no_sync_context(model):
#     if isinstance(model, FSDP):
#         model.no_sync_context.__exit__(None, None, None)

# def fsdp_reduce_gradients(model):
#     for m in model.modules():
#         if isinstance(m, FSDP):
#             m.training_state = TrainingState.FORWARD_BACKWARD
#             if hasattr(m, "_handles"):
#                 for handle in m._handles:
#                     handle._training_state = HandleTrainingState.BACKWARD_PRE
#                     _unshard(m, m._handles, m._streams["unshard"], m._streams["pre_unshard"])
#                     _post_backward_hook(m, handle, None)
#             else:
#                 if m._handle != None:
#                     m._handle._training_state = HandleTrainingState.BACKWARD_PRE
#                     _unshard(m, m._handle, m._unshard_stream, m._pre_unshard_stream)
#                     _post_backward_hook(m, m._handle, None)

#     for m in model.modules():
#         if isinstance(m, FSDP) and m._is_root:
#             _post_backward_final_callback(m, m)


def sync_embedding(model):
    if not _tie_word_embeddings_enabled(model):
        return
    if parallel_state.pp_deg == 1:
        _allreduce_word_embedding_no_pipeline(model)
    else:
        if parallel_state.pp_prev_rank == None:
            _allreduce_word_embedding(model, "vocab_embed")
        elif parallel_state.pp_next_rank == None:
            _allreduce_word_embedding(model, "lm_head")


def finalize_wte_grads_func(model):
    if not _tie_word_embeddings_enabled(model):
        return
    if parallel_state.pp_deg == 1:
        _allreduce_word_embedding_grads_no_pipeline(model)
    else:
        if parallel_state.pp_prev_rank == None:
            _allreduce_word_embedding_grads(model, "vocab_embed")
        elif parallel_state.pp_next_rank == None:
            _allreduce_word_embedding_grads(model, "lm_head")


@torch.no_grad()
def finalize_token_grads(model, num_tokens: int) -> int:
    if num_tokens < 0:
        raise RuntimeError(f"num_tokens must be non-negative, got {num_tokens}.")

    total_num_tokens = int(num_tokens)
    if total_num_tokens <= 0:
        raise RuntimeError("Total number of valid tokens in the global batch must be positive.")

    if args.mixed_precision == "fp16":
        return total_num_tokens

    scaling = 1.0 / float(total_num_tokens)
    for param in model.parameters():
        if param.grad is not None:
            param.grad.mul_(scaling)

    return total_num_tokens


def _tie_word_embeddings_enabled(module: torch.nn.Module) -> bool:
    current = module
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if hasattr(current, "tie_word_embeddings"):
            return bool(getattr(current, "tie_word_embeddings"))
        if hasattr(current, "_fsdp_wrapped_module"):
            current = current._fsdp_wrapped_module
            continue
        if hasattr(current, "module"):
            current = current.module
            continue
        break
    return False


@torch.no_grad()
def _allreduce_word_embedding_grads_no_pipeline(model):
    wte = model.vocab_embed
    lm_head = model.lm_head
    if hasattr(wte, "_handles"):
        for wte_handle, lm_head_handle in zip(wte._handles, lm_head._handles):
            assert wte_handle.flat_param.grad is not None
            assert lm_head_handle.flat_param.grad is not None
            wte_handle.flat_param.grad.copy_((wte_handle.flat_param.grad + lm_head_handle.flat_param.grad))
            lm_head_handle.flat_param.grad.copy_((wte_handle.flat_param.grad + lm_head_handle.flat_param.grad))
    else:
        assert wte._handle.flat_param.grad is not None
        assert lm_head._handle.flat_param.grad is not None
        wte._handle.flat_param.grad.copy_((wte._handle.flat_param.grad + lm_head._handle.flat_param.grad))
        lm_head._handle.flat_param.grad.copy_((wte._handle.flat_param.grad + lm_head._handle.flat_param.grad))

@torch.no_grad()
def _allreduce_word_embedding_grads(module, attr_name):
    word_embedding = getattr(module, attr_name)
    if hasattr(word_embedding, "_handles"):
        for handle in word_embedding._handles:
            assert handle.flat_param.grad is not None
            torch.distributed.all_reduce(handle.flat_param.grad, group=parallel_state.embed_group)
    else:
        assert word_embedding._handle.flat_param.grad is not None
        torch.distributed.all_reduce(word_embedding._handle.flat_param.grad, group=parallel_state.embed_group)

@torch.no_grad()
def _allreduce_word_embedding_no_pipeline(model):
    wte = model.vocab_embed
    lm_head = model.lm_head
    if hasattr(wte, "_handles"):
        for wte_handle, lm_head_handle in zip(wte._handles, lm_head._handles):
            assert wte_handle.flat_param.data is not None
            assert lm_head_handle.flat_param.data is not None
            wte_handle.flat_param.data.copy_(wte_handle.flat_param.data + lm_head_handle.flat_param.data)
            lm_head_handle.flat_param.data.copy_(wte_handle.flat_param.data + lm_head_handle.flat_param.data)
    else:
        assert wte._handle.flat_param.data is not None
        assert lm_head._handle.flat_param.data is not None
        wte._handle.flat_param.data.copy_(wte._handle.flat_param.data + lm_head._handle.flat_param.data)
        lm_head._handle.flat_param.data.copy_(wte._handle.flat_param.data + lm_head._handle.flat_param.data)


# For Finalization of Model Gradients
@torch.no_grad()
def _allreduce_word_embedding(model, attr_name):
    word_embedding = getattr(model, attr_name)
    if hasattr(word_embedding, "_handles"):
        for handle in word_embedding._handles:
            assert handle.flat_param.data is not None
            torch.distributed.all_reduce(handle.flat_param.data, op=torch.distributed.ReduceOp.AVG, group=parallel_state.embed_group)
    else:
        assert word_embedding._handle.flat_param.data is not None
        torch.distributed.all_reduce(word_embedding._handle.flat_param.data, op=torch.distributed.ReduceOp.AVG, group=parallel_state.embed_group)
