import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .mpu import parallel_state


def stage_layer_range(n_layer: int, pp_deg: int, pp_rank: int):
    if n_layer % pp_deg != 0:
        raise ValueError(f"n_layer={n_layer} is not divisible by pp_deg={pp_deg}")
    layers_per_stage = n_layer // pp_deg
    start = pp_rank * layers_per_stage
    end = start + layers_per_stage
    return start, end


def resolve_hf_checkpoint_file(hf_path: Path):
    if hf_path.is_file():
        return hf_path
    single_file = hf_path / "model.safetensors"
    if single_file.exists():
        return single_file
    index_file = hf_path / "model.safetensors.index.json"
    if index_file.exists():
        return index_file
    raise FileNotFoundError(f"Unsupported HuggingFace checkpoint path: {hf_path}")


def load_hf_tensors(hf_path: Path, tensor_keys):
    resolved_path = resolve_hf_checkpoint_file(hf_path)
    if resolved_path.name == "model.safetensors":
        state = load_file(str(resolved_path), device="cpu")
        return {key: state[key].contiguous() for key in tensor_keys}

    with resolved_path.open("r", encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    file_to_keys = {}
    for key in tensor_keys:
        shard_name = weight_map.get(key)
        if shard_name is None:
            raise KeyError(f"Tensor {key} not found in HuggingFace index {resolved_path}")
        file_to_keys.setdefault(hf_path / shard_name, []).append(key)

    tensors = {}
    for shard_path, keys in file_to_keys.items():
        shard_state = load_file(str(shard_path), device="cpu")
        for key in keys:
            tensors[key] = shard_state[key].contiguous()
    return tensors


def resolve_infinipipe_checkpoint_dir(input_path: Path):
    meta_file = input_path / "checkpoint_meta.json"
    if meta_file.exists():
        return input_path
    iter_dirs = sorted(
        [child for child in input_path.iterdir() if child.is_dir() and child.name.startswith("iter_")]
    )
    if not iter_dirs:
        raise FileNotFoundError(f"No InfiniPipe checkpoint directory found under {input_path}")
    return iter_dirs[-1]


def pack_grouped_qkv(q_weight: torch.Tensor, k_weight: torch.Tensor, v_weight: torch.Tensor, config):
    heads_per_group = config.n_head // config.num_query_groups
    q_weight = q_weight.view(config.num_query_groups, heads_per_group * config.head_dim, config.hidden_size)
    k_weight = k_weight.view(config.num_query_groups, config.head_dim, config.hidden_size)
    v_weight = v_weight.view(config.num_query_groups, config.head_dim, config.hidden_size)
    return torch.cat([q_weight, k_weight, v_weight], dim=1).reshape(-1, config.hidden_size).contiguous()


def unpack_grouped_qkv(qkv_weight: torch.Tensor, config):
    heads_per_group = config.n_head // config.num_query_groups
    qkv_weight = qkv_weight.view(
        config.num_query_groups,
        (heads_per_group + 2) * config.head_dim,
        config.hidden_size,
    )
    q_weight = qkv_weight[:, : heads_per_group * config.head_dim, :]
    k_weight = qkv_weight[:, heads_per_group * config.head_dim : (heads_per_group + 1) * config.head_dim, :]
    v_weight = qkv_weight[:, (heads_per_group + 1) * config.head_dim :, :]
    return (
        q_weight.reshape(config.hidden_size, config.hidden_size).contiguous(),
        k_weight.reshape(config.num_query_groups * config.head_dim, config.hidden_size).contiguous(),
        v_weight.reshape(config.num_query_groups * config.head_dim, config.hidden_size).contiguous(),
    )


def load_stage_state_from_hf(hf_path: Path, config):
    tie_embeddings = not config.untie_embeddings_and_output_weights
    start, end = stage_layer_range(config.n_layer, parallel_state.pp_deg, parallel_state.pp_rank)
    stage_state = {}
    needed_keys = []

    if parallel_state.pp_rank == 0:
        needed_keys.append("model.embed_tokens.weight")

    for global_layer_idx in range(start, end):
        hf_prefix = f"model.layers.{global_layer_idx}"
        needed_keys.extend(
            [
                f"{hf_prefix}.input_layernorm.weight",
                f"{hf_prefix}.self_attn.q_proj.weight",
                f"{hf_prefix}.self_attn.k_proj.weight",
                f"{hf_prefix}.self_attn.v_proj.weight",
                f"{hf_prefix}.self_attn.o_proj.weight",
                f"{hf_prefix}.post_attention_layernorm.weight",
                f"{hf_prefix}.mlp.gate_proj.weight",
                f"{hf_prefix}.mlp.up_proj.weight",
                f"{hf_prefix}.mlp.down_proj.weight",
            ]
        )
        if getattr(config, "qk_layernorm", False):
            needed_keys.extend(
                [
                    f"{hf_prefix}.self_attn.q_norm.weight",
                    f"{hf_prefix}.self_attn.k_norm.weight",
                ]
            )

    if parallel_state.pp_next_rank is None:
        needed_keys.append("model.norm.weight")
        if tie_embeddings:
            needed_keys.append("model.embed_tokens.weight")
        else:
            needed_keys.append("lm_head.weight")

    hf_state = load_hf_tensors(hf_path, needed_keys)

    if parallel_state.pp_rank == 0:
        stage_state["vocab_embed.weight"] = hf_state["model.embed_tokens.weight"]

    for local_layer_idx, global_layer_idx in enumerate(range(start, end)):
        prefix = f"layers.{local_layer_idx}"
        hf_prefix = f"model.layers.{global_layer_idx}"
        stage_state[f"{prefix}.attention.norm.weight"] = hf_state[f"{hf_prefix}.input_layernorm.weight"]
        stage_state[f"{prefix}.attention.attention.qkv_proj.weight"] = pack_grouped_qkv(
            hf_state[f"{hf_prefix}.self_attn.q_proj.weight"],
            hf_state[f"{hf_prefix}.self_attn.k_proj.weight"],
            hf_state[f"{hf_prefix}.self_attn.v_proj.weight"],
            config,
        )
        if getattr(config, "qk_layernorm", False):
            stage_state[f"{prefix}.attention.attention.q_norm.weight"] = hf_state[
                f"{hf_prefix}.self_attn.q_norm.weight"
            ]
            stage_state[f"{prefix}.attention.attention.k_norm.weight"] = hf_state[
                f"{hf_prefix}.self_attn.k_norm.weight"
            ]
        stage_state[f"{prefix}.attention.attention.o_proj.weight"] = hf_state[f"{hf_prefix}.self_attn.o_proj.weight"]
        stage_state[f"{prefix}.mlp.norm.weight"] = hf_state[f"{hf_prefix}.post_attention_layernorm.weight"]
        stage_state[f"{prefix}.mlp.gate_up_proj.weight"] = torch.cat(
            [
                hf_state[f"{hf_prefix}.mlp.gate_proj.weight"],
                hf_state[f"{hf_prefix}.mlp.up_proj.weight"],
            ],
            dim=0,
        ).contiguous()
        stage_state[f"{prefix}.mlp.down_proj.weight"] = hf_state[f"{hf_prefix}.mlp.down_proj.weight"]

    if parallel_state.pp_next_rank is None:
        stage_state["final_norm.weight"] = hf_state["model.norm.weight"]
        if tie_embeddings:
            stage_state["lm_head.weight"] = hf_state["model.embed_tokens.weight"]
        else:
            stage_state["lm_head.weight"] = hf_state["lm_head.weight"]

    return stage_state


def convert_stage_full_to_hf(stage_state, config):
    start, end = stage_layer_range(config.n_layer, parallel_state.pp_deg, parallel_state.pp_rank)
    hf_state = {}
    tie_embeddings = not config.untie_embeddings_and_output_weights

    if parallel_state.pp_rank == 0:
        hf_state["model.embed_tokens.weight"] = stage_state["vocab_embed.weight"].contiguous()

    for local_idx, global_idx in enumerate(range(start, end)):
        prefix = f"layers.{local_idx}"
        hf_prefix = f"model.layers.{global_idx}"
        hf_state[f"{hf_prefix}.input_layernorm.weight"] = stage_state[f"{prefix}.attention.norm.weight"].contiguous()
        qkv_weight = stage_state[f"{prefix}.attention.attention.qkv_proj.weight"]
        q_weight, k_weight, v_weight = unpack_grouped_qkv(qkv_weight, config)
        hf_state[f"{hf_prefix}.self_attn.q_proj.weight"] = q_weight
        hf_state[f"{hf_prefix}.self_attn.k_proj.weight"] = k_weight
        hf_state[f"{hf_prefix}.self_attn.v_proj.weight"] = v_weight
        if getattr(config, "qk_layernorm", False):
            hf_state[f"{hf_prefix}.self_attn.q_norm.weight"] = stage_state[
                f"{prefix}.attention.attention.q_norm.weight"
            ].contiguous()
            hf_state[f"{hf_prefix}.self_attn.k_norm.weight"] = stage_state[
                f"{prefix}.attention.attention.k_norm.weight"
            ].contiguous()
        hf_state[f"{hf_prefix}.self_attn.o_proj.weight"] = stage_state[
            f"{prefix}.attention.attention.o_proj.weight"
        ].contiguous()
        hf_state[f"{hf_prefix}.post_attention_layernorm.weight"] = stage_state[f"{prefix}.mlp.norm.weight"].contiguous()
        gate_up = stage_state[f"{prefix}.mlp.gate_up_proj.weight"]
        gate_size = config.ffn_hidden_size
        hf_state[f"{hf_prefix}.mlp.gate_proj.weight"] = gate_up[:gate_size].contiguous()
        hf_state[f"{hf_prefix}.mlp.up_proj.weight"] = gate_up[gate_size:].contiguous()
        hf_state[f"{hf_prefix}.mlp.down_proj.weight"] = stage_state[f"{prefix}.mlp.down_proj.weight"].contiguous()

    if parallel_state.pp_next_rank is None:
        hf_state["model.norm.weight"] = stage_state["final_norm.weight"].contiguous()
        if not tie_embeddings:
            hf_state["lm_head.weight"] = stage_state["lm_head.weight"].contiguous()

    return hf_state
