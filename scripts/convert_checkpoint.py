import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


PROJECT_ROOT = Path(__file__).resolve().parent.parent
META_CONFIG_DIR = PROJECT_ROOT / "infiniPipe" / "model" / "meta_configs"
MODEL_META_FILES = {
    "llama3.1-8b": "llama-3.1-8b.json",
    "llama3.1-70b": "llama-3.1-70b.json",
    "llama3.2-1b": "llama-3.2-1b.json",
    "qwen3-4b": "qwen3-4b.json",
    "qwen3-8b": "qwen3-8b.json",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Convert checkpoints between HuggingFace and InfiniPipe formats.")
    parser.add_argument(
        "--direction",
        type=str,
        required=True,
        choices=["hf_to_infinipipe", "infinipipe_to_hf"],
    )
    parser.add_argument("--input_path", type=str, required=True, help="Input checkpoint file or directory.")
    parser.add_argument("--output_path", type=str, required=True, help="Output checkpoint directory.")
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        choices=sorted(MODEL_META_FILES.keys()),
        help="InfiniPipe model config name.",
    )
    parser.add_argument(
        "--pp_deg",
        type=int,
        default=1,
        help="Pipeline parallel degree used by InfiniPipe checkpoints.",
    )
    return parser.parse_args()


def load_model_meta(model_name: str):
    meta_path = META_CONFIG_DIR / MODEL_META_FILES[model_name]
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def stage_file(output_dir: Path, pp_rank: int):
    return output_dir / f"stage_{pp_rank:02d}.safetensors"


def checkpoint_meta_file(output_dir: Path):
    return output_dir / "checkpoint_meta.json"


def stage_layer_range(n_layer: int, pp_deg: int, pp_rank: int):
    if n_layer % pp_deg != 0:
        raise ValueError(f"n_layer={n_layer} is not divisible by pp_deg={pp_deg}")
    layers_per_stage = n_layer // pp_deg
    start = pp_rank * layers_per_stage
    end = start + layers_per_stage
    return start, end


def hf_weight_map(input_path: Path):
    if input_path.is_file():
        if input_path.suffix != ".safetensors":
            raise ValueError(f"Unsupported input file: {input_path}")
        return None

    index_path = input_path / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            return json.load(f)["weight_map"]

    single_path = input_path / "model.safetensors"
    if single_path.exists():
        return None

    raise FileNotFoundError(
        f"Could not find model.safetensors or model.safetensors.index.json under {input_path}"
    )


def resolve_hf_tensor_file(input_path: Path, tensor_key: str, weight_map):
    if input_path.is_file():
        return input_path
    if weight_map is None:
        return input_path / "model.safetensors"
    shard_name = weight_map.get(tensor_key)
    if shard_name is None:
        raise KeyError(f"Tensor {tensor_key} not found in HuggingFace index.")
    return input_path / shard_name


def load_hf_tensors(input_path: Path, tensor_keys):
    weight_map = hf_weight_map(input_path)
    file_to_keys = {}
    for key in tensor_keys:
        tensor_file = resolve_hf_tensor_file(input_path, key, weight_map)
        file_to_keys.setdefault(tensor_file, []).append(key)

    loaded = {}
    for tensor_file, keys in file_to_keys.items():
        shard_tensors = load_file(str(tensor_file), device="cpu")
        for key in keys:
            if key not in shard_tensors:
                raise KeyError(f"Tensor {key} missing from shard {tensor_file}")
            loaded[key] = shard_tensors[key].contiguous()
    return loaded


def hf_layer_keys(layer_idx: int):
    prefix = f"model.layers.{layer_idx}"
    keys = [
        f"{prefix}.input_layernorm.weight",
        f"{prefix}.self_attn.q_proj.weight",
        f"{prefix}.self_attn.k_proj.weight",
        f"{prefix}.self_attn.v_proj.weight",
        f"{prefix}.self_attn.o_proj.weight",
        f"{prefix}.post_attention_layernorm.weight",
        f"{prefix}.mlp.gate_proj.weight",
        f"{prefix}.mlp.up_proj.weight",
        f"{prefix}.mlp.down_proj.weight",
    ]
    return keys


def convert_hf_to_infinipipe(input_path: Path, output_path: Path, model_meta, pp_deg: int, model_name: str):
    ensure_dir(output_path)
    n_layer = model_meta["n_layer"]
    tie_embeddings = not model_meta["untie_embeddings_and_output_weights"]

    for pp_rank in range(pp_deg):
        stage_state = {}
        start, end = stage_layer_range(n_layer, pp_deg, pp_rank)
        needed_keys = []
        for layer_idx in range(start, end):
            needed_keys.extend(hf_layer_keys(layer_idx))
            if model_meta.get("qk_layernorm", False):
                hf_prefix = f"model.layers.{layer_idx}"
                needed_keys.extend(
                    [
                        f"{hf_prefix}.self_attn.q_norm.weight",
                        f"{hf_prefix}.self_attn.k_norm.weight",
                    ]
                )
        if pp_rank == 0:
            needed_keys.append("model.embed_tokens.weight")
        if pp_rank == pp_deg - 1:
            needed_keys.append("model.norm.weight")
            if tie_embeddings:
                needed_keys.append("model.embed_tokens.weight")
            if not tie_embeddings:
                needed_keys.append("lm_head.weight")

        hf_state = load_hf_tensors(input_path, needed_keys)
        if pp_rank == 0:
            stage_state["vocab_embed.weight"] = hf_state["model.embed_tokens.weight"]

        local_layer_idx = 0
        for layer_idx in range(start, end):
            prefix = f"layers.{local_layer_idx}"
            hf_prefix = f"model.layers.{layer_idx}"
            stage_state[f"{prefix}.attention.norm.weight"] = hf_state[f"{hf_prefix}.input_layernorm.weight"]
            stage_state[f"{prefix}.attention.attention.qkv_proj.weight"] = torch.cat(
                [
                    hf_state[f"{hf_prefix}.self_attn.q_proj.weight"],
                    hf_state[f"{hf_prefix}.self_attn.k_proj.weight"],
                    hf_state[f"{hf_prefix}.self_attn.v_proj.weight"],
                ],
                dim=0,
            ).contiguous()
            if model_meta.get("qk_layernorm", False):
                stage_state[f"{prefix}.attention.attention.q_norm.weight"] = hf_state[
                    f"{hf_prefix}.self_attn.q_norm.weight"
                ]
                stage_state[f"{prefix}.attention.attention.k_norm.weight"] = hf_state[
                    f"{hf_prefix}.self_attn.k_norm.weight"
                ]
            stage_state[f"{prefix}.attention.attention.o_proj.weight"] = hf_state[
                f"{hf_prefix}.self_attn.o_proj.weight"
            ]
            stage_state[f"{prefix}.mlp.norm.weight"] = hf_state[f"{hf_prefix}.post_attention_layernorm.weight"]
            stage_state[f"{prefix}.mlp.gate_up_proj.weight"] = torch.cat(
                [
                    hf_state[f"{hf_prefix}.mlp.gate_proj.weight"],
                    hf_state[f"{hf_prefix}.mlp.up_proj.weight"],
                ],
                dim=0,
            ).contiguous()
            stage_state[f"{prefix}.mlp.down_proj.weight"] = hf_state[f"{hf_prefix}.mlp.down_proj.weight"]
            local_layer_idx += 1

        if pp_rank == pp_deg - 1:
            stage_state["final_norm.weight"] = hf_state["model.norm.weight"]
            if tie_embeddings:
                stage_state["lm_head.weight"] = hf_state["model.embed_tokens.weight"]
            else:
                stage_state["lm_head.weight"] = hf_state["lm_head.weight"]

        save_file(stage_state, str(stage_file(output_path, pp_rank)))
        print(f"Saved stage {pp_rank} to {stage_file(output_path, pp_rank)}")

    meta = {
        "format": "infiniPipe-safetensors",
        "source_format": "huggingface-safetensors",
        "model_name": model_name,
        "pp_deg": pp_deg,
    }
    with checkpoint_meta_file(output_path).open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_infinipipe_stage(input_path: Path, pp_rank: int):
    file_path = stage_file(input_path, pp_rank)
    if not file_path.exists():
        raise FileNotFoundError(f"Missing InfiniPipe stage file: {file_path}")
    return load_file(str(file_path), device="cpu")


def convert_infinipipe_to_hf(input_path: Path, output_path: Path, model_meta, pp_deg: int):
    ensure_dir(output_path)
    n_layer = model_meta["n_layer"]
    tie_embeddings = not model_meta["untie_embeddings_and_output_weights"]
    hf_state = {}

    for pp_rank in range(pp_deg):
        stage_state = load_infinipipe_stage(input_path, pp_rank)
        start, end = stage_layer_range(n_layer, pp_deg, pp_rank)

        if pp_rank == 0:
            hf_state["model.embed_tokens.weight"] = stage_state["vocab_embed.weight"].contiguous()

        for local_idx, layer_idx in enumerate(range(start, end)):
            prefix = f"layers.{local_idx}"
            hf_prefix = f"model.layers.{layer_idx}"
            hf_state[f"{hf_prefix}.input_layernorm.weight"] = stage_state[
                f"{prefix}.attention.norm.weight"
            ].contiguous()
            qkv_weight = stage_state[f"{prefix}.attention.attention.qkv_proj.weight"]
            hidden_size = model_meta["hidden_size"]
            head_dim = model_meta.get("head_dim", hidden_size // model_meta["n_head"])
            kv_size = model_meta["num_query_groups"] * head_dim
            q_size = model_meta["n_head"] * head_dim
            hf_state[f"{hf_prefix}.self_attn.q_proj.weight"] = qkv_weight[:q_size].contiguous()
            hf_state[f"{hf_prefix}.self_attn.k_proj.weight"] = qkv_weight[q_size : q_size + kv_size].contiguous()
            hf_state[f"{hf_prefix}.self_attn.v_proj.weight"] = qkv_weight[q_size + kv_size :].contiguous()
            if model_meta.get("qk_layernorm", False):
                hf_state[f"{hf_prefix}.self_attn.q_norm.weight"] = stage_state[
                    f"{prefix}.attention.attention.q_norm.weight"
                ].contiguous()
                hf_state[f"{hf_prefix}.self_attn.k_norm.weight"] = stage_state[
                    f"{prefix}.attention.attention.k_norm.weight"
                ].contiguous()
            hf_state[f"{hf_prefix}.self_attn.o_proj.weight"] = stage_state[
                f"{prefix}.attention.attention.o_proj.weight"
            ].contiguous()
            hf_state[f"{hf_prefix}.post_attention_layernorm.weight"] = stage_state[
                f"{prefix}.mlp.norm.weight"
            ].contiguous()
            gate_up_weight = stage_state[f"{prefix}.mlp.gate_up_proj.weight"]
            gate_size = model_meta["ffn_hidden_size"]
            hf_state[f"{hf_prefix}.mlp.gate_proj.weight"] = gate_up_weight[:gate_size].contiguous()
            hf_state[f"{hf_prefix}.mlp.up_proj.weight"] = gate_up_weight[gate_size:].contiguous()
            hf_state[f"{hf_prefix}.mlp.down_proj.weight"] = stage_state[
                f"{prefix}.mlp.down_proj.weight"
            ].contiguous()

        if pp_rank == pp_deg - 1:
            hf_state["model.norm.weight"] = stage_state["final_norm.weight"].contiguous()
            hf_state["lm_head.weight"] = stage_state["lm_head.weight"].contiguous()

    save_file(hf_state, str(output_path / "model.safetensors"))
    print(f"Saved HuggingFace checkpoint to {output_path / 'model.safetensors'}")

    if tie_embeddings:
        embed_weight = hf_state["model.embed_tokens.weight"]
        lm_head_weight = hf_state["lm_head.weight"]
        if not torch.equal(embed_weight, lm_head_weight):
            print("Warning: tied-embedding model has different embed/lm_head tensors after conversion.")


def main():
    args = parse_args()
    input_path = Path(args.input_path).resolve()
    output_path = Path(args.output_path).resolve()
    model_meta = load_model_meta(args.model_name)

    if args.direction == "hf_to_infinipipe":
        convert_hf_to_infinipipe(input_path, output_path, model_meta, args.pp_deg, args.model_name)
        return

    convert_infinipipe_to_hf(input_path, output_path, model_meta, args.pp_deg)


if __name__ == "__main__":
    main()
