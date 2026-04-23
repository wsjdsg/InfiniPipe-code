from dataclasses import dataclass
from typing import Any, Dict
import json
import os

import torch


@dataclass
class LlamaConfig:
    vocab_size: int = 128256
    hidden_size: int = 4096
    n_head: int = 32
    head_dim: int | None = None
    num_query_groups: int = 8
    ffn_hidden_size: int = 14336
    n_layer: int = 32
    max_position_embedding: int = 131072
    rope_theta: float = 500000.0
    rope_percent: float = 1.0
    rope_scaling: bool = True
    rope_scaling_factor: float = 8.0
    rope_scaling_low_freq_factor: float = 1.0
    rope_scaling_high_freq_factor: float = 4.0
    rope_scaling_original_max_position_embeddings: int = 8192
    rms_norm_epsilon: float = 1e-5
    untie_embeddings_and_output_weights: bool = True
    qk_layernorm: bool = False

    def __init__(self, data: Dict[str, Any] | None = None):
        if data is None:
            data = {}
        for field_name, field_def in self.__dataclass_fields__.items():
            setattr(self, field_name, data.get(field_name, field_def.default))
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.n_head


path_dict = {
    "llama3.1-8b": "llama-3.1-8b.json",
    "llama3.1-70b": "llama-3.1-70b.json",
    "llama3.2-1b": "llama-3.2-1b.json",
    "qwen3-4b": "qwen3-4b.json",
    "qwen3-8b": "qwen3-8b.json",
}


def mixed_precision_dtype(mixed_precision):
    return {"fp32": torch.float, "fp16": torch.float16, "bf16": torch.bfloat16}[mixed_precision]


def config_from_meta(args) -> LlamaConfig:
    meta_config_dir = os.path.dirname(__file__)
    config_json_file = os.path.join(meta_config_dir, "..", "model", "meta_configs", path_dict[args.model_name])
    with open(config_json_file, "r") as f:
        params = json.load(f)
    config = LlamaConfig(params)
    config.max_position_embedding = max(config.max_position_embedding, args.seq_length)
    config.params_dtype = mixed_precision_dtype(args.mixed_precision)

    args.hidden_size = config.hidden_size
    args.n_layer = config.n_layer
    args.n_head = config.n_head
    args.head_dim = config.head_dim
    args.num_query_groups = config.num_query_groups
    args.ffn_hidden_size = config.ffn_hidden_size
    args.vocab_size = config.vocab_size
    return config
