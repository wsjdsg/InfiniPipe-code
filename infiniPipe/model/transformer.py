import torch
import torch.distributed as dist
import torch.utils
import torch.utils.checkpoint
from torch import Tensor, nn
from typing import Any, Tuple

# Original implementation uses FA3.
from .flash_attn_compat import flash_attn_varlen_func
from einops import rearrange

from utils import SeqChunkMetaData, parallel_state
from .flash_attn_kvcache import FlashAttnWithKVCache
from .rope import LlamaRotaryPosEmbed
import torch.nn.functional as F

class Embedding(nn.Module):
    def __init__(self, embed_size, embedding_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(embed_size, embedding_dim))

    def forward(self, inputs):
        return F.embedding(inputs, self.weight)

RMSNorm = nn.RMSNorm

@torch.compile(fullgraph=True)
def swiglu(y: torch.Tensor) -> torch.Tensor:
    y_1, y_2 = torch.chunk(y, 2, dim=-1)
    return F.silu(y_1) * y_2

def swiglu_impl(input: torch.Tensor):
    return swiglu(input)


class LlamaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = LlamaAttention(config)
        self.mlp = LlamaMLP(config)

    def forward(self, hidden_states, rotary_freqs, chunk_meta: SeqChunkMetaData, checkpoint):
        def custom_forward(hidden_states, rotary_freqs, chunk_meta):
            hidden_states = self.attention(hidden_states, rotary_freqs, chunk_meta)
            hidden_states = self.mlp(hidden_states)
            return hidden_states

        if checkpoint:
            return torch.utils.checkpoint.checkpoint(
                custom_forward, hidden_states, rotary_freqs, chunk_meta, use_reentrant=False
            )
        return custom_forward(hidden_states, rotary_freqs, chunk_meta)


class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_epsilon,
        )
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.ffn_hidden_size, bias=False)
        self.down_proj = nn.Linear(config.ffn_hidden_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        hidden_states = swiglu_impl(self.gate_up_proj(hidden_states))
        hidden_states = self.down_proj(hidden_states)
        return hidden_states + residual


class LlamaAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_epsilon,
        )
        self.attention = ParallelAttention(config)

    def forward(self, hidden_states, rotary_freqs, chunk_meta):
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        hidden_states = self.attention(hidden_states, rotary_freqs, chunk_meta)
        return hidden_states + residual


class FlashSelfAttention(nn.Module):
    def __init__(self, causal=False, softmax_scale=None, device=None, dtype=None):
        super().__init__()
        assert flash_attn_varlen_func is not None, (
            "Please install FlashAttention-3 first, e.g., with pip install flash-attn"
        )
        assert rearrange is not None, "Please install einops first, e.g., with pip install einops"
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.kv_cache = {}
        self.kv_grad = {}

    def forward(self, q, k, v, chunk_meta: SeqChunkMetaData):
        assert all((i.dtype in [torch.float16, torch.bfloat16] for i in (q, k, v)))
        assert all((i.is_cuda for i in (q, k, v)))
        q, k, v = [x.squeeze(0) for x in [q, k, v]]
        if chunk_meta.use_cache:
            output = FlashAttnWithKVCache.apply(
                q,
                k,
                v,
                self.kv_cache,
                self.kv_grad,
                self.causal,
                self.softmax_scale,
                chunk_meta,
            )
        else:
            cu_seqlens_q = chunk_meta.cu_seqlens_q
            cu_seqlens_k = chunk_meta.cu_seqlens_k
            if cu_seqlens_q is None or cu_seqlens_k is None:
                raise RuntimeError("chunk_meta cu_seqlens tensors must be prepared before attention")
            max_seqlen_q = max_seqlen_k = chunk_meta.max_seqlen_q
            output = flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                softmax_scale=self.softmax_scale,
                causal=self.causal,
            )
        return output.unsqueeze(0)


class ParallelAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim
        self.n_head = config.n_head
        self.num_query_groups = config.num_query_groups
        self.num_heads_per_group = self.n_head // self.num_query_groups
        query_projection_size = self.n_head * self.head_dim
        kv_projection_size = self.num_query_groups * self.head_dim
        self.qkv_proj = nn.Linear(
            config.hidden_size, query_projection_size + 2 * kv_projection_size, bias=False
        )
        self.q_norm = (
            RMSNorm(self.head_dim, eps=config.rms_norm_epsilon) if getattr(config, "qk_layernorm", False) else None
        )
        self.k_norm = (
            RMSNorm(self.head_dim, eps=config.rms_norm_epsilon) if getattr(config, "qk_layernorm", False) else None
        )
        local_attn = FlashSelfAttention(causal=True)
        self.dist_attn = DistributedAttention(local_attn, parallel_state.sp_group, gather_idx=1)
        self.o_proj = nn.Linear(query_projection_size, config.hidden_size, bias=False)

    def forward(self, hidden_states, rotary_freqs, chunk_meta: SeqChunkMetaData):
        mixed_x_layer = self.qkv_proj(hidden_states)
        new_tensor_shape = mixed_x_layer.size()[:-1] + (
            self.num_query_groups,
            (self.num_heads_per_group + 2) * self.head_dim,
        )
        mixed_x_layer = mixed_x_layer.view(*new_tensor_shape)
        query_layer, key_layer, value_layer = torch.split(
            mixed_x_layer,
            [self.num_heads_per_group * self.head_dim, self.head_dim, self.head_dim],
            dim=2,
        )
        query_layer = query_layer.reshape(query_layer.size(0), self.n_head, self.head_dim)
        if self.q_norm is not None:
            query_layer = self.q_norm(query_layer)
        if self.k_norm is not None:
            key_layer = self.k_norm(key_layer)
        query_layer = LlamaRotaryPosEmbed.apply(query_layer, rotary_freqs)
        key_layer = LlamaRotaryPosEmbed.apply(key_layer, rotary_freqs)
        batch_dim_idx = 0
        query_layer = query_layer.unsqueeze(0)
        key_layer = key_layer.unsqueeze(0)
        value_layer = value_layer.unsqueeze(0)
        context_layer = self.dist_attn(query_layer, key_layer, value_layer, batch_dim_idx, chunk_meta)
        context_layer = context_layer.squeeze(0).reshape(hidden_states.size(0), -1).contiguous()
        return self.o_proj(context_layer)


def post_all2all(scatter_idx, batch_dim_idx, seq_world_size, bs, seq_len, num_head, head_dim):
    def post_func(input):
        if batch_dim_idx == 0:
            if scatter_idx < 2:
                output = input.permute(1, 2, 0, 3, 4).contiguous()
                output = output.reshape(
                    bs, seq_len // seq_world_size, seq_world_size * num_head, head_dim
                ).contiguous()
            else:
                output = input.permute(1, 0, 2, 3, 4).contiguous()
                output = output.reshape(
                    bs, seq_world_size * seq_len, num_head // seq_world_size, head_dim
                ).contiguous()
        else:
            if scatter_idx < 2:
                output = input.permute(1, 2, 0, 3, 4).contiguous()
                output = output.reshape(
                    seq_len // seq_world_size, bs, seq_world_size * num_head, head_dim
                ).contiguous()
            else:
                output = input.reshape(
                    seq_len * seq_world_size, bs, num_head // seq_world_size, head_dim
                ).contiguous()
        return output

    return post_func


def single_all_to_all(input, scatter_idx, gather_idx, batch_dim_idx, group, async_op=False, handle=None, type=None):
    seq_world_size = dist.get_world_size(group)
    if batch_dim_idx != 0 or input.dim() != 4:
        raise RuntimeError("single_all_to_all only supports [batch, token, head, dim] tensors")
    bs, seq_len, num_heads, head_dim = input.shape
    if scatter_idx < 2:
        input_t = input.reshape(
            [bs, seq_world_size, seq_len // seq_world_size, num_heads, head_dim]
        ).permute(1, 0, 2, 3, 4).contiguous()
        post_all2all_fun = post_all2all(
            scatter_idx, batch_dim_idx, seq_world_size, bs, seq_len, num_heads, head_dim
        )
    else:
        assert num_heads % seq_world_size == 0, (
            f"Number of heads ({num_heads}) must be divisible by the sequence parallel "
            f"size ({seq_world_size})!"
        )
        input_t = input.reshape(
            [bs, seq_len, seq_world_size, num_heads // seq_world_size, head_dim]
        ).permute(2, 0, 1, 3, 4).contiguous()
        post_all2all_fun = post_all2all(
            scatter_idx, batch_dim_idx, seq_world_size, bs, seq_len, num_heads, head_dim
        )

    output = torch.empty_like(input_t)
    work = dist.all_to_all_single(output, input_t, group=group, async_op=async_op)

    if async_op:
        if type in ("dq", "dk"):
            handle[type + "_work"] = work
            handle[type + "_grad"] = output
            handle[type + "_post_all2all_func"] = post_all2all_fun
            return output

    return post_all2all_fun(output)


class _SeqAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        input: Tensor,
        scatter_idx: int,
        gather_idx: int,
        batch_dim_idx: int,
        stream=None,
        handle=None,
        type=None,
        is_fwd=True,
    ) -> Tensor:
        ctx.group = group
        ctx.scatter_idx = scatter_idx
        ctx.gather_idx = gather_idx
        ctx.stream = stream
        ctx.handle = handle
        ctx.type = type
        ctx.batch_dim_idx = batch_dim_idx
        if ctx.handle is None:
            return single_all_to_all(input, scatter_idx, gather_idx, batch_dim_idx, group, False)
        return input

    @staticmethod
    def backward(ctx: Any, *grad_output: Tensor) -> Tuple[None, Tensor, None, None]:
        return (
            None,
            _SeqAllToAll.apply(
                ctx.group,
                *grad_output,
                ctx.gather_idx,
                ctx.scatter_idx,
                ctx.batch_dim_idx,
                ctx.stream,
                ctx.handle,
                ctx.type,
                False,
            ),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class DistributedAttention(nn.Module):
    def __init__(
        self,
        local_attention: nn.Module,
        sequence_process_group: dist.ProcessGroup,
        scatter_idx: int = 2,
        gather_idx: int = 0,
        sp_stream=None,
    ) -> None:
        super().__init__()
        self.local_attn = local_attention
        self.spg = sequence_process_group
        self.scatter_idx = scatter_idx
        self.gather_idx = gather_idx
        self.sp_overlap_comm = False
        self.overlap_handles = None
        self.sp_stream = sp_stream

    def _sp_world_size(self) -> int:
        if self.spg is None or not dist.is_available() or not dist.is_initialized():
            return 1
        return dist.get_world_size(self.spg)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, batch_dim_idx: int, *args: Any, **kwargs) -> Tensor:
        if self._sp_world_size() > 1:
            query_layer = _SeqAllToAll.apply(
                self.spg, query, self.scatter_idx, self.gather_idx, batch_dim_idx, None, self.overlap_handles, "q"
            )
            key_layer = _SeqAllToAll.apply(
                self.spg, key, self.scatter_idx, self.gather_idx, batch_dim_idx, None, self.overlap_handles, "k"
            )
            value_layer = _SeqAllToAll.apply(
                self.spg, value, self.scatter_idx, self.gather_idx, batch_dim_idx, None, self.overlap_handles, "v"
            )
        else:
            query_layer, key_layer, value_layer = query, key, value

        query_layer, key_layer, value_layer = [x.squeeze(0) for x in (query_layer, key_layer, value_layer)]
        head_dim = query_layer.shape[-1]
        context_layer = self.local_attn(query_layer, key_layer, value_layer, *args, **kwargs)
        context_layer = context_layer.view(context_layer.shape[0], context_layer.shape[1], -1, head_dim)
        if self._sp_world_size() > 1:
            return _SeqAllToAll.apply(
                self.spg,
                context_layer,
                self.gather_idx,
                self.scatter_idx,
                batch_dim_idx,
                self.sp_stream,
                self.overlap_handles,
                "o",
            )
        return context_layer
