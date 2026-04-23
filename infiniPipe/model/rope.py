import torch
from torch import Tensor
from infiniPipe import _rope_ops

class LlamaRotaryPosEmbed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: Tensor, freqs: Tensor) -> Tensor:
        ctx.save_for_backward(freqs)
        return _rope_ops.fused_rope_forward(tensor, freqs)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (freqs,) = ctx.saved_tensors
        grad_input = _rope_ops.fused_rope_backward(grad_output.contiguous(), freqs)
        return grad_input, None

    @staticmethod
    @torch.no_grad()
    def apply_llama3_rope_scaling(
        inv_freq: Tensor,
        factor: float = 8.0,
        low_freq_factor: float = 1.0,
        high_freq_factor: float = 4.0,
        original_max_position_embeddings: int = 8192,
    ) -> Tensor:
        low_freq_wavelen = original_max_position_embeddings / low_freq_factor
        high_freq_wavelen = original_max_position_embeddings / high_freq_factor

        wavelen = 2 * torch.pi / inv_freq
        scaled_inv_freq = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
        smooth_factor = (original_max_position_embeddings / wavelen - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        smoothed_inv_freq = (1 - smooth_factor) * scaled_inv_freq / factor + smooth_factor * scaled_inv_freq
        is_medium_freq = torch.logical_and(
            wavelen <= low_freq_wavelen, wavelen >= high_freq_wavelen
        )
        return torch.where(is_medium_freq, smoothed_inv_freq, scaled_inv_freq)

    @staticmethod
    @torch.no_grad()
    def build_rotary_inv_freq(
        head_dim: int,
        rope_percent: float,
        rope_theta: float,
        rope_scaling: bool = False,
        rope_scaling_factor: float = 8.0,
        rope_scaling_low_freq_factor: float = 1.0,
        rope_scaling_high_freq_factor: float = 4.0,
        rope_scaling_original_max_position_embeddings: int = 8192,
    ) -> Tensor:
        rotary_dim = int(head_dim * rope_percent)
        rotary_dim = rotary_dim if rotary_dim % 2 == 0 else rotary_dim - 1
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        if rope_scaling:
            inv_freq = LlamaRotaryPosEmbed.apply_llama3_rope_scaling(
                inv_freq,
                factor=rope_scaling_factor,
                low_freq_factor=rope_scaling_low_freq_factor,
                high_freq_factor=rope_scaling_high_freq_factor,
                original_max_position_embeddings=rope_scaling_original_max_position_embeddings,
            )
        return inv_freq

    @staticmethod
    @torch.no_grad()
    def build_rotary_freqs(inv_freq: Tensor, position_ids: Tensor, device: torch.device) -> Tensor:
        position_ids = position_ids.to(device=device, dtype=torch.float32)
        inv_freq = inv_freq.to(device=device, dtype=torch.float32)
        freqs = torch.outer(position_ids, inv_freq)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.to(dtype=torch.float32).unsqueeze(1).contiguous()
