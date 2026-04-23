import contextlib
import torch
import torch.distributed
from torch import Tensor, nn
from torch.utils.checkpoint import set_device_states

from .fused_cross_entropy import fused_cross_entropy_2d
from .transformer import Embedding, LlamaBlock, RMSNorm
from utils import (
    LlamaConfig,
    Operate,
    ScheduleMetaData,
    SeqChunkMetaData,
    parallel_state,
    record_fwd_states,
)

from .rope import LlamaRotaryPosEmbed

class LlamaModel(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.tie_word_embeddings = not config.untie_embeddings_and_output_weights
        if parallel_state.pp_rank == 0:
            self.vocab_embed = Embedding(config.vocab_size, config.hidden_size)
        assert config.n_layer % parallel_state.pp_deg == 0
        self.layers = nn.ModuleList(
            [LlamaBlock(config) for _ in range(config.n_layer // parallel_state.pp_deg)]
        )
        self.rotary_inv_freq = LlamaRotaryPosEmbed.build_rotary_inv_freq(
            config.head_dim,
            config.rope_percent,
            config.rope_theta,
            rope_scaling=getattr(config, "rope_scaling", False),
            rope_scaling_factor=getattr(config, "rope_scaling_factor", 8.0),
            rope_scaling_low_freq_factor=getattr(config, "rope_scaling_low_freq_factor", 1.0),
            rope_scaling_high_freq_factor=getattr(config, "rope_scaling_high_freq_factor", 4.0),
            rope_scaling_original_max_position_embeddings=getattr(
                config, "rope_scaling_original_max_position_embeddings", 8192
            ),
        )
        if parallel_state.pp_next_rank is None:
            self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_epsilon)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, schedule_meta: ScheduleMetaData):
        from utils import fwd_states

        if schedule_meta.op == Operate.FWD:
            chunk_meta = schedule_meta.chunk_meta
            if (chunk_meta.sequence_id, chunk_meta.chunk_rank) not in fwd_states:
                return self.custom_forward(schedule_meta.input, schedule_meta, schedule_meta.ckpt_layer)
            return self.fwd_with_previous_context(
                schedule_meta.input, schedule_meta, schedule_meta.ckpt_layer
            )
        return None

    def fwd_with_previous_context(self, input_tensor, schedule_meta, ckpt_layer):
        from utils import fwd_states

        chunk_meta = schedule_meta.chunk_meta
        rng_devices = []
        idx_tuple = (chunk_meta.sequence_id, chunk_meta.chunk_rank)
        had_device_in_fwd = fwd_states[idx_tuple]["had_device_in_fwd"]
        device = fwd_states[idx_tuple]["device"]
        fwd_devices = fwd_states[idx_tuple]["fwd_devices"]
        fwd_cpu_state = fwd_states[idx_tuple]["fwd_cpu_state"]
        fwd_device_states = fwd_states[idx_tuple]["fwd_device_states"]
        device_autocast_kwargs = fwd_states[idx_tuple]["device_autocast_kwargs"]
        cpu_autocast_kwargs = fwd_states[idx_tuple]["cpu_autocast_kwargs"]
        if had_device_in_fwd:
            rng_devices = fwd_devices
        with torch.random.fork_rng(devices=rng_devices, enabled=True, device_type=device):
            torch.set_rng_state(fwd_cpu_state)
            if had_device_in_fwd:
                set_device_states(fwd_devices, fwd_device_states)

            device_autocast_ctx = (
                torch.amp.autocast(device_type=device, **device_autocast_kwargs)
                if torch.amp.is_autocast_available(device)
                else contextlib.nullcontext()
            )
            with (
                torch.enable_grad(),
                device_autocast_ctx,
                torch.cpu.amp.autocast(**cpu_autocast_kwargs),  # type: ignore[attr-defined]
            ):
                outputs = self.custom_forward(input_tensor, schedule_meta, ckpt_layer)
        del fwd_states[idx_tuple]
        return outputs

    def fwd_without_record_activation(
        self, input_tensor: Tensor, chunk_meta: SeqChunkMetaData, ckpt_layer=0
    ):
        record_fwd_states(input_tensor, chunk_meta)
        with torch.no_grad():
            schedule_meta = ScheduleMetaData(input=input_tensor, chunk_meta=chunk_meta)
            schedule_meta.prepare_for_train(
                sp_rank=parallel_state.sp_rank,
                sp_deg=parallel_state.sp_deg,
            )
            return self.custom_forward(input_tensor, schedule_meta, ckpt_layer)

    def compute_loss(self, logits: torch.Tensor, labels: torch.Tensor):
        return fused_cross_entropy_2d(logits, labels)

    def custom_forward(self, input_tensor: Tensor, schedule_meta: ScheduleMetaData, ckpt_layer):
        chunk_meta = schedule_meta.chunk_meta
        hidden_states = input_tensor.cuda()
        if parallel_state.pp_rank == 0:
            tokens = hidden_states
            hidden_states = self.vocab_embed(tokens)
        rotary_freqs = LlamaRotaryPosEmbed.build_rotary_freqs(
            self.rotary_inv_freq,
            schedule_meta.position_ids,
            hidden_states.device,
        )
        for layer in self.layers[:ckpt_layer]:
            hidden_states = layer(hidden_states, rotary_freqs, chunk_meta, True)
        for layer in self.layers[ckpt_layer:]:
            hidden_states = layer(hidden_states, rotary_freqs, chunk_meta, False)
        if parallel_state.pp_next_rank is None:
            labels = schedule_meta.labels
            if labels is None:
                raise RuntimeError("schedule_meta.labels must be materialized on the last pipeline stage before loss computation.")
            if labels.shape[0] != hidden_states.shape[0]:
                raise RuntimeError(
                    f"labels length {labels.shape[0]} does not match hidden_states length {hidden_states.shape[0]}"
                )
            hidden_states = self.final_norm(hidden_states)
            logits = self.lm_head(hidden_states)
            token_loss = self.compute_loss(logits, labels)
            loss_mask = schedule_meta.loss_mask
            if loss_mask is None:
                loss_mask = torch.ones_like(token_loss, dtype=torch.float32)
            loss = torch.sum(token_loss.reshape(-1).float() * loss_mask.reshape(-1).float())
            return loss
        return hidden_states
