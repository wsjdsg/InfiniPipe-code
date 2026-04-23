from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _online_softmax_kernel(
        X_ptr,
        X_stride,
        Y_ptr,
        Y_stride,
        m_d_X_y_ptr,
        m_d_X_y_stride,
        rank,
        n_cols,
        ignore_idx,
        n_non_ignore,
        BLOCK_SIZE: tl.constexpr,
    ):
        program_id = tl.program_id(0).to(tl.int64)
        X_ptr += program_id * X_stride
        Y_ptr += program_id * Y_stride
        y = tl.load(Y_ptr)

        if y != ignore_idx:
            tl.atomic_add(n_non_ignore, 1)

        vocab_start_idx = rank * n_cols
        vocab_end_idx = (rank + 1) * n_cols
        if y >= vocab_start_idx:
            if y < vocab_end_idx:
                X_y = tl.load(X_ptr + y - vocab_start_idx).to(tl.float32)
            else:
                X_y = float("-inf")
        else:
            X_y = float("-inf")

        m_d_X_y_ptr += program_id * m_d_X_y_stride * 3
        m = float("-inf")
        d = 0.0

        for i in range(0, n_cols, BLOCK_SIZE):
            X_offsets = i + tl.arange(0, BLOCK_SIZE)
            X_block = tl.load(X_ptr + X_offsets, mask=X_offsets < n_cols, other=float("-inf")).to(
                tl.float32
            )
            block_max = tl.max(X_block)
            m_new = tl.maximum(m, block_max)
            d = d * tl.exp(m - m_new) + tl.sum(tl.exp(X_block - m_new))
            m = m_new

        tl.store(m_d_X_y_ptr, m)
        tl.store(m_d_X_y_ptr + m_d_X_y_stride, d)
        tl.store(m_d_X_y_ptr + (2 * m_d_X_y_stride), X_y)


    @triton.jit
    def _cross_entropy_kernel(
        X_ptr,
        X_stride,
        Y_ptr,
        Y_stride,
        loss_ptr,
        loss_stride,
        m_d_X_y_ptr,
        m_d_X_y_stride,
        rank,
        world_size,
        ignore_idx,
        n_cols,
        n_rows,
        n_non_ignore,
        reduce_loss: tl.constexpr,
        label_smoothing: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        program_id = tl.program_id(0).to(tl.int64)
        n_non_ignore = tl.load(n_non_ignore)

        X_ptr += program_id * X_stride
        Y_ptr += program_id * Y_stride
        y = tl.load(Y_ptr)

        if y == ignore_idx:
            for i in range(0, n_cols, BLOCK_SIZE):
                X_offsets = i + tl.arange(0, BLOCK_SIZE)
                tl.store(X_ptr + X_offsets, 0.0, mask=X_offsets < n_cols)
            return

        loss_ptr += program_id * loss_stride
        m_d_X_y_ptr += program_id * 3 * m_d_X_y_stride

        m = tl.load(m_d_X_y_ptr)
        d = tl.load(m_d_X_y_ptr + m_d_X_y_stride)
        ori_X_y = tl.load(m_d_X_y_ptr + (2 * m_d_X_y_stride))

        for i in range(1, world_size):
            offset = i * 3 * n_rows * m_d_X_y_stride
            access_ptr = m_d_X_y_ptr + offset
            m_new = tl.load(access_ptr)
            d_new = tl.load(access_ptr + m_d_X_y_stride)
            X_y_new = tl.load(access_ptr + (2 * m_d_X_y_stride))

            d = d * tl.exp(m - tl.maximum(m, m_new)) + d_new * tl.exp(
                m_new - tl.maximum(m, m_new)
            )
            m = tl.maximum(m, m_new)
            ori_X_y = tl.maximum(ori_X_y, X_y_new)

        scaled_x_sum = 0.0
        eps = label_smoothing / (n_cols * world_size)

        for i in range(0, n_cols, BLOCK_SIZE):
            X_offsets = i + tl.arange(0, BLOCK_SIZE)
            X_block = tl.load(X_ptr + X_offsets, mask=X_offsets < n_cols, other=float("-inf"))
            grad_dtype = X_block.dtype
            X_block = X_block.to(tl.float32)
            if label_smoothing > 0:
                scaled_x_sum += tl.sum(tl.where(X_offsets < n_cols, -eps * X_block, 0.0))
            if reduce_loss:
                X_block = (tl.exp(X_block - m) / d - eps) / n_non_ignore
            else:
                X_block = tl.exp(X_block - m) / d - eps
            tl.store(X_ptr + X_offsets, X_block.to(grad_dtype), mask=X_offsets < n_cols)

        tl.debug_barrier()

        loss = -(ori_X_y - m - tl.log(d))
        if label_smoothing > 0:
            smooth_loss = scaled_x_sum + label_smoothing * (m + tl.log(d))
            loss = loss * (1 - label_smoothing) + smooth_loss

        vocab_start_idx = rank * n_cols
        vocab_end_idx = (rank + 1) * n_cols
        if y >= vocab_start_idx:
            if y < vocab_end_idx:
                X_y = tl.load(X_ptr + y - vocab_start_idx)
                if reduce_loss:
                    X_y += -(1 - label_smoothing) / n_non_ignore
                else:
                    X_y += -(1 - label_smoothing)
                tl.store(X_ptr + y - vocab_start_idx, X_y)

        tl.store(loss_ptr, loss)


    @triton.jit
    def _element_mul_kernel(
        X_ptr,
        X_stride,
        grad_output_ptr,
        grad_output_stride,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        program_id = tl.program_id(0).to(tl.int64)
        X_ptr += program_id * X_stride
        grad_output_ptr += program_id * grad_output_stride
        grad_output = tl.load(grad_output_ptr)

        for i in range(0, n_cols, BLOCK_SIZE):
            X_offsets = i + tl.arange(0, BLOCK_SIZE)
            X_block = tl.load(X_ptr + X_offsets, mask=X_offsets < n_cols)
            tl.store(X_ptr + X_offsets, X_block * grad_output, mask=X_offsets < n_cols)


    MAX_FUSED_SIZE = 65536 // 2


    def _cross_entropy_forward_2d(logits: torch.Tensor, target: torch.Tensor):
        total_token, vocab_size = logits.shape
        block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab_size))

        loss = torch.zeros(total_token, dtype=torch.float32, device=logits.device)
        mdxy = torch.zeros(total_token * 3, dtype=torch.float32, device=logits.device)
        n_non_ignore = torch.zeros(1, dtype=torch.int64, device=logits.device)

        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        if target.stride(-1) != 1:
            target = target.contiguous()

        _online_softmax_kernel[(total_token,)](
            X_ptr=logits,
            X_stride=logits.stride(-2),
            Y_ptr=target,
            Y_stride=target.stride(-1),
            m_d_X_y_ptr=mdxy,
            m_d_X_y_stride=mdxy.stride(-1),
            rank=0,
            n_cols=vocab_size,
            ignore_idx=-100,
            n_non_ignore=n_non_ignore,
            BLOCK_SIZE=block_size,
            num_warps=32,
        )

        n_non_ignore = torch.clamp(n_non_ignore, min=1)

        _cross_entropy_kernel[(total_token,)](
            X_ptr=logits,
            X_stride=logits.stride(-2),
            Y_ptr=target,
            Y_stride=target.stride(-1),
            loss_ptr=loss,
            loss_stride=loss.stride(-1),
            m_d_X_y_ptr=mdxy,
            m_d_X_y_stride=mdxy.stride(-1),
            rank=0,
            world_size=1,
            ignore_idx=-100,
            n_cols=vocab_size,
            n_rows=total_token,
            n_non_ignore=n_non_ignore,
            reduce_loss=False,
            label_smoothing=0.0,
            BLOCK_SIZE=block_size,
            num_warps=32,
        )

        return loss, logits


    def _cross_entropy_backward_2d(logits: torch.Tensor, grad_output: torch.Tensor):
        total_token, vocab_size = logits.shape
        if not torch.equal(grad_output, torch.tensor(1.0, device=grad_output.device)):
            block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab_size))
            _element_mul_kernel[(total_token,)](
                logits,
                logits.stride(-2),
                grad_output.contiguous(),
                1 if grad_output.numel() > 1 else 0,
                vocab_size,
                BLOCK_SIZE=block_size,
                num_warps=32,
            )
        return logits


class _FusedCrossEntropy2D(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, target):
        if not HAS_TRITON:
            raise RuntimeError("Triton is required for fused cross entropy.")
        loss, logits = _cross_entropy_forward_2d(logits, target)
        ctx.save_for_backward(logits.detach())
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        (logits,) = ctx.saved_tensors
        grad_logits = _cross_entropy_backward_2d(logits, grad_output)
        return grad_logits, None


def fused_cross_entropy_2d(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if logits.dim() != 2:
        raise RuntimeError(f"Expected logits to have shape [total_token, vocab], got {logits.shape}")
    if target.dim() != 1:
        raise RuntimeError(f"Expected target to have shape [total_token], got {target.shape}")
    return _FusedCrossEntropy2D.apply(logits, target)
