import torch
from .flash_attn_compat import _flash_attn_backward, _flash_attn_forward
from utils import SeqChunkMetaData

class FlashAttnWithKVCache(torch.autograd.Function):
    # qkv shape, [S,H,D]
    @staticmethod
    def _flash_attn_forward(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal):
        out, softmax_lse, *rest = _flash_attn_forward(
            q=q,
            k=k,
            v=v,
            k_new=None,
            v_new=None,
            qv=None,
            out_=None,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            cu_seqlens_k_new=None,
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            page_table=None,
            kv_batch_idx=None,
            leftpad_k=None,
            rotary_cos=None,
            rotary_sin=None,
            seqlens_rotary=None,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size_left=-1,
            window_size_right=-1,
            attention_chunk=0,
            softcap=0.0,
            rotary_interleaved=True,
            scheduler_metadata=None,
            num_splits=1,
            pack_gqa=None,
            sm_margin=0,
        )
        return out, softmax_lse

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        kv_cache,
        kv_grad,
        causal,
        softmax_scale,
        chunk_meta: SeqChunkMetaData
    ):
        sequence_id = chunk_meta.sequence_id
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        if chunk_meta.offset == 0 and (sequence_id not in kv_cache.keys()):
            kv_cache[sequence_id] = {"k_cache":[], "v_cache":[]}
            kv_grad[sequence_id] = {"k_grad":[], "v_grad":[]}
        
        if not chunk_meta.is_last_chunk:
            # the last chunk doesn't need to set kv_cache
            if len(kv_cache[sequence_id]["k_cache"]) > chunk_meta.chunk_rank:
                # for checkpointing, drop old kv and set to new
                kv_cache[sequence_id]["k_cache"][chunk_meta.chunk_rank] = k
                kv_cache[sequence_id]["v_cache"][chunk_meta.chunk_rank] = v
            #     del kv_cache[chunk_meta.first_chunk_seq_id]["k_cache"][chunk_meta.chunk_rank]
            #     del kv_cache[chunk_meta.first_chunk_seq_id]["v_cache"][chunk_meta.chunk_rank]
            else:
                kv_cache[sequence_id]["k_cache"].append(k)
                kv_cache[sequence_id]["v_cache"].append(v)
        
        if not chunk_meta.is_last_chunk:
            key = torch.concat(kv_cache[sequence_id]["k_cache"])
            value = torch.concat(kv_cache[sequence_id]["v_cache"])
        else:
            key = torch.concat(kv_cache[sequence_id]["k_cache"] + [k])
            value = torch.concat(kv_cache[sequence_id]["v_cache"] + [v])

        cu_seqlens_q = chunk_meta.cu_seqlens_q
        cu_seqlens_k = chunk_meta.cu_seqlens_k
        if cu_seqlens_q is None or cu_seqlens_k is None:
            raise RuntimeError("chunk_meta cu_seqlens tensors must be prepared before cache attention")
        max_seqlen_q = chunk_meta.max_seqlen_q
        max_seqlen_k = chunk_meta.max_seqlen_k

        out_padded, softmax_lse = FlashAttnWithKVCache._flash_attn_forward(
            q,
            key,
            value,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            causal,
        )

        ctx.chunk_meta = chunk_meta
        ctx.kv_cache = kv_cache
        ctx.kv_grad = kv_grad
        if not chunk_meta.is_last_chunk:
            ctx.save_for_backward(
                q, out_padded, softmax_lse, cu_seqlens_q, cu_seqlens_k
            )
        else:
            ctx.save_for_backward(
                q, k, v, out_padded, softmax_lse, cu_seqlens_q, cu_seqlens_k
            )
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.deterministic = False
        return out_padded 

    @staticmethod
    def backward(ctx, dout, *args):
        sequence_id = ctx.chunk_meta.sequence_id
        if not ctx.chunk_meta.is_last_chunk:
            q, out, softmax_lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
            k = torch.concat(ctx.kv_cache[sequence_id]['k_cache'])
            v = torch.concat(ctx.kv_cache[sequence_id]['v_cache'])
        else:
            q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
            k = torch.concat(ctx.kv_cache[sequence_id]['k_cache'] + [k])
            v = torch.concat(ctx.kv_cache[sequence_id]['v_cache'] + [v])

        chunk_rank = ctx.chunk_meta.chunk_rank
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        head_size_og = dout.size(2)
        dout_padded = dout
        if head_size_og % 8 != 0:
            dout_padded = torch.nn.functional.pad(dout, [0, 8 - head_size_og % 8])
        _flash_attn_backward(
            dout_padded,
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_seqlens_q,
            cu_seqlens_k,
            None,
            None,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            dq,
            dk,
            dv,
            ctx.softmax_scale,
            ctx.causal,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            deterministic=ctx.deterministic,
            sm_margin=0,
        )
        dq = dq[..., : dout.shape[-1]]  # We could have padded the head dimension
        dk = dk[..., : dout.shape[-1]]
        dv = dv[..., : dout.shape[-1]]
        if ctx.chunk_meta.is_last_chunk:
            chunk_sizes = [k_cache.size(0) for k_cache in ctx.kv_cache[sequence_id]['k_cache']]
            offs = 0
            for i in range(chunk_rank):
                ctx.kv_grad[sequence_id]['k_grad'].append(dk[offs: offs + chunk_sizes[i]])
                ctx.kv_grad[sequence_id]['v_grad'].append(dv[offs: offs + chunk_sizes[i]])
                offs += chunk_sizes[i]
            dk = dk[offs:]
            dv = dv[offs:]

        if not ctx.chunk_meta.is_last_chunk:
            chunk_sizes = [k_cache.size(0) for k_cache in ctx.kv_cache[sequence_id]['k_cache']]
            offs = 0
            for i in range(chunk_rank):
                ctx.kv_grad[sequence_id]['k_grad'][i] += dk[offs: offs + chunk_sizes[i]]
                ctx.kv_grad[sequence_id]['v_grad'][i] += dv[offs: offs + chunk_sizes[i]]
                offs += chunk_sizes[i]
            dk = dk[offs:] + ctx.kv_grad[sequence_id]['k_grad'].pop()
            dv = dv[offs:] + ctx.kv_grad[sequence_id]['v_grad'].pop()
            ctx.kv_cache[sequence_id]['k_cache'].pop()
            ctx.kv_cache[sequence_id]['v_cache'].pop()

        if chunk_rank == 0:
            del ctx.kv_cache[sequence_id]
            del ctx.kv_grad[sequence_id]

        return dq, dk, dv, None, None, None, None, None
