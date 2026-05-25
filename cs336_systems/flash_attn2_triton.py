import math
import torch
import triton
import triton.language as tl

@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES: tl.constexpr,
    N_KEYS: tl.constexpr,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    # program ids
    pid_q = tl.program_id(0)  # query tile id
    pid_b = tl.program_id(1)  # batch id

    # block pointers for Q/K/V/O/L tiles
    # block pointers encapsulate base, shape, strides, and OOB handling;
    # advancing them avoids re-materializing raw pointer arithmetic in the loop
    Q_bp = tl.make_block_ptr(
        base=Q_ptr + pid_b * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(pid_q * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_bp = tl.make_block_ptr(
        base=K_ptr + pid_b * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    V_bp = tl.make_block_ptr(
        base=V_ptr + pid_b * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    O_bp = tl.make_block_ptr(
        base=O_ptr + pid_b * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(pid_q * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    L_bp = tl.make_block_ptr(
        base=L_ptr + pid_b * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(pid_q * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    # load in q
    q = tl.load(Q_bp, boundary_check=(0, 1), padding_option="zero")  # (Q_TILE_SIZE, D)
    q_rawtype = q.dtype
    q = q.to(tl.float32)
    # init buffer for write
    m = tl.full((Q_TILE_SIZE,), -float('inf'), dtype=tl.float32) # (Q_TILE_SIZE,)
    l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    acc = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32) # (Q_TILE_SIZE, D)   

    # iterate over K/V tile by advancing block pointers (instead of re-building raw pointers)
    K_it = K_bp
    V_it = V_bp
    for _ in range(0, N_KEYS, K_TILE_SIZE):
        k = tl.load(K_it, boundary_check=(0, 1), padding_option="zero").to(tl.float32)  # (K_TILE_SIZE, D)
        v = tl.load(V_it, boundary_check=(0, 1), padding_option="zero").to(tl.float32)  # (K_TILE_SIZE, D)

        s = tl.dot(q, tl.trans(k)) * scale# (Q_TILE_SIZE, K_TILE_SIZE)

        # online softmax update
        m_new = tl.maximum(m, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None]) # (Q_TILE_SIZE, K_TILE_SIZE)

        alpha = tl.exp(m - m_new)
        l_new = alpha * l + tl.sum(p, axis=1) 

        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(v.dtype), v)

        m = m_new
        l = l_new

        # advance K/V block pointers to the next tile along the sequence dimension
        K_it = K_it.advance((K_TILE_SIZE, 0))
        V_it = V_it.advance((K_TILE_SIZE, 0))      
    
    o = (acc / l[:, None]).to(q_rawtype)
    tl.store(O_bp, o, boundary_check=(0, 1))


    L = m + tl.log(l)  # [Bq]
    tl.store(L_bp, L, boundary_check=(0,))



class FlashAttention2Triton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, is_causal):
        B, Q, D = q.shape
        K = k.shape[1]
        scale = 1.0 / math.sqrt(D)

        Bq = 32
        Bk = 32

        o = torch.empty((B, Q, D), device=q.device, dtype=q.dtype)
        L = torch.empty((B, Q), device=q.device, dtype=torch.float32)

        grid = (triton.cdiv(Q, Bq), B)
        flash_fwd_kernel[grid](
            q, k, v,
            o, L,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            L.stride(0), L.stride(1),
            N_QUERIES=Q,
            N_KEYS=K,
            scale=scale,
            D=D,
            Q_TILE_SIZE=Bq,
            K_TILE_SIZE=Bk,
            IS_CAUSAL=is_causal,
        )

        # save for backward
        ctx.save_for_backward(L, q, k, v, o)
        ctx.is_causal = is_causal
        return o