# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code adapted from the flash-linear-attention project
# and the vLLM RWKV7 implementation.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
#
# This is a standalone triton-ascend implementation of the RWKV7 fused
# recurrent operation with checkpoint support.
# ruff: noqa: E501
# mypy: ignore-errors

import torch

import triton
import triton.language as tl
HAS_TRITON = True




def _fused_recurrent_rwkv7_available() -> bool:
    """Check if triton-ascend is available and can run fused_recurrent_rwkv7."""
    if not HAS_TRITON:
        return False
    if not torch.npu.is_available():
        return False
    return True


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "STORE_CHECKPOINT_STATE": lambda args: args["hc"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def fused_recurrent_rwkv7_fwd_kernel(
    r,
    w,
    k,
    v,
    neg_kk,
    kka,
    o,
    h0,
    ht,
    checkpoint_positions,
    checkpoint_offsets,
    hc,
    cu_seqlens,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STORE_CHECKPOINT_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """
    Fused RWKV7 recurrent forward kernel.

    Key equations:
        b_act_a = b_a
        b_b = b_kk
        b_h = exp(b_w) * b_h + b_b * sum(b_act_a * b_h) + k * v

    Args:
        r: [B, T, H, K] - reception gate
        w: [B, T, H, K] - forget gate (in log space)
        k: [B, T, H, K] - key
        v: [B, T, H, V] - value
        kk: [B, T, H, K] - key normalization
        a: [B, T, H, K] - a gate
        o: [B, T, H, V] - output
        h0: [N, H, K, V] - initial state (N = number of sequences)
        ht: [N, H, K, V] - final state
        checkpoint_positions: [num_checkpoints] - positions to save checkpoints
        checkpoint_offsets: [N+1] - offsets for each sequence's checkpoints
        hc: [num_checkpoints, H, K, V] - checkpoint states
        cu_seqlens: [N+1] - cumulative sequence lengths for varlen
        scale: float - scaling factor for r
    """
    i_v, i_nh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_h = i_nh // H, i_nh % H

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    p_r = r + bos * H * K + i_h * K + o_k
    p_w = w + bos * H * K + i_h * K + o_k
    p_k = k + bos * H * K + i_h * K + o_k
    p_v = v + bos * H * V + i_h * V + o_v
    p_a = neg_kk + bos * H * K + i_h * K + o_k
    p_kk = kka + bos * H * K + i_h * K + o_k
    p_o = o + bos * H * V + i_h * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]
    b_h = tl.zeros([BK, BV], dtype=tl.float32)

    if USE_INITIAL_STATE:
        p_h0 = h0 + i_nh * K * V + o_k[:, None] * V + o_v
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    if STORE_CHECKPOINT_STATE:
        checkpoint_idx = tl.load(checkpoint_offsets + i_n).to(tl.int64)
        checkpoint_end = tl.load(checkpoint_offsets + i_n + 1).to(tl.int64)
        has_checkpoint = checkpoint_idx < checkpoint_end
        checkpoint_pos = tl.load(
            checkpoint_positions + checkpoint_idx,
            mask=has_checkpoint,
            other=0,
        ).to(tl.int64)

    for t in range(0, T):
        b_r = tl.load(p_r, mask=mask_k, other=0).to(tl.float32) * scale
        b_w = tl.load(p_w, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_a = tl.load(p_a, mask=mask_k, other=0).to(tl.float32)
        b_kk = tl.load(p_kk, mask=mask_k, other=0).to(tl.float32)
        b_act_a = b_a
        b_b = b_kk

        decay = tl.exp(-0.6065306597 / (1.0 + tl.exp(-b_w)))
        sa = tl.sum(b_act_a[:, None] * b_h, 0)
        b_h = b_h * decay[:, None] + (b_b[:, None] * sa[None, :] + b_k[:, None] * b_v[None, :])
        b_o = tl.sum(b_h * b_r[:, None], 0)

        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if STORE_CHECKPOINT_STATE:
            should_store = has_checkpoint & (t == checkpoint_pos)
            safe_checkpoint_idx = tl.where(has_checkpoint, checkpoint_idx, 0)
            p_hc = hc + (safe_checkpoint_idx * H + i_h) * K * V + o_k[:, None] * V + o_v
            tl.store(
                p_hc,
                b_h.to(p_hc.dtype.element_ty),
                mask=mask_h & should_store,
            )
            checkpoint_idx += should_store.to(tl.int64)
            has_checkpoint = checkpoint_idx < checkpoint_end
            checkpoint_pos = tl.load(
                checkpoint_positions + checkpoint_idx,
                mask=has_checkpoint,
                other=checkpoint_pos,
            ).to(tl.int64)

        p_r += H * K
        p_w += H * K
        p_k += H * K
        p_v += H * V
        p_a += H * K
        p_kk += H * K
        p_o += H * V

    if STORE_FINAL_STATE:
        p_ht = ht + i_nh * K * V + o_k[:, None] * V + o_v
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)




def wkv(r, w, k, v, neg_kk, kka, state=None):
    B,T,C=r.shape;H=C//64
    shape=(B,T,H,64)
    r,w,k,v,neg_kk,kka=[x.reshape(shape).contiguous() for x in (r,w,k,v,neg_kk,kka)]
    initial=r.new_zeros((B,H,64,64),dtype=torch.float32) if state is None else state
    final=torch.empty_like(initial);out=torch.empty_like(v)
    fused_recurrent_rwkv7_fwd_kernel[(1,B*H)](
        r,w,k,v,neg_kk,kka,out,initial,final,None,None,None,None,1.0,T,
        B=B,H=H,K=64,V=64,BK=64,BV=64,num_warps=4,num_stages=1,enable_fp_fusion=False)
    return out.reshape(B,T,C),final
