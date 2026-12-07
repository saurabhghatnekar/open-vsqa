"""
Open-VSQA v6 + Blackwell NVFP4 End-to-End 14B Video Generation Engine (LightWan2.2-A14B).

Quality & Speed Architecture (sm_120a):
  1. Open-VSQA v6 (`vsqa_v6_sla_128x64`):
       - Exact LightWan2.2 1D (BLKQ=128, BLKK=64) SLA routing (4x finer than 256-tok cubes, zero 4-frame RoPE cancellation!)
       - Smooth-K (`K - K_mean`) for BOTH routing AND NVFP4 K quantization (exact softmax identity, 30x higher dynamic range!)
       - Smooth-V (`V - V_mean` + register-fused `+ V_mean` epilogue, exact softmax identity!)
       - Per-16-key independent ue4m3 P scaling (`scale_vec::4X`, 4 independent scales per 64-key tile!)
       - Native sm_120a `mxf4nvf4.m16n8k64` + `ldmatrix.x4` + 3-stage single-barrier ring buffer (~900 TFLOPS, 0 spills!)
  2. Native cuBLASLt NVFP4 GEMMs (`torch._scaled_mm`, ~1,460 TFLOPS) on pre-swizzled LightWan2.2-A14B weights
     with vertically fused QKV weight matrix [15360, 5120]
  3. Fused sm_120a DiT epilogues (`dit_ops_sm120.cu` v3)
  4. Precomputed per-prompt Cross-Attention KV cache across all 40 blocks
  5. Exact LightX2V `WanStepDistillScheduler` + parallel GPU-resident `TAEHV` (`taew2_1`) raw-latent decoder
"""

import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


def wan_sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Exact WanModel sinusoidal embedding ([cos, sin] order, float64 freqs)."""
    assert dim % 2 == 0
    half = dim // 2
    pos = position.to(torch.float64)
    freqs = torch.pow(
        10000.0,
        -torch.arange(half, device=position.device, dtype=torch.float64) / half,
    )
    sinusoid = torch.outer(pos, freqs)
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1).to(torch.float32)


def build_wan_3d_rope_raster(
    latent_t: int,
    latent_hp: int,
    latent_wp: int,
    head_dim: int = 128,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precomputes exact Wan2.1/Wan2.2 3D RoPE (cos, sin) of shape [N, 64] float32
    in exact 1D raster order [T, Hp, Wp] matching LightWan2.2-A14B's (BLKQ=128, BLKK=64) SLA training order.
    """
    d = head_dim
    c_t = (d - 4 * (d // 6)) // 2  # 22
    c_h = (2 * (d // 6)) // 2      # 21
    c_w = (2 * (d // 6)) // 2      # 21

    def rope_1d(max_len: int, c_dim: int) -> torch.Tensor:
        idx = torch.arange(max_len, device=device, dtype=torch.float64)
        inv_freq = 1.0 / torch.pow(
            10000.0, torch.arange(0, c_dim, device=device, dtype=torch.float64) / c_dim
        )
        return torch.outer(idx, inv_freq)

    ft = rope_1d(latent_t, c_t).view(latent_t, 1, 1, c_t).expand(latent_t, latent_hp, latent_wp, c_t)
    fh = rope_1d(latent_hp, c_h).view(1, latent_hp, 1, c_h).expand(latent_t, latent_hp, latent_wp, c_h)
    fw = rope_1d(latent_wp, c_w).view(1, 1, latent_wp, c_w).expand(latent_t, latent_hp, latent_wp, c_w)
    angles = torch.cat([ft, fh, fw], dim=-1).reshape(latent_t * latent_hp * latent_wp, 64)
    return torch.cos(angles).float().contiguous(), torch.sin(angles).float().contiguous()


@dataclass
class NVFP4LinearParams:
    w_fp4_t: torch.Tensor
    w_sf_swiz: torch.Tensor
    bias: torch.Tensor
    alpha: float
    igs: float


@dataclass
class CrossAttnKVCache:
    k_pads: torch.Tensor        # [40, 40, L_pad, 128] bf16
    v_t_pads: torch.Tensor      # [40, 40, 128, L_pad] bf16
    pad_meta_i32: torch.Tensor  # [2] int32 on CUDA: [L_eff, pad_idx]
    pad_log_f32: torch.Tensor   # [1] float32 on CUDA: [pad_log_weight]
    L_pad: int
    cache_id: int


_KV_CACHE_COUNTER = 0
_SHARED_GRAPH_POOL = None


def _get_shared_graph_pool():
    global _SHARED_GRAPH_POOL
    if _SHARED_GRAPH_POOL is None:
        _SHARED_GRAPH_POOL = torch.cuda.graph_pool_handle()
    return _SHARED_GRAPH_POOL


class LightWan22Block:
    """Single Wan2.2-A14B DiT Block running 100% NVFP4 Linears + Open-VSQA v6 (128x64 Smooth-K/V + Per-16 P)."""

    def __init__(self, f_handle, prefix: str, dit_ops_mod, device: str = "cuda"):
        def load_raw(name: str):
            w_u8 = f_handle.get_tensor(f"{prefix}.{name}.weight").to(device, non_blocking=True).contiguous()
            ws = f_handle.get_tensor(f"{prefix}.{name}.weight_scale").to(device, non_blocking=True).contiguous()
            bias = f_handle.get_tensor(f"{prefix}.{name}.bias").to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()
            alpha = float(f_handle.get_tensor(f"{prefix}.{name}.alpha").item())
            igs = float(f_handle.get_tensor(f"{prefix}.{name}.input_global_scale").item())
            return w_u8, ws, bias, alpha, igs

        def load_nvfp4(name: str) -> NVFP4LinearParams:
            w_u8, ws, bias, alpha, igs = load_raw(name)
            return NVFP4LinearParams(
                w_fp4_t=w_u8.view(torch.float4_e2m1fn_x2).T,
                w_sf_swiz=ws,
                bias=bias,
                alpha=alpha,
                igs=igs,
            )

        self.modulation = f_handle.get_tensor(f"{prefix}.modulation").to(device=device, dtype=torch.float32, non_blocking=True).squeeze(0).contiguous()
        self.norm3_w = f_handle.get_tensor(f"{prefix}.norm3.weight").to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()
        self.norm3_b = f_handle.get_tensor(f"{prefix}.norm3.bias").to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()

        wq, wsq, bq, aq, igsq = load_raw("self_attn.q")
        wk, wsk, bk, ak, igsk = load_raw("self_attn.k")
        wv, wsv, bv, av, igsv = load_raw("self_attn.v")
        self.sa_qkv_w_t = torch.cat([wq, wk, wv], dim=0).contiguous().view(torch.float4_e2m1fn_x2).T
        self.sa_qkv_sf = torch.cat([wsq, wsk, wsv], dim=0).contiguous()
        self.sa_q_bias, self.sa_k_bias, self.sa_v_bias = bq, bk, bv

        self.sa_igs_common = igsq
        self.sa_alpha_q = aq
        self.sa_alpha_k = ak * (igsk / igsq)
        self.sa_alpha_v = av * (igsv / igsq)

        self.sa_o = load_nvfp4("self_attn.o")
        self.sa_norm_q = f_handle.get_tensor(f"{prefix}.self_attn.norm_q.weight").to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()
        self.sa_norm_k = f_handle.get_tensor(f"{prefix}.self_attn.norm_k.weight").to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()

        self.ca_q = load_nvfp4("cross_attn.q")
        self.ca_k = load_nvfp4("cross_attn.k")
        self.ca_v = load_nvfp4("cross_attn.v")
        self.ca_o = load_nvfp4("cross_attn.o")
        self.ca_norm_q = f_handle.get_tensor(f"{prefix}.cross_attn.norm_q.weight").to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()
        self.ca_norm_k = f_handle.get_tensor(f"{prefix}.cross_attn.norm_k.weight").to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()

        self.ffn0 = load_nvfp4("ffn.0")
        self.ffn2 = load_nvfp4("ffn.2")

    def precompute_cross_kv_into(
        self,
        context_bf16: torch.Tensor,
        dit_ops_mod,
        L_eff: int,
        k_pad_dst: torch.Tensor,    # [40, L_pad, 128] pre-zeroed
        v_t_pad_dst: torch.Tensor,  # [40, 128, L_pad] pre-zeroed
    ) -> None:
        L_txt = context_bf16.shape[0]
        ck_fp4, ck_sf = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(
            context_bf16, None, 1.0, self.ca_k.igs, False
        )
        k_raw = torch._scaled_mm(ck_fp4, self.ca_k.w_fp4_t, scale_a=ck_sf, scale_b=self.ca_k.w_sf_swiz, out_dtype=torch.bfloat16)
        k_txt = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(k_raw, self.ca_k.bias, self.ca_norm_k, self.ca_k.alpha, 1e-6)
        k_txt = k_txt.view(L_txt, 40, 128).transpose(0, 1)  # [40, L_txt, 128]

        if abs(self.ca_v.igs - self.ca_k.igs) < 1e-6:
            cv_fp4, cv_sf = ck_fp4, ck_sf
        else:
            cv_fp4, cv_sf = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(
                context_bf16, None, 1.0, self.ca_v.igs, False
            )
        v_raw = torch._scaled_mm(cv_fp4, self.ca_v.w_fp4_t, scale_a=cv_sf, scale_b=self.ca_v.w_sf_swiz, out_dtype=torch.bfloat16)
        v_txt = (v_raw * self.ca_v.alpha + self.ca_v.bias).view(L_txt, 40, 128).transpose(0, 1)  # [40, L_txt, 128]

        k_pad_dst[:, :L_eff, :].copy_(k_txt[:, :L_eff, :])
        v_t_pad_dst[:, :, :L_eff].copy_(v_txt[:, :L_eff, :].transpose(1, 2))

    def forward(
        self,
        x: torch.Tensor,          # [N, 5120] bf16, IN-PLACE updated (native 1D raster order!)
        x_fp4: torch.Tensor,      # [N, 2560] fp4x2 pre-quantized for sa_qkv
        x_sf: torch.Tensor,       # [N, 320] fp8 swizzled scales for sa_qkv
        gate_msa: torch.Tensor,   # [5120] bf16
        shift_mlp: torch.Tensor,  # [5120] bf16
        scale_mlp: torch.Tensor,  # [5120] bf16
        gate_mlp: torch.Tensor,   # [5120] bf16
        next_msa: Optional[Tuple[torch.Tensor, torch.Tensor, float]],  # (shift, scale, igs) of next block
        rope_cos: torch.Tensor,   # [N, 64] float32
        rope_sin: torch.Tensor,   # [N, 64] float32
        k_pad: torch.Tensor,      # [40, L_pad, 128] bf16
        v_t_pad: torch.Tensor,    # [40, 128, L_pad] bf16
        pad_meta_i32: torch.Tensor,  # [2] int32 on CUDA: [L_eff, pad_idx]
        pad_log_f32: torch.Tensor,   # [1] float32 on CUDA: [pad_log_weight]
        topk_k64: int,
        vsqa_mod,
        dit_ops_mod,
        attn_mode: str = "vsqa",  # "vsqa" | "sparse_bf16" | "dense_fa2"
        stage_timers: Optional[Dict[str, float]] = None,
        vsqa_variant: int = 5,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        N = x.shape[0]
        sm_scale = 128.0 ** -0.5

        def _rec():
            if stage_timers is None:
                return None
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev

        def _acc(key: str, ev0):
            if stage_timers is not None and ev0 is not None:
                ev1 = torch.cuda.Event(enable_timing=True)
                ev1.record()
                torch.cuda.synchronize()
                stage_timers[key] = stage_timers.get(key, 0.0) + ev0.elapsed_time(ev1)

        # ---- 1. Self-Attention (1 Fused QKV NVFP4 GEMM!) ----
        t0 = _rec()
        qkv_raw = torch._scaled_mm(
            x_fp4, self.sa_qkv_w_t, scale_a=x_sf, scale_b=self.sa_qkv_sf, out_dtype=torch.bfloat16
        )
        _acc("sa_qkv_ms", t0)

        t0 = _rec()
        if attn_mode == "vsqa":
            # v6: Exact LightWan2.2 1D (BLKQ=128, BLKK=64) SLA + Smooth-K + Smooth-V + Per-16 P
            # + EXP-720p WIN #3: Direct fused NVFP4 output epilogue (zero 786MB o_heads write/read!)
            q_fp4, q_sf, q_pool = dit_ops_mod.fused_q_rmsnorm_rope_pool128_quant(
                qkv_raw, 0, self.sa_q_bias, self.sa_norm_q, rope_cos, rope_sin, self.sa_alpha_q, 1e-6
            )
            k_fp4, k_sf, k_pool_centered = dit_ops_mod.fused_k_rmsnorm_rope_chunk64_smooth_quant(
                qkv_raw, 5120, self.sa_k_bias, self.sa_norm_k, rope_cos, rope_sin, self.sa_alpha_k, 1e-6
            )
            v_fp4, v_sf, v_mean = dit_ops_mod.fused_v_smooth_quant_transpose_64(
                qkv_raw, 10240, self.sa_v_bias, self.sa_alpha_v
            )
            _acc("sa_prep_ms", t0)

            t0 = _rec()
            # Drop redundant `* sm_scale` before topk (positive constant doesn't change topk indices!)
            sc = torch.bmm(q_pool, k_pool_centered.transpose(-2, -1))
            if hasattr(dit_ops_mod, "fast_topk_bf16_i32") and sc.dtype == torch.bfloat16 and sc.size(-1) <= 16384:
                topk_idx_i32 = dit_ops_mod.fast_topk_bf16_i32(sc, topk_k64)
            else:
                _, topk_idx = torch.topk(sc, k=topk_k64, dim=-1, sorted=False)
                topk_idx_i32 = topk_idx.to(torch.int32)
            o_fp4, o_sf = vsqa_mod.vsqa_v7_sla_128x64_quant_nvfp4_variant(
                q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean,
                topk_idx_i32, sm_scale, self.sa_o.igs, vsqa_variant
            )
            del qkv_raw, q_fp4, q_sf, q_pool, k_fp4, k_sf, k_pool_centered, v_fp4, v_sf, v_mean, sc, topk_idx_i32
            _acc("sa_vsqa_ms", t0)
            t0 = _rec()
        elif attn_mode == "sparse_bf16":
            # Fair Open-Source BF16 Block-Sparse baseline: EXACT same 1D (128x64) centered SLA routing,
            # computed in exact BF16 via native Triton `_sla_attn_fwd` (ZERO torch.gather copies!)
            from engine.turbodiffusion_engine import triton_block_sparse_bf16_attn

            q_raw = qkv_raw[:, :5120].contiguous()
            k_raw = qkv_raw[:, 5120:10240].contiguous()
            v_raw = qkv_raw[:, 10240:].contiguous()
            del qkv_raw
            q = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(q_raw, self.sa_q_bias, self.sa_norm_q, self.sa_alpha_q, 1e-6).view(N, 40, 64, 2).float()
            k = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(k_raw, self.sa_k_bias, self.sa_norm_k, self.sa_alpha_k, 1e-6).view(N, 40, 64, 2).float()
            del q_raw, k_raw
            rc, rs = rope_cos.unsqueeze(1), rope_sin.unsqueeze(1)
            q_rot = torch.stack([q[..., 0] * rc - q[..., 1] * rs, q[..., 0] * rs + q[..., 1] * rc], dim=-1).view(N, 40, 128).transpose(0, 1).to(torch.bfloat16).contiguous()
            k_rot = torch.stack([k[..., 0] * rc - k[..., 1] * rs, k[..., 0] * rs + k[..., 1] * rc], dim=-1).view(N, 40, 128).transpose(0, 1).to(torch.bfloat16).contiguous()
            del q, k
            v_h = (v_raw * self.sa_alpha_v + self.sa_v_bias).view(N, 40, 128).transpose(0, 1).contiguous()
            del v_raw

            num_q128 = N // 128
            num_k64 = N // 64
            q_pool = q_rot.view(40, num_q128, 128, 128).mean(dim=2)
            k_pool = k_rot.view(40, num_k64, 64, 128).mean(dim=2)
            k_pool_c = k_pool - k_pool.mean(dim=1, keepdim=True)
            _, topk_idx = torch.topk(torch.bmm(q_pool, k_pool_c.transpose(-2, -1)), k=topk_k64, dim=-1, sorted=False)

            o_heads = triton_block_sparse_bf16_attn(q_rot, k_rot, v_h, topk_idx, sm_scale, blk_q=128, blk_k=64)
            del q_rot, k_rot, v_h, q_pool, k_pool, k_pool_c, topk_idx
            _acc("sa_vsqa_ms", t0)
            t0 = _rec()
            # fused_head_transpose_quant_nvfp4 expects 4D [40, num_q128, 128, 128] (computes N = size(1) * size(2))
            o_fp4, o_sf = dit_ops_mod.fused_head_transpose_quant_nvfp4(o_heads, self.sa_o.igs)
            del o_heads
        elif attn_mode == "sage3":
            from sageattn3 import sageattn3_blackwell

            q_raw = qkv_raw[:, :5120].contiguous()
            k_raw = qkv_raw[:, 5120:10240].contiguous()
            v_raw = qkv_raw[:, 10240:].contiguous()
            del qkv_raw
            q = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(q_raw, self.sa_q_bias, self.sa_norm_q, self.sa_alpha_q, 1e-6).view(N, 40, 64, 2).float()
            k = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(k_raw, self.sa_k_bias, self.sa_norm_k, self.sa_alpha_k, 1e-6).view(N, 40, 64, 2).float()
            del q_raw, k_raw
            rc, rs = rope_cos.unsqueeze(1), rope_sin.unsqueeze(1)
            q_rot = torch.stack([q[..., 0] * rc - q[..., 1] * rs, q[..., 0] * rs + q[..., 1] * rc], dim=-1).view(1, N, 40, 128).transpose(1, 2).to(torch.bfloat16).contiguous()
            k_rot = torch.stack([k[..., 0] * rc - k[..., 1] * rs, k[..., 0] * rs + k[..., 1] * rc], dim=-1).view(1, N, 40, 128).transpose(1, 2).to(torch.bfloat16).contiguous()
            del q, k
            v_h = (v_raw * self.sa_alpha_v + self.sa_v_bias).view(1, N, 40, 128).transpose(1, 2).contiguous()
            del v_raw
            o_h = sageattn3_blackwell(q_rot, k_rot, v_h, is_causal=False)
            del q_rot, k_rot, v_h
            o_flat = o_h.transpose(1, 2).contiguous()
            del o_h
            _acc("sa_vsqa_ms", t0)
            t0 = _rec()
            o_fp4, o_sf = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(o_flat.view(N, 5120), None, 1.0, self.sa_o.igs, False)
            del o_flat
        else:
            q_raw = qkv_raw[:, :5120].contiguous()
            k_raw = qkv_raw[:, 5120:10240].contiguous()
            v_raw = qkv_raw[:, 10240:].contiguous()
            q = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(q_raw, self.sa_q_bias, self.sa_norm_q, self.sa_alpha_q, 1e-6).view(N, 40, 64, 2).float()
            k = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(k_raw, self.sa_k_bias, self.sa_norm_k, self.sa_alpha_k, 1e-6).view(N, 40, 64, 2).float()
            rc, rs = rope_cos.unsqueeze(1), rope_sin.unsqueeze(1)
            q_rot = torch.stack([q[..., 0] * rc - q[..., 1] * rs, q[..., 0] * rs + q[..., 1] * rc], dim=-1).view(1, N, 40, 128).transpose(1, 2).to(torch.bfloat16)
            k_rot = torch.stack([k[..., 0] * rc - k[..., 1] * rs, k[..., 0] * rs + k[..., 1] * rc], dim=-1).view(1, N, 40, 128).transpose(1, 2).to(torch.bfloat16)
            v_h = (v_raw * self.sa_alpha_v + self.sa_v_bias).view(1, N, 40, 128).transpose(1, 2).contiguous()
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
                o_h = F.scaled_dot_product_attention(q_rot, k_rot, v_h)
            o_flat = o_h.transpose(1, 2)
            if not o_flat.is_contiguous():
                o_flat = o_flat.contiguous()
            o_fp4, o_sf = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(o_flat.view(N, 5120), None, 1.0, self.sa_o.igs, False)
            _acc("sa_vsqa_ms", t0)
            t0 = _rec()

        o_raw = torch._scaled_mm(o_fp4, self.sa_o.w_fp4_t, scale_a=o_sf, scale_b=self.sa_o.w_sf_swiz, out_dtype=torch.bfloat16)
        # EXP-720p WIN #1: Fused SA residual + norm3 + NVFP4 quant (1 pass over x!)
        xc_fp4, xc_sf = dit_ops_mod.fused_residual_adaln_quant_nvfp4(
            x, o_raw, self.sa_o.bias, gate_msa, self.sa_o.alpha,
            self.norm3_b, self.norm3_w, 1e-6, self.ca_q.igs, False
        )
        _acc("sa_out_ms", t0)

        # ---- 2. Cross-Attention (EXP-720p WIN #2: Fused Q-RMSNorm + Exact Pad-Folded MMA + Fused NVFP4 Quant!) ----
        t0 = _rec()
        cq_raw = torch._scaled_mm(xc_fp4, self.ca_q.w_fp4_t, scale_a=xc_sf, scale_b=self.ca_q.w_sf_swiz, out_dtype=torch.bfloat16)
        ca_fp4, ca_sf = dit_ops_mod.fused_cross_attn_rmsnorm_padfold_quant_nvfp4_dev(
            cq_raw, self.ca_q.bias, self.ca_norm_q, self.ca_q.alpha, 1e-6,
            k_pad, v_t_pad, pad_meta_i32, pad_log_f32, sm_scale, self.ca_o.igs
        )
        co_raw = torch._scaled_mm(ca_fp4, self.ca_o.w_fp4_t, scale_a=ca_sf, scale_b=self.ca_o.w_sf_swiz, out_dtype=torch.bfloat16)
        # EXP-720p WIN #1: Fused CA residual + FFN AdaLN + NVFP4 quant (1 pass over x!)
        xf_fp4, xf_sf = dit_ops_mod.fused_residual_adaln_quant_nvfp4(
            x, co_raw, self.ca_o.bias, None, self.ca_o.alpha,
            shift_mlp, scale_mlp, 1e-6, self.ffn0.igs, True
        )
        _acc("cross_attn_ms", t0)

        # ---- 3. FFN ----
        t0 = _rec()
        h_raw = torch._scaled_mm(xf_fp4, self.ffn0.w_fp4_t, scale_a=xf_sf, scale_b=self.ffn0.w_sf_swiz, out_dtype=torch.bfloat16)
        h_fp4, h_sf = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(
            h_raw, self.ffn0.bias, self.ffn0.alpha, self.ffn2.igs, True
        )
        y_raw = torch._scaled_mm(h_fp4, self.ffn2.w_fp4_t, scale_a=h_sf, scale_b=self.ffn2.w_sf_swiz, out_dtype=torch.bfloat16)
        if next_msa is not None:
            # EXP-720p WIN #1: Fused FFN residual + NEXT block SA AdaLN + NVFP4 quant (1 pass over x!)
            next_shift_msa, next_scale_msa, next_sa_igs = next_msa
            next_x_fp4, next_x_sf = dit_ops_mod.fused_residual_adaln_quant_nvfp4(
                x, y_raw, self.ffn2.bias, gate_mlp, self.ffn2.alpha,
                next_shift_msa, next_scale_msa, 1e-6, next_sa_igs, True
            )
        else:
            dit_ops_mod.fused_alpha_bias_gate_residual(x, y_raw, self.ffn2.bias, gate_mlp, self.ffn2.alpha)
            next_x_fp4, next_x_sf = None, None
        _acc("ffn_ms", t0)

        return x, next_x_fp4, next_x_sf


class LightWan22Expert:
    """One 14B MoE Expert (high-noise or low-noise) loaded completely into VRAM (~7.5 GB NVFP4)."""

    def __init__(self, safetensors_path: str, dit_ops_mod, device: str = "cuda"):
        t0 = time.perf_counter()
        self.device = device
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            def load_bf16(k: str) -> torch.Tensor:
                return f.get_tensor(k).to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()

            def load_f32(k: str) -> torch.Tensor:
                return f.get_tensor(k).to(device=device, dtype=torch.float32, non_blocking=True).contiguous()

            self.patch_w = load_bf16("patch_embedding.weight")
            self.patch_b = load_bf16("patch_embedding.bias")

            self.txt0_w, self.txt0_b = load_bf16("text_embedding.0.weight"), load_bf16("text_embedding.0.bias")
            self.txt2_w, self.txt2_b = load_bf16("text_embedding.2.weight"), load_bf16("text_embedding.2.bias")

            self.t0_w, self.t0_b = load_f32("time_embedding.0.weight"), load_f32("time_embedding.0.bias")
            self.t2_w, self.t2_b = load_f32("time_embedding.2.weight"), load_f32("time_embedding.2.bias")
            self.tp_w, self.tp_b = load_f32("time_projection.1.weight"), load_f32("time_projection.1.bias")

            self.head_mod = load_f32("head.modulation").squeeze(0)
            self.head_w = load_bf16("head.head.weight")
            self.head_b = load_bf16("head.head.bias")

            self.blocks = [LightWan22Block(f, f"blocks.{i}", dit_ops_mod, device=device) for i in range(40)]

        # Precompute sinusoidal timestep frequencies on GPU (zero allocs inside CUDA Graph!)
        half = 128
        self._sin_freqs = torch.pow(
            10000.0,
            -torch.arange(half, device=device, dtype=torch.float64) / half,
        ).contiguous()
        self._graphs: Dict[Tuple, dict] = {}

        torch.cuda.synchronize()
        print(f"Loaded {os.path.basename(safetensors_path)} (40 NVFP4 blocks) in {time.perf_counter() - t0:.2f}s")

    def precompute_prompt_kv(
        self, raw_context: torch.Tensor, dit_ops_mod, seq_len: int = 512
    ) -> CrossAttnKVCache:
        global _KV_CACHE_COUNTER
        c = F.linear(raw_context.squeeze(0), self.txt0_w, self.txt0_b)
        c = F.gelu(c, approximate="tanh")
        c = F.linear(c, self.txt2_w, self.txt2_b).contiguous()
        L_txt = c.shape[0]

        # Exact log-weighted pad folding: rows [seq_len..511] are identical zero-pad UMT5 tokens!
        if seq_len < L_txt:
            L_eff = seq_len + 1
            pad_idx = seq_len
            pad_log_weight = math.log(float(L_txt - seq_len))
        else:
            L_eff = L_txt
            pad_idx = -1
            pad_log_weight = 0.0

        # Power-of-2 bucketed L_pad so 1 captured CUDA Graph (L_pad=64) handles all prompts <= 63 tokens!
        if L_eff <= 64:
            L_pad = 64
        elif L_eff <= 128:
            L_pad = 128
        elif L_eff <= 256:
            L_pad = 256
        else:
            L_pad = 512

        k_pads = torch.zeros((40, 40, L_pad, 128), device=self.device, dtype=torch.bfloat16)
        v_t_pads = torch.zeros((40, 40, 128, L_pad), device=self.device, dtype=torch.bfloat16)
        for i, blk in enumerate(self.blocks):
            blk.precompute_cross_kv_into(c, dit_ops_mod, L_eff, k_pads[i], v_t_pads[i])

        pad_meta_i32 = torch.tensor([L_eff, pad_idx], device=self.device, dtype=torch.int32)
        pad_log_f32 = torch.tensor([pad_log_weight], device=self.device, dtype=torch.float32)
        _KV_CACHE_COUNTER += 1
        return CrossAttnKVCache(
            k_pads=k_pads,
            v_t_pads=v_t_pads,
            pad_meta_i32=pad_meta_i32,
            pad_log_f32=pad_log_f32,
            L_pad=L_pad,
            cache_id=_KV_CACHE_COUNTER,
        )

    def _forward_eager(
        self,
        latents_bf16: torch.Tensor,
        t_tensor: torch.Tensor,
        k_pads: torch.Tensor,
        v_t_pads: torch.Tensor,
        pad_meta_i32: torch.Tensor,
        pad_log_f32: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        topk_k64: int,
        vsqa_mod,
        dit_ops_mod,
        attn_mode: str = "vsqa",
        stage_timers: Optional[Dict[str, float]] = None,
        vsqa_variant: int = 5,
        layer_bf16_start: Optional[int] = None,
    ) -> torch.Tensor:
        x5 = F.conv3d(latents_bf16, self.patch_w, self.patch_b, stride=(1, 2, 2))
        _, C, T, Hp, Wp = x5.shape
        N = T * Hp * Wp
        # Native 1D raster order [T, Hp, Wp, C] -> [N, C] (exact match to LightWan2.2 SLA!)
        x = x5.squeeze(0).permute(1, 2, 3, 0).contiguous().view(N, C)

        sinusoid = torch.outer(t_tensor.to(torch.float64), self._sin_freqs)
        t_emb = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1).to(torch.float32)
        e = F.linear(F.silu(F.linear(t_emb, self.t0_w, self.t0_b)), self.t2_w, self.t2_b)
        e0 = F.linear(F.silu(e), self.tp_w, self.tp_b).view(6, 5120)

        e_blks = [(blk.modulation + e0).to(torch.bfloat16).unbind(0) for blk in self.blocks]
        x_fp4, x_sf = dit_ops_mod.fused_adaln_quant_nvfp4(
            x, e_blks[0][0], e_blks[0][1], 1e-6, self.blocks[0].sa_igs_common, True
        )
        for i, blk in enumerate(self.blocks):
            _, _, gate_msa, shift_mlp, scale_mlp, gate_mlp = e_blks[i]
            next_msa = (
                (e_blks[i + 1][0], e_blks[i + 1][1], self.blocks[i + 1].sa_igs_common)
                if i < 39 else None
            )
            blk_mode = "sparse_bf16" if (layer_bf16_start is not None and i >= layer_bf16_start) else attn_mode
            x, x_fp4, x_sf = blk.forward(
                x, x_fp4, x_sf,
                gate_msa, shift_mlp, scale_mlp, gate_mlp,
                next_msa,
                rope_cos, rope_sin,
                k_pads[i], v_t_pads[i], pad_meta_i32, pad_log_f32,
                topk_k64, vsqa_mod, dit_ops_mod,
                attn_mode=blk_mode,
                stage_timers=stage_timers,
                vsqa_variant=vsqa_variant,
            )

        e_h = (self.head_mod + e).to(torch.bfloat16)
        shift_h, scale_h = e_h[0], e_h[1]
        x_norm = F.layer_norm(x.float(), (C,), eps=1e-6).to(torch.bfloat16)
        x_out = F.linear(x_norm * (1.0 + scale_h) + shift_h, self.head_w, self.head_b)

        # Unpatchify [T, Hp, Wp, 2, 2, 16] -> [1, 16, T, Hp*2, Wp*2]
        out = (
            x_out.view(T, Hp, Wp, 2, 2, 16)
            .permute(5, 0, 1, 3, 2, 4)
            .contiguous()
            .view(1, 16, T, Hp * 2, Wp * 2)
        )
        return out

    @torch.no_grad()
    def forward(
        self,
        latents: torch.Tensor,
        timestep: float,
        kv_cache: CrossAttnKVCache,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        topk_k64: int,
        vsqa_mod,
        dit_ops_mod,
        attn_mode: str = "vsqa",  # "vsqa" | "sparse_bf16" | "dense_fa2"
        stage_timers: Optional[Dict[str, float]] = None,
        use_cuda_graph: bool = False,
        vsqa_variant: int = 5,
        layer_bf16_start: Optional[int] = None,
    ) -> torch.Tensor:
        if not (use_cuda_graph and attn_mode == "vsqa" and stage_timers is None and layer_bf16_start is None):
            t_tensor = torch.tensor([timestep], device=self.device, dtype=torch.float32)
            return self._forward_eager(
                latents.to(torch.bfloat16), t_tensor,
                kv_cache.k_pads, kv_cache.v_t_pads, kv_cache.pad_meta_i32, kv_cache.pad_log_f32,
                rope_cos, rope_sin, topk_k64, vsqa_mod, dit_ops_mod,
                attn_mode=attn_mode, stage_timers=stage_timers, vsqa_variant=vsqa_variant,
                layer_bf16_start=layer_bf16_start,
            )

        _, _, T, H_l, W_l = latents.shape
        g_key = (T, H_l, W_l, kv_cache.L_pad, topk_k64, vsqa_variant)
        entry = self._graphs.get(g_key)
        if entry is None:
            g_lat = torch.empty((1, 16, T, H_l, W_l), device=self.device, dtype=torch.bfloat16)
            g_t = torch.empty((1,), device=self.device, dtype=torch.float32)
            g_k_pads = torch.empty_like(kv_cache.k_pads)
            g_v_t_pads = torch.empty_like(kv_cache.v_t_pads)
            g_pad_meta = torch.empty_like(kv_cache.pad_meta_i32)
            g_pad_log = torch.empty_like(kv_cache.pad_log_f32)
            g_rope_cos = rope_cos.clone()
            g_rope_sin = rope_sin.clone()

            g_lat.copy_(latents)
            g_t.fill_(float(timestep))
            g_k_pads.copy_(kv_cache.k_pads)
            g_v_t_pads.copy_(kv_cache.v_t_pads)
            g_pad_meta.copy_(kv_cache.pad_meta_i32)
            g_pad_log.copy_(kv_cache.pad_log_f32)

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    _ = self._forward_eager(
                        g_lat, g_t, g_k_pads, g_v_t_pads, g_pad_meta, g_pad_log,
                        g_rope_cos, g_rope_sin, topk_k64, vsqa_mod, dit_ops_mod,
                        attn_mode="vsqa", stage_timers=None, vsqa_variant=vsqa_variant,
                    )
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            pool = _get_shared_graph_pool()
            with torch.cuda.graph(g, pool=pool, stream=s):
                g_out = self._forward_eager(
                    g_lat, g_t, g_k_pads, g_v_t_pads, g_pad_meta, g_pad_log,
                    g_rope_cos, g_rope_sin, topk_k64, vsqa_mod, dit_ops_mod,
                    attn_mode="vsqa", stage_timers=None, vsqa_variant=vsqa_variant,
                )
            torch.cuda.synchronize()

            entry = {
                "graph": g,
                "g_lat": g_lat,
                "g_t": g_t,
                "g_k_pads": g_k_pads,
                "g_v_t_pads": g_v_t_pads,
                "g_pad_meta": g_pad_meta,
                "g_pad_log": g_pad_log,
                "g_rope_cos": g_rope_cos,
                "g_rope_sin": g_rope_sin,
                "rope_ptrs": (rope_cos.data_ptr(), rope_sin.data_ptr()),
                "kv_cache_id": kv_cache.cache_id,
                "g_out": g_out,
            }
            self._graphs[g_key] = entry
            # Capture already recorded on current inputs; replay once so g_out is populated!
            g.replay()
            return g_out.clone()

        entry["g_lat"].copy_(latents)
        entry["g_t"].fill_(float(timestep))
        if entry["kv_cache_id"] != kv_cache.cache_id:
            entry["g_k_pads"].copy_(kv_cache.k_pads)
            entry["g_v_t_pads"].copy_(kv_cache.v_t_pads)
            entry["g_pad_meta"].copy_(kv_cache.pad_meta_i32)
            entry["g_pad_log"].copy_(kv_cache.pad_log_f32)
            entry["kv_cache_id"] = kv_cache.cache_id
        r_ptrs = (rope_cos.data_ptr(), rope_sin.data_ptr())
        if entry["rope_ptrs"] != r_ptrs:
            entry["g_rope_cos"].copy_(rope_cos)
            entry["g_rope_sin"].copy_(rope_sin)
            entry["rope_ptrs"] = r_ptrs
        entry["graph"].replay()
        return entry["g_out"].clone()


class FP8WeightLinear(nn.Module):
    """Per-output-channel FP8 (E4M3) weight-only Linear for zero-offload UMT5-XXL on 32GB GPUs."""

    def __init__(self, weight_fp8: torch.Tensor, scale: torch.Tensor, bias: Optional[torch.Tensor] = None):
        super().__init__()
        self.out_features, self.in_features = weight_fp8.shape
        self.register_buffer("weight_fp8", weight_fp8)
        self.register_buffer("scale", scale)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        # Exposes BF16 dtype/device for HF UMT5LayerFF dtype checks without casting activations to FP8!
        return self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_fp8.to(x.dtype) * self.scale
        return F.linear(x, w, self.bias)


class FP8Embedding(nn.Module):
    """Per-row FP8 (E4M3) Embedding table: halves 2.1GB UMT5 vocab table to 1.05GB with ~0.9998 cosine."""

    def __init__(self, weight_fp8: torch.Tensor, scale: torch.Tensor, padding_idx: Optional[int] = None):
        super().__init__()
        self.num_embeddings, self.embedding_dim = weight_fp8.shape
        self.register_buffer("weight_fp8", weight_fp8)
        self.register_buffer("scale", scale)
        self.padding_idx = padding_idx

    @property
    def weight(self) -> torch.Tensor:
        return self.scale

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        w = F.embedding(input_ids, self.weight_fp8, padding_idx=self.padding_idx).to(self.scale.dtype)
        s = F.embedding(input_ids, self.scale, padding_idx=self.padding_idx)
        return w * s


@torch.no_grad()
def quantize_umt5_to_fp8(model: nn.Module, device: str = "cuda") -> nn.Module:
    """Convert UMT5EncoderModel Linear & Embedding weights layer-by-layer to FP8 E4M3 on GPU (~5.7 GB total)."""
    # 1. Quantize shared token embedding table in chunks to avoid peak VRAM spikes
    if hasattr(model, "shared") and isinstance(model.shared, nn.Embedding):
        w_cpu = model.shared.weight.data
        vocab, dim = w_cpu.shape
        w_fp8 = torch.empty((vocab, dim), dtype=torch.float8_e4m3fn, device=device)
        scale = torch.empty((vocab, 1), dtype=torch.bfloat16, device=device)
        chunk = 16384
        for s0 in range(0, vocab, chunk):
            s1 = min(vocab, s0 + chunk)
            wc = w_cpu[s0:s1].to(device=device, dtype=torch.float32)
            amax = wc.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-12)
            sc = (amax / 448.0).to(torch.bfloat16)
            w_fp8[s0:s1] = (wc / sc.float()).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
            scale[s0:s1] = sc
        fp8_emb = FP8Embedding(w_fp8, scale, padding_idx=model.shared.padding_idx)
        model.shared = fp8_emb
        if hasattr(model, "encoder") and hasattr(model.encoder, "embed_tokens"):
            model.encoder.embed_tokens = fp8_emb

    # 2. Replace all nn.Linear submodules layer-by-layer with FP8WeightLinear on GPU
    def _replace_linears(parent: nn.Module):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                w = child.weight.data.to(device=device, dtype=torch.float32)
                amax = w.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-12)
                sc = (amax / 448.0).to(torch.bfloat16)
                w_fp8 = (w / sc.float()).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
                bias = child.bias.data.to(device=device, dtype=torch.bfloat16) if child.bias is not None else None
                setattr(parent, name, FP8WeightLinear(w_fp8, sc, bias))
                del w
            else:
                _replace_linears(child)

    _replace_linears(model)
    # 3. Move remaining lightweight norms / relative attention biases to GPU in BF16
    model.to(device=device)
    torch.cuda.empty_cache()
    return model.eval()


class OpenVSQAVideoEngine:
    """Complete End-to-End 14B Video Generation Engine (UMT5 + Dual NVFP4 Experts + Open-VSQA v7 + TAEHV)."""

    def __init__(
        self,
        vsqa_mod,
        dit_ops_mod,
        wan_base_dir: str = "/cache/hf/Wan2.1-T2V-14B-Diffusers",
        high_ckpt: str = "/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_high.safetensors",
        low_ckpt: str = "/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_low.safetensors",
        taehv_dir: str = "/cache/taehv",
        device: str = "cuda",
        text_encoder_device: Optional[str] = None,
        text_encoder_precision: str = "bf16",  # "bf16" | "fp8"
    ):
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.device = device
        self.text_encoder_device = text_encoder_device or device
        self.text_encoder_precision = text_encoder_precision
        self.vsqa_mod = vsqa_mod
        self.dit_ops_mod = dit_ops_mod

        print(
            f"Loading UMT5-XXL tokenizer & text encoder "
            f"(device={self.text_encoder_device}, precision={self.text_encoder_precision})..."
        )
        self.tokenizer = AutoTokenizer.from_pretrained(wan_base_dir, subfolder="tokenizer")
        if self.text_encoder_precision == "fp8" and self.text_encoder_device != "cpu":
            te_cpu = UMT5EncoderModel.from_pretrained(
                wan_base_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16
            ).eval()
            self.text_encoder = quantize_umt5_to_fp8(te_cpu, device=self.text_encoder_device)
            del te_cpu
        else:
            self.text_encoder = UMT5EncoderModel.from_pretrained(
                wan_base_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16
            ).to(self.text_encoder_device).eval()

        if taehv_dir not in sys.path:
            sys.path.insert(0, taehv_dir)
        from taehv import TAEHV
        self.taehv = TAEHV(os.path.join(taehv_dir, "taew2_1.pth")).to(device=device, dtype=torch.bfloat16).eval()

        self.expert_high = LightWan22Expert(high_ckpt, dit_ops_mod, device=device)
        self.expert_low = LightWan22Expert(low_ckpt, dit_ops_mod, device=device)
        total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        self.taehv_parallel = total_vram_gb >= 48.0

        self._rope_cache: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}

    def get_rope(self, T: int, Hp: int, Wp: int):
        key = (T, Hp, Wp)
        if key not in self._rope_cache:
            self._rope_cache[key] = build_wan_3d_rope_raster(T, Hp, Wp, 128, self.device)
        return self._rope_cache[key]

    @torch.no_grad()
    def encode_prompt_with_len(self, prompt: str, max_seq_len: int = 512) -> Tuple[torch.Tensor, int]:
        import html
        import re
        import ftfy
        text = re.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(prompt)))).strip()
        toks = self.tokenizer(
            [text], padding="max_length", max_length=max_seq_len, truncation=True,
            add_special_tokens=True, return_attention_mask=True, return_tensors="pt"
        )
        seq_len = int(toks.attention_mask.sum().item())
        # Exact active-token execution (both CPU & GPU): pad tokens have mask=0 and are zeroed below.
        ids = toks.input_ids[:, :seq_len].to(self.text_encoder_device)
        mask = toks.attention_mask[:, :seq_len].to(self.text_encoder_device)
        active_emb = self.text_encoder(ids, mask).last_hidden_state
        emb = torch.zeros(
            (1, max_seq_len, active_emb.shape[-1]),
            dtype=torch.bfloat16,
            device=self.device,
        )
        emb[:, :seq_len, :] = active_emb.to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
        return emb.contiguous(), seq_len

    @torch.no_grad()
    def encode_prompt(self, prompt: str, max_seq_len: int = 512) -> torch.Tensor:
        emb, _ = self.encode_prompt_with_len(prompt, max_seq_len=max_seq_len)
        return emb

    @torch.no_grad()
    def decode_taehv(self, latents_ncthw: torch.Tensor) -> np.ndarray:
        frames_ntchw = self.taehv.decode_video(
            latents_ncthw.transpose(1, 2).to(torch.bfloat16),
            parallel=self.taehv_parallel,
            show_progress_bar=False,
        )
        frames_u8 = (
            frames_ntchw[0]
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .round_()
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        return frames_u8.cpu().numpy()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        resolution: str = "720p",
        num_steps: int = 4,
        sparsity: float = 0.90,
        seed: int = 42,
        sample_shift: float = 5.0,
        use_dense_attn: bool = False,
        attn_mode: Optional[str] = None,  # "vsqa" | "sparse_bf16" | "dense_fa2"
        profile_stages: bool = False,
        use_cuda_graph: bool = False,
        vsqa_variant: int = 5,
        step_attn_overrides: Optional[Dict[int, Tuple[str, Optional[int]]]] = None,
    ) -> Tuple[np.ndarray, dict]:
        if attn_mode is None:
            attn_mode = "dense_fa2" if use_dense_attn else "vsqa"
        if resolution == "720p":
            num_frames, height, width = 77, 768, 1280
            T, H_l, W_l = 20, 96, 160
        else:
            num_frames, height, width = 61, 448, 896
            T, H_l, W_l = 16, 56, 112

        N = T * (H_l // 2) * (W_l // 2)
        num_k64 = N // 64
        topk_k64 = max(1, min(num_k64, int(round((1.0 - sparsity) * num_k64))))
        rope_cos, rope_sin = self.get_rope(T, H_l // 2, W_l // 2)

        num_train_timesteps = 1000
        base_sigmas = torch.linspace(1.0, 0.0, num_train_timesteps + 1)[:-1]
        shifted_sigmas = sample_shift * base_sigmas / (1.0 + (sample_shift - 1.0) * base_sigmas)
        shifted_ts = shifted_sigmas * num_train_timesteps

        if num_steps == 3:
            step_list = [1000, 750, 500]
            experts = [self.expert_high, self.expert_high, self.expert_low]
        elif num_steps == 4:
            step_list = [1000, 750, 500, 250]
            experts = [self.expert_high, self.expert_high, self.expert_low, self.expert_low]
        else:
            raise ValueError(f"Unsupported num_steps={num_steps} (use 3 or 4)")

        step_indices = [num_train_timesteps - s for s in step_list]
        sigmas = [float(shifted_sigmas[idx].item()) for idx in step_indices]
        timesteps = [float(shifted_ts[idx].item()) for idx in step_indices]

        stage_timers = {} if profile_stages else None

        # Ensure Triton BF16 sparse kernels are pre-compiled BEFORE starting the inference timer!
        need_triton = (attn_mode == "sparse_bf16") or (
            step_attn_overrides is not None and any(m == "sparse_bf16" or l0 is not None for m, l0 in step_attn_overrides.values())
        )
        if need_triton:
            from engine.turbodiffusion_engine import warmup_sla_triton_kernels
            warmup_sla_triton_kernels(self.device)

        torch.cuda.synchronize()
        t_all_0 = time.perf_counter()

        ctx, seq_len = self.encode_prompt_with_len(prompt)
        kv_high = self.expert_high.precompute_prompt_kv(ctx, self.dit_ops_mod, seq_len=seq_len)
        kv_low = self.expert_low.precompute_prompt_kv(ctx, self.dit_ops_mod, seq_len=seq_len)
        torch.cuda.synchronize()
        t_text = time.perf_counter() - t_all_0

        gen = torch.Generator(device=self.device).manual_seed(seed)
        latents = torch.randn((1, 16, T, H_l, W_l), generator=gen, device=self.device, dtype=torch.float32)

        t_dit_0 = time.perf_counter()
        step_events = []
        for s_idx in range(num_steps):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            expert = experts[s_idx]
            kv = kv_high if expert is self.expert_high else kv_low
            step_mode, step_bf16_start = (
                step_attn_overrides[s_idx] if (step_attn_overrides is not None and s_idx in step_attn_overrides)
                else (attn_mode, None)
            )
            flow_pred = expert.forward(
                latents, timesteps[s_idx], kv, rope_cos, rope_sin,
                topk_k64, self.vsqa_mod, self.dit_ops_mod,
                attn_mode=step_mode, stage_timers=stage_timers,
                use_cuda_graph=use_cuda_graph, vsqa_variant=vsqa_variant,
                layer_bf16_start=step_bf16_start,
            ).float()

            sigma = sigmas[s_idx]
            x0_pred = latents - sigma * flow_pred
            if s_idx < num_steps - 1:
                sigma_n = sigmas[s_idx + 1]
                latents = x0_pred + sigma_n * flow_pred
            else:
                latents = x0_pred
            ev1.record()
            step_events.append((ev0, ev1))

        torch.cuda.synchronize()
        t_dit = time.perf_counter() - t_dit_0
        step_times = [ev0.elapsed_time(ev1) / 1000.0 for ev0, ev1 in step_events]

        t_vae_0 = time.perf_counter()
        frames = self.decode_taehv(latents)
        torch.cuda.synchronize()
        t_vae = time.perf_counter() - t_vae_0

        t_e2e = t_text + t_dit + t_vae
        clip_duration_s = num_frames / 16.0
        metrics = {
            "resolution": resolution,
            "geometry": f"{num_frames}x{height}x{width}",
            "num_steps": num_steps,
            "sparsity": sparsity,
            "attn_mode": attn_mode,
            "use_dense_attn": (attn_mode == "dense_fa2"),
            "text_and_kv_s": round(t_text, 3),
            "dit_total_s": round(t_dit, 3),
            "dit_per_step_s": [round(x, 3) for x in step_times],
            "taehv_s": round(t_vae, 3),
            "e2e_s": round(t_e2e, 3),
            "clip_duration_s": round(clip_duration_s, 2),
            "realtime_factor": round(clip_duration_s / t_e2e, 2),
            "effective_fps": round(num_frames / t_e2e, 2),
            "stage_breakdown_ms": {k: round(v, 1) for k, v in stage_timers.items()} if stage_timers else None,
        }
        return frames, metrics
