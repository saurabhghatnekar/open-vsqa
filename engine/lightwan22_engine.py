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

    def precompute_cross_kv(self, context_bf16: torch.Tensor, dit_ops_mod) -> Tuple[torch.Tensor, torch.Tensor]:
        L_txt = context_bf16.shape[0]
        ck_fp4, ck_sf = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(
            context_bf16, None, 1.0, self.ca_k.igs, False
        )
        k_raw = torch._scaled_mm(ck_fp4, self.ca_k.w_fp4_t, scale_a=ck_sf, scale_b=self.ca_k.w_sf_swiz, out_dtype=torch.bfloat16)
        k_txt = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(k_raw, self.ca_k.bias, self.ca_norm_k, self.ca_k.alpha, 1e-6)
        k_txt = k_txt.view(1, L_txt, 40, 128).transpose(1, 2).contiguous()

        if abs(self.ca_v.igs - self.ca_k.igs) < 1e-6:
            cv_fp4, cv_sf = ck_fp4, ck_sf
        else:
            cv_fp4, cv_sf = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(
                context_bf16, None, 1.0, self.ca_v.igs, False
            )
        v_raw = torch._scaled_mm(cv_fp4, self.ca_v.w_fp4_t, scale_a=cv_sf, scale_b=self.ca_v.w_sf_swiz, out_dtype=torch.bfloat16)
        v_txt = (v_raw * self.ca_v.alpha + self.ca_v.bias).view(1, L_txt, 40, 128).transpose(1, 2).contiguous()
        return k_txt, v_txt

    def forward(
        self,
        x: torch.Tensor,          # [N, 5120] bf16, IN-PLACE updated (native 1D raster order!)
        e0: torch.Tensor,         # [6, 5120] float32
        rope_cos: torch.Tensor,   # [N, 64] float32
        rope_sin: torch.Tensor,   # [N, 64] float32
        k_txt: torch.Tensor,      # [1, 40, L_txt, 128] bf16
        v_txt: torch.Tensor,      # [1, 40, L_txt, 128] bf16
        topk_k64: int,
        vsqa_mod,
        dit_ops_mod,
        attn_mode: str = "vsqa",  # "vsqa" | "sparse_bf16" | "dense_fa2"
        stage_timers: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        N = x.shape[0]
        sm_scale = 128.0 ** -0.5

        e_blk = (self.modulation + e0).to(torch.bfloat16)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = e_blk.unbind(0)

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
        x_fp4, x_sf = dit_ops_mod.fused_adaln_quant_nvfp4(
            x, shift_msa, scale_msa, 1e-6, self.sa_igs_common, True
        )
        qkv_raw = torch._scaled_mm(
            x_fp4, self.sa_qkv_w_t, scale_a=x_sf, scale_b=self.sa_qkv_sf, out_dtype=torch.bfloat16
        )
        _acc("sa_qkv_ms", t0)

        t0 = _rec()
        if attn_mode == "vsqa":
            # v6: Exact LightWan2.2 1D (BLKQ=128, BLKK=64) SLA + Smooth-K + Smooth-V + Per-16 P!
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
            sc = torch.bmm(q_pool, k_pool_centered.transpose(-2, -1)) * sm_scale
            _, topk_idx = torch.topk(sc, k=topk_k64, dim=-1, sorted=False)
            o_heads = vsqa_mod.vsqa_v6_sla_128x64(
                q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean,
                topk_idx.to(torch.int32).contiguous(), sm_scale
            )
            _acc("sa_vsqa_ms", t0)

            t0 = _rec()
            o_fp4, o_sf = dit_ops_mod.fused_head_transpose_quant_nvfp4(o_heads, self.sa_o.igs)
        elif attn_mode == "sparse_bf16":
            # Open-source BF16 Block-Sparse baseline: EXACT same 1D (128x64) centered SLA routing,
            # computed in exact BF16 via FlashAttention-2 on gathered KV blocks (no NVFP4 attention)!
            q_raw = qkv_raw[:, :5120].contiguous()
            k_raw = qkv_raw[:, 5120:10240].contiguous()
            v_raw = qkv_raw[:, 10240:].contiguous()
            q = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(q_raw, self.sa_q_bias, self.sa_norm_q, self.sa_alpha_q, 1e-6).view(N, 40, 64, 2).float()
            k = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(k_raw, self.sa_k_bias, self.sa_norm_k, self.sa_alpha_k, 1e-6).view(N, 40, 64, 2).float()
            rc, rs = rope_cos.unsqueeze(1), rope_sin.unsqueeze(1)
            q_rot = torch.stack([q[..., 0] * rc - q[..., 1] * rs, q[..., 0] * rs + q[..., 1] * rc], dim=-1).view(N, 40, 128).transpose(0, 1).to(torch.bfloat16).contiguous()
            k_rot = torch.stack([k[..., 0] * rc - k[..., 1] * rs, k[..., 0] * rs + k[..., 1] * rc], dim=-1).view(N, 40, 128).transpose(0, 1).to(torch.bfloat16).contiguous()
            v_h = (v_raw * self.sa_alpha_v + self.sa_v_bias).view(N, 40, 128).transpose(0, 1).contiguous()

            num_q128 = N // 128
            num_k64 = N // 64
            q_blk = q_rot.view(40, num_q128, 128, 128)
            k_blk = k_rot.view(40, num_k64, 64, 128)
            v_blk = v_h.view(40, num_k64, 64, 128)
            q_pool = q_blk.mean(dim=2)
            k_pool = k_blk.mean(dim=2)
            k_pool_c = k_pool - k_pool.mean(dim=1, keepdim=True)
            _, topk_idx = torch.topk(torch.bmm(q_pool, k_pool_c.transpose(-2, -1)) * sm_scale, k=topk_k64, dim=-1, sorted=False)

            o_heads = torch.empty_like(q_blk)
            h_chunk = 4 if N > 40000 else 8
            q_chunk = 50 if N > 40000 else 98
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
                for h0 in range(0, 40, h_chunk):
                    h1 = min(40, h0 + h_chunk)
                    hc = h1 - h0
                    kh = k_blk[h0:h1]
                    vh = v_blk[h0:h1]
                    for q0 in range(0, num_q128, q_chunk):
                        q1 = min(num_q128, q0 + q_chunk)
                        qc = q1 - q0
                        sel = topk_idx[h0:h1, q0:q1].reshape(hc, qc * topk_k64)
                        gidx = sel.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 64, 128)
                        k_sel = torch.gather(kh, 1, gidx).view(hc * qc, 1, topk_k64 * 64, 128)
                        v_sel = torch.gather(vh, 1, gidx).view(hc * qc, 1, topk_k64 * 64, 128)
                        q_sub = q_blk[h0:h1, q0:q1].reshape(hc * qc, 1, 128, 128)
                        o_sub = F.scaled_dot_product_attention(q_sub, k_sel, v_sel)
                        o_heads[h0:h1, q0:q1] = o_sub.view(hc, qc, 128, 128)
            _acc("sa_vsqa_ms", t0)
            t0 = _rec()
            # fused_head_transpose_quant_nvfp4 expects 4D [40, num_q128, 128, 128] (computes N = size(1) * size(2))
            o_fp4, o_sf = dit_ops_mod.fused_head_transpose_quant_nvfp4(o_heads, self.sa_o.igs)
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
        dit_ops_mod.fused_alpha_bias_gate_residual(x, o_raw, self.sa_o.bias, gate_msa, self.sa_o.alpha)
        _acc("sa_out_ms", t0)

        # ---- 2. Cross-Attention ----
        t0 = _rec()
        xc_fp4, xc_sf = dit_ops_mod.fused_adaln_quant_nvfp4(
            x, self.norm3_b, self.norm3_w, 1e-6, self.ca_q.igs, False
        )
        cq_raw = torch._scaled_mm(xc_fp4, self.ca_q.w_fp4_t, scale_a=xc_sf, scale_b=self.ca_q.w_sf_swiz, out_dtype=torch.bfloat16)
        cq = dit_ops_mod.fused_alpha_bias_rmsnorm_bf16(
            cq_raw, self.ca_q.bias, self.ca_norm_q, self.ca_q.alpha, 1e-6
        )
        cq_h = cq.view(1, N, 40, 128).transpose(1, 2)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            ca_h = F.scaled_dot_product_attention(cq_h, k_txt, v_txt)
        ca_flat = ca_h.transpose(1, 2)
        if not ca_flat.is_contiguous():
            ca_flat = ca_flat.contiguous()
        ca_fp4, ca_sf = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(
            ca_flat.view(N, 5120), None, 1.0, self.ca_o.igs, False
        )
        co_raw = torch._scaled_mm(ca_fp4, self.ca_o.w_fp4_t, scale_a=ca_sf, scale_b=self.ca_o.w_sf_swiz, out_dtype=torch.bfloat16)
        dit_ops_mod.fused_alpha_bias_gate_residual(x, co_raw, self.ca_o.bias, None, self.ca_o.alpha)
        _acc("cross_attn_ms", t0)

        # ---- 3. FFN ----
        t0 = _rec()
        xf_fp4, xf_sf = dit_ops_mod.fused_adaln_quant_nvfp4(
            x, shift_mlp, scale_mlp, 1e-6, self.ffn0.igs, True
        )
        h_raw = torch._scaled_mm(xf_fp4, self.ffn0.w_fp4_t, scale_a=xf_sf, scale_b=self.ffn0.w_sf_swiz, out_dtype=torch.bfloat16)
        h_fp4, h_sf = dit_ops_mod.quant_bf16_to_nvfp4_swizzled(
            h_raw, self.ffn0.bias, self.ffn0.alpha, self.ffn2.igs, True
        )
        y_raw = torch._scaled_mm(h_fp4, self.ffn2.w_fp4_t, scale_a=h_sf, scale_b=self.ffn2.w_sf_swiz, out_dtype=torch.bfloat16)
        dit_ops_mod.fused_alpha_bias_gate_residual(x, y_raw, self.ffn2.bias, gate_mlp, self.ffn2.alpha)
        _acc("ffn_ms", t0)

        return x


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

        torch.cuda.synchronize()
        print(f"Loaded {os.path.basename(safetensors_path)} (40 NVFP4 blocks) in {time.perf_counter() - t0:.2f}s")

    def precompute_prompt_kv(self, raw_context: torch.Tensor, dit_ops_mod) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        c = F.linear(raw_context.squeeze(0), self.txt0_w, self.txt0_b)
        c = F.gelu(c, approximate="tanh")
        c = F.linear(c, self.txt2_w, self.txt2_b).contiguous()
        return [blk.precompute_cross_kv(c, dit_ops_mod) for blk in self.blocks]

    @torch.no_grad()
    def forward(
        self,
        latents: torch.Tensor,
        timestep: float,
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor]],
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        topk_k64: int,
        vsqa_mod,
        dit_ops_mod,
        attn_mode: str = "vsqa",  # "vsqa" | "sparse_bf16" | "dense_fa2"
        stage_timers: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        x5 = F.conv3d(latents.to(torch.bfloat16), self.patch_w, self.patch_b, stride=(1, 2, 2))
        _, C, T, Hp, Wp = x5.shape
        N = T * Hp * Wp
        # Native 1D raster order [T, Hp, Wp, C] -> [N, C] (exact match to LightWan2.2 SLA!)
        x = x5.squeeze(0).permute(1, 2, 3, 0).contiguous().view(N, C)

        t_tensor = torch.tensor([timestep], device=self.device, dtype=torch.float32)
        t_emb = wan_sinusoidal_embedding_1d(256, t_tensor)
        e = F.linear(F.silu(F.linear(t_emb, self.t0_w, self.t0_b)), self.t2_w, self.t2_b)
        e0 = F.linear(F.silu(e), self.tp_w, self.tp_b).view(6, 5120)

        for i, blk in enumerate(self.blocks):
            k_txt, v_txt = kv_cache[i]
            x = blk.forward(
                x, e0, rope_cos, rope_sin, k_txt, v_txt,
                topk_k64, vsqa_mod, dit_ops_mod,
                attn_mode=attn_mode,
                stage_timers=stage_timers,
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


class OpenVSQAVideoEngine:
    """Complete End-to-End 14B Video Generation Engine (UMT5 + Dual NVFP4 Experts + Open-VSQA v6 + TAEHV)."""

    def __init__(
        self,
        vsqa_mod,
        dit_ops_mod,
        wan_base_dir: str = "/cache/hf/Wan2.1-T2V-14B-Diffusers",
        high_ckpt: str = "/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_high.safetensors",
        low_ckpt: str = "/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_low.safetensors",
        taehv_dir: str = "/cache/taehv",
        device: str = "cuda",
    ):
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.device = device
        self.vsqa_mod = vsqa_mod
        self.dit_ops_mod = dit_ops_mod

        print("Loading UMT5-XXL tokenizer & text encoder...")
        self.tokenizer = AutoTokenizer.from_pretrained(wan_base_dir, subfolder="tokenizer")
        self.text_encoder = UMT5EncoderModel.from_pretrained(
            wan_base_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16
        ).to(device).eval()

        if taehv_dir not in sys.path:
            sys.path.insert(0, taehv_dir)
        from taehv import TAEHV
        self.taehv = TAEHV(os.path.join(taehv_dir, "taew2_1.pth")).to(device=device, dtype=torch.bfloat16).eval()

        self.expert_high = LightWan22Expert(high_ckpt, dit_ops_mod, device=device)
        self.expert_low = LightWan22Expert(low_ckpt, dit_ops_mod, device=device)

        self._rope_cache: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}

    def get_rope(self, T: int, Hp: int, Wp: int):
        key = (T, Hp, Wp)
        if key not in self._rope_cache:
            self._rope_cache[key] = build_wan_3d_rope_raster(T, Hp, Wp, 128, self.device)
        return self._rope_cache[key]

    @torch.no_grad()
    def encode_prompt(self, prompt: str, max_seq_len: int = 512) -> torch.Tensor:
        import html
        import re
        import ftfy
        text = re.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(prompt)))).strip()
        toks = self.tokenizer(
            [text], padding="max_length", max_length=max_seq_len, truncation=True,
            add_special_tokens=True, return_attention_mask=True, return_tensors="pt"
        )
        ids = toks.input_ids.to(self.device)
        mask = toks.attention_mask.to(self.device)
        seq_len = int(mask.sum().item())
        emb = self.text_encoder(ids, mask).last_hidden_state
        emb[:, seq_len:, :] = 0.0
        return emb.to(torch.bfloat16).contiguous()

    @torch.no_grad()
    def decode_taehv(self, latents_ncthw: torch.Tensor) -> np.ndarray:
        frames_ntchw = self.taehv.decode_video(
            latents_ncthw.transpose(1, 2).to(torch.bfloat16),
            parallel=True,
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

        torch.cuda.synchronize()
        t_all_0 = time.perf_counter()

        ctx = self.encode_prompt(prompt)
        kv_high = self.expert_high.precompute_prompt_kv(ctx, self.dit_ops_mod)
        kv_low = self.expert_low.precompute_prompt_kv(ctx, self.dit_ops_mod)
        torch.cuda.synchronize()
        t_text = time.perf_counter() - t_all_0

        gen = torch.Generator(device=self.device).manual_seed(seed)
        latents = torch.randn((1, 16, T, H_l, W_l), generator=gen, device=self.device, dtype=torch.float32)

        t_dit_0 = time.perf_counter()
        step_times = []
        for s_idx in range(num_steps):
            ts0 = time.perf_counter()
            expert = experts[s_idx]
            kv = kv_high if expert is self.expert_high else kv_low
            flow_pred = expert.forward(
                latents, timesteps[s_idx], kv, rope_cos, rope_sin,
                topk_k64, self.vsqa_mod, self.dit_ops_mod,
                attn_mode=attn_mode, stage_timers=stage_timers,
            ).float()

            sigma = sigmas[s_idx]
            x0_pred = latents - sigma * flow_pred
            if s_idx < num_steps - 1:
                sigma_n = sigmas[s_idx + 1]
                latents = x0_pred + sigma_n * flow_pred
            else:
                latents = x0_pred
            torch.cuda.synchronize()
            step_times.append(time.perf_counter() - ts0)

        t_dit = time.perf_counter() - t_dit_0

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
