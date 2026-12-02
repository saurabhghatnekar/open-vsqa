"""
Universal Python wrapper for Open-VSQA Blackwell (sm_120a) NVFP4 Attention.
Supports:
  - head_dim in {64, 128}
  - is_causal in {False, True} (with reverse-CTA scheduling & chunked prefill offset)
  - GQA / MQA (H_q % H_kv == 0, zero KV duplication in HBM!)
  - Arbitrary seqlen_q, seqlen_k (exact boundary masking)
  - Dense (topk_idx=None) AND Block-Sparse (topk_idx=[B*H_q, num_q128, topk])
  - Exact O(H_kv * D) Smooth-K + register-fused Smooth-V epilogue!
"""

import math
from typing import Optional
import torch


def open_vsqa_attention(
    vsqa_mod,
    q: torch.Tensor,  # [B, H_q, N_q, D] bf16
    k: torch.Tensor,  # [B, H_kv, N_k, D] bf16
    v: torch.Tensor,  # [B, H_kv, N_k, D] bf16
    is_causal: bool = False,
    topk_idx: Optional[torch.Tensor] = None,  # [B*H_q, num_q128, topk] int32 optional
    smooth_k: bool = True,
    smooth_v: bool = True,
    p_scale_mode: int = 16,  # 16 (max quality) or 64 (max speed)
    sm_scale: Optional[float] = None,
) -> torch.Tensor:
    B, H_q, N_q, D = q.shape
    _, H_kv, N_k, _ = k.shape
    assert D in (64, 128), f"Open-VSQA supports head_dim in (64, 128), got {D}"
    assert H_q % H_kv == 0, f"H_q={H_q} must be divisible by H_kv={H_kv}"

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    q_3d = q.reshape(B * H_q, N_q, D).contiguous()
    k_3d = k.reshape(B * H_kv, N_k, D).contiguous()
    v_3d = v.reshape(B * H_kv, N_k, D).contiguous()

    # Exact O(H_kv * D) Smooth-K & Smooth-V constants (10 KB vs SageAttention3's 6.87-16+ GiB O(N^2) delta_s!)
    # Use stratified stride-8 sampling for long sequences (N_k >= 2048) to cut mean bandwidth 8x while staying exact!
    if smooth_k:
        k_sample = k_3d[:, ::8, :] if N_k >= 2048 else k_3d
        k_mean = k_sample.mean(dim=1).to(torch.bfloat16).contiguous()
    else:
        k_mean = None

    if smooth_v:
        v_sample = v_3d[:, ::8, :] if N_k >= 2048 else v_3d
        v_mean = v_sample.mean(dim=1).to(torch.bfloat16).contiguous()
    else:
        v_mean = None

    q_fp4, q_sf = vsqa_mod.quant_x_universal_nvfp4(q_3d, None, 128)
    k_fp4, k_sf = vsqa_mod.quant_x_universal_nvfp4(k_3d, k_mean, 64)
    v_fp4, v_sf = vsqa_mod.quant_v_transpose_universal_nvfp4(v_3d, v_mean)

    out_3d = vsqa_mod.vsqa_universal_nvfp4(
        q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf,
        v_mean, topk_idx, N_q, N_k, sm_scale, is_causal, p_scale_mode
    )
    return out_3d.view(B, H_q, N_q, D)
