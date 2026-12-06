"""
Universal Python API wrapper for Open-VSQA Blackwell (sm_120a) NVFP4 Attention.
Delegates to single-call C++ `open_vsqa_forward_bf16` when available for minimal
launch overhead, with clean fallback to the modular kernel entry points.
"""

from __future__ import annotations

import math
from typing import Optional
import torch


def open_vsqa_attention(
    vsqa_mod,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
    topk_idx: Optional[torch.Tensor] = None,
    smooth_k: bool = True,
    smooth_v: bool = True,
    p_scale_mode: int = 16,
    sm_scale: Optional[float] = None,
    use_d64_bn128: bool = False,
) -> torch.Tensor:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, H, N, D] tensors, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    D = q.size(-1)
    if D not in (64, 128):
        raise ValueError(f"Unsupported head_dim={D}; supported: {{64, 128}}")

    if hasattr(vsqa_mod, "open_vsqa_forward_bf16"):
        import open_vsqa

        return open_vsqa.attention(
            q,
            k,
            v,
            is_causal=is_causal,
            topk_idx=topk_idx,
            smooth_k=smooth_k,
            smooth_v=smooth_v,
            p_scale_mode=p_scale_mode,
            sm_scale=sm_scale,
            use_d64_bn128=use_d64_bn128,
            ext=vsqa_mod,
        )

    orig_dtype = q.dtype
    q_bf = q.to(torch.bfloat16) if orig_dtype != torch.bfloat16 else q
    k_bf = k.to(torch.bfloat16) if orig_dtype != torch.bfloat16 else k
    v_bf = v.to(torch.bfloat16) if orig_dtype != torch.bfloat16 else v
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    # Legacy fallback path
    B, H_q, N_q, _ = q_bf.shape
    _, H_kv, N_k, _ = k_bf.shape
    q_3d = q_bf.contiguous().view(B * H_q, N_q, D)
    k_3d = k_bf.contiguous().view(B * H_kv, N_k, D)
    v_3d = v_bf.contiguous().view(B * H_kv, N_k, D)
    k_mean = k_3d.mean(dim=1).to(torch.bfloat16).contiguous() if smooth_k else None
    v_mean = v_3d.mean(dim=1).to(torch.bfloat16).contiguous() if smooth_v else None
    q_fp4, q_sf = vsqa_mod.quant_x_universal_nvfp4(q_3d, None, 128)
    k_fp4, k_sf = vsqa_mod.quant_x_universal_nvfp4(k_3d, k_mean, 64)
    v_fp4, v_sf = vsqa_mod.quant_v_transpose_universal_nvfp4(v_3d, v_mean)
    tki_3d = None
    if topk_idx is not None:
        tki_3d = topk_idx.to(torch.int32).contiguous()
        if tki_3d.ndim == 4:
            tki_3d = tki_3d.view(B * H_q, tki_3d.size(2), tki_3d.size(3))
    out_3d = vsqa_mod.vsqa_universal_nvfp4(
        q_fp4, q_sf, k_fp4, k_sf, v_fp4, v_sf, v_mean, tki_3d,
        N_q, N_k, scale, bool(is_causal), int(p_scale_mode),
    )
    out = out_3d.view(B, H_q, N_q, D)
    return out.to(orig_dtype) if orig_dtype != torch.bfloat16 else out
