"""
open_vsqa: Universal Blackwell (sm_120a) NVFP4 Attention Library
================================================================
Drop-in BF16/FP16 interface to Blackwell native `mxf4nvf4.block_scale.m16n8k64`
attention with O(H_kv * d) Dual-Invariant Smooth-K + Register-Fused Smooth-V:
  - HEAD_DIM in {64, 128} (d=64 BN=128 double-width & d=128 4w2q 3-stage ring)
  - Dense AND Block-Sparse (128x64 top-k routing)
  - Causal (reverse-CTA load balancing + chunked prefill) AND Bidirectional
  - Native GQA / MQA (H_q % H_kv == 0, zero KV duplication)
  - Arbitrary unaligned seqlen_q, seqlen_k

Example:
    import torch, open_vsqa
    q = torch.randn(1, 32, 8192, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(1, 8,  8192, 128, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(1, 8,  8192, 128, dtype=torch.bfloat16, device="cuda")
    out = open_vsqa.attention(q, k, v, is_causal=True)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

import torch

__version__ = "0.2.1"
__all__ = ["attention", "flash_attn_nvfp4", "OpenVSQAKVCache", "load_extension", "__version__"]

_EXT_CACHE = None


def load_extension(build_dir: Optional[str] = None, verbose: bool = False):
    """Load pre-built `open_vsqa._C` or JIT-compile `kernels/vsqa_sm120.cu` for sm_120a."""
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE

    # 1. Prefer AOT pip-installed extension
    try:
        from open_vsqa import _C as ext  # type: ignore
        _EXT_CACHE = ext
        return _EXT_CACHE
    except ImportError:
        pass

    # 2. Fallback: JIT compile from repository source
    from torch.utils.cpp_extension import load

    repo_root = Path(__file__).resolve().parent.parent
    src_cu = repo_root / "kernels" / "vsqa_sm120.cu"
    if not src_cu.exists():
        raise FileNotFoundError(
            f"Neither prebuilt open_vsqa._C nor source {src_cu} was found. "
            "Install on Blackwell via `pip install --no-build-isolation -e .`."
        )
    cache_root = Path(build_dir or os.environ.get("OPEN_VSQA_CACHE_DIR", Path.home() / ".cache" / "open_vsqa"))
    cache_root.mkdir(parents=True, exist_ok=True)
    cu_dst = cache_root / "open_vsqa_ext.cu"
    src_text = src_cu.read_text()
    if not cu_dst.exists() or cu_dst.read_text() != src_text:
        cu_dst.write_text(src_text)

    _EXT_CACHE = load(
        name="open_vsqa_ext",
        sources=[str(cu_dst)],
        extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
        build_directory=str(cache_root),
        verbose=verbose,
    )
    return _EXT_CACHE


def attention(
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
    ext=None,
) -> torch.Tensor:
    """
    Universal Blackwell (sm_120a) NVFP4 Attention.

    Args:
        q: [B, H_q, N_q, D] CUDA tensor (BF16 or FP16; D in {64, 128}).
        k: [B, H_kv, N_k, D] CUDA tensor (H_q % H_kv == 0).
        v: [B, H_kv, N_k, D] CUDA tensor.
        is_causal: Enable causal masking with reverse-CTA load balancing & chunked prefill.
        topk_idx: Optional [B, H_q, ceil(N_q/128), K_sel] int32 block-sparse indices (None => dense).
        smooth_k: Enable O(H_kv * D) softmax-invariant Smooth-K centering.
        smooth_v: Enable O(H_kv * D) register-fused Smooth-V centering.
        p_scale_mode: 16 (Per-16 UE4M3 P scales, fidelity default) or 64 (Per-64, max throughput).
        sm_scale: Softmax scale (defaults to 1 / sqrt(D)).
        use_d64_bn128: For D=64, False (default) selects the faster 3-CTA/SM BN=64 kernel; True selects the 2-CTA/SM BN=128 kernel.
        ext: Optional pre-loaded C++ extension module.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, N, D] tensors, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    D = q.size(-1)
    if D not in (64, 128):
        raise ValueError(f"open_vsqa supports head_dim in {{64, 128}}, got {D}")

    orig_dtype = q.dtype
    if orig_dtype == torch.float16:
        q_bf, k_bf, v_bf = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
    elif orig_dtype == torch.bfloat16:
        q_bf, k_bf, v_bf = q, k, v
    else:
        raise TypeError(f"open_vsqa expects bfloat16 or float16 inputs, got {orig_dtype}")

    mod = ext if ext is not None else load_extension()
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    out = mod.open_vsqa_forward_bf16(
        q_bf, k_bf, v_bf, topk_idx, scale, bool(is_causal),
        bool(smooth_k), bool(smooth_v), int(p_scale_mode), bool(use_d64_bn128),
    )
    return out.to(orig_dtype) if orig_dtype != torch.bfloat16 else out


flash_attn_nvfp4 = attention

from open_vsqa.kv_cache import OpenVSQAKVCache  # noqa: E402
