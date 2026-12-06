"""
open_vsqa: Universal Blackwell (sm_120a) NVFP4 Attention Library
================================================================
Drop-in BF16/FP16 interface to Blackwell native `mxf4nvf4.block_scale.m16n8k64`
attention with O(H_kv * d) Dual-Invariant Smooth-K + Register-Fused Smooth-V:
  - HEAD_DIM in {64, 128} (d=64 BN=64/BN=128 & d=128 4w2q 3-stage ring)
  - Dense AND Block-Sparse (128x64 top-k routing)
  - Causal (reverse-CTA load balancing + chunked prefill) AND Bidirectional
  - Native GQA / MQA (H_q % H_kv == 0, zero KV duplication)
  - Arbitrary unaligned seqlen_q, seqlen_k
  - Full `torch.compile(fullgraph=True)` compatibility via `torch.library.custom_op`

Example:
    import torch, open_vsqa
    q = torch.randn(1, 32, 8192, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(1, 8,  8192, 128, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(1, 8,  8192, 128, dtype=torch.bfloat16, device="cuda")
    out = open_vsqa.attention(q, k, v, is_causal=True)
"""

import hashlib
import math
import os
import tempfile
from pathlib import Path
from typing import Optional

import torch

__version__ = "0.2.2"
__all__ = ["attention", "flash_attn_nvfp4", "OpenVSQAKVCache", "load_extension", "__version__"]

_EXT_CACHE = None


def _check_sm120_capability(device: torch.device) -> None:
    """Verify target CUDA device is Blackwell sm_120 (required for -arch=sm_120a PTX)."""
    if device.type != "cuda":
        return
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) != (12, 0):
        raise RuntimeError(
            f"open_vsqa sm_120a kernels require a Blackwell sm_120 GPU "
            f"(e.g., RTX 5090 / RTX PRO 6000), got sm_{major}{minor} on {device}"
        )


def _find_kernel_source() -> Optional[Path]:
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "_kernels" / "vsqa_sm120.cu",
        pkg_dir.parent / "kernels" / "vsqa_sm120.cu",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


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

    # 2. Fallback: multi-process-safe JIT compile from packaged/repo CUDA source
    from torch.utils.cpp_extension import load

    src_cu = _find_kernel_source()
    if src_cu is None:
        raise FileNotFoundError(
            "Neither prebuilt open_vsqa._C nor source kernels/vsqa_sm120.cu was found. "
            "Install on Blackwell via `pip install --no-build-isolation -e .`."
        )
    src_text = src_cu.read_text()
    key_input = f"{src_text}|{torch.__version__}|{torch.version.cuda or 'nocuda'}".encode("utf-8")
    cache_key = hashlib.sha256(key_input).hexdigest()[:12]

    cache_base = Path(build_dir or os.environ.get("OPEN_VSQA_CACHE_DIR", Path.home() / ".cache" / "open_vsqa"))
    cache_root = cache_base / f"sm120_{cache_key}"
    cache_root.mkdir(parents=True, exist_ok=True)
    cu_dst = cache_root / "open_vsqa_ext.cu"

    lock_path = cache_root / ".build.lock"
    lock_fh = open(lock_path, "w")
    try:
        try:
            import fcntl
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass

        if not cu_dst.exists() or cu_dst.read_text() != src_text:
            fd, tmp_name = tempfile.mkstemp(dir=str(cache_root), prefix=".vsqa_", suffix=".cu")
            try:
                with os.fdopen(fd, "w") as tmp_fh:
                    tmp_fh.write(src_text)
                os.replace(tmp_name, cu_dst)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

        _EXT_CACHE = load(
            name=f"open_vsqa_ext_{cache_key}",
            sources=[str(cu_dst)],
            extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
            build_directory=str(cache_root),
            verbose=verbose,
        )
    finally:
        lock_fh.close()
    return _EXT_CACHE


def _validate_topk_idx(
    topk_idx: Optional[torch.Tensor],
    *,
    batch_size: int,
    num_q_heads: int,
    seqlen_q: int,
    device: torch.device,
) -> None:
    if topk_idx is None:
        return
    if topk_idx.device != device:
        raise ValueError(f"topk_idx device {topk_idx.device} must match query device {device}")
    if topk_idx.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"topk_idx must be int32 or int64, got {topk_idx.dtype}")
    num_q128 = (seqlen_q + 127) // 128
    if topk_idx.ndim == 4:
        expected = (batch_size, num_q_heads, num_q128)
        if tuple(topk_idx.shape[:3]) != expected or topk_idx.size(3) <= 0:
            raise ValueError(
                f"4D topk_idx must have shape [B={batch_size}, H_q={num_q_heads}, ceil(N_q/128)={num_q128}, K_sel>0], "
                f"got {tuple(topk_idx.shape)}"
            )
    elif topk_idx.ndim == 3:
        expected = (batch_size * num_q_heads, num_q128)
        if tuple(topk_idx.shape[:2]) != expected or topk_idx.size(2) <= 0:
            raise ValueError(
                f"3D topk_idx must have shape [B*H_q={batch_size * num_q_heads}, ceil(N_q/128)={num_q128}, K_sel>0], "
                f"got {tuple(topk_idx.shape)}"
            )
    else:
        raise ValueError(
            f"topk_idx must be 3D [B*H_q, ceil(N_q/128), K_sel] or 4D [B, H_q, ceil(N_q/128), K_sel], "
            f"got {topk_idx.ndim}D {tuple(topk_idx.shape)}"
        )


def _validate_attention_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    topk_idx: Optional[torch.Tensor] = None,
    p_scale_mode: int = 16,
    is_causal: bool = False,
    allow_meta: bool = False,
) -> None:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, H, N, D] tensors, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"open_vsqa expects bfloat16 or float16 inputs, got q.dtype={q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError(
            f"q, k, v must have matching dtypes, got q={q.dtype}, k={k.dtype}, v={v.dtype}"
        )

    B, H_q, N_q, D = q.shape
    B_k, H_kv, N_k, D_k = k.shape
    if D not in (64, 128):
        raise ValueError(f"open_vsqa supports head_dim in {{64, 128}}, got {D}")
    if B <= 0 or H_q <= 0 or H_kv <= 0 or N_q <= 0 or N_k <= 0:
        raise ValueError(
            f"Batch, head counts, and sequence lengths must be positive, "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}"
        )
    if B_k != B or D_k != D or k.shape != v.shape:
        raise ValueError(
            f"Incompatible q/k/v shapes: q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv}) for GQA/MQA")
    if p_scale_mode not in (16, 64):
        raise ValueError(f"p_scale_mode must be 16 or 64, got {p_scale_mode}")
    if is_causal and N_q > N_k:
        raise ValueError(f"is_causal=True requires N_q <= N_k, got N_q={N_q} > N_k={N_k}")

    valid_device = q.is_cuda or (allow_meta and q.device.type == "meta")
    if not valid_device:
        raise ValueError(f"open_vsqa requires CUDA tensors (sm_120a), got device={q.device}")
    if k.device != q.device or v.device != q.device:
        raise ValueError(
            f"q, k, v must reside on the same device, got q={q.device}, k={k.device}, v={v.device}"
        )
    _validate_topk_idx(
        topk_idx,
        batch_size=B,
        num_q_heads=H_q,
        seqlen_q=N_q,
        device=q.device,
    )


def _run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    topk_idx: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    smooth_k: bool = True,
    smooth_v: bool = True,
    p_scale_mode: int = 16,
    sm_scale: Optional[float] = None,
    use_d64_bn128: bool = False,
    ext=None,
) -> torch.Tensor:
    _validate_attention_inputs(
        q,
        k,
        v,
        topk_idx=topk_idx,
        p_scale_mode=p_scale_mode,
        is_causal=is_causal,
        allow_meta=False,
    )
    if ext is None:
        _check_sm120_capability(q.device)
    D = q.size(-1)
    orig_dtype = q.dtype
    if orig_dtype == torch.float16:
        q_bf, k_bf, v_bf = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
    else:
        q_bf, k_bf, v_bf = q, k, v

    mod = ext if ext is not None else load_extension()
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    out = mod.open_vsqa_forward_bf16(
        q_bf,
        k_bf,
        v_bf,
        topk_idx,
        scale,
        bool(is_causal),
        bool(smooth_k),
        bool(smooth_v),
        int(p_scale_mode),
        bool(use_d64_bn128),
    )
    return out.to(orig_dtype) if orig_dtype != torch.bfloat16 else out


@torch.library.custom_op("open_vsqa::attention", mutates_args=())
def _attention_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_idx: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    smooth_k: bool = True,
    smooth_v: bool = True,
    p_scale_mode: int = 16,
    sm_scale: Optional[float] = None,
    use_d64_bn128: bool = False,
) -> torch.Tensor:
    return _run_attention(
        q,
        k,
        v,
        topk_idx=topk_idx,
        is_causal=is_causal,
        smooth_k=smooth_k,
        smooth_v=smooth_v,
        p_scale_mode=p_scale_mode,
        sm_scale=sm_scale,
        use_d64_bn128=use_d64_bn128,
        ext=None,
    )


@_attention_op.register_fake
def _attention_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk_idx: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    smooth_k: bool = True,
    smooth_v: bool = True,
    p_scale_mode: int = 16,
    sm_scale: Optional[float] = None,
    use_d64_bn128: bool = False,
) -> torch.Tensor:
    _validate_attention_inputs(
        q,
        k,
        v,
        topk_idx=topk_idx,
        p_scale_mode=p_scale_mode,
        is_causal=is_causal,
        allow_meta=True,
    )
    return torch.empty_like(q)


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
    Universal Blackwell (sm_120a) NVFP4 Attention (inference-only).

    Registered as ``torch.ops.open_vsqa.attention`` for zero-graph-break
    ``torch.compile(fullgraph=True)`` tracing when ``ext is None``.

    Args:
        q: [B, H_q, N_q, D] CUDA tensor (BF16 or FP16; D in {64, 128}).
            Note: FP16 inputs are converted to BF16 internally before quantization
            and cast back to FP16 on output.
        k: [B, H_kv, N_k, D] CUDA tensor (H_q % H_kv == 0).
        v: [B, H_kv, N_k, D] CUDA tensor.
        is_causal: Enable causal masking with reverse-CTA load balancing & chunked prefill.
        topk_idx: Optional [B, H_q, ceil(N_q/128), K_sel] (or 3D [B*H_q, ceil(N_q/128), K_sel])
            int32/int64 block-sparse indices (None => dense). Out-of-range or negative
            entries (e.g., -1 padding sentinels) are safely masked to zero weight on-device.
        smooth_k: Enable O(H_kv * D) softmax-invariant Smooth-K centering.
        smooth_v: Enable O(H_kv * D) register-fused Smooth-V centering.
        p_scale_mode: 16 (Per-16 UE4M3 P scales, fidelity default) or 64 (Per-64, max throughput).
        sm_scale: Softmax scale (defaults to 1 / sqrt(D)).
        use_d64_bn128: For D=64, False (default) selects the faster 3-CTA/SM BN=64 kernel;
            True selects the 2-CTA/SM BN=128 kernel.
        ext: Optional pre-loaded C++ extension module (bypasses custom_op when provided).
    """
    if ext is None:
        return _attention_op(
            q,
            k,
            v,
            topk_idx,
            bool(is_causal),
            bool(smooth_k),
            bool(smooth_v),
            int(p_scale_mode),
            None if sm_scale is None else float(sm_scale),
            bool(use_d64_bn128),
        )
    return _run_attention(
        q,
        k,
        v,
        topk_idx=topk_idx,
        is_causal=is_causal,
        smooth_k=smooth_k,
        smooth_v=smooth_v,
        p_scale_mode=p_scale_mode,
        sm_scale=sm_scale,
        use_d64_bn128=use_d64_bn128,
        ext=ext,
    )


flash_attn_nvfp4 = attention

from open_vsqa.kv_cache import OpenVSQAKVCache  # noqa: E402
