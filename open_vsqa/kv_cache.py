"""
open_vsqa.kv_cache: Streaming Frozen-Anchor NVFP4 KV-Cache for Blackwell (sm_120a)
===================================================================================
Because Smooth-K (softmax shift invariance) and Smooth-V (convex-combination linearity)
hold algebraically for *any* constant channel vector (c_K, c_V) in R^D — not only the
global full-sequence mean — a persistent NVFP4 KV cache can:

  1. Compute (c_K, c_V) ONCE during prefill (skipping BOS token 0; 4 KB/layer for 8 KV heads).
  2. Quantize completed 64-token KV blocks into NVFP4 + UE4M3 scales (0.5625 B/elem = 3.56x
     smaller than BF16 KV cache).
  3. On chunked prefill or single-token streaming decode, quantize ONLY the newly arriving
     tokens (plus the <=63-token partial tail block) against the frozen (c_K, c_V) — with
     ZERO re-quantization of any prior completed 64-token block!
"""

from __future__ import annotations

import math
import warnings
from typing import Optional

import torch

from open_vsqa import _check_sm120_capability, _validate_topk_idx, load_extension


class OpenVSQAKVCache:
    """Persistent single-layer NVFP4 KV cache with O(H_kv * D) frozen Smooth-K/V anchors."""

    BLOCK_N = 64

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        max_seqlen: int,
        *,
        device: torch.device | str = "cuda",
        smooth_k: bool = True,
        smooth_v: bool = True,
        ext=None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}")
        if max_seqlen <= 0:
            raise ValueError(f"max_seqlen must be positive, got {max_seqlen}")
        if head_dim not in (64, 128):
            raise ValueError(f"head_dim must be 64 or 128, got {head_dim}")
        self.batch_size = int(batch_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.bh_kv = self.batch_size * self.num_kv_heads
        self.device = torch.device(device)
        self.smooth_k = bool(smooth_k)
        self.smooth_v = bool(smooth_v)
        self._ext = ext  # Lazily resolved on first CUDA append/attend if None

        self.max_blocks = max(1, (int(max_seqlen) + self.BLOCK_N - 1) // self.BLOCK_N)
        self.seqlen = 0
        self.full_blocks = 0  # Number of immutable, completed 64-token NVFP4 blocks
        self.k_mean: Optional[torch.Tensor] = None
        self.v_mean: Optional[torch.Tensor] = None
        self._k_tail: Optional[torch.Tensor] = None  # [B, H_kv, tail_len, D] BF16 (tail_len < 64)
        self._v_tail: Optional[torch.Tensor] = None

        self._alloc_buffers(self.max_blocks)
        # Normalize `torch.device("cuda")` (index=None) to the concrete allocated device (e.g. `cuda:0`).
        self.device = self.k_fp4.device

    def _get_ext(self):
        if self._ext is None:
            if self.device.type != "cuda":
                raise ValueError(f"OpenVSQAKVCache requires a CUDA device, got {self.device}")
            _check_sm120_capability(self.device)
            self._ext = load_extension()
        return self._ext

    def _alloc_buffers(self, max_blocks: int) -> None:
        u8 = dict(dtype=torch.uint8, device=self.device)
        D = self.head_dim
        self.k_fp4 = torch.empty((self.bh_kv, max_blocks, 64, D // 2), **u8)
        self.k_sf = torch.empty((self.bh_kv, max_blocks, 64, D // 16), **u8)
        self.v_fp4 = torch.empty((self.bh_kv, max_blocks, D, 32), **u8)
        self.v_sf = torch.empty((self.bh_kv, max_blocks, D, 4), **u8)
        self.max_blocks = max_blocks

    def _ensure_capacity(self, needed_blocks: int) -> None:
        if needed_blocks <= self.max_blocks:
            return
        new_max = max(needed_blocks, self.max_blocks * 2)
        old_k_fp4, old_k_sf, old_v_fp4, old_v_sf = self.k_fp4, self.k_sf, self.v_fp4, self.v_sf
        old_used = (self.seqlen + self.BLOCK_N - 1) // self.BLOCK_N
        self._alloc_buffers(new_max)
        if old_used > 0:
            self.k_fp4[:, :old_used].copy_(old_k_fp4[:, :old_used])
            self.k_sf[:, :old_used].copy_(old_k_sf[:, :old_used])
            self.v_fp4[:, :old_used].copy_(old_v_fp4[:, :old_used])
            self.v_sf[:, :old_used].copy_(old_v_sf[:, :old_used])

    def reset(self) -> None:
        self.seqlen = 0
        self.full_blocks = 0
        self.k_mean = None
        self.v_mean = None
        self._k_tail = None
        self._v_tail = None

    def kv_bytes(self) -> int:
        """Logical byte footprint of currently populated NVFP4 KV blocks + frozen anchors + tail."""
        used_blocks = (self.seqlen + self.BLOCK_N - 1) // self.BLOCK_N
        D = self.head_dim
        per_block = 64 * (D // 2 + D // 16) + D * (32 + 4)  # K + V FP4 & UE4M3 scales
        total = self.bh_kv * used_blocks * per_block
        if self.k_mean is not None:
            total += self.k_mean.numel() * self.k_mean.element_size()
        if self.v_mean is not None:
            total += self.v_mean.numel() * self.v_mean.element_size()
        if self._k_tail is not None:
            total += 2 * self._k_tail.numel() * self._k_tail.element_size()
        return total

    def allocated_bytes(self) -> int:
        """Actual preallocated device buffer footprint (across all `max_blocks`) + anchors + tail."""
        total = (
            self.k_fp4.numel() * self.k_fp4.element_size()
            + self.k_sf.numel() * self.k_sf.element_size()
            + self.v_fp4.numel() * self.v_fp4.element_size()
            + self.v_sf.numel() * self.v_sf.element_size()
        )
        if self.k_mean is not None:
            total += self.k_mean.numel() * self.k_mean.element_size()
        if self.v_mean is not None:
            total += self.v_mean.numel() * self.v_mean.element_size()
        if self._k_tail is not None:
            total += 2 * self._k_tail.numel() * self._k_tail.element_size()
        return total

    def bf16_equivalent_bytes(self) -> int:
        return 2 * self.bh_kv * self.seqlen * self.head_dim * 2

    def append(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        *,
        freeze_anchors: bool = True,
    ) -> None:
        """Append [B, H_kv, N_new, D] BF16/FP16 keys & values with zero prefix re-quantization.

        Note: FP16 inputs are cast to BF16 internally before quantization. On the initial
        append (`seqlen == 0`), prefer prefilling `N_new > 32` tokens so BOS-skip activates
        when freezing the Smooth-K anchor.
        """
        if k_new.ndim != 4 or v_new.ndim != 4:
            raise ValueError(f"Expected 4D [B, H_kv, N_new, D] tensors, got {k_new.shape} and {v_new.shape}")
        if k_new.size(0) != self.batch_size or k_new.size(1) != self.num_kv_heads or k_new.size(3) != self.head_dim:
            raise ValueError(
                f"k_new shape {tuple(k_new.shape)} incompatible with cache (B={self.batch_size}, H_kv={self.num_kv_heads}, D={self.head_dim})"
            )
        if v_new.shape != k_new.shape:
            raise ValueError(f"v_new shape {tuple(v_new.shape)} must match k_new shape {tuple(k_new.shape)}")
        if k_new.size(2) <= 0:
            raise ValueError(f"k_new sequence length N_new must be positive, got {k_new.size(2)}")
        if k_new.device != self.device or v_new.device != self.device:
            raise ValueError(
                f"k_new ({k_new.device}) and v_new ({v_new.device}) must reside on cache device {self.device}"
            )
        if k_new.dtype not in (torch.bfloat16, torch.float16) or v_new.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(
                f"k_new and v_new must be bfloat16 or float16, got k_new={k_new.dtype}, v_new={v_new.dtype}"
            )

        if k_new.dtype != torch.bfloat16:
            k_new = k_new.to(torch.bfloat16)
        if v_new.dtype != torch.bfloat16:
            v_new = v_new.to(torch.bfloat16)
        if not k_new.is_contiguous():
            k_new = k_new.contiguous()
        if not v_new.is_contiguous():
            v_new = v_new.contiguous()

        ext = self._get_ext()

        # Freeze O(H_kv * D) Smooth-K/V anchors once on initial prefill (commit only after quant succeeds)
        km_target = self.k_mean
        vm_target = self.v_mean
        if self.seqlen == 0 and freeze_anchors and (self.smooth_k or self.smooth_v):
            if self.smooth_k and k_new.size(2) <= 32:
                warnings.warn(
                    f"Freezing Smooth-K anchor on a short initial chunk (N_new={k_new.size(2)} <= 32); "
                    "BOS-skip only activates for N_k > 32, so a 1-token initial append may freeze on a "
                    "BOS attention-sink outlier. Prefer prefilling >32 tokens first.",
                    UserWarning,
                    stacklevel=2,
                )
            km, vm = ext.open_vsqa_compute_kv_mean(k_new, v_new)
            km_target = km if self.smooth_k else None
            vm_target = vm if self.smooth_v else None

        # Combine ONLY the <=63-token partial tail block with arriving tokens
        if self._k_tail is not None:
            k_work = torch.cat([self._k_tail, k_new], dim=2).contiguous()
            v_work = torch.cat([self._v_tail, v_new], dim=2).contiguous()
        else:
            k_work, v_work = k_new, v_new

        work_len = k_work.size(2)
        n_blocks_work = (work_len + self.BLOCK_N - 1) // self.BLOCK_N
        start_blk = self.full_blocks
        end_blk = start_blk + n_blocks_work
        self._ensure_capacity(end_blk)

        # Quantize ONLY the newly appended / tail blocks against frozen (k_mean, v_mean)
        kf, ks, vf, vs = ext.open_vsqa_quant_kv_blocks(k_work, v_work, km_target, vm_target)
        self.k_fp4[:, start_blk:end_blk].copy_(kf)
        self.k_sf[:, start_blk:end_blk].copy_(ks)
        self.v_fp4[:, start_blk:end_blk].copy_(vf)
        self.v_sf[:, start_blk:end_blk].copy_(vs)

        self.k_mean = km_target
        self.v_mean = vm_target
        self.seqlen += k_new.size(2)
        self.full_blocks = self.seqlen // self.BLOCK_N
        tail_rem = self.seqlen % self.BLOCK_N
        if tail_rem > 0:
            self._k_tail = k_work[:, :, work_len - tail_rem :, :].contiguous()
            self._v_tail = v_work[:, :, work_len - tail_rem :, :].contiguous()
        else:
            self._k_tail = None
            self._v_tail = None

    def attend(
        self,
        q: torch.Tensor,
        *,
        is_causal: bool = True,
        topk_idx: Optional[torch.Tensor] = None,
        p_scale_mode: int = 16,
        sm_scale: Optional[float] = None,
        use_d64_bn128: bool = False,
    ) -> torch.Tensor:
        """Attend [B, H_q, N_q, D] queries directly over the persistent NVFP4 KV cache.

        Note: Optimized for chunked prefill and batched decode (BM=128 per CTA; no Split-K
        yet for B=1, N_q=1 decode). FP16 queries are cast through BF16 internally.
        """
        if self.seqlen == 0:
            raise RuntimeError("OpenVSQAKVCache is empty; call append() or prefill() first.")
        if q.ndim != 4:
            raise ValueError(f"Expected 4D [B, H_q, N_q, D] query tensor, got {tuple(q.shape)}")
        if q.size(0) != self.batch_size or q.size(3) != self.head_dim:
            raise ValueError(
                f"q shape {tuple(q.shape)} incompatible with cache (B={self.batch_size}, D={self.head_dim})"
            )
        if q.size(1) <= 0 or q.size(1) % self.num_kv_heads != 0:
            raise ValueError(f"H_q ({q.size(1)}) must be a positive multiple of H_kv ({self.num_kv_heads})")
        if q.size(2) <= 0:
            raise ValueError(f"Query sequence length N_q must be positive, got {q.size(2)}")
        if is_causal and q.size(2) > self.seqlen:
            raise ValueError(
                f"is_causal=True requires N_q <= cache.seqlen, got N_q={q.size(2)} > seqlen={self.seqlen}"
            )
        if q.device != self.device:
            raise ValueError(f"q device ({q.device}) must match cache device ({self.device})")
        if q.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(f"q must be bfloat16 or float16, got {q.dtype}")
        if p_scale_mode not in (16, 64):
            raise ValueError(f"p_scale_mode must be 16 or 64, got {p_scale_mode}")
        _validate_topk_idx(
            topk_idx,
            batch_size=self.batch_size,
            num_q_heads=q.size(1),
            seqlen_q=q.size(2),
            device=self.device,
        )

        orig_dtype = q.dtype
        q_bf = q.to(torch.bfloat16) if orig_dtype != torch.bfloat16 else q
        scale = (1.0 / math.sqrt(self.head_dim)) if sm_scale is None else float(sm_scale)
        ext = self._get_ext()
        out = ext.open_vsqa_forward_prequant_kv(
            q_bf,
            self.k_fp4,
            self.k_sf,
            self.v_fp4,
            self.v_sf,
            self.v_mean,
            topk_idx,
            int(self.seqlen),
            scale,
            bool(is_causal),
            int(p_scale_mode),
            bool(use_d64_bn128),
        )
        return out.to(orig_dtype) if orig_dtype != torch.bfloat16 else out

    def prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        is_causal: bool = True,
        p_scale_mode: int = 16,
        sm_scale: Optional[float] = None,
        use_d64_bn128: bool = False,
    ) -> torch.Tensor:
        """Reset cache, freeze O(H_kv * D) Smooth-K/V anchors on prefill, and attend."""
        self.reset()
        self.append(k, v, freeze_anchors=True)
        return self.attend(
            q, is_causal=is_causal, p_scale_mode=p_scale_mode, sm_scale=sm_scale, use_d64_bn128=use_d64_bn128
        )

    def append_and_attend(
        self,
        q_new: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        *,
        is_causal: bool = True,
        p_scale_mode: int = 16,
        sm_scale: Optional[float] = None,
        use_d64_bn128: bool = False,
    ) -> torch.Tensor:
        """Append new KV chunk (or 1 decode token) using frozen anchors and attend immediately."""
        self.append(k_new, v_new, freeze_anchors=(self.seqlen == 0))
        return self.attend(
            q_new, is_causal=is_causal, p_scale_mode=p_scale_mode, sm_scale=sm_scale, use_d64_bn128=use_d64_bn128
        )
