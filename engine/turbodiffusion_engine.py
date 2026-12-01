"""
Official TurboDiffusion-14B (`TurboWan2.1-T2V-14B-720P`) Live Inference Engine.

One of the main open-source baselines benchmarked in JetDiffusion Table 8
(arXiv:2611.33268: 27.33 s @ 720p 3-step matched with TAEHV on RTX 5090).

Faithfully implements:
  1. Official `thu-ml/TurboDiffusion` Sparse-Linear Attention (SLA, BLKQ=128, BLKK=64):
       - Triton `compress_kernel` mean pooling with Smooth-K centered routing
       - Triton `_attn_fwd` sparse attention kernel (`BLOCK_M=128, BLOCK_N=64`)
       - Softmax feature-map linear attention branch + fine-tuned `proj_l` residual
  2. Official `Wan2.1-T2V-14B` BF16 DiT (40 blocks, dim=5120, 40 heads, ffn=13824)
     loaded from `/cache/sparse_ckpts/turbowan21/TurboWan2.1-T2V-14B-720P.pth`
  3. Official `rCM` TrigFlow-to-RectifiedFlow 1–4 step distillation sampler (`sigma_max=80`)
  4. Shared UMT5-XXL text encoder and `TAEHV` decoder for exact apples-to-apples live racing
"""

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from engine.lightwan22_engine import wan_sinusoidal_embedding_1d


# =============================================================================
# Official TurboDiffusion SLA Triton Kernels (thu-ml/TurboDiffusion SLA/)
# =============================================================================
@triton.jit
def _sla_compress_kernel(
    X, XM,
    L: tl.constexpr,
    D: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    idx_l = tl.program_id(0)
    idx_bh = tl.program_id(1)

    offs_l = idx_l * BLOCK_L + tl.arange(0, BLOCK_L)
    offs_d = tl.arange(0, D)

    x_offset = idx_bh * L * D
    xm_offset = idx_bh * ((L + BLOCK_L - 1) // BLOCK_L) * D
    x = tl.load(X + x_offset + offs_l[:, None] * D + offs_d[None, :], mask=offs_l[:, None] < L, other=0.0)

    nx = tl.minimum(BLOCK_L, L - idx_l * BLOCK_L)
    x_mean = tl.sum(x, axis=0, dtype=tl.float32) / nx
    tl.store(XM + xm_offset + idx_l * D + offs_d, x_mean.to(XM.dtype.element_ty))


@triton.jit
def _sla_attn_fwd(
    Q, K, V,
    qk_scale: tl.constexpr,
    topk: tl.constexpr,
    LUT, OS,
    L: tl.constexpr,
    M_BLOCKS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    idx_m = tl.program_id(0).to(tl.int64)
    idx_bh = tl.program_id(1).to(tl.int64)

    qkv_offset = idx_bh * L * D
    lut_offset = (idx_bh * M_BLOCKS + idx_m) * topk
    offs_m = idx_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    Q_ptrs = Q + qkv_offset + offs_m[:, None] * D + offs_d[None, :]
    K_ptrs = K + qkv_offset + offs_n[None, :] * D + offs_d[:, None]
    V_ptrs = V + qkv_offset + offs_n[:, None] * D + offs_d[None, :]
    OS_ptrs = OS + qkv_offset + offs_m[:, None] * D + offs_d[None, :]
    LUT_ptr = LUT + lut_offset

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    o_s = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    q = tl.load(Q_ptrs, mask=offs_m[:, None] < L, other=0.0)
    for block_idx in tl.range(topk):
        idx_n = tl.load(LUT_ptr + block_idx)
        n_mask = offs_n < L - idx_n * BLOCK_N

        k = tl.load(K_ptrs + idx_n * BLOCK_N * D, mask=n_mask[None, :], other=0.0)
        qk = tl.dot(q, k) * (qk_scale * 1.4426950408889634)  # 1 / ln(2)
        qk = tl.where(n_mask[None, :], qk, float("-inf"))

        v = tl.load(V_ptrs + idx_n * BLOCK_N * D, mask=n_mask[:, None], other=0.0)
        local_m = tl.max(qk, 1)
        new_m = tl.maximum(m_i, local_m)
        qk = qk - new_m[:, None]

        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - new_m)
        o_s = o_s * alpha[:, None]
        o_s += tl.dot(p.to(v.dtype), v)

        l_i = l_i * alpha + l_ij
        m_i = new_m

    o_s = o_s / l_i[:, None]
    tl.store(OS_ptrs, o_s.to(OS.type.element_ty), mask=offs_m[:, None] < L)


def _sla_mean_pool(x: torch.Tensor, blk: int) -> torch.Tensor:
    b, h, l, d = x.shape
    l_blocks = (l + blk - 1) // blk
    xm = torch.empty((b, h, l_blocks, d), device=x.device, dtype=x.dtype)
    _sla_compress_kernel[(l_blocks, b * h)](x, xm, l, d, blk)
    return xm


def triton_block_sparse_bf16_attn(
    q: torch.Tensor,         # [40, N, 128] or [1, 40, N, 128] contiguous bf16
    k: torch.Tensor,         # [40, N, 128] or [1, 40, N, 128] contiguous bf16
    v: torch.Tensor,         # [40, N, 128] or [1, 40, N, 128] contiguous bf16
    topk_idx: torch.Tensor,  # [40, num_q128, topk_k64] int64 contiguous
    sm_scale: float,
    blk_q: int = 128,
    blk_k: int = 64,
) -> torch.Tensor:
    """
    Fair BF16 block-sparse SLA kernel using Triton `_sla_attn_fwd` directly (ZERO torch.gather HBM copies!).
    Returns `[bh, num_q128, blk_q, 128]` contiguous bf16 ready for `fused_head_transpose_quant_nvfp4`.
    """
    if q.dim() == 4:
        b, h, l, d = q.shape
        bh = b * h
    else:
        bh, l, d = q.shape
    num_q128 = topk_idx.shape[1]
    topk = topk_idx.shape[2]
    lut = topk_idx.contiguous()
    o_s = torch.empty((bh, l, d), device=q.device, dtype=q.dtype)
    _sla_attn_fwd[(num_q128, bh)](
        q, k, v,
        sm_scale, topk,
        lut, o_s,
        l, num_q128, d,
        blk_q, blk_k,
        num_warps=8,
        num_stages=3,
    )
    return o_s.view(bh, num_q128, blk_q, d)


_TRITON_WARMED_KEYS = set()


@torch.no_grad()
def warmup_sla_triton_kernels(device: str = "cuda") -> float:
    """
    Pre-compiles Triton `_sla_compress_kernel` and `_sla_attn_fwd` PTX for all supported
    (resolution, sparsity) constexpr pairs using a tiny 1-head dummy tensor (~20 MB VRAM, ~1.5s total)
    so neither TurboDiffusion-14B nor BF16 Block-Sparse SLA ever pays Triton JIT inside timed inference!
    """
    t0 = time.perf_counter()
    # Exact (L, topk_list) pairs covering 480p (L=25088) & 720p (L=76800) at 90% & 85% sparsity
    configs = [
        (25088, (39, 58, 59)),
        (76800, (120, 180)),
    ]
    d = 128
    sm_scale = d ** -0.5
    for L, topks in configs:
        need_any = any((L, tk) not in _TRITON_WARMED_KEYS for tk in topks)
        if not need_any:
            continue
        q = torch.zeros((1, 1, L, d), device=device, dtype=torch.bfloat16)
        k = torch.zeros((1, 1, L, d), device=device, dtype=torch.bfloat16)
        v = torch.zeros((1, 1, L, d), device=device, dtype=torch.bfloat16)
        o = torch.empty_like(v)
        _ = _sla_mean_pool(q, 128)
        _ = _sla_mean_pool(k, 64)
        m_blocks = L // 128
        for tk in topks:
            if (L, tk) in _TRITON_WARMED_KEYS:
                continue
            lut = torch.zeros((1, 1, m_blocks, tk), device=device, dtype=torch.int64)
            _sla_attn_fwd[(m_blocks, 1)](
                q, k, v,
                sm_scale, tk,
                lut, o,
                L, m_blocks, d,
                128, 64,
                num_warps=8,
                num_stages=3,
            )
            _TRITON_WARMED_KEYS.add((L, tk))
        del q, k, v, o
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def turbo_sla_forward(
    q: torch.Tensor,       # [1, 40, N, 128] contiguous bf16
    k: torch.Tensor,       # [1, 40, N, 128] contiguous bf16
    v: torch.Tensor,       # [1, 40, N, 128] contiguous bf16
    proj_l_w: torch.Tensor,  # [128, 128] bf16
    proj_l_b: torch.Tensor,  # [128] bf16
    topk_ratio: float = 0.1,
    blk_q: int = 128,
    blk_k: int = 64,
) -> torch.Tensor:
    """Official TurboDiffusion SLA forward: Triton sparse branch + softmax linear branch + proj_l."""
    b, h, l, d = q.shape
    arg_k = k - k.mean(dim=-2, keepdim=True)
    pq = _sla_mean_pool(q, blk_q)
    pk = _sla_mean_pool(arg_k, blk_k)
    pooled_score = torch.matmul(pq, pk.transpose(-1, -2))

    k_blocks = pooled_score.shape[-1]
    topk = max(1, min(k_blocks, int(topk_ratio * k_blocks)))
    lut = torch.topk(pooled_score, topk, dim=-1, sorted=False).indices.contiguous()

    m_blocks = triton.cdiv(l, blk_q)
    o_s = torch.empty_like(v)
    _sla_attn_fwd[(m_blocks, b * h)](
        q, k, v,
        d ** -0.5, topk,
        lut, o_s,
        l, m_blocks, d,
        blk_q, blk_k,
        num_warps=8,
        num_stages=3,
    )

    # Softmax feature-map linear attention branch + fine-tuned proj_l projection
    c_q = F.softmax(q, dim=-1).to(torch.bfloat16)
    c_k = F.softmax(k, dim=-1).to(torch.bfloat16)
    kvsum = torch.matmul(c_k.transpose(-1, -2), v)
    ksum = c_k.sum(dim=-2, keepdim=True)
    o_l = torch.matmul(c_q, kvsum) / (1e-5 + (c_q * ksum).sum(dim=-1, keepdim=True))
    o_l = F.linear(o_l, proj_l_w, proj_l_b)

    return o_s + o_l


def _wan_rmsnorm(x: torch.Tensor, w_f32: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact WanRMSNorm (matches rcm/networks/wan2pt1.py)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w_f32).to(x.dtype)


class TurboWan21Block:
    """Single TurboWan2.1-14B BF16 DiT block with exact SLA (`proj_l`) weights."""

    def __init__(self, sd: dict, idx: int, device: str = "cuda"):
        p = f"blocks.{idx}"

        def take_bf16(k: str) -> torch.Tensor:
            return sd.pop(f"{p}.{k}").to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()

        def take_f32(k: str) -> torch.Tensor:
            return sd.pop(f"{p}.{k}").to(device=device, dtype=torch.float32, non_blocking=True).contiguous()

        self.modulation = take_f32("modulation").squeeze(0)  # [6, 5120]

        # Vertically fuse QKV [15360, 5120] into 1 BF16 GEMM (same math as 3 linears, cleaner memory access)
        self.sa_qkv_w = torch.cat(
            [take_bf16("self_attn.q.weight"), take_bf16("self_attn.k.weight"), take_bf16("self_attn.v.weight")],
            dim=0,
        ).contiguous()
        self.sa_qkv_b = torch.cat(
            [take_bf16("self_attn.q.bias"), take_bf16("self_attn.k.bias"), take_bf16("self_attn.v.bias")],
            dim=0,
        ).contiguous()
        self.sa_norm_q = take_f32("self_attn.norm_q.weight")
        self.sa_norm_k = take_f32("self_attn.norm_k.weight")
        self.proj_l_w = take_bf16("self_attn.attn_op.local_attn.proj_l.weight")
        self.proj_l_b = take_bf16("self_attn.attn_op.local_attn.proj_l.bias")
        self.sa_o_w = take_bf16("self_attn.o.weight")
        self.sa_o_b = take_bf16("self_attn.o.bias")

        self.norm3_w = take_f32("norm3.weight")
        self.norm3_b = take_f32("norm3.bias")
        self.ca_q_w = take_bf16("cross_attn.q.weight")
        self.ca_q_b = take_bf16("cross_attn.q.bias")
        self.ca_k_w = take_bf16("cross_attn.k.weight")
        self.ca_k_b = take_bf16("cross_attn.k.bias")
        self.ca_v_w = take_bf16("cross_attn.v.weight")
        self.ca_v_b = take_bf16("cross_attn.v.bias")
        self.ca_norm_q = take_f32("cross_attn.norm_q.weight")
        self.ca_norm_k = take_f32("cross_attn.norm_k.weight")
        self.ca_o_w = take_bf16("cross_attn.o.weight")
        self.ca_o_b = take_bf16("cross_attn.o.bias")

        self.ffn0_w = take_bf16("ffn.0.weight")
        self.ffn0_b = take_bf16("ffn.0.bias")
        self.ffn2_w = take_bf16("ffn.2.weight")
        self.ffn2_b = take_bf16("ffn.2.bias")

    def precompute_cross_kv(self, context_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        L_txt = context_bf16.shape[0]
        k = _wan_rmsnorm(F.linear(context_bf16, self.ca_k_w, self.ca_k_b), self.ca_norm_k)
        k = k.view(1, L_txt, 40, 128).transpose(1, 2).contiguous()
        v = F.linear(context_bf16, self.ca_v_w, self.ca_v_b).view(1, L_txt, 40, 128).transpose(1, 2).contiguous()
        return k, v

    def forward(
        self,
        x: torch.Tensor,          # [N, 5120] bf16
        e0: torch.Tensor,         # [6, 5120] f32
        rope_cos: torch.Tensor,   # [N, 64] f32
        rope_sin: torch.Tensor,   # [N, 64] f32
        k_txt: torch.Tensor,      # [1, 40, L_txt, 128] bf16
        v_txt: torch.Tensor,      # [1, 40, L_txt, 128] bf16
        topk_ratio: float = 0.1,
    ) -> torch.Tensor:
        N = x.shape[0]
        e = self.modulation + e0  # [6, 5120] f32
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = e.unbind(0)

        # 1. Self-Attention with Official TurboDiffusion SLA (Triton sparse + linear proj_l)
        x_in = (F.layer_norm(x.float(), (5120,), eps=1e-6) * (1.0 + scale_msa) + shift_msa).to(torch.bfloat16)
        qkv = F.linear(x_in, self.sa_qkv_w, self.sa_qkv_b)
        q = _wan_rmsnorm(qkv[:, :5120], self.sa_norm_q).view(N, 40, 64, 2).float()
        k = _wan_rmsnorm(qkv[:, 5120:10240], self.sa_norm_k).view(N, 40, 64, 2).float()
        rc, rs = rope_cos.unsqueeze(1), rope_sin.unsqueeze(1)
        q_rot = torch.stack([q[..., 0] * rc - q[..., 1] * rs, q[..., 0] * rs + q[..., 1] * rc], dim=-1)
        k_rot = torch.stack([k[..., 0] * rc - k[..., 1] * rs, k[..., 0] * rs + k[..., 1] * rc], dim=-1)
        q_h = q_rot.view(1, N, 40, 128).transpose(1, 2).to(torch.bfloat16).contiguous()
        k_h = k_rot.view(1, N, 40, 128).transpose(1, 2).to(torch.bfloat16).contiguous()
        v_h = qkv[:, 10240:].view(1, N, 40, 128).transpose(1, 2).contiguous()

        o_h = turbo_sla_forward(q_h, k_h, v_h, self.proj_l_w, self.proj_l_b, topk_ratio=topk_ratio)
        o_flat = o_h.transpose(1, 2).contiguous().view(N, 5120)
        y = F.linear(o_flat, self.sa_o_w, self.sa_o_b)
        x = (x.float() + y.float() * gate_msa).to(torch.bfloat16)

        # 2. Cross-Attention (FlashAttention-2 over 512-token UMT5 context)
        xc = F.layer_norm(x.float(), (5120,), weight=self.norm3_w, bias=self.norm3_b, eps=1e-6).to(torch.bfloat16)
        q_ca = _wan_rmsnorm(F.linear(xc, self.ca_q_w, self.ca_q_b), self.ca_norm_q)
        q_ca = q_ca.view(1, N, 40, 128).transpose(1, 2).contiguous()
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            o_ca = F.scaled_dot_product_attention(q_ca, k_txt, v_txt)
        o_ca = o_ca.transpose(1, 2).contiguous().view(N, 5120)
        x = x + F.linear(o_ca, self.ca_o_w, self.ca_o_b)

        # 3. FFN (GELU-tanh)
        xf = (F.layer_norm(x.float(), (5120,), eps=1e-6) * (1.0 + scale_mlp) + shift_mlp).to(torch.bfloat16)
        h = F.gelu(F.linear(xf, self.ffn0_w, self.ffn0_b), approximate="tanh")
        yf = F.linear(h, self.ffn2_w, self.ffn2_b)
        x = (x.float() + yf.float() * gate_mlp).to(torch.bfloat16)
        return x


class TurboDiffusion14BEngine:
    """
    Lazy-loaded official TurboDiffusion-14B (`TurboWan2.1-T2V-14B-720P`) opponent engine.
    Shares UMT5-XXL, 3D RoPE cache, and TAEHV decoder with `OpenVSQAVideoEngine`.
    """

    def __init__(
        self,
        parent_engine,
        ckpt_path: str = "/cache/sparse_ckpts/turbowan21/TurboWan2.1-T2V-14B-720P.pth",
        device: str = "cuda",
    ):
        self.parent = parent_engine
        self.ckpt_path = ckpt_path
        self.device = device
        self.loaded = False

    def ensure_loaded(self):
        if self.loaded:
            return
        t0 = time.perf_counter()
        print(f"Lazy-loading official TurboDiffusion-14B ({self.ckpt_path}) into VRAM...")
        sd = torch.load(self.ckpt_path, map_location="cpu", mmap=True, weights_only=False)
        if "state_dict" in sd:
            sd = sd["state_dict"]

        def take_bf16(k: str) -> torch.Tensor:
            return sd.pop(k).to(device=self.device, dtype=torch.bfloat16, non_blocking=True).contiguous()

        def take_f32(k: str) -> torch.Tensor:
            return sd.pop(k).to(device=self.device, dtype=torch.float32, non_blocking=True).contiguous()

        self.patch_w = take_bf16("patch_embedding.weight").reshape(5120, 16, 1, 2, 2).contiguous()
        self.patch_b = take_bf16("patch_embedding.bias")

        self.text_w0 = take_bf16("text_embedding.0.weight")
        self.text_b0 = take_bf16("text_embedding.0.bias")
        self.text_w2 = take_bf16("text_embedding.2.weight")
        self.text_b2 = take_bf16("text_embedding.2.bias")

        self.time_w0 = take_f32("time_embedding.0.weight")
        self.time_b0 = take_f32("time_embedding.0.bias")
        self.time_w2 = take_f32("time_embedding.2.weight")
        self.time_b2 = take_f32("time_embedding.2.bias")
        self.time_proj_w = take_f32("time_projection.1.weight")
        self.time_proj_b = take_f32("time_projection.1.bias")

        self.head_mod = take_f32("head.modulation").squeeze(0)  # [2, 5120]
        self.head_w = take_f32("head.head.weight")               # [64, 5120]
        self.head_b = take_f32("head.head.bias")                 # [64]

        self.blocks: List[TurboWan21Block] = [
            TurboWan21Block(sd, i, device=self.device) for i in range(40)
        ]
        del sd
        torch.cuda.synchronize()
        t_jit = warmup_sla_triton_kernels(self.device)
        self.loaded = True
        print(
            f"Loaded TurboWan2.1-T2V-14B-720P (40 BF16 SLA blocks) + pre-warmed Triton SLA "
            f"(JIT {t_jit:.2f}s) in {time.perf_counter() - t0:.2f}s"
        )

    @torch.no_grad()
    def _precompute_prompt(self, text_emb_512: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        ctx = F.gelu(F.linear(text_emb_512[0], self.text_w0, self.text_b0), approximate="tanh")
        ctx = F.linear(ctx, self.text_w2, self.text_b2)
        return [blk.precompute_cross_kv(ctx) for blk in self.blocks]

    @torch.no_grad()
    def _forward_dit(
        self,
        latents: torch.Tensor,    # [1, 16, T, H_l, W_l] bf16
        timestep_val: float,
        kv_cache: List[Tuple[torch.Tensor, torch.Tensor]],
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        topk_ratio: float,
    ) -> torch.Tensor:
        x5 = F.conv3d(latents, self.patch_w, self.patch_b, stride=(1, 2, 2))
        _, C, T, Hp, Wp = x5.shape
        x = x5[0].permute(1, 2, 3, 0).contiguous().view(T * Hp * Wp, C)

        t_t = torch.tensor([timestep_val], device=self.device, dtype=torch.float32)
        t_emb = wan_sinusoidal_embedding_1d(256, t_t)
        e = F.linear(F.silu(F.linear(t_emb, self.time_w0, self.time_b0)), self.time_w2, self.time_b2)
        e0 = F.linear(F.silu(e), self.time_proj_w, self.time_proj_b).view(6, C)

        for blk, (k_txt, v_txt) in zip(self.blocks, kv_cache):
            x = blk.forward(x, e0, rope_cos, rope_sin, k_txt, v_txt, topk_ratio=topk_ratio)

        # Head in float32 (exact match to rcm/networks/wan2pt1.py Head.forward)
        e_h = self.head_mod + e  # [2, 5120] f32
        x_norm = F.layer_norm(x.float(), (C,), eps=1e-6)
        x_out = F.linear(x_norm * (1.0 + e_h[1]) + e_h[0], self.head_w, self.head_b)

        return (
            x_out.view(T, Hp, Wp, 2, 2, 16)
            .permute(5, 0, 1, 3, 2, 4)
            .contiguous()
            .view(1, 16, T, Hp * 2, Wp * 2)
        )

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        resolution: str = "480p",
        num_steps: int = 4,
        sparsity: float = 0.90,
        seed: int = 42,
        sigma_max: float = 80.0,
    ) -> Tuple[np.ndarray, dict]:
        # Load weights BEFORE starting inference timer so E2E is pure steady-state inference
        self.ensure_loaded()

        if resolution == "720p":
            num_frames, height, width = 77, 768, 1280
            T, H_l, W_l = 20, 96, 160
        else:
            num_frames, height, width = 61, 448, 896
            T, H_l, W_l = 16, 56, 112

        Hp, Wp = H_l // 2, W_l // 2
        topk_ratio = max(0.05, min(1.0, 1.0 - sparsity))
        rope_cos, rope_sin = self.parent.get_rope(T, Hp, Wp)

        torch.cuda.synchronize()
        t_e2e_start = time.perf_counter()

        text_emb = self.parent.encode_prompt(prompt)
        kv_cache = self._precompute_prompt(text_emb)
        torch.cuda.synchronize()
        t_text = time.perf_counter() - t_e2e_start

        # Official TurboDiffusion rCM TrigFlow -> RectifiedFlow schedule (wan2.1_t2v_infer.py)
        num_steps = max(1, min(4, int(num_steps)))
        mid_t = [1.5, 1.4, 1.0][: num_steps - 1]
        t_steps = torch.tensor(
            [math.atan(sigma_max), *mid_t, 0.0],
            dtype=torch.float64,
            device=self.device,
        )
        t_steps = torch.sin(t_steps) / (torch.cos(t_steps) + torch.sin(t_steps))

        gen = torch.Generator(device=self.device).manual_seed(seed)
        init_noise = torch.randn((1, 16, T, H_l, W_l), generator=gen, device=self.device, dtype=torch.float32)
        x = init_noise.to(torch.float64) * t_steps[0]

        step_times = []
        t_dit_start = time.perf_counter()
        for s_idx in range(num_steps):
            t_cur = t_steps[s_idx]
            t_next = t_steps[s_idx + 1]
            t_s = time.perf_counter()
            v_pred = self._forward_dit(
                x.to(torch.bfloat16),
                float(t_cur.item() * 1000.0),
                kv_cache,
                rope_cos,
                rope_sin,
                topk_ratio,
            ).to(torch.float64)
            x = (1.0 - t_next) * (x - t_cur * v_pred) + t_next * torch.randn(
                x.shape, generator=gen, device=self.device, dtype=torch.float32
            )
            torch.cuda.synchronize()
            step_times.append(time.perf_counter() - t_s)
        t_dit = time.perf_counter() - t_dit_start

        t_vae_start = time.perf_counter()
        frames_u8 = self.parent.decode_taehv(x.float())
        torch.cuda.synchronize()
        t_vae = time.perf_counter() - t_vae_start

        t_e2e = time.perf_counter() - t_e2e_start
        clip_dur = num_frames / 16.0
        metrics = {
            "resolution": resolution,
            "geometry": f"{num_frames}x{height}x{width}",
            "num_steps": num_steps,
            "sparsity": sparsity,
            "attn_mode": "turbodiffusion",
            "use_dense_attn": False,
            "text_and_kv_s": round(t_text, 3),
            "dit_total_s": round(t_dit, 3),
            "dit_per_step_s": [round(s, 3) for s in step_times],
            "taehv_s": round(t_vae, 3),
            "e2e_s": round(t_e2e, 3),
            "clip_duration_s": round(clip_dur, 2),
            "realtime_factor": round(clip_dur / t_e2e, 2),
            "effective_fps": round(num_frames / t_e2e, 2),
            "stage_breakdown_ms": None,
        }
        return frames_u8, metrics
