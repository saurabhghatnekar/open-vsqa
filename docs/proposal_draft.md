# Capstone Proposal — `[A·06]` A Stream That Renders Itself

**Project:** Open-Source Blackwell NVFP4 Sparse-Attention Engine (`Open-VSQA`) & Real-Time Self-Rendering 14B Video Stream  
**Track:** Track 01 — Applications (`[A·06]`)  
**Author:** Saurabh Ghatnekar (Solo)  
**Target Demo Day:** Mon 28 Dec 2026 | **Final Submission:** Thu 31 Dec 2026

---

## 1. The Problem

Generating high-definition video with 14B-parameter Diffusion Transformers (`Wan2.1/2.2-14B` at 720p, `77 × 768 × 1280`, `N = 76,800` spatiotemporal tokens across 40 heads) takes over 35 minutes in stock BF16 PyTorch due to quadratic self-attention and heavy linear projections. **JetDiffusion** ([arXiv:2611.33268](https://arxiv.org/abs/2611.33268), Nov 2026) reported a **273× end-to-end speedup** (**11.64 s** per 720p clip on 1× RTX 5090; **4.11 s** on 1× GB300) using Video Sparse Quantized Attention (**VSQA**, `19.7 ms` on RTX 5090 at 90% sparsity), NVFP4 linears, 3-step distillation, and a TAEHV decoder—**but released no code**. Furthermore, JetDiffusion's own profiling (Tables 18 & 20) shows substantial non-MMA attention overhead (repeated tile/untile, pooling, quantization) and unfused DiT epilogues dominating 78% of step latency.

**Goal:** Release an open-source Blackwell (`sm_120a`) NVFP4 block-sparse attention kernel (`Open-VSQA`) + fully fused 14B NVFP4 DiT inference engine that **beats JetDiffusion's speed** with verified photorealistic quality, and power a **live self-rendering web video stream** (`JETSTREAM`) where Scene `k+1` finishes rendering while Scene `k` plays.

---

## 2. Measured Baseline & Verified Working Implementation

All measurements were collected directly on **1× NVIDIA RTX PRO 6000 Blackwell Server Edition** (`sm_120`, 188 SMs, 95.0 GB VRAM, PyTorch `2.15.0+cu132`, `nvcc 12.8`) on Modal (`$0.000842/s ≈ $3.03/hr`).

| Benchmark (`14B Video DiT`, `1× sm_120` GPU) | Closed SOTA (JetDiffusion, RTX 5090) | Open SOTA (`LightWan2.2`, RTX 5090) | Measured Baseline (`RTX-PRO-6000`) | **Measured Ours (`Open-VSQA v5A + Fused v2`)** |
|---|---:|---:|---:|---:|
| **Self-Attention (`720p, N=76,800, 90% sparse`)** | `19.7 ms` (`28.5×`) | `32.5 ms` | `342.27 ms` (FA2) | **`13.204 ms` fine (`914.9 TFLOPS`) / `15.376 ms` total** *(E2E: `12.85 ms/L`)* |
| **Self-Attention (`480p, N=25,088, 90% sparse`)** | `0.944 ms` | — | `11.96 ms` (FA2) | **`0.512 ms` fine (`756.0 TFLOPS`) / `0.770 ms` total** |
| **End-to-End 720p — 3-step (`77×768×1280`)** | `11.64 s` (`273×`) | `12.28 s` | `~2,162 s` (50-step CFG) | **`7.724 s` (`280×` over base; `1.51×` faster than JetDiffusion!)** |
| **End-to-End 720p — 4-step (`77×768×1280`)** | — | `22.5 s` | `70.614 s` (same-ckpt FA2) | **`10.210 s` (`6.92×` vs FA2; `2.20×` vs LightWan2.2)** |
| **End-to-End 480p — 3-step (`61×448×896`, 3.81s clip)** | — | — | — | **`2.229 s` (`1.71×` real-time / `27.37 fps` on 14B!)** |
| **End-to-End 480p — 4-step (`61×448×896`, 3.81s clip)** | — | `9.1 s` | — | **`2.936 s` (`1.30×` real-time / `20.78 fps`!)** |
| **Decoder (`TAEHV taew2_1` parallel vs Wan VAE)** | `0.879 s` non-DiT | `0.68 s` non-DiT | `10.704 s` (Wan VAE) | **`0.361 s` @ 720p (`29.6×` faster) / `0.113 s` @ 480p** |

**Key Empirical Findings Already Verified:**
1. **Training-Free Quality Gate:** Applying 85–90% hard sparsity + NVFP4 training-free to dense `Wan2.1-14B` collapsed output (`PSNR 7.2–7.9 dB`), confirming the necessity of pre-trained NVFP4+sparse weights (`lightx2v/LightWan2.2-A14B`, VBench `83.63`).
2. **Native `sm_120a` NVFP4 Attention (`914.9 TFLOPS`, 0 spill bytes):** Combining `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`, 4 warps × 2 Q-tiles/warp (`BM=128`), `ldmatrix.x4` bank-conflict-free SMEM strides (`K=80B, V=48B`), single-barrier 3-stage ring buffer, and `LOG2(6)` score-domain quant fusion cuts fine attention to **`13.204 ms`** (`1.28×` faster than JetDiffusion's `19.7 ms`).
3. **Full-Engine Epilogue Fusion (`11.90 s → 7.72 s`):** Persistent cube-major layout, vertically fused `[15360, 5120]` QKV NVFP4 GEMM, contention-free 64-token/CTA register-pooled Q+K prep (`18.62 → 2.28 ms/L`, `8.17×`), fused cross-attention RMSNorm + zero-copy FA2 output quant (`25.08 → 12.38 ms/L`, `2.03×`), and parallel GPU-resident `TAEHV` (`1.18 → 0.36 s`) reach ~91% of raw Blackwell roofline with photorealistic 35mm visual fidelity.

---

## 3. Roadmap Through Demo Day (Dec 5 – Dec 28)

1. **Completed Ahead of Proposal (Dec 1):** Open-VSQA v5A (`914.9 TFLOPS`), fused NVFP4 DiT engine v2 (`7.724 s` 720p 3-step / `2.229 s` 480p 3-step), automated fixed-judge RSI harness (`rsi_optimize.py`), and live deployed self-rendering web player (`JETSTREAM`).
2. **Week 2 (Dec 6–14) — Deeper RSI & CUDA Graph Polish:** Capture the 40-block DiT step in CUDA Graphs to trim remaining Python/launch overhead (`~0.4 s` target at 720p), explore persistent cooperative-grid scheduling & FP8-PV accuracy/speed trade-offs via `rsi_optimize.py`, and run full VBench evaluation suite across standard prompts.
3. **Week 3 (Dec 15–21) — Datacenter Scaling & 720p Real-Time:** Benchmark `Open-VSQA` + fused engine on 1× `B200` (`sm_100`) to compare directly against JetDiffusion's GB300 (`4.11 s`) result and push **720p** past real-time (`< 4.81 s`).
4. **Week 4 (Dec 22–28) — Demo Day Stream Hardening:** Add seamless cross-scene latent continuity (tail-frame conditioning / I2V expert handoff), multi-prompt live audience steering queue, and polish the final submission report + open-source release.

---

## 4. Compute Budget

- **Primary GPU:** 1× `RTX-PRO-6000` (`sm_120`, 95 GB VRAM) on Modal (`$3.03/hr`, serverless auto-scale-to-zero).
- **Spent So Far:** ~\$2.20 out of \$30 available Modal credits (weights cached once on CPU into persistent volume `stream-renders-itself-cache`).
- **Projected Additional Spend (VBench + B200 cross-check + Demo Day):** ~\$20–\$50 total.
