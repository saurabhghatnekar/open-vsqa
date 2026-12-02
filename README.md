# Open-VSQA

**Open-source Blackwell (`sm_120a`) NVFP4 Sparse Attention & Zero-Roundtrip 14B Video Diffusion Engine**

`Open-VSQA` is a clean-room CUDA/PTX inference engine for 14B Video Diffusion Transformers (`Wan2.2-A14B`) built specifically for NVIDIA Blackwell (`sm_120a`) silicon — combining a hand-tuned native block-scaled FP4 sparse attention kernel (`mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`, up to **`875.8 TFLOPS`** on a stock 575 W consumer **`RTX 5090`** and **`892–915 TFLOPS`** on **`RTX PRO 6000`**), mathematically exact single-pass Smooth-K/Smooth-V quantization, exact log-weighted pad-folded cross-attention, and zero-roundtrip DiT epilogue fusions eliminating **`~740 GB`** of HBM traffic per 720p clip while fitting a dual-14B-expert pipeline inside **`25.53 GB / 31.36 GB`** VRAM on a consumer 32 GB GPU.

![Physical RTX 5090 720p 3-Step Visual Parity: Open-VSQA v7 vs Fair Triton 3.9 BF16 SLA](docs/rtx5090_720p_v7_vs_bf16.png)
*Direct 1-to-1 physical `NVIDIA GeForce RTX 5090` 720p 3-step visual parity (frames 0, 38, 76; `seed=42`, identical 14B weights, `90%` sparsity, `TAEHV`). **Left:** `Open-VSQA v7` (`7.40 s` DiT / `7.88 s` DiT+VAE). **Right:** Fair native `Triton 3.9 BF16 SLA` (`17.35 s` DiT, **`2.34×` slower**).*

---

## Verified Dual-GPU Results (`14B Wan2.2-A14B`, `90%` Sparsity)

> **Honest Attribution:** Upstream pretrained open-source weights (`lightx2v/LightWan2.2-A14B`, step/CFG distillation + NVFP4 linears) and `TAEHV` deliver the first `~30×` speedup (`2,162 s → 73.4 s`). **Our engineering contribution is the `10.0×` jump from `73.4 s → 7.31 s`** over same-checkpoint Dense FA2 — and **`2.03–2.34×` DiT speedup** over a fair, zero-JIT-penalty native `Triton 3.9 BF16 Block-Sparse SLA` baseline on identical weights, seeds, routing, and `TAEHV`.

| Configuration (`14B`, `90%` Sparse) | Physical GPU (`SMs`) | Steps | DiT Only | `DiT + TAEHV` | Full E2E | Key Comparison |
|---|---|---:|---:|---:|---:|---|
| **720p (`77×768×1280`, `4.81 s` clip, `N=76,800`)** | | | | | | |
| Base `Wan2.1-14B` (50-step CFG BF16 + Wan VAE) | PRO 6000 (`188`) | 50 | `~2,150 s` | — | `~2,162 s` | `1.0×` baseline |
| Same-Ckpt Dense FA2 (`LightWan2.2` + `TAEHV`) | PRO 6000 (`188`) | 4 | `72.97 s` | `73.33 s` | `73.40 s` | `29.5×` (upstream) |
| `TurboDiffusion-14B` *(JetDiffusion Table 8)* | RTX 5090 (`170`) | 3 | `26.49 s` | — | `27.33 s` | `0.43×` vs Jet |
| `LightWan2.2-A14B` *(JetDiffusion Table 8)* | RTX 5090 (`170`) | 3 | `11.61 s` | — | `12.28 s` | `0.95×` vs Jet |
| Closed SOTA: JetDiffusion ([arXiv:2611.33268](https://arxiv.org/abs/2611.33268)) | RTX 5090 (`170`) | 3 | — | — | `11.64 s` | Closed reference |
| Fair Native `Triton 3.9 BF16 SLA` *(same wts)* | RTX 5090 (`170`) | 3 | `17.347 s` | `17.805 s` | `17.864 s`* | `1.00×` (fair 5090) |
| **`Open-VSQA v7` (Physical 5090, 575 W, `PT 2.15/cu13.2`)** | **RTX 5090 (`170`)** | **3** | **`7.404 s`** | **`7.883 s`** | **`7.942 s`**\* | **`2.34×` DiT / `1.48×` vs Jet** |
| **`Open-VSQA v7` (Physical 5090, `EUR-IS-1` CPU UMT5)** | **RTX 5090 (`170`)** | **3** | `7.734 s` | `8.161 s` | **`8.434 s`**† | Real CPU-text E2E (`25.5 GB` VRAM) |
| **`Open-VSQA v7` (Physical 5090, 575 W, `PT 2.15/cu13.2`)** | **RTX 5090 (`170`)** | **4** | **`10.190 s`** | **`10.652 s`** | **`10.711 s`**\* | **Beats Jet 3-step by `0.93 s` at 4 steps** |
| Fair Native `Triton 3.9 BF16 SLA` *(same wts)* | PRO 6000 (`188`) | 3 | `14.870 s` | `15.220 s` | `15.272 s` | `1.00×` (fair 6000) |
| **`Open-VSQA v7` (`RTX PRO 6000`, `PT 2.15`)** | **PRO 6000 (`188`)** | **3** | **`6.867 s`** | **`7.229 s`** | **`7.308 s`** | **`2.17×` DiT / `10.0×` vs FA2 (`296×`)** |
| **`Open-VSQA v7` (`RTX PRO 6000`, `PT 2.15`)** | **PRO 6000 (`188`)** | **4** | **`9.205 s`** | **`9.566 s`** | **`9.634 s`** | Sub-10 s 4-step 720p |
| **480p (`61×448×896`, `3.81 s` clip, `N=25,088`)** | | | | | | |
| Fair Native `Triton 3.9 BF16 SLA` *(same wts)* | RTX 5090 (`170`) | 4 | `5.636 s` | `5.791 s` | `5.850 s`* | `1.00×` (fair 5090) |
| **`Open-VSQA v7` (Physical 5090, `PT 2.15/cu13.2`)** | **RTX 5090 (`170`)** | **4** | **`2.777 s`** | **`2.928 s`** | **`2.987 s`**\* | **`2.03×` DiT · `1.28×` real-time (`20.4 fps`)** |
| **`Open-VSQA v7` (Physical 5090, `PT 2.15/cu13.2`)** | **RTX 5090 (`170`)** | **3** | **`2.066 s`** | **`2.225 s`** | **`2.284 s`**\* | **`1.67×` real-time (`26.7 fps`)** |
| **`Open-VSQA v7` (`RTX PRO 6000`, `PT 2.15`)** | **PRO 6000 (`188`)** | **4 / 3** | `2.56 / 1.95 s` | `2.66 / 2.05 s` | **`2.73 / 2.09 s`** | **`1.40×` / `1.83×` real-time** |

*\*GPU-text-equivalent E2E (adds measured `0.039 s` GPU UMT5 + `0.020 s` KV projection); BF16 UMT5 is CPU-offloaded on 32 GB RTX 5090 (`0.27 s` on AVX512-BF16 EPYC `EUR-IS-1` → †`8.434 s` full CPU-text E2E; `4.8–6.4 s` on non-AVX512 15-vCPU `EUR-NO-1`). Quantizing UMT5-XXL to FP8 (`~5.7 GB`) fits 100% GPU-resident within the `5.83 GB` headroom.*

---

## Automated 34-Clip Multi-Prompt Quality Audit (`68` Full 14B Videos)

Evaluated via `modal_quality_eval.py` comparing `Open-VSQA v7` vs fair native Triton `BF16 Block-Sparse SLA` on identical weights, seeds, `90%` routing, and `TAEHV` across **30 diverse VBench-style prompts @ 480p 4-step** (8 categories, including **3 long `122–130`-token prompts** testing multi-tile `L_pad = 128` cross-attention) + **4 prompts @ 720p 3-step**, scored in FP32 with `openai/clip-vit-large-patch14` ([raw JSON](docs/quality_eval_30prompts.json)):

- **Paired Speedup:** **`2.001× ± 0.004×`** @ 480p 4-step (`2.766 s` vs `5.532 s`) and **`2.043×`** @ 720p 3-step (`7.553 s` vs `15.436 s`).
- **Semantic & Temporal Parity (Statistically Tied with Exact BF16):** CLIP Text-Image `28.447` vs `28.632` ($\Delta = -0.185 \pm 0.371$, $t = -0.98$, 14/30 wins; 720p `28.562` vs `28.568`), CLIP Temporal Adj `98.30` vs `98.39` ($t = -0.76$), CLIP Image-Image similarity **`95.75`** (480p) / **`97.81`** (720p), Temporal Flicker `10.12` vs `10.13` ($t = -0.08$; 720p `11.68` vs `12.84`). Long `122–130`-token prompts show zero pad-fold degradation ($\Delta\text{CLIP-T2I} = -0.109$, `1.99–2.04×` speedup).
- **Honest Quantization Nuance:** Pixel-aligned SSIM is `0.386` (expected chaotic 160-layer diffusion ODE shift despite twin-like frames), and mean Laplacian sharpness variance is **`0.948 ± 0.028`** (`-5.2%`, $t = -3.70$) — a subtle, measurable smoothing fingerprint of 4-bit `Per-64 P` quantization (`v5`). Users wanting maximum micro-texture crispness can switch to `v0` (`Per-16 P`, `+0.17 s` @ 720p).

![30-Prompt 8-Category Quality Grid](docs/quality_30prompt_grid.png)

---

## Core Kernel & Systems Architecture

1. **Native Blackwell `sm_120a` NVFP4 Sparse Attention (`kernels/vsqa_sm120.cu`):**
   - Inline PTX `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (`16,384` FLOPs/instruction), `4 warps × 2 Q-tiles/warp` KV register reuse (`248` regs/thread, `0 B` spills, `2 CTAs/SM`), bank-conflict-free SMEM strides (`K_STRIDE_B = 80`, `V_STRIDE_B = 48`), single-barrier 3-stage `cp.async.cg` ring buffer (`36 KB`/CTA), `LOG2(6)` FMA score-domain softmax with `P_SCALE_BOOST = 256.0`, register-only quad transposition (`transpose_quad_4bytes`), and a register-fused `+V_mean` + `SWIZZLE_32_4_4` NVFP4 epilogue (`875.8 TFLOPS` on RTX 5090 w/ `CUDA 13.2` `-gencode=arch=compute_120a,code=sm_120a`; `892–915 TFLOPS` on PRO 6000).
2. **Exact Single-Pass Smooth-K/Smooth-V + Zero-Roundtrip DiT Fusions (`kernels/dit_ops_sm120.cu`):**
   - Stratified jittered stride-8 shift estimation (`t = s*8 + ((k_chunk + s) & 7)`, zero RoPE aliasing) + 1-pass RMSNorm/RoPE/Smooth-K/Pack (`-188 GB` `K_rot` HBM traffic, bit-identical `K_pool64` routing).
   - Exact log-weighted pad-folded cross-attention folding `512` UMT5 tokens down to `seq_len + 1` with additive logit bias $+\ln(512 - \text{seq\_len})$ (`L_pad ∈ {64, 128, 256, 512}`), read-only `307 KB` `inv_rms[N]`, and fused `SWIZZLE_32_4_4` output (`-401.8 ms`, `mm_cos = 0.999455`).
   - In-place fused Residual + AdaLN/LayerNorm + `SWIZZLE_32_4_4` NVFP4 quantization (`-283 GB` HBM traffic, `100.0%` bit-exact).
3. **32 GB Consumer VRAM Engineering (`engine/lightwan22_engine.py`):**
   - Fits both 14B NVFP4 experts (`16.32 GB` static) + activations + streaming `TAEHV` (`parallel=False` on `< 48 GB` VRAM) + active-token CPU UMT5 inside **`25.53 GB / 31.36 GB`** peak VRAM with zero expert swapping.

---

## Live Self-Rendering Stream Demo (`JETSTREAM` UI)

- **Live Stream:** https://ghatnekar-saurabh--stream-renders-itself-live-jetstreams-e40ab9.us-east.modal.run
- **Side-by-Side Race & Benchmark:** https://ghatnekar-saurabh--stream-renders-itself-live-jetstreams-e40ab9.us-east.modal.run/#compare

*(Serverless Modal deployment on `1× RTX-PRO-6000` with `max_containers=1` and `scaledown_window=120` — auto-scales to \$0/hr when idle.)*

---

## Repository Layout

- `kernels/vsqa_sm120.cu` — Native `sm_120a` NVFP4 sparse attention (`Open-VSQA v5A / v6 / v7`, `Per-16 / Per-32 / Per-64 P`, register-fused Smooth-V + `SWIZZLE_32_4_4` epilogue).
- `kernels/dit_ops_sm120.cu` — Fused Blackwell DiT ops (in-place Residual+AdaLN+NVFP4, stratified stride-8 1-pass Smooth-K/V, pad-folded cross-attention + fused Q-RMSNorm, `SWIZZLE_32_4_4` quantizers).
- `engine/lightwan22_engine.py` — Full 14B dual-expert `Open-VSQA v7` + fair native Triton `BF16 SLA` + `TAEHV` engine with automatic 32 GB consumer VRAM mode.
- `engine/turbodiffusion_engine.py` — Official `TurboDiffusion-14B` (`TurboWan2.1-T2V-14B-720P`) baseline with zero-JIT-penalty pre-warming.
- `bench_rtx5090.py` — Standalone physical `RTX 5090` benchmark harness (CUDA 12.8 & CUDA 13.2 `-gencode=arch=compute_120a,code=sm_120a`).
- `modal_quality_eval.py` — 30-prompt (480p) + 4-prompt (720p) interleaved automated CLIP ViT-L/14 + signal quality harness.
- `modal_bench_720p_exp.py` — 120-layer stage profiler, kernel variant racer, and visual parity runner on Modal.
- `modal_stream_app.py` + `web/index.html` — Live self-rendering fMP4 streaming server & ping-pong web player + `#compare` race UI.
- `docs/*.json`, `docs/*.png` — Raw physical RTX 5090 & 34-clip quality benchmark artifacts and visual comparison grids.
- `WORKLOG.md` — Full chronological measurement-backed engineering log.

---

## Quick Reproduction Commands

```bash
# 1. Standalone Physical RTX 5090 Benchmark (32 GB VRAM, 720p & 480p vs Fair Triton BF16 SLA)
python3 bench_rtx5090.py

# 2. 120-Layer Stage Profiler & 720p Benchmark on Modal (RTX PRO 6000)
modal run modal_bench_720p_exp.py

# 3. 34-Clip Automated CLIP + Signal Quality Audit (Open-VSQA v7 vs Fair Triton BF16 SLA)
modal run modal_quality_eval.py

# 4. Deploy Live Self-Rendering Stream Web App (auto-scales to zero)
modal deploy modal_stream_app.py
```
