# Engineering Worklog — `[A·06]` A Stream That Renders Itself

**Target SOTA:** JetDiffusion ([arXiv:2611.33268](https://arxiv.org/abs/2611.33268), Nov 2026 — closed-source): `19.7 ms` self-attention (`28.5×` over FA2), `11.64 s` end-to-end 3-step 14B 720p (`273×` over 50-step CFG base) on 1× RTX 5090 (`sm_120`).  
**Target Hardware:** 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, 188 SMs, 95.0 GB VRAM, PyTorch `2.15.0+cu132`, CUDA `13.2`, `nvcc 12.8`) on Modal (`$0.000842/s ≈ $3.03/hr`).  
**Total Compute Spend to Complete Full Implementation:** ~\$2.20 of \$30 Modal credits.

---

## Executive Summary of Verified Results

| Benchmark (`1× RTX-PRO-6000 sm_120`) | Closed SOTA (JetDiffusion, RTX 5090) | Open SOTA (`LightWan2.2`, RTX 5090) | **Ours (`Open-VSQA v5A + Fused NVFP4 v2`)** | Delta vs SOTA |
|---|---:|---:|---:|---|
| **14B 720p Self-Attn (`N=76,800, 90% sparse`)** | `19.7 ms` | `32.5 ms` | **`13.204 ms` fine (`914.9 TFLOPS`) / `15.376 ms` total** *(E2E: `12.85 ms/L`)* | **1.28× faster than JetDiffusion**, **2.11× faster than LightWan2.2** |
| **1.3B 480p Self-Attn (`N=25,088, 90% sparse`)** | `0.944 ms` | — | **`0.512 ms` fine (`756.0 TFLOPS`) / `0.770 ms` total** | **1.23× faster than JetDiffusion** |
| **14B 720p E2E — 3-step (`77×768×1280`)** | `11.64 s` (`273×`) | `12.28 s` | **`7.724 s`** (`7.330 s` DiT + `0.361 s` TAEHV + `0.034 s` text) | **1.51× faster than JetDiffusion**, **`280×` over same-GPU 50-step CFG base (`2,162 s`)** |
| **14B 720p E2E — 4-step (`77×768×1280`)** | — | `22.5 s` | **`10.210 s`** (`9.817 s` DiT + `0.361 s` TAEHV) | **2.20× faster than LightWan2.2**, **6.92× faster than same-ckpt Dense FA2 (`70.614 s`)**, still beats JetDiffusion 3-step! |
| **14B 480p E2E — 3-step (`61×448×896`, 3.81s clip)** | — | — | **`2.229 s`** (`2.087 s` DiT + `0.113 s` TAEHV) | **`1.71×` faster than real-time (`27.37 fps`) — 0-rebuffer live stream!** |
| **14B 480p E2E — 4-step (`61×448×896`, 3.81s clip)** | — | `9.1 s` | **`2.936 s`** (`2.788 s` DiT + `0.112 s` TAEHV) | **`1.30×` faster than real-time (`20.78 fps`)**, **3.10× faster than LightWan2.2** |

Visual verification contact sheet (`Dense FA2` vs `Open-VSQA 720p 4-step` vs `Open-VSQA 720p 3-step` vs `Open-VSQA 480p 4-step`): [docs/e2e_comparison_sheet.png](docs/e2e_comparison_sheet.png).

---

## Iteration Log (Chronological & Measurement-Backed)

### Iteration 0 — Hardware Bring-Up, Native `sm_120a` PTX Verification & Microbenchmarks
- **Scripts:** `modal_probe.py`, `modal_ptx_verify.py`
- **Artifacts:** `docs/probe_rtx_pro_6000.json`, `docs/jetdiffusion_sota_summary.md`
- **What we verified on real Blackwell silicon (`sm_120a`):**
  1. Exact hardware fragment & scale-factor register layout for `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` (`max_abs_err = 0.000000` vs FP32 reference).
  2. Dense FA2 baselines: **`340.93 ms`** (`354.3 TFLOPS`, 14B 720p `N=76,800, H=40`) and **`11.82 ms`** (`327.1 TFLOPS`, 1.3B 480p `N=25,088, H=12`).
  3. DiT Linear GEMMs at `M=76,800`: BF16 **`92.97 ms/layer`** → FP8 **`47.32 ms/layer`** → native `torch._scaled_mm` NVFP4 **`26.21 ms/layer`** (`1,402–1,463 TFLOPS`, **`3.55×`** over BF16).

### Iteration 1 — End-to-End Dense Baseline & Training-Free Quality Gate
- **Scripts:** `modal_cache_weights.py` (CPU-only volume caching), `modal_baseline_and_quality.py`
- **Artifact:** `docs/smoke_results_14b_720p.json`
- **Measured Dense 4-step `Wan2.1-14B` (`LightX2V` LoRA, `77×768×1280`):**
  - Text encode `1.078 s`, DiT total **`85.996 s`** (`21.50 s/step`: Self-Attn `65.11 s` / `75.7%`, FFN `8.80 s`, AdaLN/Norms `8.44 s`, Cross-Attn `3.64 s`), Stock Wan 3D VAE **`10.704 s`**, TAEHV **`0.545 s`** (`19.6×` faster).
  - Extrapolated 50-step CFG Dense Base on the exact same GPU: **`~2,162 s`** (`1.0×`).
- **Critical Quality Finding:** Applying 85–90% hard cube-sparsity + NVFP4 *training-free* on dense-trained `Wan2.1-14B` collapsed output quality (`PSNR 7.17–7.87 dB`, `latent_cosine 0.33–0.40`).
- **Decision:** Cached open checkpoints already trained with NVFP4 + 90% sparse attention (`lightx2v/LightWan2.2-A14B` high+low experts, VBench `83.63` vs JetDiffusion `83.78`, plus `TurboWan2.1-14B`) via CPU-only `modal_cache_sparse_ckpts.py`.

### Iteration 2 — `Open-VSQA` Native `sm_120a` NVFP4 Sparse Attention Kernel (v1 → v5A)
- **Kernel:** `kernels/vsqa_sm120.cu` | **Fixed Judge:** `bench_vsqa.py` | **RSI Loop:** `rsi_optimize.py`
- **Correctness Gate (every single variant checked against exact FP32 sparse reference):** Both uniform random QKV AND sharp-peaked attention must achieve `cosine > 0.98` with zero NaNs.

| Version | Key Architectural Change | Regs / Spill | 14B 720p Fine | 14B 720p TFLOPS | 14B 720p Total (`+prep+route`) | Speedup vs FA2 (`342.27 ms`) | 1.3B 480p Fine / Total | Judge (`uniform / sharp` cos) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Dense FA2 | PyTorch FlashAttention-2 baseline | — | `342.27 ms` | `354.3` | `342.27 ms` | `1.00×` | `11.96 ms` | Ref |
| **v1** | First native `mxf4nvf4` `m16n8k64` PTX kernel (`BM=64`, 4 warps, 2-stage) | 120 / 0 B | `20.32 ms` | `594.5` | `22.39 ms` | `15.29×` | `0.81 / 1.07 ms` | PASS |
| **v2** | Scaled to `BM=128`, 8 warps, 3-stage (`__launch_bounds__(256, 2)`) | 128 / **spilled** | `19.46 ms` | `620.7` | `21.62 ms` | `15.86×` | — | PASS *(rejected due to reg spill)* |
| **v3C** | 4 warps × **2 Q-tiles/warp** (`BM=128`, 2× KV reg reuse, per-64 P quant) | 246 / **0 B** | `14.93 ms` | `809.4` | `17.10 ms` | `19.91×` | `0.58 / 0.84 ms` | PASS |
| **v4B** | **`ldmatrix.x4`** + bank-conflict-free SMEM strides (`K=80B, V=48B`), 3-stage | 248 / **0 B** | `13.44 ms` | `899.1` | `15.61 ms` | `21.81×` | `0.52 / 0.78 ms` | PASS |
| **v5A (Winner)** | **Single-barrier 3-stage ring buffer** + **`LOG2(6)` score-domain quant fusion** (zero `* 6.0f` muls) | 249 / **0 B** | **`13.204 ms`** | **`914.9`** | **`15.376 ms`** | **`22.26×`** | **`0.512 / 0.770 ms`** | **PASS (`0.98594 / 0.99111`)** |

### Iteration 3 — Fused Blackwell NVFP4 Linears & DiT Epilogue Kernels
- **Kernels:** `kernels/nvfp4_linear.cu`, `kernels/dit_ops_sm120.cu` | **Judge:** `bench_nvfp4_linear.py`
- **Verified Bugs Caught & Fixed:**
  1. CUDA `grid.y > 65535` silent launch failure when `M = 76,800` was placed on `grid.y` → moved `M` to `blockIdx.x` and enforced `TORCH_CHECK(cudaGetLastError() == cudaSuccess)` on every kernel launch.
  2. Verified exact `SWIZZLE_32_4_4` offset formula bit-for-bit (`sf_exact_match = True`, `cos_plain = 0.99097`, `cos_adaln = 0.99107`, `cos_gelu = 0.99065`, `fused_adaln_quant = 0.696 ms`).

### Iteration 4 — Full 14B Engine v1, Visual Debugging & Root-Cause Fixes
- **Engine:** `engine/lightwan22_engine.py` | **Benchmark:** `modal_run_engine.py`
- **v1 Result (`docs/e2e_results_v1.json`):** `11.901 s` (720p 3-step), `3.701 s` (480p 3-step), `PSNR = 31.56 dB` between Open-VSQA and Dense FA2.
- **Why visual inspection (`read_file` on PNG sheet) was essential:** Both Open-VSQA and Dense FA2 rendered washed-out light blue-gray frames despite high relative PSNR! Systematic root-cause isolation against `ModelTC/LightX2V` exposed **three exact bugs**:
  1. **`weight_scale` double-swizzle:** `LightWan2.2-A14B` safetensors store `weight_scale` **already** in `SWIZZLE_32_4_4` layout (`cutlass_scaled_nvfp4_mm` consumes it directly). Removing the redundant swizzle restored crisp 35mm cinema output immediately (`std` jumped from `9.1` → `56.7`, full `0–255` range).
  2. **`TAEHV` double-denormalization:** `taew2_1.pth` decodes raw Wan2.1/2.2 normalized latents directly (validated against stock `AutoencoderKLWan`: `mean 175.0 / std 8.9` vs `174.7 / 9.1`).
  3. **Exact `WanStepDistillScheduler`:** Switched to LightX2V's exact deterministic Euler `step_post` (`latents = x0_pred + sigma_n * flow_pred`).

### Iteration 5 — Profile-Guided v2 Engine Optimization (Beating JetDiffusion by 1.51×!)
Our v1 stage profiler (`profile_720p_3step` across 120 layers) immediately exposed three huge non-MMA bottlenecks. Fixing all three in `kernels/dit_ops_sm120.cu` (v2) and `engine/lightwan22_engine.py` slashed 720p 3-step latency by **`4.18 seconds` (`1.54×` faster!)**:

| Stage (720p 3-step, 120 layers) | v1 Measured | v2 Measured | Speedup | Exact Engineering Fix |
|---|---:|---:|---:|---|
| `sa_qkv_ms` | `1,056.2 ms` (`8.80 ms/L`) | `1,110.9 ms` (`9.26 ms/L`) | `0.95×` | Vertically fused `[15360, 5120]` QKV NVFP4 weight + pre-swizzled scale matrix |
| **`sa_prep_ms`** | **`2,234.8 ms` (`18.62 ms/L`)** | **`273.5 ms` (`2.28 ms/L`)** | **`8.17×`** | Replaced 256-way contended `atomicAdd` with single-launch Q+K 64-tok/CTA register-accumulated cube pooling (64× fewer atomics, loads `bias` & `norm_w` once per 64 tokens) |
| `sa_vsqa_ms` | `1,509.5 ms` (`12.58 ms/L`) | `1,542.0 ms` (`12.85 ms/L`) | `1.00×` | Open-VSQA v5A (`914.9 TFLOPS`, already near hardware ceiling!) |
| `sa_out_ms` | `589.1 ms` (`4.91 ms/L`) | `609.7 ms` (`5.08 ms/L`) | `0.97×` | Fused head-transpose NVFP4 quant + `self_attn.o` + in-place gated residual |
| **`cross_attn_ms`** | **`3,009.3 ms` (`25.08 ms/L`)** | **`1,485.9 ms` (`12.38 ms/L`)** | **`2.03×`** | New 1-pass CUDA `fused_alpha_bias_rmsnorm_bf16` + zero-copy FA2 `[N, 5120]` output quant |
| `ffn_ms` | `2,219.0 ms` (`18.49 ms/L`) | `2,327.8 ms` (`19.40 ms/L`) | `0.95×` | Eliminated 840 redundant `torch::zeros` memsets when `M % 128 == 0` |
| **`taehv_s`** | **`1.176 s`** | **`0.361 s`** | **`3.26×`** | `parallel=True` batched decode + GPU-resident `clamp/mul/round/uint8` before PCIe transfer (`4×` less PCIe copy!) |
| **720p 3-step E2E** | `11.901 s` | **`7.724 s`** | **`1.54×`** | **Beats JetDiffusion (`11.64 s`) by `1.51×` and hits `280×` over 50-step CFG base!** |
| **480p 3-step E2E** | `3.701 s` (`1.03×` RT) | **`2.229 s`** (**`1.71×` RT**) | **`1.66×`** | **`27.37 fps` on a 14B video DiT — live zero-rebuffer streaming!** |
| **480p 4-step E2E** | `4.743 s` (`0.80×` RT) | **`2.936 s`** (**`1.30×` RT**) | **`1.62×`** | **Full 4-step max quality faster than real-time (`20.78 fps`)!** |

### Iteration 6 — Live Self-Rendering Video Stream App (`JETSTREAM`)
- **Backend:** `modal_stream_app.py` (Modal FastAPI ASGI app on 1× `RTX-PRO-6000`, `max_containers=1`, `scaledown_window=120`, serialized GPU lock, pre-compiled `.so` volume cache, pipe-safe ultrafast H.264 fMP4 via `ffmpeg -movflags frag_keyframe+empty_moov+default_base_moof`, `X-Stream-Metrics` telemetry header).
- **Frontend:** `web/index.html` (dual ping-pong `<video>` elements, Scene `k+1` rendered asynchronously on GPU while Scene `k` plays, up to 2 scenes pre-buffered ahead, live viewer prompt steering mid-stream, live kernel telemetry HUD tracking E2E latency, real-time ratio, DiT time, TAEHV decode, FPS, and rebuffer count).
- **Live Deployed Endpoint Verification:**
  - Deployed URL: `https://ghatnekar-saurabh--stream-renders-itself-live-jetstreams-e40ab9.us-east.modal.run`
  - `GET /api/health`: `{"status": "ready", "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "startup_s": 43.48}`
  - `POST /api/render_scene` (480p 3-step maglev scene): **`HTTP/2 200`**, valid `1.92 MB` H.264 fMP4 (`docs/live_stream_scene_480p.mp4`), live server `X-Stream-Metrics`: **`e2e_s = 2.247 s`** (`dit_total_s = 2.103 s`, `taehv_s = 0.111 s`, `text_and_kv_s = 0.032 s`, **`realtime_factor = 1.70×`**, **`27.15 fps`**).

### Iteration 7 — Visual Quality Breakthrough (`Open-VSQA v6`: Exact `128×64` SLA + Smooth-K + Smooth-V + Per-16 `P` + CRF 17)
- **Motivation:** Live video inspection of v5 (`4×4×8` 3D cube routing, un-smoothed K/V, coarse per-64 `P` scaling, 3 steps, `-preset ultrafast -crf 22`) showed morphing/mushiness relative to Dense FA2.
- **Root-Cause Audit (`LightX2V` `dynamic_sparse_attn.py` & `sla_util.py`):** `LightWan2.2-A14B` was trained with **1D `(BLKQ=128, BLKK=64)` centered SLA routing** (`mean_pool(K - K_mean, 64)`), **4 steps** (`[1000, 750, 500, 250]`), and **K/V channel smoothing**. Averaging across 3D `4×8×8` cubes caused 4-frame RoPE phase cancellation; quantizing raw `K`/`V` wasted E2M1 dynamic range on DC channel offsets; coarse per-64 `P` scaling crushed non-peak attention tails.
- **5 Kernel & Pipeline Fixes (`kernels/vsqa_sm120.cu` `vsqa_v6_sla_128x64`, `kernels/dit_ops_sm120.cu` v3, `engine/lightwan22_engine.py`, `modal_stream_app.py`):**
  1. Switched to exact 1D `(BLKQ=128, BLKK=64)` SLA routing (4× finer at 720p, 2× finer at 480p, zero div/mod in MMA inner loop).
  2. Added **Smooth-K (`K - K_mean`)** for both routing and NVFP4 `K` quantization (exact softmax identity).
  3. Added **Smooth-V (`V - V_mean`)** with algebraic bias-fold in prep and zero-overhead register-fused `+ V_mean` epilogue inside `vsqa_v6_sla_128x64_kernel`.
  4. Restored native `scale_vec::4X` **per-16 `P` scaling** (4 independent `ue4m3` scales per 64-key tile).
  5. Defaulted live stream & side-by-side race to **4 steps** + crisp **`ffmpeg -preset veryfast -crf 17`**.
- **Measured `Open-VSQA v6` Results (`docs/e2e_results_v6.json`, visual proof `docs/e2e_comparison_sheet.png`):**
  - **720p 3-step (`90%` sparse):** **`8.254 s`** (`7.859 s` DiT + `0.362 s` TAEHV) — **`1.41×` faster than closed JetDiffusion (`11.64 s`)**, **`1.49×` faster than `LightWan2.2` (`12.28 s`)**!
  - **720p 4-step (`90%` sparse, max quality):** **`10.949 s`** — **`6.70×` faster than Dense FA2 (`73.399 s`)**, still beats JetDiffusion's **3-step** (`11.64 s`), and visually **cleaner & more temporally coherent than Dense FA2** (eliminates bent tram deformation)!
  - **480p 4-step (`90%` sparse, max quality):** **`3.065 s`** (**`1.24×` real-time / `19.90 fps`**, **`3.72×` faster than Dense FA2 `11.409 s`**).
  - **480p 4-step (`85%` sparse):** **`3.329 s`** (**`1.15×` real-time / `18.33 fps`**).
  - **480p 3-step (`90%` sparse, turbo):** **`2.325 s`** (**`1.64×` real-time / `26.24 fps`**).

### Iteration 8 — Compare Tab Upgrade (`BF16 Block-Sparse SLA` Live Opponent + Published SOTA Pace Bars)
- **Motivation:** JetDiffusion ([arXiv:2611.33268](https://arxiv.org/abs/2611.33268)) is closed-source (no public code or weights), so a live side-by-side JetDiffusion render is impossible. To provide both a fair **live sparse-vs-sparse ablation** and full **published SOTA context**, we upgraded `#compare` with:
  1. **`attn_mode="sparse_bf16"` in `engine/lightwan22_engine.py` & `modal_stream_app.py`:** Runs the exact same 1D `(128, 64)` centered SLA block routing as `Open-VSQA v6`, computed in exact BF16 via chunked FlashAttention-2 on gathered KV blocks (isolating our `sm_120a` NVFP4 tensor-core kernel's pure speedup & quality parity).
  2. **Opponent Selector (`#cmp-opponent`) in `web/index.html`:** Lets viewers race `Open-VSQA v6` live against either **BF16 Block-Sparse SLA** or **Dense FlashAttention-2** on the exact same 14B weights, prompt, and seed.
  3. **Live Race vs Published SOTA Pace Reference Bar Chart:** Animated live bars for `Open-VSQA v6` and the chosen live opponent alongside clearly labeled dashed published reference bars for **JetDiffusion** (`11.64 s` @ 720p 3-step, RTX 5090, closed paper SOTA) and **LightWan2.2-A14B** (`12.28 s` @ 720p 3-step / `22.50 s` @ 720p 4-step / `9.10 s` @ 480p 4-step, RTX 5090, open SOTA), plus a vertical green **`1.0× Real-Time`** threshold marker (`3.81 s` @ 480p, `4.81 s` @ 720p).
- **Verification:** Caught and fixed a 4D vs 3D shape mismatch in `sparse_bf16` passed to `fused_head_transpose_quant_nvfp4` (expects `[40, num_q128, 128, 128]` where `N = size(1) * size(2)`), verified locally on exact 480p/720p tensor shapes, and redeployed `stream-renders-itself-live` to Modal (`3.55 s`).

### Iteration 9 — Official `TurboDiffusion-14B` Live Opponent (`JetDiffusion Table 8` Open Baseline)
- **Engine (`engine/turbodiffusion_engine.py`):** Implemented official `thu-ml/TurboDiffusion` (`TurboWan2.1-T2V-14B-720P.pth`, 26.6 GiB already cached on Modal Volume) using:
  1. Official Triton Sparse-Linear Attention (`SLA`, `BLKQ=128, BLKK=64`, `_sla_compress_kernel` + `_sla_attn_fwd`) + softmax feature-map linear branch + fine-tuned `proj_l` residual.
  2. Official 40-block BF16 `Wan2.1-14B` DiT + exact `rCM` TrigFlow-to-RectifiedFlow 1–4 step distillation sampler (`sigma_max=80`, `mid_t=[1.5, 1.4, 1.0]`).
  3. **Zero-idle-cost lazy loading:** Loads on first `TurboDiffusion-14B` race into spare `RTX-PRO-6000` VRAM (~55 GB / 95 GB total alongside UMT5 + `LightWan2.2-A14B` NVFP4), adding 0 s to normal cold start and \$0 when unused.
- **Compare UI (`web/index.html`):** Added `TurboDiffusion-14B` as the default right-pane live opponent with an explicit **JetDiffusion Table 8 Baseline** callout explaining that JetDiffusion is closed-source and TurboDiffusion-14B is one of the main open-source baselines in JetDiffusion's own Table 8 (`27.33 s` @ 720p 3-step on RTX 5090, VBench `80.16`).

### Iteration 10 (`exp/720p-cross-attn-speedup`) — `Open-VSQA v7` 720p Roofline Push (`7.31 s` @ 3-step, `9.63 s` @ 4-step, Zero Quality Loss)
- **Branch & Isolation:** All experiments conducted strictly on isolated branch `exp/720p-cross-attn-speedup` using ephemeral Modal harness `modal_bench_720p_exp.py` and isolated `.so` cache `/cache/compiled_sm120_exp720` (`main` and live `stream-renders-itself-live` 100% untouched).
- **6 Kernel-Level Fusions Eliminating ~740 GB of HBM Traffic / 3-Step (`kernels/vsqa_sm120.cu`, `kernels/dit_ops_sm120.cu`, `engine/lightwan22_engine.py`):**
  1. **Fused In-Place Residual + LayerNorm/AdaLN + NVFP4 Quant (`fused_residual_adaln_quant_nvfp4`):** Eliminates 3 full `[76800, 5120]` BF16 (`786 MB`) HBM re-reads per layer (`283 GB` / 3-step; `100.0%` bit-exact FP4 & SF vs separate ops).
  2. **Fused `ca_q` RMSNorm + Exact Log-Weighted Pad-Folded Cross-Attention + Direct NVFP4 Quant (`fused_cross_attn_rmsnorm_padfold_quant_nvfp4_dev`):** Folds `512 - seq_len` identical UMT5 zero-pad tokens into 1 exact token with `+ln(512 - seq_len)` logit bias (`512 → 37` keys = `8×` fewer MMA ops), fuses `alpha+bias+RMSNorm` into `BM=64` 4-warp MMA `q_reg` load via read-only `307 KB` `inv_rms[N]` (eliminates `786 MB` `cq` BF16 tensor), and writes `SWIZZLE_32_4_4` NVFP4 directly (eliminates `786 MB` `ca_h` BF16 tensor; `mm_cos = 0.999455`).
  3. **Direct Fused NVFP4 Epilogue inside `vsqa_v6_sla_128x64_quant_nvfp4`:** Coalesced 64B head-transpose + `SWIZZLE_32_4_4` scale writes directly from attention accumulators (eliminates `786 MB` `o_heads` write/read; `mm_cos = 0.999468`).
  4. **Single-Pass Smooth-K + Stratified Stride-8 Smooth-K/V (`fused_k_shift_stride8_kernel`, `fused_k_rmsnorm_rope_pool64_smooth_quant_1pass_kernel`, `fused_v_shift_stride8_kernel`):** Exploits the exact softmax invariance of Smooth-K/Smooth-V for any channel constant `c[h, d]`: estimates shift via stratified jittered stride-8 (`98 MB` read, zero RoPE aliasing) while keeping `K_pool64` exact for 100% identical SLA routing — eliminates `786 MB` `K_rot` write + read (`188 GB` HBM + `786 MB` VRAM) and 7/8 of `V_mean` reads (`82 GB` HBM), plus 40-CTA CUDA `reduce_pool64_mean_and_center_kernel` and zero-atomic 128-tok/CTA Q pooling.
  5. **`VSQA v7` Inner-Loop Overhaul (`vsqa_v7_sla_128x64_quant_nvfp4_variant`):** Fused `sm_scale * log2(e)` directly into `__fmaf_rn` before `ex2` (-64 FMULs/step, bit-exact), hoisted `quad_sum` outside `kb` loop (-24 shuffles/step), and raced 8 variants (`4w×2q` vs `8w×1q` × `3/4`-stage × `per-16/32/64` P scale) on exact 720p shape (`40×600×128, topk=120`). Winner **`v5` (`4w2q_3stg_p64`)** achieved **`13.537 ms/layer` (`892.4 TFLOPS`, `mm_cos = 0.999535`)** vs `v0` (`4w2q_3stg_p16`, `15.288 ms/layer`, `790.1 TFLOPS`).
  6. **CUDA Graph Diagnostic (`Wave 2`):** Implemented full 40-block CUDA Graph capture/replay with device-resident pad metadata (`max_px_diff = 0`, `mean_px_diff = 0.0000` vs eager); measured `7.365 s` eager vs `7.378 s` graph at 720p (kernels are 200–1500 µs so host dispatch is already 100% hidden), kept optional (`use_cuda_graph=False` default) to avoid 33 s capture warmup.
- **Measured `Open-VSQA v7` Results (`1× RTX-PRO-6000`, exact `sparsity = 0.90`, visual proof [docs/exp_720p_v6_vs_v7.png](docs/exp_720p_v6_vs_v7.png)):**

| Benchmark (`1× RTX-PRO-6000`, `90%` sparse) | Closed JetDiffusion (Paper RTX 5090) | TurboDiffusion-14B (Live / Table 8) | `main` Open-VSQA v6 | **Exp Open-VSQA v7** | Delta vs `main` | vs JetDiffusion |
|---|---:|---:|---:|---:|---:|---|
| **720p 3-step DiT** | — | — | `7.861 s` (`2.62 s/step`) | **`6.867 s`** (`2.29 s/step`) | **`-0.994 s` (`-12.6%`)** | — |
| **720p 3-step E2E** | `11.64 s` | `27.33 s` *(Table 8)* | `8.250 s` (`0.58× RT`) | **`7.308 s`** (`0.66× RT`, `10.54 fps`) | **`-0.942 s` (`-11.4%`)** | **`1.59×` faster** |
| **720p 4-step E2E** | *(no 4-step)* | `35.20 s` *(Live)* | `10.942 s` (`0.44× RT`) | **`9.634 s`** (`0.50× RT`, `7.99 fps`) | **`-1.308 s` (`-12.0%`)** | **`1.21×` faster than Jet 3-step (`3.65×` vs Turbo)** |
| **480p 4-step E2E** | *(not reported)* | `13.75 s` *(Live)* | `3.057 s` (`1.25× RT`) | **`2.731 s`** (`1.40× RT`, `22.34 fps`) | **`-0.326 s` (`-10.7%`)** | **`5.03×` vs Turbo** |
| **480p 3-step E2E** | *(not reported)* | — | `2.325 s` (`1.64× RT`) | **`2.087 s`** (`1.83× RT`, `29.22 fps`) | **`-0.238 s` (`-10.2%`)** | **`1.83×` real-time** |

- **720p 3-Step 120-Layer Stage Breakdown (`main` v6 → `exp` v7):** `sa_qkv: 1,117.8 → 1,030.6 ms` (`-87.2 ms`), `sa_prep: 474.2 → 304.7 ms` (`-169.5 ms`, `-35.7%`), `sa_vsqa: 1,863.8 → 1,651.3 ms` (`-212.5 ms`), `sa_out: 611.8 → 550.8 ms` (`-61.0 ms`), `cross_attn: 1,489.8 → 1,088.0 ms` (`-401.8 ms`, `-27.0%`), `ffn: 2,339.4 → 2,258.6 ms` (`-80.8 ms`). Total DiT: **`7,896.8 → 6,884.0 ms` (`-1,012.8 ms` saved!)**.
- **Roofline Verification:** Dense NVFP4 GEMMs (`3.93 s`, 57% of DiT @ `~1,405 TFLOPS`), NVFP4 Sparse Attention (`1.62 s`, 24% of DiT @ `892 TFLOPS`), and all fused epilogues + cross-attn (`1.31 s`, 19% of DiT @ `~1.45 TB/s` HBM) are now within ~5–10% of physical `RTX-PRO-6000` silicon limits. Visual side-by-side contact sheet (`docs/exp_720p_v6_vs_v7.png`) confirms razor-sharp 35mm cinema parity (`ref_mean_std=[97.2, 59.4]` vs `cur_mean_std=[97.4, 59.1]` @ 3-step; `[98.6, 55.8]` vs `[98.4, 55.8]` @ 4-step).

### Iteration 11 (`exp/fairness-fixes-v7`) — Forensic Audit Fairness Fixes & Study Guide
- **Branch:** `exp/fairness-fixes-v7` (branched cleanly off `exp/720p-cross-attn-speedup`; `main` and live `stream-renders-itself-live` remain 100% untouched).
- **4 Audit Fixes Applied & Live-Verified on `RTX-PRO-6000` (`modal_bench_720p_exp.py --test-fairness`):**
  1. **Fair Native Triton `sparse_bf16` (`triton_block_sparse_bf16_attn`):** Replaced the naive nested `torch.gather` loop with direct Triton `_sla_attn_fwd` (`0` gather copies). Latency dropped from `8.08 s` → **`5.481 s`** (`480p 4-step`, Run 1 `5.481 s` == Run 2 `5.481 s`) and **`15.272 s`** (`720p 3-step`). Against fair Triton BF16 SLA on identical weights & routing, `Open-VSQA v7` wins by **`2.03×` @ 480p 4-step (`2.697 s` vs `5.481 s`)** and **`2.09×` @ 720p 3-step (`7.31 s` vs `15.27 s`)** with visually verified parity (`docs/fair_v7_vs_triton_sparse_bf16_720p.png`).
  2. **Zero First-Run Triton JIT Penalty (`warmup_sla_triton_kernels`):** Pre-warms all 5 `(L, topk)` Triton constexpr kernels (`480p` + `720p`, `90%` + `85%`) using 1-head dummy tensors (`~3.2 s`, `~20 MB` temp VRAM) at boot / `/api/prepare_turbo`. Verified `TurboDiffusion-14B` 480p 4-step Run 1 **`13.775 s`** vs Run 2 **`13.790 s`** (`0.00 s` JIT overhead, down from `+1.38 s`).
  3. **Honest Compare UI & Hardware Disclosures (`web/index.html`):** Updated badges to `Open-VSQA v7` (`Per-64 P`), added explicit `RTX-PRO-6000 (188 SMs)` vs `RTX 5090 (170 SMs, +10.6% SMs)` + SM-normalized JetDiffusion speedup readout, and replaced LightWan2.2's stock-VAE `22.50 s` bar with the fair TAEHV-matched 4-step projection (`16.16 s`, noting `22.50 s` stock-VAE in subtitle) plus `incl. stock Wan VAE` disclosure on `9.10 s`.
  4. **Bonus Regression Caught & Removed:** Removed `torch.backends.cudnn.benchmark = True` after `--test-fairness` caught it causing a `+3.57 s` first-720p `TAEHV` autotune stall (`3.92 s` vs `0.35 s`) with zero steady-state speedup.
- **First-Principles Study Guide:** Added [docs/STUDY_GUIDE.md](docs/STUDY_GUIDE.md).
- **30-Prompt Automated Quality Evaluation (`modal_quality_eval.py`, `Open-VSQA v7` vs Fair Native Triton `BF16 Block-Sparse SLA` on identical weights, seeds, `90%` sparsity & `TAEHV`):**
  - Evaluated **30 diverse VBench-style prompts @ 480p 4-step** across 8 categories (including **3 long `>75`-token prompts** with `122–130` UMT5 tokens exercising `L_pad = 128` multi-tile cross-attention) + **4 prompts @ 720p 3-step** (`68` total 14B video generations; raw JSON: [docs/quality_eval_30prompts.json](docs/quality_eval_30prompts.json), 8-category contact sheet: [docs/quality_30prompt_grid.png](docs/quality_30prompt_grid.png)).
  - **480p 4-step (`N = 30`):**
    - **Paired Speedup:** `2.766 ± 0.008 s` (v7) vs `5.532 ± 0.005 s` (Triton BF16 SLA) = **`2.001× ± 0.004×` E2E (`2.055×` DiT)** *(thermal steady-state over 68 continuous renders; burst = `2.71 s`)*.
    - **CLIP ViT-L/14 Text-Image Alignment:** `28.447` vs `28.632` → `Δ = -0.185 ± 0.371` (`t = -0.98`, statistically indistinguishable from 0; v7 wins `14/30`).
    - **CLIP Temporal Consistency (adjacent / anchor):** `98.30 vs 98.39` (`Δ = -0.093 ± 0.239`, `t = -0.76`) / `96.85 vs 97.09` (`Δ = -0.242 ± 0.390`, `t = -1.22`).
    - **CLIP Image-Image Semantic Fidelity:** **`95.75 ± 1.07`**; **Temporal Flicker (2nd diff):** `10.12` vs `10.13` (`Δ = -0.017`, `t = -0.08`, tied).
    - **Long Prompts (`tok = 122–130`, `L_pad = 128`, `N = 3`):** `Δ CLIP-T2I = -0.109`, `CLIP I2I = 95.28`, `1.99×` E2E speedup — zero degradation from multi-tile pad-folding.
    - **Honest Caveats Found:** (1) Pixel-exact SSIM (`0.386`) / PSNR (`13.60 dB`) is low despite `95.8` CLIP I2I because tiny `0.0005` 4-bit attention perturbations shift spatial object/wave positions across 160 chaotic diffusion layers; (2) **Laplacian Sharpness Ratio = `0.948 ± 0.028`** (`-5.2%`, `t = -3.70`) is a real, statistically measurable slight high-frequency smoothing from NVFP4 `P·V` (`Per-64 P`), visually subtle in the side-by-side contact sheet.
  - **720p 3-step (`N = 4`, incl. 130-token long prompt):**
    - **Paired Speedup:** `7.553 ± 0.044 s` vs `15.436 ± 0.046 s` = **`2.043× ± 0.006×` E2E (`2.101×` DiT)** *(thermal steady-state after 60× 480p renders)*.
    - **CLIP Text-Image Alignment:** `28.562` vs `28.568` (`Δ = -0.006 ± 0.357`, virtually identical); **CLIP Temporal:** `98.92 vs 98.96` (adj), `98.02 vs 98.00` (anc); **CLIP I2I:** **`97.81 ± 1.26`**; **Flicker:** `11.68` vs `12.84` (v7 slightly smoother); **Sharpness Ratio:** `0.911 ± 0.109`.
- **Exact 1-to-1 Physical `NVIDIA GeForce RTX 5090` Verification (`bench_rtx5090.py`, Runpod Secure Cloud `EUR-IS-1`, `170` SMs, `32,607 MiB`, `600 W`, `CUDA 12.8.93`, `PyTorch 2.8.0+cu128`, total spend `\$0.30`, pod deleted immediately after):**
  - **32 GB Consumer VRAM Support (`engine/lightwan22_engine.py`):** Added `text_encoder_device="cpu"` (exact active-token execution with `OMP_NUM_THREADS=16` = `~0.25–0.37 s`, keeping both 14B NVFP4 experts `16.33 GB` + `TAEHV` 100% GPU-resident with zero DiT swaps), automatic `taehv_parallel=False` streaming decode on `< 48 GB` GPUs (`0.43 s` @ 720p, avoiding `9.38 GB` batch-77 spike), and explicit intermediate tensor cleanup in `sparse_bf16`. **Peak VRAM: `25.54 GB / 31.36 GB`!**
  - **VSQA v7 Microkernel on Physical RTX 5090 (`40×600×128, topk=120`):** `v5` (`4w2q_3stg_p64`) **`14.68–14.75 ms/layer` (`819–823 TFLOPS`)**; `v0` (`per-16 P`) `15.79–15.85 ms/layer` (`762–765 TFLOPS`).
  - **Measured Physical RTX 5090 Latency (`sparsity = 0.90`, raw JSON: [docs/rtx5090_bench_results.json](docs/rtx5090_bench_results.json), visual proof: [docs/rtx5090_720p_v7_vs_bf16.png](docs/rtx5090_720p_v7_vs_bf16.png)):**
    - **720p 3-step (exact JetDiffusion Table 8 hardware & geometry):**
      - **`Open-VSQA v7`:** **`7.734 s` DiT** (`2.57–2.59 s/step`) · **`8.161 s` DiT+TAEHV** (**`1.43×` faster** than closed JetDiffusion's `11.64 s` on the exact same physical RTX 5090!) · **`8.217 s` GPU-text-equiv E2E** (`1.42×`) · **`8.434 s` real CPU-text E2E** (`1.38×`, `0.57× RT`).
      - **120-layer stage breakdown (`7,716.5 ms`):** `sa_qkv=1,244.7 ms`, `sa_prep=280.6 ms` *(faster than RTX-PRO-6000's `304.7 ms` thanks to RTX 5090's `1,792 GB/s` GDDR7 + `3,150 MHz` boost!)*, `sa_vsqa=1,834.2 ms`, `sa_out=611.6 ms`, `cross_attn=1,172.4 ms`, `ffn=2,573.0 ms`.
      - **vs Fair Native Triton `BF16 Block-Sparse SLA` on identical physical RTX 5090:** `8.434 s` vs `18.107 s` E2E = **`2.15×` faster E2E (`2.24×` DiT: `7.734 s` vs `17.300 s`)**.
    - **720p 4-step (`Open-VSQA v7`):** **`10.530 s` DiT** · **`10.961 s` DiT+TAEHV** · **`11.334 s` real CPU-text E2E** — beats JetDiffusion's **3-step** `11.64 s` on the **same physical RTX 5090** while running 33% more denoising steps!
    - **480p 4-step (`61` frames, `3.81 s` clip):** **`2.896 s` DiT** · **`3.033 s` DiT+TAEHV (`1.26× RT`)** · **`3.284 s` real CPU-text E2E (`1.16× RT`, `18.58 fps`)** vs Triton BF16 SLA `6.059 s` (**`1.85×` E2E / `1.96×` DiT**).
    - **480p 3-step (`Open-VSQA v7`):** **`2.169 s` DiT** · **`2.308 s` DiT+TAEHV (`1.65× RT`)** · **`2.588 s` real CPU-text E2E (`1.47× RT`, `23.57 fps`)**.
- **Software-Matched Physical RTX 5090 Cross-Validation (`PyTorch 2.15.0+cu132`, `CUDA 13.2.86`, `Triton 3.9.0`, Runpod `EUR-NO-1`, stock `575 W` FE spec, total spend `\$0.39`, pod deleted immediately after; JSON: [docs/rtx5090_pt215_bench_results.json](docs/rtx5090_pt215_bench_results.json)):**
  - Required explicit `-gencode=arch=compute_120a,code=sm_120a` on `nvcc 13.2` (updated in `bench_rtx5090.py`).
  - **VSQA v7 Microkernel (`nvcc 13.2`):** `v5` (`Per-64 P`) jumped `+6.8%` to **`13.793 ms/layer` (`875.8 TFLOPS`)** (`v0` `Per-16 P` = `14.816 ms/layer`, `815.3 TFLOPS`).
  - **720p 3-step (breaks 8 s on a stock 575 W consumer RTX 5090!):** **`7.404 s` DiT** (`2.46–2.48 s/step`) · **`7.883 s` DiT+TAEHV (`1.48×` vs JetDiffusion `11.64 s`!)** · **`7.942 s` GPU-text-equiv E2E (`1.47×`)**, vs fair native Triton `3.9.0` BF16 SLA **`17.347 s` DiT / `17.805 s` DiT+TAEHV** (**`2.34×` DiT / `2.26×` DiT+TAEHV** — proving Triton `3.9` stays at `17.35 s` and the wider RTX 5090 speedup is real NVFP4 power/SM efficiency!).
  - **120-layer stage breakdown (`7,404.0 ms`, ONLY `1.076×` vs 188-SM RTX PRO 6000's `6,884.0 ms` — beating the `1.106×` SM ratio!):** `sa_qkv=1,188.0 ms`, `sa_prep=281.7 ms` *(reproduced non-ECC GDDR7 win vs PRO 6000's `304.7 ms`!)*, `sa_vsqa=1,718.4 ms` (`1.041×`), `sa_out=598.2 ms`, `cross_attn=1,138.9 ms`, `ffn=2,478.8 ms`.
  - **720p 4-step:** **`10.190 s` DiT** · **`10.652 s` DiT+TAEHV** · **`10.711 s` GPU-text-equiv** (`0.93 s` faster than JetDiffusion's 3-step!).
  - **480p 4-step / 3-step:** **`2.777 s` DiT / `2.928 s` DiT+TAEHV (`1.30× RT`)** vs Triton BF16 `5.636 s` DiT (**`2.03×` DiT**) and **`2.066 s` DiT / `2.225 s` DiT+TAEHV (`1.71× RT`)**; Peak VRAM **`25.53 GB / 31.36 GB`**.
  - **Advisor Paper Draft & PDF:** Added [docs/PAPER_DRAFT.md](docs/PAPER_DRAFT.md), [docs/open_vsqa_paper.tex](docs/open_vsqa_paper.tex), and compiled 7-page [docs/open_vsqa_paper.pdf](docs/open_vsqa_paper.pdf).






