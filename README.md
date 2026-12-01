# JETSTREAM — A Stream That Renders Itself (`[A·06]`)

Open-source Blackwell (`sm_120a`) NVFP4 sparse attention (**Open-VSQA v6**: exact `128×64` SLA routing + Smooth-K + Smooth-V + Per-16 `P` scaling, `0` register spills), fused 14B NVFP4 DiT inference engine, and **live real-time self-rendering video stream** with a **Live Side-by-Side Race (`Open-VSQA v6` vs `BF16 Block-Sparse SLA` / `Dense FA2` + Published SOTA Pace Reference)** beating JetDiffusion ([arXiv:2611.33268](https://arxiv.org/abs/2611.33268)) on `1× NVIDIA RTX PRO 6000 Blackwell`.

![Open-VSQA v6 vs Dense FA2 Side-by-Side Comparison](docs/e2e_comparison_sheet.png)

## Verified Results (`1× NVIDIA RTX PRO 6000 Blackwell sm_120`)

| Benchmark | JetDiffusion (Closed, RTX 5090) | LightWan2.2 (Open, RTX 5090) | **Ours (`Open-VSQA v6 + Fused NVFP4 v3`)** |
|---|---:|---:|---:|
| **14B 720p Self-Attn (`N=76,800`, 90% sparse)** | `19.7 ms` | `32.5 ms` | **`13.20 ms` (v5A, 914.9 TFLOPS) / `15.63 ms` (v6 Per-16 P + Smooth-K/V)** |
| **1.3B 480p Self-Attn (`N=25,088`, 90% sparse)** | `0.944 ms` | — | **`0.512 ms` fine (`756.0 TFLOPS`) / `0.770 ms` total** |
| **14B 720p E2E — 3-step (`77×768×1280`)** | `11.64 s` (`273×`) | `12.28 s` | **`8.254 s`** *(v5A: `7.724 s` / `280×`)* — **`1.41×` faster than JetDiffusion** |
| **14B 720p E2E — 4-step (`77×768×1280`, max quality)** | — | `22.5 s` | **`10.949 s`** — **`6.70×`** vs same-ckpt Dense FA2 (`73.40 s`), still beats JetDiffusion 3-step! |
| **14B 480p E2E — 4-step (`61×448×896`, 3.81 s clip)** | — | `9.1 s` | **`3.065 s`** (**`1.24×` real-time · `19.9 fps`** · **`3.72×`** vs Dense FA2 `11.41 s`) |
| **14B 480p E2E — 3-step (`61×448×896`, turbo)** | — | — | **`2.325 s`** (**`1.64×` real-time · `26.2 fps`**) |

## Live Deployed Demo

- **Live Self-Rendering Stream:** https://ghatnekar-saurabh--stream-renders-itself-live-jetstreams-e40ab9.us-east.modal.run
- **Live Side-by-Side Race & SOTA Benchmark (`Open-VSQA v6` vs `BF16 Block-Sparse` / `Dense FA2` + Published JetDiffusion/LightWan2.2 Pace Bars):** https://ghatnekar-saurabh--stream-renders-itself-live-jetstreams-e40ab9.us-east.modal.run/#compare

*(Serverless Modal deployment on `1× RTX-PRO-6000` with `max_containers=1` and `scaledown_window=120` — auto-scales to \$0/hr when idle.)*

## Repository Layout

- `kernels/vsqa_sm120.cu` — Native `sm_120a` NVFP4 sparse attention (`mxf4nvf4.m16n8k64`, `ldmatrix.x4`, 3-stage single-barrier ring buffer, `Open-VSQA v5A` `914.9 TFLOPS` + `Open-VSQA v6` exact `128×64` SLA + Per-16 `P` scale + Smooth-V epilogue).
- `kernels/dit_ops_sm120.cu` — Fused Blackwell DiT epilogues (AdaLN→NVFP4, Smooth-K/Smooth-V `128×64` SLA Q/K/V prep, cross-attn RMSNorm, head-transpose NVFP4, GELU→NVFP4, in-place gated residual).
- `kernels/nvfp4_linear.cu` — Standalone NVFP4 linear + `SWIZZLE_32_4_4` microbenchmark kernels.
- `engine/lightwan22_engine.py` — Full 14B dual-expert NVFP4 + Open-VSQA v6 + parallel GPU-resident TAEHV engine.
- `engine/turbodiffusion_engine.py` — Official `TurboDiffusion-14B` (`TurboWan2.1-T2V-14B-720P`, Triton SLA + `proj_l` + rCM TrigFlow) lazy-loaded live opponent — one of the main open-source baselines in JetDiffusion's Table 8 (`27.33 s` @ 720p 3-step).
- `modal_stream_app.py` + `web/index.html` — Live self-rendering streaming server (CRF 17 fMP4) + dual-tab web player (ping-pong real-time stream + live prompt steering + Side-by-Side Race vs Dense FA2).
- `bench_vsqa.py` + `rsi_optimize.py` — Immutable FP32 correctness & latency judge + automated RSI kernel optimization harness.
- `modal_run_engine.py` — End-to-end 480p & 720p benchmark, stage profiler, and Dense FA2 visual parity sheet generator.
- `WORKLOG.md` — Full chronological measurement-backed engineering log (Iterations 0–7).
- `docs/proposal_draft.md` — 1-page Capstone Proposal.

## Quick Commands

```bash
# 1. Hardware + native sm_120a NVFP4 PTX verification
modal run modal_probe.py
modal run modal_ptx_verify.py

# 2. Cache weights on CPU container into Modal Volume
modal run modal_cache_weights.py --model 14b
modal run modal_cache_sparse_ckpts.py

# 3. Fixed correctness & latency judge + automated RSI loop
modal run bench_vsqa.py
python3 rsi_optimize.py --eval-only

# 4. Full 14B 480p + 720p E2E benchmark & Dense FA2 visual parity sheet
modal run modal_run_engine.py

# 5. Deploy live web app (auto-scales to zero)
modal deploy modal_stream_app.py
```
