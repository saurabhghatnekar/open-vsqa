# Open-VSQA (`v0.2.1`)

**Universal Blackwell (`sm_120a`) NVFP4 Sparse & Causal Attention Library, Streaming Frozen-Anchor KV-Cache, and Zero-Offload 14B Video Diffusion Engine**

`open-vsqa` is an Apache-2.0, `pip`-installable CUDA/PTX library and 14B video diffusion engine built natively for NVIDIA Blackwell (`sm_120a` — `RTX 5090` and `RTX PRO 6000`). Using hand-tuned `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` kernels paired with **$O(H_{kv}d)$ Dual-Invariant `Smooth-K` + Register-Fused `Smooth-V`**, exact power-of-2 `UE4M3` probability scaling (`1536 = 6 × 256`), and K-only BOS-skip centering, `Open-VSQA` beats **PyTorch BF16 FA2**, official **SageAttention2++ (INT8/FP8)**, and official **SageAttention3 (FP4)** across **all 9/9 standalone workloads (`d=64` & `d=128`, causal & bidirectional)** under strict 256 MB L2-flushed 3-permutation timing — while eliminating `SageAttention3`'s $\Omega(BHN^2/B_M)$ FP32 $\delta_s$ memory wall (`18.5×` lower workspace VRAM at 128K; zero 32 GB OOMs; zero CUTLASS TMA `XID 13` crashes).

![128K Causal LLM Throughput & O(Hd) vs O(N^2) Memory Wall](docs/figures/fig5_llm_128k_and_vram.png)

---

## Quick Install & 3-Line Python API (Blackwell `sm_120a`)

```bash
git clone https://github.com/saurabhghatnekar/open-vsqa.git
cd open-vsqa
pip install --no-build-isolation -e .
pytest -v tests/   # 27/27 tests: 9 CPU API/meta/KV-cache tests + 18 Blackwell sm_120a GPU tests (incl. torch.compile fullgraph=True)
```

```python
import torch, open_vsqa

# 1. Drop-in BF16/FP16 universal attention: d in {64, 128}, native GQA/MQA, arbitrary N, causal or sparse
q = torch.randn(1, 32, 65536, 128, dtype=torch.bfloat16, device="cuda")
k = torch.randn(1, 8,  65536, 128, dtype=torch.bfloat16, device="cuda")
v = torch.randn(1, 8,  65536, 128, dtype=torch.bfloat16, device="cuda")
out = open_vsqa.attention(q, k, v, is_causal=True, p_scale_mode=64)  # 850 TFLOPS @ 64K, 864 TFLOPS @ 128K (L2-flushed)

# 2. Zero-graph-break torch.compile integration via torch.ops.open_vsqa.attention
compiled_attn = torch.compile(open_vsqa.attention, fullgraph=True)
out_compiled = compiled_attn(q, k, v, is_causal=True, p_scale_mode=16)

# 3. Persistent Streaming Frozen-Anchor NVFP4 KV-Cache (3.46x KV compression, zero prefix re-quantization)
cache = open_vsqa.OpenVSQAKVCache(batch_size=1, num_kv_heads=8, head_dim=128, max_seqlen=8192)
out_prefill = cache.prefill(q[:, :, :4096], k[:, :, :4096], v[:, :, :4096], is_causal=True)
out_decode  = cache.append_and_attend(q[:, :, 4096:4097], k[:, :, 4096:4097], v[:, :, 4096:4097], is_causal=True)
```

---

## Headline Verified Benchmarks (Matched `CUDA 12.8 / PyTorch 2.11.0+cu128`)

### 1. Rigorous 256 MB L2-Flushed, 3-Permutation Standalone Attention (`9/9` Clean Sweep, `RTX PRO 6000`)

Every measurement includes **end-to-end online `Smooth-K/V` + NVFP4 quantization + attention** in a single C++ call (`open_vsqa.attention`), flushing 256 MB L2 between iterations across 3 interleaved provider permutations ([docs/rigorous_audit_v02.json](docs/rigorous_audit_v02.json)):

| Workload | `Open-VSQA (P16)` | `Open-VSQA (P64)` | `SageAttn2++` (8-bit) | `SageAttn3` (FP4) | `BF16 FA2` | **`P64` vs. FA2 / Sage2 / Sage3** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CogVideoX` (`d=64`, `17.8K` unaligned)** | **`4.33 ms (560.5 T)`** | **`3.80 ms (638.7 T)`** | `4.47 ms` | `5.07 ms` | `6.85 ms` | **`1.80×` / `1.18×` / `1.33×`** |
| **Causal GQA (`d=64`, `32K`, `32:8`)** | **`7.73 ms (569.3 T)`** | **`6.80 ms (646.8 T)`** | `7.74 ms` | `10.04 ms` | `12.36 ms` | **`1.82×` / `1.14×` / `1.48×`** |
| **Causal GQA (`d=64`, `64K`, `32:8`)** | **`29.56 ms (595.2 T)`** | **`25.95 ms (677.9 T)`** | `29.99 ms` | `37.58 ms` | `48.92 ms` | **`1.89×` / `1.16×` / `1.45×`** |
| **`FLUX-12B` 2048p (`d=128`, `16.6K`)** | **`4.65 ms (731.4 T)`** | **`4.37 ms (778.8 T)`** | `5.93 ms` | `5.13 ms` | `9.75 ms` | **`2.23×` / `1.36×` / `1.17×`** |
| **`Wan2.1` 480p (`d=128`, `25.1K`)** | **`5.28 ms (732.7 T)`** | **`4.95 ms (781.5 T)`** | `6.67 ms` | `5.62 ms` | `11.23 ms` | **`2.27×` / `1.35×` / `1.14×`** |
| **`Llama-3-8B` 8K Causal (`d=128`, `32:8`)** | **`1.01 ms (544.7 T)`** | **`0.96 ms (570.1 T)`** | `1.17 ms` | `1.42 ms` | `1.79 ms` | **`1.85×` / `1.21×` / `1.47×`** |
| **`Llama-3-8B` 32K Causal (`d=128`, `32:8`)** | **`11.67 ms (753.5 T)`** | **`10.85 ms (810.7 T)`** | `14.49 ms` | `14.37 ms` | `25.84 ms` | **`2.38×` / `1.34×` / `1.32×`** |
| **`Llama-3-8B` 64K Causal (`d=128`, `32:8`)** | **`44.78 ms (785.7 T)`** | **`41.42 ms (849.5 T)`** | `55.98 ms` | `52.82 ms` | `102.17 ms` | **`2.47×` / `1.35×` / `1.28×`** |
| **`Llama-3-8B` 128K Causal (`d=128`, `32:8`)** | **`175.67 ms (801.1 T)`** | **`162.87 ms (864.1 T)`** | `220.42 ms` | `204.25 ms` (`+26.3 GB`!) | `407.83 ms` | **`2.50×` / `1.35×` / `1.25×`** |

- **Mean-Removed AC Accuracy under `+10×` DC Outliers (`N=1,024`, [docs/rigorous_audit_v02.json](docs/rigorous_audit_v02.json)):** Subtracting $\mu_V$ so large DC norms cannot mask attention error, **4-bit `Open-VSQA (P16)` beats 8-bit `SageAttention2++` by `1.7–2.2×` lower AC relative $L_2$ error** (`0.211` vs. `0.357` causal `d=128`; `0.406` vs. `0.803` bidir `d=128`; `0.407` vs. `0.915` bidir `d=64`) and beats `SageAttention3` by **`16–88×`** (`18.595` causal, `cos = 0.042`).
- **Zero-Mean Gaussian Accuracy Floor (`N=1,024`):** Without DC channel bias, 4-bit FP4 carries an inherent `0.171–0.191` relative $L_2$ noise floor (`Open-VSQA P16`: `cos = 0.982–0.985`, matching `Sage3` `0.188–0.192` bidir), compared to `0.034–0.038` (`cos = 0.9993–0.9994`) for 8-bit `SageAttention2++`.

### 2. Real-Prose 128K LLMs & Streaming `OpenVSQAKVCache` (`100%` Layers FP4)

All `v0.2.1` numbers below come verbatim from [docs/rigorous_audit_v02.json](docs/rigorous_audit_v02.json) unless a separate run file is explicitly cited:

- **`Meta-Llama-3.1-8B-Instruct` (Native 128K, 32/32 layers FP4):**
  - **Real-Prose WikiText-2 Haystack NIAH (zero repeated filler):** **`8/8` (100%)** across `8K / 32K / 64K / 128K` (`20/50/80%` depths) for both `P16` and `P64`, at **`11.07 s` (`P64`) / `11.49 s` (`P16`)** vs. `12.68 s` `Sage2++` and `18.57 s` `FA2` (**`1.68×` E2E**) with zero peak VRAM increase (`44.82 GB`); `Sage3` hits `XID 13` crash at `128K`.
  - **WikiText-2 PPL (`4K / 8K`, `v0.2.1` `P_SCALE_BOOST=1536` + K-only BOS-skip):** `7.209 / 7.674` (`P64`, improved from `10.656` @ 4K in `v0.2.0`), `7.327 / 7.755` (`P16`), `7.167 / 7.620` (`Smooth-K` only), `7.080 / 7.548` (no smooth) vs. BF16 `FA2` `6.754 / 7.164` and 8-bit `Sage2++` `6.760 / 7.171` (vs. `Sage3`: `28.51 / 21.24` in [docs/track_b_tier3_option_c.json](docs/track_b_tier3_option_c.json)).
  - **Streaming Frozen-Anchor KV-Cache (4K prefill → 4K..8K chunks + 1-tok decodes):** **`296.0 MB` vs. `1,023.9 MB` BF16 (`3.46×` KV compression)**, continuation PPL `8.311` vs. `7.591` `FA2`.
- **`Qwen/Qwen2.5-7B-Instruct` (YaRN 128K, 28/28 layers FP4):**
  - **`19/20` (`5/5` @ 128K)** on the 20-cell NIAH heatmap ([docs/track_b_tier3_option_c.json](docs/track_b_tier3_option_c.json)) and **`7/8`** on continuous WikiText-2 real-prose NIAH at **`9.37 s` (`P64`) / `9.68 s` (`P16`)** vs. `10.61 s` `Sage2++` and `15.14 s` `FA2` (**`1.62×` E2E**, `38.11 GB` peak VRAM; sole miss at `128K@80%` predicted `917361` vs. `917362`).
  - **WikiText-2 PPL (`4K / 8K`):** `6.514 / 7.107` (`P64`), `6.585 / 7.101` (`P16`), `6.534 / 7.042` (`Smooth-K` only) vs. BF16 `FA2` `5.972 / 6.493` and 8-bit `Sage2++` `5.996 / 6.494` — while removing `Smooth-K` explodes PPL **`179×` to `1,067.6`** @ 4K (`986.6` @ 8K). *(In the earlier single-window 4K ablation [docs/track_b_tier1_llm_ablation.json](docs/track_b_tier1_llm_ablation.json): `5.822–5.887` vs. `5.764` BF16; no-smooth `2,725.5`; `Sage3`: `125.9` PPL, `0%` NIAH, `XID 13` crash at `128K`.)*
  - **Streaming Frozen-Anchor KV-Cache (4K→8K):** **`129.5 MB` vs. `448.0 MB` BF16 (`3.46×` KV compression)**, continuation PPL `7.666` vs. `7.066` `FA2`.

![20-Cell Qwen2.5-7B NIAH Heatmap & v0.2 Universal Speedups](docs/figures/fig7_niah_heatmap_and_d64.png)

### 3. Zero-Offload 14B Video Diffusion on Physical 32 GB `RTX 5090` & `RTX PRO 6000`

Combining `Open-VSQA v7` (`933.7 TFLOPS` dense / `898.3 TFLOPS` 90% sparse on PRO 6000; `878.0 / 855.0 TFLOPS` on RTX 5090), zero-roundtrip `SWIZZLE_32_4_4` epilogues, log-weighted pad-folded cross-attention (`seq_len ≤ 255`), and weight-only `FP8 UMT5-XXL` (`5.30 GB`):

| Engine (`LightWan2.2-A14B` + `FP8 UMT5` + `TAEHV`) | Physical GPU | Res / Steps | 100% GPU-Resident? | DiT Only | Real E2E | Key Comparison |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Dense BF16 FA2 | PRO 6000 (96G) | 720p / 3 | Yes | `52.08 s` | `52.48 s` | Baseline (`1.0×`) |
| Official `SageAttention3` (FP4 Dense) | PRO 6000 (96G) | 720p / 3 | Yes | `30.38 s` | `30.78 s` | `1.71×` |
| Fair Native Triton BF16 SLA (`90%` sp.) | PRO 6000 (96G) | 720p / 3 | Yes | `15.04 s` | `15.44 s` | `3.40×` |
| **`Open-VSQA v7` (Zero-Offload)** | **PRO 6000 (96G)** | **720p / 3** | **Yes** | **`7.12 s`** | **`7.52 s`** (`7.31s` PT2.15) | **`4.09×` vs. Sage3 · `2.11×` DiT vs. Triton** |
| Official `SageAttention3` (FP4 Dense) | RTX 5090 (32G) | 720p / 3 | **OOM** | *OOMs even w/ UMT5 evicted (`+6.87 GiB` $\delta_s$)* | — | Fails on 32 GB |
| Fair Native Triton BF16 SLA (`90%` sp.) | RTX 5090 (32G) | 720p / 3 | No (evict) | `17.41 s` | `17.88 s`* | Required evicting UMT5 |
| JetDiffusion (Closed SOTA, Table 8) | RTX 5090 (32G) | 720p / 3 | — | — | `11.64 s` | Closed reference |
| **`Open-VSQA v7` (Zero-Offload)** | **RTX 5090 (32G)** | **720p / 3** | **Yes (`30.01 GB`)** | **`7.49 s`** | **`7.995 s`** | **`1.45×` vs. Jet · `2.32×` DiT vs. Triton** |
| **`Open-VSQA v7` (Zero-Offload)** | **RTX 5090 (32G)** | **720p / 4** | **Yes (`30.01 GB`)** | **`10.10 s`** | **`10.595 s`** | **Beats Jet 3-step at 4 steps** |
| **`Open-VSQA v7` (Zero-Offload)** | **RTX 5090 (32G)** | **480p / 4 / 3** | **Yes** | `2.80 / 2.10 s` | **`3.003 / 2.319 s`** | **`1.27×` / `1.64×` real-time (`20–26 fps`)** |

![Physical RTX 5090 720p 3-Step Visual Parity](docs/rtx5090_720p_fp8_v7_vs_bf16.png)

### 4. Official 16/16 VBench (`944` Videos), Double-Blind Human A/B Parity & Multi-Arch DiT Transfer

- **Complete 16/16 Official VBench (`LightWan2.2-A14B` `hybrid_s4_last10` — just `6.25%` BF16 layers, `944` unique prompts, `1` seed/prompt, `2.93 s/video = 1.30×` RT, `0` errors; all 16 sub-scores reported as official `normalized_pct` from [docs/vbench_official_hybrid_s4_last10_480p_s4_seeds1.json](docs/vbench_official_hybrid_s4_last10_480p_s4_seeds1.json)):**
  - **Official Total VBench Score: `83.13%`**
  - **Official Quality Score (7/7): `84.98%`** (Subject `94.99%`, Background `93.81%`, Flickering `95.86%`, Motion Smoothness `94.40%`, Dynamic Degree `73.61%`, Aesthetic `66.57%`, Imaging `69.96%`).
  - **Official Semantic Score (9/9): `75.72%`** (Object Class `90.51%`, Multiple Objects `84.91%`, Human Action `88.00%`, Color `88.55%`, Spatial Relationship `86.46%`, Scene `37.72%`, Appearance Style `67.45%`, Temporal Style `67.07%`, Overall Consistency `70.80%`).
- **180-Video Sharpness-Recovery Pareto (`30 prompts × 6 configs`, [docs/track_b_tier2_sharpness_vbench.json](docs/track_b_tier2_sharpness_vbench.json)):** `hybrid_s4_last10` (`6.25%` BF16) cuts Tenengrad damping in half (`0.923 → 0.962`), restores Laplacian to `0.996`, and attains the **highest LAION-Aesthetic V2 (`6.031` vs. `6.010` BF16 SLA)** and **CLIP-B Background (`97.71`)** at `2.944 s` (`1.29× RT`).
- **Double-Blind Human A/B Study (`9` independent external raters, `86` pairwise judgments across `57/60` pairs, median `19.9 s`/pair, excluding author; [docs/human_ab_results.json](docs/human_ab_results.json)):**
  - **Pure 100% NVFP4 (`vsqa_v5_all`) vs. Full BF16 SLA (`n=42`):** `14` win / `9` tie / `19` loss → **`54.8%` win-or-tie** (`[39.9, 68.8]%`), two-sided binomial **`p = 0.4869`** (statistically indistinguishable from 50/50 parity).
  - **Hybrid (`hybrid_s4_full`) vs. Full BF16 SLA (`n=44`):** `15` win / `11` tie / `18` loss → **`59.1%` win-or-tie** (`[44.4, 72.3]%`), two-sided binomial **`p = 0.7283`** (statistical parity).
- **Zero-Shot Drop-In `diffusers` E2E across 3 DiT Families (`v0.2.1` single-call C++ vs. `Sage2++` and `Sage3`):**
  - **`FLUX-12B MMDiT` (`shuttle-3-diffusion`, 4-step, `2048p`):** Fastest wall-clock in [docs/rigorous_audit_v02.json](docs/rigorous_audit_v02.json) at **`5.51 s` (`P64`) / `5.58 s` (`P16`)** vs. `Sage3` (`5.70 s`), `Sage2++` (`5.76 s`), and `FA2` (`6.64 s`), with pure zero-shot 4-bit PSNR `14.55 / 14.12 dB` vs. `Sage3` (`20.78 dB`) and 8-bit `Sage2++` (`26.96 dB`). Across the 4-prompt CLIP audit ([docs/track_b_tier1_nonwan_e2e.json](docs/track_b_tier1_nonwan_e2e.json)), semantic alignment stayed on par (`30.14` `P64` / `29.84` `P16` CLIP-T2I vs. `30.12` `FA2`).
  - **`CogVideoX-2b` (`d=64`, `25` steps):** Fastest wall-clock in [docs/rigorous_audit_v02.json](docs/rigorous_audit_v02.json) (2-prompt audit) at **`19.58 s` (`P64`) / `20.41 s` (`P16`)** vs. `Sage2++` (`20.56 s`), `Sage3` (`21.61 s`), and `FA2` (`24.18 s`), with PSNR `19.43 dB` (`P16`) / `19.04 dB` (`P64`) vs. `Sage3` (`21.61 dB`) and `Sage2++` (`24.13 dB`). Across the 4-prompt CLIP/Tenengrad audit ([docs/track_b_tier1_nonwan_e2e.json](docs/track_b_tier1_nonwan_e2e.json)), `P16` achieved `22.01 dB` PSNR, `27.31` CLIP-T2I, and `0.998` Tenengrad vs. `Sage3` (`20.91 dB` / `27.05` / `0.984`).
  - **`Wan2.1-T2V-1.3B` (`d=128`, stock un-finetuned, [docs/track_b_tier1_nonwan_e2e.json](docs/track_b_tier1_nonwan_e2e.json)):** Pure 100% FP4 `Open-VSQA` beats pure `Sage3` by `+5.17 dB` PSNR (`23.65` vs. `18.48 dB` on `P16`), `+8.81` CLIP-I2I (`89.53` vs. `80.72` on `P64`), and `+5.38` DINOv2 (`85.90` vs. `80.52` on `P64`), while 8-bit `Sage2++` retains higher pixel fidelity (`31.53 dB` PSNR).

---

## Honest Limitations & Tradeoffs

- **Inference-only (no backward pass):** `open_vsqa.attention` is registered via `torch.library.custom_op("open_vsqa::attention")` for `torch.compile(fullgraph=True)` inference without an autograd backward kernel; attempting `.backward()` raises a PyTorch `RuntimeError`.
- **Architecture & dtype scope:** Kernels emit Blackwell `sm_120a` (`RTX 5090` / `RTX PRO 6000`) warp-level `mma.sync.aligned.kind::mxf4nvf4` PTX and do **not** run on datacenter `sm_100` (`B200`/`GB200`, which requires `tcgen05.mma` / TMEM) or pre-Blackwell GPUs (`sm_80`/`sm_89`/`sm_90`). Supported shapes are `head_dim ∈ {64, 128}` with `bfloat16` or `float16` inputs (FP16 converts through BF16 internally).
- **4-bit quantization floor vs. 8-bit attention:** On zero-mean Gaussian tensors without DC outliers, 4-bit FP4 incurs a `~17–19%` relative $L_2$ noise floor vs. `~3.4–3.8%` for 8-bit `SageAttention2++`. On real models this surfaces as:
  - `+0.45–0.61` WikiText-2 PPL when running 100% of LLM layers in FP4 vs. BF16/8-bit `Sage2++` (still avoiding `Sage3`'s `28.5–125.9` PPL collapse and `XID 13` 128K crashes).
  - Pixel-level PSNR drift on zero-shot 4-step `FLUX-12B` (`14.1–14.6 dB`) and un-finetuned `CogVideoX-2b` (`19.0–22.0 dB`). For pixel-strict diffusion parity, retain a small fraction of final denoising layers in BF16 (as in `LightWan2.2` `hybrid_s4_last10`: `6.25%` BF16 layers → `83.13%` official 16-dim VBench and human A/B parity).
- **Streaming KV-cache regime:** `OpenVSQAKVCache` compresses KV memory `3.46×` with zero prefix re-quantization across chunked prefill and single-token decode; single-token decode at batch size 1 is HBM-bandwidth-bound rather than MMA-compute-bound, and frozen prefill anchors assume stationary channel DC offsets across continuation tokens.

---

## Repository Layout

- `open_vsqa/__init__.py`, `open_vsqa/kv_cache.py`, `setup.py`, `pyproject.toml`, `LICENSE` — Apache-2.0 `pip`-installable universal Blackwell NVFP4 attention (`torch.ops.open_vsqa.attention`) & streaming frozen-anchor KV-cache package.
- `kernels/vsqa_sm120.cu` — Native `sm_120a` NVFP4 sparse & universal causal/GQA/dense kernels (`d ∈ {64, 128}`, `P_SCALE_BOOST = 1536`, K-only BOS-skip, `CUDAGuard` + strict `TORCH_CHECK` across all C++ entrypoints, `open_vsqa_forward_bf16`, and pre-quantized KV-cache ops).
- `kernels/dit_ops_sm120.cu` — Zero-roundtrip DiT fusions (in-place Residual+AdaLN+NVFP4, stride-8 1-pass Smooth-K/V, pad-folded cross-attention).
- `engine/lightwan22_engine.py` — Full 14B zero-offload engine (`FP8 UMT5-XXL`, `hybrid_s4_last10` selective BF16 hook, streaming `TAEHV`).
- `tests/test_api_and_cpu.py` & `tests/test_universal_nvfp4.py` — 27-test `pytest` suite covering CPU API/meta/KV-cache invariants, Blackwell `sm_120a` accuracy & streaming KV-cache, `torch.compile(fullgraph=True)`, and CUDA/C++ validation guards.
- `modal_rigorous_audit.py` & `modal_vbench_official.py` — Reproducible L2-flushed 3-permutation audit (`--pytest-only` for fast Blackwell CI) & official 16-dimension VBench runner.
- `scripts/human_ab_study.py` & `modal_human_ab_app.py` — Double-blind human A/B video preference server & exact binomial analyzer.
- `docs/*.json` & `docs/figures/` — Complete raw benchmark JSONs and reproducible publication figures.

---

## Live Self-Rendering Stream Demo (`JETSTREAM` UI)

- **Live Stream:** https://ghatnekar-saurabh--stream-renders-itself-live-jetstreams-e40ab9.us-east.modal.run
- **Side-by-Side Race & Benchmark:** https://ghatnekar-saurabh--stream-renders-itself-live-jetstreams-e40ab9.us-east.modal.run/#compare
