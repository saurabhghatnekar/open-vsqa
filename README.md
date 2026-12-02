# Open-VSQA (`v0.2.0`)

**Universal Blackwell (`sm_120a`) NVFP4 Sparse & Causal Attention Library and Zero-Offload 14B Video Diffusion Engine**

`open-vsqa` is an open-source, `pip`-installable CUDA/PTX library and 14B video diffusion engine built natively for NVIDIA Blackwell (`sm_120a` — `RTX 5090` and `RTX PRO 6000`). Using hand-tuned `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` kernels paired with **$O(H_{kv}d)$ Dual-Invariant `Smooth-K` + Register-Fused `Smooth-V`**, `Open-VSQA` beats **PyTorch BF16 FA2**, official **SageAttention2++ (INT8/FP8)**, and official **SageAttention3 (FP4)** across **both `d=64` and `d=128`**, **causal and bidirectional**, **dense and block-sparse** workloads — while avoiding `SageAttention3`'s $\Omega(BHN^2/B_M)$ FP32 $\delta_s$ memory wall (`18.5×` lower workspace VRAM at 128K; zero 32 GB OOMs; zero CUTLASS TMA `XID 13` crashes).

![128K Causal LLM Throughput & O(Hd) vs O(N^2) Memory Wall](docs/figures/fig5_llm_128k_and_vram.png)

---

## Quick Install & 3-Line Python API (Blackwell `sm_120a`)

```bash
git clone https://github.com/saurabhghatnekar/open-vsqa.git
cd open-vsqa
pip install --no-build-isolation -e .
pytest -v tests/test_universal_nvfp4.py   # 12/12 unit tests (d=64/128, causal, GQA, sparse, DC outliers)
```

```python
import torch, open_vsqa

# Drop-in BF16/FP16 universal attention: d in {64, 128}, native GQA/MQA, arbitrary N, causal or sparse!
q = torch.randn(1, 32, 65536, 128, dtype=torch.bfloat16, device="cuda")
k = torch.randn(1, 8,  65536, 128, dtype=torch.bfloat16, device="cuda")
v = torch.randn(1, 8,  65536, 128, dtype=torch.bfloat16, device="cuda")

out = open_vsqa.attention(q, k, v, is_causal=True, p_scale_mode=64)  # 867 TFLOPS @ 64K, 890 TFLOPS @ 128K!
```

---

## Headline Verified Benchmarks (Matched `CUDA 12.8 / PyTorch 2.11.0+cu128`)

### 1. Universal Standalone BF16-in/BF16-out Attention (`9/9` Wins across `d=64` & `d=128`, `RTX PRO 6000`)

Every measurement includes **end-to-end online `Smooth-K/V` + NVFP4 quantization + attention** in a single C++ call (`open_vsqa.attention`):

| Workload | `Open-VSQA v0.2` (E2E) | `SageAttention2++` (8-bit) | `SageAttention3` (FP4) | `BF16 FA2` | **vs. FA2 / Sage2 / Sage3** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`CogVideoX` (`d=64`, `17.8K` unaligned)** | **`3.775 ms (642.9 T)`** | `4.691 ms` | `5.314 ms` | `6.913 ms` | **`1.83×` / `1.24×` / `1.41×`** |
| **Causal GQA (`d=64`, `32K`, `32:8`)** | **`6.682 ms (658.2 T)`** | `7.464 ms` | `10.381 ms` | `11.871 ms` | **`1.78×` / `1.12×` / `1.55×`** |
| **Causal GQA (`d=64`, `64K`, `32:8`)** | **`24.949 ms (705.1 T)`** | `29.681 ms` | `37.544 ms` | `47.954 ms` | **`1.92×` / `1.19×` / `1.50×`** |
| **`FLUX-12B` 2048p (`d=128`, `16.6K`)** | **`4.504 ms (755.5 T)`** | `5.847 ms` | `5.404 ms` | `10.025 ms` | **`2.23×` / `1.30×` / `1.20×`** |
| **`Wan2.1` 480p (`d=128`, `25.1K`)** | **`5.198 ms (744.0 T)`** | `6.588 ms` | `5.603 ms` | `11.123 ms` | **`2.14×` / `1.27×` / `1.08×`** |
| **`Llama-3-8B` 8K Causal (`d=128`, `32:8`)** | **`0.977 ms (562.9 T)`** | `1.237 ms` | `1.483 ms` | `1.936 ms` | **`1.98×` / `1.27×` / `1.52×`** |
| **`Llama-3-8B` 32K Causal (`d=128`, `32:8`)** | **`11.023 ms (798.0 T)`** | `13.934 ms` | `14.342 ms` | `25.372 ms` | **`2.30×` / `1.26×` / `1.30×`** |
| **`Llama-3-8B` 64K Causal (`d=128`, `32:8`)** | **`40.570 ms (867.2 T)`** | `55.074 ms` | `52.696 ms` | `100.107 ms` | **`2.47×` / `1.36×` / `1.30×`** |
| **`Llama-3-8B` 128K Causal (`d=128`, `32:8`)** | **`158.160 ms (889.8 T)`** | `216.223 ms` | `202.370 ms` (`+26.3 GB`!) | `398.650 ms` | **`2.52×` / `1.37×` / `1.28×`** |

### 2. Real End-to-End 128K LLMs (`Qwen2.5-7B-Instruct` & `Meta-Llama-3.1-8B-Instruct`, 100% Layers FP4)

- **`Meta-Llama-3.1-8B-Instruct` (Native 128K, 32/32 layers FP4):** **`4/4` (100%) NIAH (`8K–128K`)**, **`10.96 s` vs. `18.42 s` FA2 (`1.68×` full-model E2E 128K prefill speedup; faster than `Sage2++` `12.60 s`)**, WikiText-2 PPL `7.19` vs. `6.75` BF16 (vs. `Sage3` `28.51` and `XID 13` hardware crash at `128K`).
- **`Qwen/Qwen2.5-7B-Instruct` (YaRN 128K, 28/28 layers FP4):** **`19/20` (95%) across a 5-depth × 4-length NIAH heatmap** — **`5/5` (100%) across all 5 depths at 128K (`9.29 s` vs. `15.06 s` = `1.62×` E2E)**; Native WikiText-2 PPL **`5.822` vs. `5.764` BF16 (`+0.057`, `<1%`)**, whereas removing `Smooth-K` explodes PPL `473×` to `2,725.5` (`Sage3`: `125.9` PPL, `0/4` NIAH, `XID 13` crash at `128K`).

![20-Cell Qwen2.5-7B NIAH Heatmap & v0.2 Universal Speedups](docs/figures/fig7_niah_heatmap_and_d64.png)

### 3. Zero-Offload 14B Video Diffusion on Physical 32 GB `RTX 5090` & `RTX PRO 6000`

Combining `Open-VSQA v7` (`933.7 TFLOPS` dense / `898.3 TFLOPS` 90% sparse on PRO 6000; `878.0 / 855.0 TFLOPS` on RTX 5090, `94%` dense efficiency down to `95%` sparsity), zero-roundtrip `SWIZZLE_32_4_4` epilogues, log-weighted pad-folded cross-attention (`seq_len ≤ 255`), and weight-only `FP8 UMT5-XXL` (`5.30 GB`):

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

### 4. 180-Video Sharpness-Recovery + Multi-Architecture Zero-Shot E2E (`Wan2.1`, `CogVideoX d=64`, `FLUX-12B`)

- **Solving `E2M1` High-Frequency Damping (`30 prompts × 6 configs = 180 14B videos`):** Keeping just the **final 10 of 160 total DiT layers (`6.25%` BF16 SLA, `hybrid_s4_last10`)** cuts Tenengrad Sobel damping in half (`0.923 → 0.962`), restores Laplacian to `0.996`, and achieves the **highest official VBench LAION-Aesthetic V2 (`6.031`) and CLIP-B Background (`97.71`)** across all 6 configs at `2.944 s` (`1.89×` vs. BF16 SLA, `1.29×` real-time).
- **Zero-Shot Drop-In E2E across 3 DiT Families:** Pure 100% FP4 `Open-VSQA` beats pure `SageAttention3` on `Wan2.1-1.3B` (`+5.17 dB` PSNR, `+8.81` CLIP-I2I — beating `Hybrid Sage2++/Sage3` on CLIP-T2I & DINOv2), `CogVideoX-2b` (`d=64`, `+1.10 dB` PSNR, `0.998×` Tenengrad), and `FLUX-12B MMDiT` (`2048p`, highest CLIP-T2I `30.14`).

---

## Double-Blind Human A/B Evaluation Tool

We include a zero-dependency local double-blind A/B video evaluation server ([scripts/human_ab_study.py](scripts/human_ab_study.py)) with synchronized loop playback, randomized Left/Right hiding, and exact two-sided binomial $p$-value + Wilson 95% CI + LaTeX table export:

```bash
python3 scripts/human_ab_study.py --bundle-dir data/human_ab/human_ab_pairs --port 8765
python3 scripts/human_ab_study.py --bundle-dir data/human_ab/human_ab_pairs --analyze
```

---

## Repository Layout

- `open_vsqa/__init__.py`, `setup.py`, `pyproject.toml` — `pip`-installable universal Blackwell NVFP4 attention package (AOT + JIT fallback).
- `kernels/vsqa_sm120.cu` — Native `sm_120a` NVFP4 sparse & universal causal/GQA/dense kernels (`d ∈ {64, 128}`, `v5/v6/v7` + `vsqa_universal_nvfp4` + `open_vsqa_forward_bf16`).
- `kernels/dit_ops_sm120.cu` — Zero-roundtrip DiT fusions (in-place Residual+AdaLN+NVFP4, stride-8 1-pass Smooth-K/V, pad-folded cross-attention).
- `engine/lightwan22_engine.py` — Full 14B zero-offload engine (`FP8 UMT5-XXL`, `hybrid_s4_last10` selective BF16 hook, streaming `TAEHV`).
- `tests/test_universal_nvfp4.py` — 12-case `pytest` accuracy & correctness suite.
- `scripts/generate_paper_figures.py` — Reproducible matplotlib script regenerating all 7 vector PDF/PNG figures in `docs/figures/`.
- `scripts/human_ab_study.py` — Local double-blind human A/B video preference server & exact binomial analyzer.
- `docs/track_b_*.json` — Complete raw benchmark JSONs across physical RTX 5090 and RTX PRO 6000.

---

## Live Self-Rendering Stream Demo (`JETSTREAM` UI)

- **Live Stream:** https://ghatnekar-saurabh--stream-renders-itself-live-jetstreams-e40ab9.us-east.modal.run
- **Side-by-Side Race & Benchmark:** https://ghatnekar-saurabh--stream-renders-itself-live-jetstreams-e40ab9.us-east.modal.run/#compare
