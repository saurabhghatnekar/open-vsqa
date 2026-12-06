# Open-VSQA (`v0.2.2`)

**Universal Blackwell (`sm_120a`) NVFP4 Sparse & Causal Attention Library, Machine-Checked Lean 4 Proofs, Streaming Frozen-Anchor KV-Cache, and Zero-Offload 14B Video Diffusion Engine**

`open-vsqa` is an Apache-2.0, `pip`-installable CUDA/PTX library and 14B video diffusion engine built natively for NVIDIA Blackwell (`sm_120a` — `RTX 5090` and `RTX PRO 6000`). Using hand-tuned `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` kernels (`0 B` register spills across all `d=128` and `d=64` P64/causal kernels; `8 B` stack on `d=64` non-causal P16; only `1.1%` quantization overhead at 128K) paired with **$O(H_{kv}d)$ Dual-Invariant `Smooth-K` + Register-Fused `Smooth-V`**, exact power-of-2 `UE4M3` probability scaling (`1536 = 6 × 256`), and K-only BOS-skip centering (formally verified in zero-`sorry` Lean 4 in [formal/](formal/)), `Open-VSQA` sweeps **NVIDIA `cuDNN 9.19.0` Blackwell SDPA**, **PyTorch BF16 FA2**, official **SageAttention2++ (INT8/FP8)**, and official **SageAttention3 (FP4)** across **all 9/9 standalone workloads (`d=64` & `d=128`, causal & bidirectional)** under strict 256 MB L2-flushed 3-permutation timing — while eliminating `SageAttention3`'s $\Omega(BHN^2/B_M)$ FP32 $\delta_s$ memory wall (`17.6×` lower workspace VRAM at 128K: `1,456` vs. `25,608 MB`; zero 32 GB OOMs; zero CUTLASS TMA `XID 13` crashes).

![128K Causal LLM Throughput & O(Hd) vs O(N^2) Memory Wall](docs/figures/fig5_llm_128k_and_vram.png)

---

## Quick Install & 3-Line Python API (Blackwell `sm_120a`)

```bash
git clone https://github.com/saurabhghatnekar/open-vsqa.git
cd open-vsqa
pip install --no-build-isolation -e .
pytest -v tests/   # 31/31 tests: 10 CPU API/meta/KV-cache tests + 21 Blackwell sm_120a GPU tests (incl. torch.compile fullgraph=True)
```

```python
import torch, open_vsqa

# 1. Drop-in BF16/FP16 universal attention: d in {64, 128}, native GQA/MQA, arbitrary N, causal or sparse
q = torch.randn(1, 32, 65536, 128, dtype=torch.bfloat16, device="cuda")
k = torch.randn(1, 8,  65536, 128, dtype=torch.bfloat16, device="cuda")
v = torch.randn(1, 8,  65536, 128, dtype=torch.bfloat16, device="cuda")
out = open_vsqa.attention(q, k, v, is_causal=True, p_scale_mode=64)  # 864.5 TFLOPS @ 64K, 875.2 TFLOPS @ 128K (L2-flushed)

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

### 1. Rigorous 256 MB L2-Flushed, 3-Permutation Standalone Attention (`9/9` Sweep vs. `cuDNN 9.19.0`, `FA2`, `Sage2++` & `Sage3`, `RTX PRO 6000`)

Every measurement includes **end-to-end online `Smooth-K/V` + NVFP4 quantization + attention** in a single C++ call (`open_vsqa.attention`), flushing 256 MB L2 between iterations across 3 interleaved provider permutations ([docs/icml_baselines_and_roofline.json](docs/icml_baselines_and_roofline.json)):

| Workload | `Open-VSQA (P16)` | `Open-VSQA (P64)` | `cuDNN 9.19 SDPA` | `BF16 FA2` | `SageAttn2++` | `SageAttn3` | **`P64` vs. cuDNN / S2 / S3** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CogVideoX` (`d=64`, `17.8K` unaligned)** | **`4.29 ms (566.0 T)`** | **`3.79 ms (639.7 T)`** | `6.85 ms (354.2 T)` | `6.64 ms` | `4.42 ms` | `5.07 ms` | **`1.81×` / `1.17×` / `1.34×`** |
| **Causal GQA (`d=64`, `32K`, `32:8`)** | **`7.52 ms (584.7 T)`** | **`6.71 ms (655.1 T)`** | `12.50 ms (351.9 T)` | `12.17 ms` | `7.54 ms` | `10.04 ms` | **`1.86×` / `1.12×` / `1.50×`** |
| **Causal GQA (`d=64`, `64K`, `32:8`)** | **`28.89 ms (609.0 T)`** | **`25.35 ms (694.0 T)`** | `49.66 ms (354.3 T)` | `47.92 ms` | `29.41 ms` | `37.55 ms` | **`1.96×` / `1.16×` / `1.48×`** |
| **`FLUX-12B` 2048p (`d=128`, `16.6K`)** | **`4.65 ms (731.1 T)`** | **`4.37 ms (778.3 T)`** | `9.13 ms (372.5 T)` | `9.68 ms` | `5.85 ms` | `5.13 ms` | **`2.09×` / `1.34×` / `1.17×`** |
| **`Wan2.1` 480p (`d=128`, `25.1K`)** | **`5.27 ms (733.1 T)`** | **`4.94 ms (782.0 T)`** | `10.47 ms (369.4 T)` | `11.15 ms` | `6.60 ms` | `5.62 ms` | **`2.12×` / `1.34×` / `1.14×`** |
| **`Llama-3-8B` 8K Causal (`d=128`, `32:8`)** | **`1.01 ms (544.0 T)`** | **`0.96 ms (571.1 T)`** | `1.55 ms (355.8 T)` | `1.79 ms` | `1.16 ms` | `1.42 ms` | **`1.61×` / `1.21×` / `1.48×`** |
| **`Llama-3-8B` 32K Causal (`d=128`, `32:8`)** | **`11.47 ms (766.9 T)`** | **`10.78 ms (815.7 T)`** | `23.13 ms (380.3 T)` | `25.39 ms` | `14.17 ms` | `14.37 ms` | **`2.14×` / `1.31×` / `1.33×`** |
| **`Llama-3-8B` 64K Causal (`d=128`, `32:8`)** | **`43.77 ms (803.8 T)`** | **`40.70 ms (864.5 T)`** | `91.82 ms (383.2 T)` | `100.41 ms` | `55.32 ms` | `52.69 ms` | **`2.26×` / `1.36×` / `1.29×`** |
| **`Llama-3-8B` 128K Causal (`d=128`, `32:8`)** | **`173.68 ms (810.3 T)`** | **`160.80 ms (875.2 T)`** | `365.52 ms (385.0 T)` | `402.69 ms` | `217.62 ms` | `202.73 ms` (`+25.6 GB`!) | **`2.27×` / `1.35×` / `1.26×`** |

- **CUDA Stage Breakdown & `ptxas` Occupancy ([docs/icml_baselines_and_roofline.json](docs/icml_baselines_and_roofline.json)):** Online `Smooth-K/V + NVFP4 Quant` is only **`1.1%`** of GPU time at 128K (`1.85 ms` of `161.22 ms`), `2.3%` at 64K, and `5.3–6.2%` at `17.8K–25.1K` DiT lengths (`93.8–98.9%` pure `mxf4nvf4` MMA). `ptxas --verbose` confirms **zero register spills (`0 B`)** across all `d=128` (`247–253` regs, `36.9 KB` SMEM) and `d=64` P64/causal kernels (`163–168` regs, `20.0 KB` SMEM → 3 CTAs/SM); extra 128K workspace VRAM is **`1,456 MB`** vs. `2,049 MB` (`Sage2++`) and `25,608 MB` (`Sage3`, **`17.6×` larger**; `cuDNN 9.19`: `1,024 MB`).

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

- **Standard Public LLM Benchmarks (`lm-eval-harness` + 48-Trial Synthetic `RULER`-Style Long-Context Probe `8K–128K` + `Smooth-V` Gate Diagnostic, [docs/icml_llm_eval.json](docs/icml_llm_eval.json)):**
  - **48-Trial Synthetic `RULER`-Style Probe (`8K / 32K / 64K / 128K`, `S-NIAH-1/2`, `MK-NIAH-1`, 4-hop `VT`; custom synthetic harness, not the full official `RULER` suite):**
    - `Llama-3.1-8B` (32/32L FP4): **`Open-VSQA (P64)` ties BF16 FA2 & `Sage2++` at `45/48` (`93.8%`)** — beating BF16 at 128K (`11/12` vs. `9/12`) at **`10.61 s` (`1.75×` E2E vs. BF16, `1.16×` vs. `Sage2++`)**.
    - `Qwen2.5-7B` (28/28L FP4): **`Open-VSQA (P64)` reaches `40/48` (`83.3%`)** at **`9.07 s` (`1.67×` E2E vs. BF16)**, tying `Sage2++` on 4-hop `VT` (`6/12`).
  - **FULL Zero-Shot `lm-eval` (`ARC-C`, `WinoGrande`, `LAMBADA-OpenAI`, `PIQA`) & `Smooth-V` Gate (`τ = 0.25`):** Both LLMs exhibit near-zero `V` DC/AC ratio (`median 0.0044–0.0053`, `max 0.0155`), so the `τ = 0.25` gate triggers on `0%` of layers across both LLMs (acting purely as a safety fallback for DC-heavy layers while disabling `Smooth-V` on standard LLMs), lifting 4-task average on both models (`Llama-3.1`: `67.83% → 68.27%` vs. `70.69%` BF16; `Qwen2.5`: `65.48% → 66.21%` vs. `68.50%` BF16).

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

### 4. Matched 3-Way Official 16/16 VBench (`2,832` Videos), Double-Blind Human A/B Parity & Multi-Arch DiT Transfer

- **Matched 3-Way Complete 16/16 Official VBench (`LightWan2.2-A14B`, all `944` unique prompts × 3 configs = `2,832` videos, `1` seed/prompt, `0` errors across all 16 dims, identical weights/seeds/decoder):**

| Config (480p, 4-step, 944 videos each) | Mean E2E | Speedup (RT) | Official Quality (7/7) | Official Semantic (9/9) | **Official Total VBench** | Raw JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Triton `BF16 SLA` (100% BF16) | `5.51 s` | `1.00×` (`0.69×`) | `84.79%` | `75.29%` | **`82.89%`** | [bf16_sla JSON](docs/vbench_official_bf16_sla_480p_s4_seeds1.json) |
| **Pure 100% NVFP4 (`v7 P64`)** | **`2.71 s`** | **`2.03×` (`1.40×`)** | **`84.92%`** | **`75.57%`** | **`83.05%`** (`+0.16%`) | [v7 P64 JSON](docs/vbench_official_vsqa_v5_all_480p_s4_seeds1.json) |
| **`Hybrid S4-L10` (`6.25%` BF16)** | **`2.93 s`** | **`1.88×` (`1.30×`)** | **`84.98%`** | **`75.72%`** | **`83.13%`** (`+0.24%`) | [hybrid_s4_last10 JSON](docs/vbench_official_hybrid_s4_last10_480p_s4_seeds1.json) |
- **180-Video Sharpness-Recovery Pareto (`30 prompts × 6 configs`, [docs/track_b_tier2_sharpness_vbench.json](docs/track_b_tier2_sharpness_vbench.json)):** `hybrid_s4_last10` (`6.25%` BF16) cuts Tenengrad damping in half (`0.923 → 0.962`), restores Laplacian to `0.996`, and attains the **highest LAION-Aesthetic V2 (`6.031` vs. `6.010` BF16 SLA)** and **CLIP-B Background (`97.71`)** at `2.944 s` (`1.29× RT`).
- **Double-Blind Human A/B Pilot (`9` independent external raters, `86` pairwise judgments across `57/60` pairs, median `19.9 s`/pair, excluding author; [docs/human_ab_results.json](docs/human_ab_results.json)):**
  - **Pure 100% NVFP4 (`v7 P64`, CLI tag `vsqa_v5_all`) vs. Full BF16 SLA (`n=42`, `33` non-tie):** `14` win / `9` tie / `19` loss → **`54.8%` win-or-tie** (`[39.9, 68.8]%`), two-sided binomial **`p = 0.4869`** (no statistically significant preference detected; note `n = 33` non-tie votes is underpowered for a formal equivalence claim).
  - **Hybrid (`hybrid_s4_full`, `25%` BF16 — distinct from `hybrid_s4_last10`'s `6.25%` BF16 in VBench) vs. Full BF16 SLA (`n=44`, `33` non-tie):** `15` win / `11` tie / `18` loss → **`59.1%` win-or-tie** (`[44.4, 72.3]%`), two-sided binomial **`p = 0.7283`** (no statistically significant preference detected in this small-N pilot).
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
- **Streaming KV-cache regime:** `OpenVSQAKVCache` compresses populated KV memory `3.46×` (`kv_bytes()` reports logical populated bytes; `allocated_bytes()` reports preallocated capacity) with zero prefix re-quantization across chunked prefill and streaming decode. Because the pre-quantized attention kernel schedules `BM = 128` queries per CTA without Split-K, batch-1 single-token decode is both HBM-bandwidth-bound and under-occupies SMs relative to chunked prefill or batched decode. Frozen prefill anchors assume stationary channel DC offsets across continuation tokens, and initial prefills should exceed `32` tokens so K-only BOS-skip activates.

---

## Repository Layout

- `open_vsqa/__init__.py`, `open_vsqa/kv_cache.py`, `setup.py`, `pyproject.toml`, `LICENSE` — Apache-2.0 `pip`-installable universal Blackwell NVFP4 attention (`torch.ops.open_vsqa.attention`) & streaming frozen-anchor KV-cache package.
- `kernels/vsqa_sm120.cu` — Native `sm_120a` NVFP4 sparse & universal causal/GQA/dense kernels (`d ∈ {64, 128}`, `P_SCALE_BOOST = 1536`, K-only BOS-skip, `CUDAGuard` + strict `TORCH_CHECK` across all C++ entrypoints, `open_vsqa_forward_bf16`, and pre-quantized KV-cache ops).
- `kernels/dit_ops_sm120.cu` — Zero-roundtrip DiT fusions (in-place Residual+AdaLN+NVFP4, stride-8 1-pass Smooth-K/V, pad-folded cross-attention; `CUDAGuard` + current-stream launches).
- `engine/lightwan22_engine.py` — Full 14B zero-offload engine (`FP8 UMT5-XXL`, `hybrid_s4_last10` selective BF16 hook, streaming `TAEHV`).
- `tests/test_api_and_cpu.py`, `tests/test_universal_nvfp4.py` & `.github/workflows/ci.yml` — 31-test `pytest` suite covering CPU API/meta/KV-cache invariants, Blackwell `sm_120a` accuracy & streaming KV-cache, `torch.compile(fullgraph=True)`, and CUDA/C++ validation & OOB `topk_idx` guards, backed by GitHub Actions CI for CPU tests and Lean 4 builds.
- `formal/` — Standalone zero-`sorry`, zero-axiom **Lean 4 formal verification** (`UE4M3AndE2M1.lean`, `SmoothKV.lean`, `KVCacheSafety.lean`) proving `UE4M3` monotonicity & `P_SCALE_BOOST = 1536` (`0x78`) exactness, arbitrary-anchor `Smooth-K/V` invariance, and `OpenVSQAKVCache` prefix immutability & exact `32/9 ≈ 3.5556×` compression.
- `modal_icml_baselines.py`, `modal_icml_llm_eval.py`, `modal_rigorous_audit.py` & `modal_vbench_official.py` — Reproducible `cuDNN 9.19.0` / roofline audit, FULL `lm-eval` + 48-trial `RULER` + Adaptive `Smooth-V` suite, L2-flushed 3-permutation audit (`--pytest-only` for fast Blackwell CI), and matched 3-way official 16-dimension VBench runner.
- `scripts/human_ab_study.py` & `modal_human_ab_app.py` — Double-blind human A/B video preference server & exact binomial analyzer.
- `docs/*.json` & `docs/figures/` — Complete raw benchmark JSONs and reproducible publication figures.

---

## Self-Rendering Live Episode Demo (`JETSTREAM` UI)

Recorded live on **1× Blackwell `RTX PRO 6000`** (`LightWan2.2-A14B` NVFP4 + `Open-VSQA v7` `sm_120a`, `480p`, 4 steps, `~2.70s` per `3.81s` scene = **`1.41×` real-time**, **`0` rebuffers**, `GPU Buffer: 1–2 scenes ahead`, with live interactive Bandersnatch story steering into *Scene #16: Rooftop Drone Ambush*):

![JETSTREAM Live Self-Rendering Episode Demo on 1x Blackwell GPU](docs/jetstream_live_demo.gif)

- **Full-Resolution Recording (`1280×800` H.264):** [docs/jetstream_live_demo.mp4](docs/jetstream_live_demo.mp4)
- **Self-Host Your Own Private Instance on Modal (1× Blackwell GPU):**
  ```bash
  modal deploy modal_stream_app.py
  ```
  *(Public unauthenticated endpoint intentionally taken offline to prevent GPU abuse; `modal_stream_app.py` splits an instant CPU frontend from the `RTX-PRO-6000` worker with `scaledown_window=120`.)*
