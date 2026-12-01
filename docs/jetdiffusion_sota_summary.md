# JetDiffusion (arXiv:2611.33268) — Exact SOTA Benchmarks & Gap Analysis

Source: *JetDiffusion: Pushing the Speed Limits of Video Generation with NVFP4 Sparse Attention* ([arXiv:2611.33268](https://arxiv.org/abs/2611.33268), Nov 2026). No code released.

## 1. Exact Target Geometries & Cube Layouts

| Model | Video (`F × H × W`) | Latent Grid (`T × H_p × W_p`) | Total Tokens `N` | Heads × Dim | Cube Size | Cubes `B` (tokens/cube) | 90% Sparsity `top-k` |
|---|---|---|---:|---|---|---|---:|
| **Wan2.1-1.3B (480p)** | `61 × 448 × 896` | `16 × 28 × 56` | `25,088` | `12 × 128` | `4 × 4 × 8` | `196` (`128` tok/cube) | `20` cubes |
| **Wan2.1-14B (720p)** | `77 × 768 × 1280` | `20 × 48 × 80` | `76,800` | `40 × 128` | `4 × 8 × 8` | `300` (`256` tok/cube) | `30` cubes |

At 16 fps: 61 frames = **3.81 s** clip, 77 frames = **4.81 s** clip.

## 2. Attention Kernel SOTA (Tables 2 & 7, 90% Sparsity)

### Wan2.1-14B, 720p (`N = 76,800, H = 40, D = 128`)
| GPU | Method | Self-Attn Latency | Speedup vs Dense FA |
|---|---|---:|---:|
| RTX 5090 (`sm_120`) | FlashAttention-2 (Table 7) / SDPA (Table 2) | `562 ms` / `546.95 ms` | `1.0×` |
| RTX 5090 (`sm_120`) | SageAttention3 (dense FP4) | `163 ms` | `3.45×` |
| RTX 5090 (`sm_120`) | VSA (sparse BF16) | `94.9 ms` | `5.92×` |
| RTX 5090 (`sm_120`) | TurboDiffusion (SageSLA) | `42.5 ms` | `13.2×` |
| RTX 5090 (`sm_120`) | LightWan2.2 (open!) | `32.5 ms` | `17.3×` |
| RTX 5090 (`sm_120`) | **JetDiffusion VSQA (closed)** | **`19.7 ms`** *(ctrl: `18.29 ms`)* | **`28.5×`** *(ctrl: `29.9×`)* |
| GB300 (`sm_100+`) | FlashAttention-4 (dense BF16) | `79.44 ms` | `1.0×` |
| GB300 (`sm_100+`) | FA4 (NVFP4 QK / FP8 PV) | `45.58 ms` | `1.74×` |
| GB300 (`sm_100+`) | FastVideo VSA (FA4 BF16) | `17.06 ms` | `4.66×` |
| GB300 (`sm_100+`) | **JetDiffusion VSQA (closed)** | **`9.98 ms`** | **`8.0×`** |

### Wan2.1-1.3B, 480p (`N = 25,088, H = 12, D = 128`)
- RTX 5090: FA2 `18.1 ms` → SageAttn3 `5.27 ms` (`3.44×`) → SageSLA `2.88 ms` (`6.28×`) → **VSQA `0.944 ms` (`19.2×`)** (controlled: `0.855 ms`, `20.6×`).

## 3. End-to-End SOTA & Matched 3-Step Comparison (Tables 8, 20, 22, 23)

| Hardware | Method | Steps | DiT / Step | DiT Total | Non-DiT (Text + Decoder) | End-to-End | VBench Total (14B) |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 5090 | Wan2.1-14B Base (BF16, CFG, Wan VAE) | 50 | `32.6 s` | `3,172 s` | `4.904 s` | `3,177 s` (`1.0×`) | `81.82` |
| RTX 5090 | TurboDiffusion-14B (matched, TAEHV) | 3 | `8.83 s` | `26.47 s` | `0.86 s` | `27.33 s` | `80.16` |
| RTX 5090 | **LightWan2.2-A14B (open, TAEHV)** | 3 | `3.87 s` | `11.60 s` | `0.68 s` | **`12.28 s`** | **`83.63`** |
| RTX 5090 | **JetDiffusion-14B (closed, TAEHV)** | 3 | `3.56 s` | `10.67 s` | `0.879 s` | **`11.64 s`** (`273×`) | **`83.78`** |
| GB300 | Wan2.1-14B Base (FA4, Wan VAE) | 50 | `4.88 s` | `487.60 s` | `1.376 s` | `488.97 s` (`1.0×`) | — |
| GB300 | **JetDiffusion-14B (closed, TAEHV)** | 3 | `1.28 s` | `3.83 s` | `0.280 s` | **`4.11 s`** (`119×`) | — |
| RTX 5090 | JetDiffusion-1.3B (480p, TAEHV) | 3 | `0.160 s` | `0.481 s` | `0.39 s` | **`0.866 s`** (`119×`) | `82.72` |

## 4. Key Optimization Holes Revealed by JetDiffusion's Own Profiling (Table 18 & 20)

1. **Non-MMA Attention Overhead:**
   - On GB300 (14B), **52.2%** of VSQA time is non-MMA: `4.518 ms` (45.1%) quant/pool/pack/tile + `0.710 ms` (7.1%) combine/untile vs `4.538 ms` (45.3%) fine attention!
   - On RTX 5090 (14B), `1.93 ms` (10.2%) quant/pool/tile + `1.15 ms` (6.1%) combine/untile + `15.66 ms` (82.8%) fine attention.
   - **Opportunity:** Keep latent layout persistently in cube-major order across all 40 DiT blocks (eliminates repeated tile/untile per layer!), fuse RMSNorm/RoPE/pooling/NVFP4 quantization with QKV projection, and fuse score-domain max rescaling into softmax→FP4 packing.
2. **Non-Attention DiT Dominates After VSQA:**
   - On RTX 5090 (14B): Self-attention is `40 × 19.7 ms = 0.788 s/step` (~22% of the `3.56 s` DiT step). **78% (`2.77 s/step`)** is NVFP4 linears + dynamic activation quantization + AdaLN/Norms/GELU + cross-attention + launch overhead!
   - **Opportunity:** Fuse AdaLN/RMSNorm + dynamic NVFP4 activation quantization directly into linear inputs, fuse gate+SiLU/GELU+quant, capture full DiT step in CUDA Graphs, and overlap Scene `k+1` DiT compute with Scene `k` TAEHV decode + streaming transfer.
3. **Open Checkpoints Close the Training Gap:**
   - Open-source `lightx2v/LightWan2.2-A14B` (pre-trained for NVFP4 + 90% sparsity + 3-4 steps) is already within **6%** (`12.28 s` vs `11.60 s`) and **0.15 VBench points** (`83.63` vs `83.78`) of JetDiffusion while using a slower `32.5 ms` attention kernel.
   - Open-source `lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill` and `TurboDiffusion/TurboWan2.1-T2V-14B-720P` provide exact Wan2.1-14B few-step checkpoints.
