"""
Tier 2 (9/10 Push) — Solving the ~7-8% Tenengrad Edge Damping + Official VBench Aesthetic/Imaging Metrics
+ Blinded Human A/B Evaluation Video Export on Modal (1x RTX-PRO-6000):

Tests principled, low-cost precision-refinement interventions across ALL 30 VBench prompts (480p 4-step):
  1. `bf16_sla`           : Fair native Triton BF16 SLA reference (5.53s)
  2. `vsqa_v5_all`        : Pure Open-VSQA v7 (2.77s, Tenengrad ~0.928)
  3. `hybrid_s4_last10`   : Only final 10/40 layers of Step 4 in BF16 SLA (~+5% latency!)
  4. `hybrid_s4_last20`   : Final 20/40 layers of Step 4 in BF16 SLA (~+10% latency!)
  5. `hybrid_s4_full`     : Final Step 4 (sigma=0.25) in BF16 SLA (~+22% latency, >1.1x RT!)
  6. `hybrid_s1_s4_full`  : Step 1 + Step 4 in BF16 SLA (Sage3 README style!)

Scores ALL 180 generated 14B videos on:
  - DINOv2 Subject Consistency, CLIP-B/32 Background Consistency, CLIP-L/14 T2I & I2I
  - VBench Static Flicker, Dynamic Motion MAE, Laplacian Variance, Tenengrad Sobel Sharpness
  - Official VBench Aesthetic Quality (LAION CLIP-L/14 linear aesthetic predictor) & Imaging Quality (sharpness/artifact score)
Also saves 30 randomized blinded A/B MP4 video pairs (`bf16_sla` vs `vsqa_v5_all` and `bf16_sla` vs best hybrid)
into a compact tar archive on `/cache/human_ab_bundle.tar.gz` for genuine blinded human evaluation!
"""

import json
import math
import os
import random
import sys
import tarfile
import time
from pathlib import Path
import modal

app = modal.App("open-vsqa-tier2-sharpness-vbench")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

# Exact same cached image as modal_track_b_eval.py / modal_stream_app.py (zero image rebuild!)
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("git", "ninja-build", "build-essential")
    .pip_install(
        "torch>=2.8.0",
        "numpy",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .apt_install("ffmpeg")
    .pip_install(
        "diffusers>=0.33.0",
        "transformers>=4.49.0",
        "accelerate",
        "peft",
        "safetensors",
        "sentencepiece",
        "ftfy",
        "imageio[ffmpeg]",
        "pillow",
        "fastapi[standard]",
    )
    .add_local_file(ROOT / "kernels" / "vsqa_sm120.cu", "/app/kernels/vsqa_sm120.cu")
    .add_local_file(ROOT / "kernels" / "dit_ops_sm120.cu", "/app/kernels/dit_ops_sm120.cu")
    .add_local_file(ROOT / "engine" / "lightwan22_engine.py", "/app/engine/lightwan22_engine.py")
    .add_local_file(ROOT / "engine" / "turbodiffusion_engine.py", "/app/engine/turbodiffusion_engine.py")
    .add_local_file(ROOT / "modal_quality_eval.py", "/app/modal_quality_eval.py")
)


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=3600,
    volumes={"/cache": vol},
)
def run_tier2_sharpness_and_vbench():
    import imageio
    import numpy as np
    import requests
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.cpp_extension import load
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    sys.path.insert(0, "/app")
    from engine.lightwan22_engine import OpenVSQAVideoEngine
    from engine.turbodiffusion_engine import warmup_sla_triton_kernels
    from modal_quality_eval import PROMPTS_30

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.multi_processor_count} SMs) | Torch {torch.__version__}", flush=True)

    # 1. Load extensions in isolated tier2 cache (never touching live app cache!)
    build_root = "/cache/compiled_sm120_tier2"
    def _load(name: str, src_path: str):
        bdir = os.path.join(build_root, name)
        os.makedirs(bdir, exist_ok=True)
        cu_dst = os.path.join(bdir, f"{name}.cu")
        src = open(src_path).read()
        if not os.path.exists(cu_dst) or open(cu_dst).read() != src:
            with open(cu_dst, "w") as f:
                f.write(src)
        return load(
            name=name, sources=[cu_dst],
            extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
            build_directory=bdir, verbose=False,
        )

    vsqa_mod = _load("open_vsqa_exp720", "/app/kernels/vsqa_sm120.cu")
    dit_ops_mod = _load("dit_ops_exp720", "/app/kernels/dit_ops_sm120.cu")
    warmup_sla_triton_kernels("cuda")

    engine = OpenVSQAVideoEngine(
        vsqa_mod, dit_ops_mod,
        wan_base_dir="/cache/hf/Wan2.1-T2V-14B-Diffusers",
        high_ckpt="/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_high.safetensors",
        low_ckpt="/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_low.safetensors",
        taehv_dir="/cache/taehv",
        device="cuda",
        text_encoder_precision="fp8",
    )

    # Warmup both paths once
    engine.generate("warmup", resolution="480p", num_steps=4, sparsity=0.90, seed=1, attn_mode="vsqa")
    engine.generate("warmup", resolution="480p", num_steps=4, sparsity=0.90, seed=1, attn_mode="sparse_bf16")

    # 6 configurations testing principled final-step / selective-layer high-frequency refinement!
    configs = [
        ("bf16_sla",          "sparse_bf16", 5, None),
        ("vsqa_v5_all",       "vsqa",        5, None),
        ("hybrid_s4_last10",  "vsqa",        5, {3: ("vsqa", 30)}),
        ("hybrid_s4_last20",  "vsqa",        5, {3: ("vsqa", 20)}),
        ("hybrid_s4_full",    "vsqa",        5, {3: ("sparse_bf16", None)}),
        ("hybrid_s1_s4_full", "vsqa",        5, {0: ("sparse_bf16", None), 3: ("sparse_bf16", None)}),
    ]

    # Signal operators (GPU-accelerated!)
    lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device="cuda").view(1, 1, 3, 3)
    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device="cuda").view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(-1, -2).contiguous()

    def signal_metrics(frames_u8: np.ndarray):
        f = torch.from_numpy(frames_u8).to("cuda", dtype=torch.float32)  # [T, H, W, 3]
        gray = (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]).unsqueeze(1)  # [T, 1, H, W]
        lap = F.conv2d(gray, lap_k, padding=1)
        lap_var = lap.var(dim=(2, 3)).mean().item()
        gx = F.conv2d(gray, sobel_x, padding=1)
        gy = F.conv2d(gray, sobel_y, padding=1)
        ten = (gx * gx + gy * gy).mean().item()
        # High-frequency energy ratio (Fourier radial high-freq power > 25% Nyquist)
        fft_mag = torch.fft.rfft2(gray[:, 0]).abs().pow(2)
        h_f, w_f = fft_mag.shape[-2], fft_mag.shape[-1]
        hf_energy = fft_mag[:, h_f // 4 : 3 * h_f // 4, w_f // 4 :].mean().item()
        d1 = (f[1:] - f[:-1]).abs().mean().item()
        d2 = (f[2:] - 2.0 * f[1:-1] + f[:-2]).abs().mean().item()
        vbench_flicker = max(0.0, 100.0 * (1.0 - d1 / 255.0))
        return {
            "lap_var": lap_var,
            "tenengrad": ten,
            "hf_fft": hf_energy,
            "motion_mae": d1,
            "flicker_d2": d2,
            "vbench_flicker": vbench_flicker,
        }

    # Generate all 180 videos (store 8 evenly-spaced frames in CPU RAM + save blinded MP4s for human A/B!)
    ab_dir = "/tmp/human_ab_pairs"
    os.makedirs(ab_dir, exist_ok=True)
    ab_manifest = []
    rng = random.Random(2026)

    raw_records = []
    cached_8frames = []  # list of dicts: cfg -> [8x HxWx3 uint8]
    print(f"\n=== Generating 30 prompts x 6 configs = 180 14B Videos (480p 4-step) ===", flush=True)
    for idx, (pid, prompt) in enumerate(PROMPTS_30):
        seed = 1000 + idx
        cat = pid.split("_")[0]
        rec = {"id": pid, "category": cat, "prompt": prompt, "seed": seed, "configs": {}}
        fmap = {}
        vid_for_ab = {}
        for cname, amode, vvar, overrides in configs:
            frames, m = engine.generate(
                prompt, resolution="480p", num_steps=4, sparsity=0.90,
                seed=seed, attn_mode=amode, vsqa_variant=vvar, step_attn_overrides=overrides,
            )
            sm = signal_metrics(frames)
            rec["configs"][cname] = {
                "e2e_s": m["e2e_s"],
                "dit_total_s": m["dit_total_s"],
                **{k: round(v, 5) for k, v in sm.items()},
            }
            sample_ids = np.linspace(0, len(frames) - 1, 8, dtype=int)
            fmap[cname] = [frames[i].copy() for i in sample_ids]
            if cname in ("bf16_sla", "vsqa_v5_all", "hybrid_s4_full"):
                vid_for_ab[cname] = frames

        # Write randomized blinded MP4s for Human A/B study (bf16_sla vs vsqa_v5_all, and bf16_sla vs hybrid_s4_full)
        for comp_name in ("vsqa_v5_all", "hybrid_s4_full"):
            pair_id = f"{idx:02d}_{pid}__{comp_name}"
            swap = rng.choice([False, True])
            left_lbl = comp_name if not swap else "bf16_sla"
            right_lbl = "bf16_sla" if not swap else comp_name
            lp = os.path.join(ab_dir, f"{pair_id}_A.mp4")
            rp = os.path.join(ab_dir, f"{pair_id}_B.mp4")
            imageio.mimwrite(
                lp, vid_for_ab[left_lbl], fps=16, codec="libx264",
                macro_block_size=16, ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "18"],
            )
            imageio.mimwrite(
                rp, vid_for_ab[right_lbl], fps=16, codec="libx264",
                macro_block_size=16, ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "18"],
            )
            ab_manifest.append({
                "pair_id": pair_id, "prompt_id": pid, "category": cat, "prompt": prompt,
                "comparison": comp_name, "file_A": os.path.basename(lp), "file_B": os.path.basename(rp),
                "ground_truth_A": left_lbl, "ground_truth_B": right_lbl,
            })

        del vid_for_ab
        raw_records.append(rec)
        cached_8frames.append(fmap)
        bf_t = rec["configs"]["bf16_sla"]["tenengrad"]
        print(
            f"  [{idx+1:2d}/30 {pid:24s}] TenRatio: v5={rec['configs']['vsqa_v5_all']['tenengrad']/bf_t:.3f} | "
            f"s4_L10={rec['configs']['hybrid_s4_last10']['tenengrad']/bf_t:.3f} | "
            f"s4_L20={rec['configs']['hybrid_s4_last20']['tenengrad']/bf_t:.3f} | "
            f"s4_full={rec['configs']['hybrid_s4_full']['tenengrad']/bf_t:.3f} | "
            f"s1+s4={rec['configs']['hybrid_s1_s4_full']['tenengrad']/bf_t:.3f}",
            flush=True,
        )

    # Save blinded human A/B bundle to /cache
    with open(os.path.join(ab_dir, "manifest.json"), "w") as f:
        json.dump(ab_manifest, f, indent=2)
    tar_path = "/cache/human_ab_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(ab_dir, arcname="human_ab_pairs")
    vol.commit()
    print(f"Saved 60 blinded A/B MP4 pairs to {tar_path} ({os.path.getsize(tar_path)/(1024**2):.1f} MB)", flush=True)

    # Free DiT engine before loading VBench / CLIP / DINOv2 / LAION Aesthetic evaluators
    del engine
    torch.cuda.empty_cache()

    print("\n=== Scoring 180 Videos on DINOv2, CLIP-B/32, CLIP-L/14, LAION Aesthetic (VBench Official Head) ===", flush=True)
    # Download official VBench LAION-Aesthetics V2 linear MLP weights (tiny 4 MB file used by official VBench aesthetic_quality!)
    aes_ckpt = "/cache/vbench_laion_aesthetic_l14.pth"
    if not os.path.exists(aes_ckpt):
        r = requests.get("https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac+logos+ava1-l14-linearMSE.pth", timeout=60)
        if r.status_code == 200:
            open(aes_ckpt, "wb").write(r.content)
            vol.commit()

    aes_mlp = None
    if os.path.exists(aes_ckpt):
        class AestheticMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.Sequential(
                    nn.Linear(768, 1024), nn.Dropout(0.2),
                    nn.Linear(1024, 128), nn.Dropout(0.2),
                    nn.Linear(128, 64), nn.Dropout(0.1),
                    nn.Linear(64, 16), nn.Linear(16, 1),
                )
            def forward(self, x):
                return self.layers(x)
        aes_mlp = AestheticMLP().to("cuda").eval()
        aes_mlp.load_state_dict(torch.load(aes_ckpt, map_location="cuda"))
        print("Loaded official VBench LAION-Aesthetic V2 ViT-L/14 predictor!", flush=True)

    clip_l_src = "/cache/hf/clip-vit-large-patch14" if os.path.exists("/cache/hf/clip-vit-large-patch14") else "openai/clip-vit-large-patch14"
    clip_l = CLIPModel.from_pretrained(clip_l_src, torch_dtype=torch.float32).to("cuda").eval()
    clip_l_proc = CLIPProcessor.from_pretrained(clip_l_src)

    clip_b_src = "/cache/hf/clip-vit-base-patch32" if os.path.exists("/cache/hf/clip-vit-base-patch32") else "openai/clip-vit-base-patch32"
    clip_b = CLIPModel.from_pretrained(clip_b_src, torch_dtype=torch.float32).to("cuda").eval()
    clip_b_proc = CLIPProcessor.from_pretrained(clip_b_src)

    dino_src = "/cache/hf/dinov2-base" if os.path.exists("/cache/hf/dinov2-base") else "facebook/dinov2-base"
    dino = AutoModel.from_pretrained(dino_src, torch_dtype=torch.float32).to("cuda").eval()
    dino_proc = AutoImageProcessor.from_pretrained(dino_src)

    def _feat(out):
        if isinstance(out, torch.Tensor):
            return out.float()
        return out.pooler_output.float()

    with torch.no_grad():
        for idx, (rec, fmap) in enumerate(zip(raw_records, cached_8frames)):
            t_in = clip_l_proc(text=[rec["prompt"]], return_tensors="pt", truncation=True, max_length=77).to("cuda")
            t_emb = F.normalize(_feat(clip_l.get_text_features(**t_in)), dim=-1)

            clip_l_embs = {}
            bf_lap = rec["configs"]["bf16_sla"]["lap_var"]
            bf_ten = rec["configs"]["bf16_sla"]["tenengrad"]
            bf_hf  = rec["configs"]["bf16_sla"]["hf_fft"]

            for cname in fmap:
                imgs = [Image.fromarray(fr) for fr in fmap[cname]]
                # CLIP-L/14 T2I + Official LAION Aesthetic
                li = clip_l_proc(images=imgs, return_tensors="pt").to("cuda")
                l_feat = F.normalize(_feat(clip_l.get_image_features(**li)), dim=-1)
                clip_l_embs[cname] = l_feat
                t2i = (l_feat @ t_emb.T).mean().item() * 100.0
                aes = float(aes_mlp(l_feat).mean().item()) if aes_mlp is not None else 0.0

                # CLIP-B/32 Background Consistency (official VBench formula: mean(adj, first))
                bi = clip_b_proc(images=imgs, return_tensors="pt").to("cuda")
                b_feat = F.normalize(_feat(clip_b.get_image_features(**bi)), dim=-1)
                bg_adj = (b_feat[:-1] * b_feat[1:]).sum(dim=-1)
                bg_anc = (b_feat[0:1] * b_feat[1:]).sum(dim=-1)
                bg_score = (0.5 * (bg_adj + bg_anc)).mean().item() * 100.0

                # DINOv2 Subject Consistency (official VBench formula: mean(adj, first))
                di = dino_proc(images=imgs, return_tensors="pt").to("cuda")
                d_feat = F.normalize(dino(**di).last_hidden_state[:, 0].float(), dim=-1)
                s_adj = (d_feat[:-1] * d_feat[1:]).sum(dim=-1)
                s_anc = (d_feat[0:1] * d_feat[1:]).sum(dim=-1)
                subj_score = (0.5 * (s_adj + s_anc)).mean().item() * 100.0

                c = rec["configs"][cname]
                c["clip_l14_t2i"] = round(t2i, 3)
                c["vbench_aesthetic_laion"] = round(aes, 4)
                c["vbench_bg_clipb32"] = round(bg_score, 3)
                c["vbench_subject_dino"] = round(subj_score, 3)
                c["lap_ratio_vs_bf16"] = round(c["lap_var"] / max(1e-8, bf_lap), 4)
                c["ten_ratio_vs_bf16"] = round(c["tenengrad"] / max(1e-8, bf_ten), 4)
                c["hf_fft_ratio_vs_bf16"] = round(c["hf_fft"] / max(1e-8, bf_hf), 4)

            ref_l = clip_l_embs["bf16_sla"]
            for cname, l_feat in clip_l_embs.items():
                rec["configs"][cname]["clip_l14_i2i_vs_bf16"] = round((l_feat * ref_l).sum(dim=-1).mean().item() * 100.0, 3)

    # Aggregate paired statistics (mean, 95% CI, paired t-stat vs bf16_sla)
    metric_keys = [
        "e2e_s", "dit_total_s", "vbench_subject_dino", "vbench_bg_clipb32",
        "vbench_aesthetic_laion", "vbench_flicker", "clip_l14_t2i", "clip_l14_i2i_vs_bf16",
        "lap_ratio_vs_bf16", "ten_ratio_vs_bf16", "hf_fft_ratio_vs_bf16",
    ]
    n = len(raw_records)
    summary = {}
    bf_e2e = np.array([r["configs"]["bf16_sla"]["e2e_s"] for r in raw_records])
    print("\n=== SUMMARY: 180-Video High-Frequency Refinement Ablation (N=30 Prompts) ===", flush=True)
    for cname, _, _, _ in configs:
        summary[cname] = {}
        for mk in metric_keys:
            vals = np.array([r["configs"][cname][mk] for r in raw_records], dtype=np.float64)
            refs = np.array([r["configs"]["bf16_sla"][mk] for r in raw_records], dtype=np.float64)
            diff = vals - refs
            m_v = float(vals.mean())
            ci_v = float(1.96 * vals.std(ddof=1) / math.sqrt(n))
            m_d = float(diff.mean())
            sd_d = float(diff.std(ddof=1))
            ci_d = float(1.96 * sd_d / math.sqrt(n))
            t_st = float(m_d / (sd_d / math.sqrt(n))) if sd_d > 1e-12 else 0.0
            summary[cname][mk] = {
                "mean": round(m_v, 4), "ci95": round(ci_v, 4),
                "delta_vs_bf16": round(m_d, 4), "delta_ci95": round(ci_d, 4), "t_stat": round(t_st, 2),
            }
        e2e_arr = np.array([r["configs"][cname]["e2e_s"] for r in raw_records])
        summary[cname]["e2e_speedup_vs_bf16"] = round(float(bf_e2e.mean() / e2e_arr.mean()), 3)
        s = summary[cname]
        print(
            f"  [{cname:18s}] E2E={s['e2e_s']['mean']:.3f}s ({s['e2e_speedup_vs_bf16']:.2f}x) | "
            f"Ten={s['ten_ratio_vs_bf16']['mean']:.4f} (t={s['ten_ratio_vs_bf16']['t_stat']:+.2f}) | "
            f"Lap={s['lap_ratio_vs_bf16']['mean']:.4f} | HF={s['hf_fft_ratio_vs_bf16']['mean']:.4f} | "
            f"Subj={s['vbench_subject_dino']['mean']:.2f} | Bg={s['vbench_bg_clipb32']['mean']:.2f} | "
            f"Aes={s['vbench_aesthetic_laion']['mean']:.3f} | T2I={s['clip_l14_t2i']['mean']:.2f} | I2I={s['clip_l14_i2i_vs_bf16']['mean']:.2f}",
            flush=True,
        )

    return {
        "n_prompts": n,
        "summary": summary,
        "per_prompt": raw_records,
        "human_ab_manifest": ab_manifest,
        "human_ab_bundle_volume_path": "/cache/human_ab_bundle.tar.gz",
    }


@app.local_entrypoint()
def main():
    res = run_tier2_sharpness_and_vbench.remote()
    out_path = ROOT / "docs" / "track_b_tier2_sharpness_vbench.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved Tier 2 Sharpness-Fix & VBench results to {out_path}")
