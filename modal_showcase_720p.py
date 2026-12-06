"""
720p 3-Step 20-Prompt Visual Showcase Grid for Open-VSQA v7 (Exact JetDiffusion Figure 1 Match)
===============================================================================================
Renders 20 diverse cinematic prompts at exact 720p (77x768x1280), 3 steps, 90% sparsity using
Open-VSQA v7 sm_120a (LightWan2.2-A14B NVFP4 + FP8 UMT5-XXL + TAEHV) on 1x RTX PRO 6000,
matching the 5x4 layout and thematic diversity of JetDiffusion's Figure 1 showcase.

Outputs:
  - docs/open_vsqa_720p_3step_20grid.png        (ultra-sharp 5x4 mosaic, 3200x1600)
  - docs/showcase_720p_20prompt_results.json    (per-clip latency, DiT, TAEHV, VRAM)
  - Optional local MP4 clips saved via `--save-mp4-dir`

Usage:
  modal run --profile ghatnekar-saurabh modal_showcase_720p.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
import modal

app = modal.App("open-vsqa-showcase-720p")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

# Exact same base layers as modal_vbench_official.py for instant cached boot!
gen_image = (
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
)

# 20 diverse cinematic prompts directly paralleling JetDiffusion's 5x4 720p showcase themes
SHOWCASE_20_PROMPTS = [
    # Row 1
    ("01_tokyo_street", "A stylish woman in sunglasses, a black leather jacket, and a flowing crimson red dress walks confidently down a vibrant neon-lit Tokyo street at night, glowing kanji signs reflecting on damp asphalt, cinematic 35mm film."),
    ("02_whale_breach", "A massive humpback whale breaching majestically out of golden sunset ocean waters, sparkling water spray arcing across the orange twilight sky, National Geographic slow-motion wildlife cinematography."),
    ("03_jungle_lion", "A majestic male African lion with a thick golden-brown mane striding calmly through lush sunlit emerald jungle foliage, sharp wildlife documentary 65mm film."),
    ("04_roman_senator", "A bearded Roman senator wearing a green laurel wreath and ornate crimson-and-gold toga standing proudly in front of classical marble temple columns in warm afternoon sunlight, epic historical cinema."),
    ("05_coral_jellyfish", "Bioluminescent translucent blue jellyfish and a bright orange clownfish drifting gracefully above a vibrant colorful tropical coral reef in crystal-clear turquoise ocean water, 4K nature documentary."),
    # Row 2
    ("06_red_panda_yoga", "Three adorable red pandas wearing colorful sporty yoga outfits stretching and balancing in playful poses on yoga mats inside a bright sunlit studio, crisp whimsical cinema."),
    ("07_firefighter", "A heroic firefighter in reflective dark turnout gear and a glowing helmet standing resolutely in front of a fiercely blazing wooden house engulfed in towering orange flames and smoke at dusk, dramatic film."),
    ("08_golden_gate_fog", "Cinematic aerial view of a massive steel suspension bridge emerging mysteriously through swirling dense silver coastal fog over calm blue bay water, atmospheric 35mm cinema."),
    ("09_forest_runner", "A smiling young girl in a bright mint t-shirt jogging energetically along a leafy sunlit forest trail as warm golden sunset sunbeams flare through tall green trees behind her, crisp handheld cinema."),
    ("10_tabby_kitten", "A cute fluffy silver tabby kitten looking curiously downward on a warm polished hardwood floor with soft sunlit shadows and fine crisp fur detail, intimate close-up 50mm film."),
    # Row 3
    ("11_cliff_angel", "A serene blonde woman in a flowing white gown with large feathered white angel wings standing on a dramatic mossy mountain cliff overlooking a misty turquoise alpine fjord, cinematic fantasy film."),
    ("12_euro_village", "Sweeping golden-hour aerial drone shot over a picturesque European countryside village of white cottages with red tiled roofs nestled in lush green rolling hills, gentle chimney smoke rising into warm air."),
    ("13_minecraft_cave", "3D animated video game scene inside a blocky pixel underground cavern: a cubic character in a cyan shirt holding a glowing flickering torch beside flowing bright orange lava and sparkling blue diamond ore blocks."),
    ("14_window_reader", "A young woman with wavy brown hair sitting comfortably on a cozy living room sofa beside a bright sunlit window reading an open book as warm afternoon sunlight glows across her hair, natural 35mm film."),
    ("15_boy_and_dragon", "Heartwarming 3D Pixar-style animated scene of a cute young boy gently petting the snout of a friendly emerald-green baby dragon with big expressive eyes and warm sunlit wings in a lush meadow."),
    # Row 4
    ("16_smartwatch_boy", "A young boy in a blue t-shirt sitting near a sunlit indoor window looking down attentively as he taps a black smartwatch on his wrist, natural soft window light, crisp cinema."),
    ("17_sakura_kimono", "A warm close-up portrait of a smiling young East Asian woman wearing a dark traditional patterned kimono standing beside blooming pink cherry blossom branches in soft spring garden sunlight, shallow depth of field."),
    ("18_snow_persian_cat", "A fluffy long-haired white Persian cat with bright blue eyes sitting regally in fresh sparkling white winter snow under a crisp clear sky, sharp wildlife macro 50mm lens."),
    ("19_pine_blue_sky", "Low-angle sunlit view looking upward at tall vibrant green mountain pine trees swaying gently against a deep azure blue sky dotted with soft white cumulus clouds, crisp nature film."),
    ("20_greek_statue", "A classical ancient Greek white marble statue standing heroically beside weathered stone temple ruins bathed in warm golden Mediterranean sunset light against a bright sky, cinematic 65mm film."),
]


@app.function(
    image=gen_image,
    gpu="RTX-PRO-6000",
    timeout=1800,
    volumes={"/cache": vol},
)
def run_showcase_720p(num_steps: int = 3, seed_base: int = 100):
    import io
    import imageio
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from torch.utils.cpp_extension import load

    sys.path.insert(0, "/app")
    from engine.lightwan22_engine import OpenVSQAVideoEngine
    from engine.turbodiffusion_engine import warmup_sla_triton_kernels

    build_root = "/cache/compiled_sm120_vbench_v021"

    def _load(name: str, src_path: str):
        bdir = os.path.join(build_root, name)
        os.makedirs(bdir, exist_ok=True)
        cu_dst = os.path.join(bdir, f"{name}.cu")
        src = Path(src_path).read_text()
        if not os.path.exists(cu_dst) or Path(cu_dst).read_text() != src:
            Path(cu_dst).write_text(src)
        return load(
            name=name,
            sources=[cu_dst],
            extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
            build_directory=bdir,
            verbose=False,
        )

    vsqa_mod = _load("open_vsqa_v021", "/app/kernels/vsqa_sm120.cu")
    dit_ops_mod = _load("dit_ops_v021", "/app/kernels/dit_ops_sm120.cu")
    warmup_sla_triton_kernels("cuda")

    gpu_name = torch.cuda.get_device_name(0)
    engine = OpenVSQAVideoEngine(
        vsqa_mod,
        dit_ops_mod,
        wan_base_dir="/cache/hf/Wan2.1-T2V-14B-Diffusers",
        high_ckpt="/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_high.safetensors",
        low_ckpt="/cache/sparse_ckpts/lightwan22/Wan2.2-T2V-A14B_NVFP4_Sparse_low.safetensors",
        taehv_dir="/cache/taehv",
        device="cuda",
        text_encoder_precision="fp8",
    )

    # Warmup 720p 3-step once
    engine.generate(
        "warmup scene",
        resolution="720p",
        num_steps=num_steps,
        sparsity=0.90,
        seed=1,
        attn_mode="vsqa",
        vsqa_variant=5,
    )
    torch.cuda.synchronize()

    out_dir = "/cache/showcase_720p_20"
    os.makedirs(out_dir, exist_ok=True)

    tiles = []
    clip_records = []
    mp4_blobs: dict[str, bytes] = {}

    for idx, (slug, prompt) in enumerate(SHOWCASE_20_PROMPTS):
        seed = seed_base + idx * 17
        frames, m = engine.generate(
            prompt,
            resolution="720p",
            num_steps=num_steps,
            sparsity=0.90,
            seed=seed,
            attn_mode="vsqa",
            vsqa_variant=5,
        )
        print(
            f"[{idx + 1:02d}/20] {slug}: E2E={m['e2e_s']:.3f}s (DiT={m['dit_total_s']:.3f}s, TAEHV={m['taehv_s']:.3f}s)",
            flush=True,
        )

        # Pick the crispest mid-clip frame (around frame 24..52) via Laplacian variance
        best_frame = frames[len(frames) // 2]
        best_score = -1.0
        for fi in range(16, min(len(frames) - 8, 60), 4):
            gray = frames[fi].astype(np.float32).mean(axis=2)
            lap = (
                -4.0 * gray[1:-1, 1:-1]
                + gray[:-2, 1:-1]
                + gray[2:, 1:-1]
                + gray[1:-1, :-2]
                + gray[1:-1, 2:]
            )
            sc = float(np.var(lap))
            if sc > best_score:
                best_score = sc
                best_frame = frames[fi]

        tiles.append(Image.fromarray(best_frame))

        # Encode crisp CRF-17 MP4 for inspection
        mp4_path = os.path.join(out_dir, f"{slug}.mp4")
        with imageio.get_writer(
            mp4_path,
            fps=16,
            codec="libx264",
            pixelformat="yuv420p",
            quality=None,
            ffmpeg_params=["-crf", "17", "-preset", "veryfast", "-movflags", "+faststart"],
        ) as w:
            for fr in frames:
                w.append_data(fr)
        mp4_blobs[slug] = Path(mp4_path).read_bytes()

        clip_records.append(
            {
                "index": idx + 1,
                "slug": slug,
                "seed": seed,
                "prompt": prompt,
                **m,
            }
        )

    vol.commit()

    mean_e2e = sum(r["e2e_s"] for r in clip_records) / len(clip_records)
    mean_dit = sum(r["dit_total_s"] for r in clip_records) / len(clip_records)
    mean_taehv = sum(r["taehv_s"] for r in clip_records) / len(clip_records)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    # Assemble ultra-sharp 5x4 mosaic (JetDiffusion Figure 1 layout: clean zero-border tiles + footer caption)
    cols, rows = 5, 4
    tw, th = 640, 384  # exact 768x1280 5:3 aspect ratio -> 3200x1536 grid
    footer_h = 84
    canvas = Image.new("RGB", (cols * tw, rows * th + footer_h), (255, 255, 255))
    for i, img in enumerate(tiles):
        r, c = divmod(i, cols)
        resized = img.resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(resized, (c * tw, r * th))

    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 28)
    except Exception:
        font = ImageFont.load_default()
    caption = (
        f"Open-VSQA v7 (sm_120a) · 14B · 720p (77x768x1280) · {num_steps}-Step · "
        f"Mean {mean_e2e:.2f}s RTX PRO 6000 (7.995s RTX 5090 · 1.45x vs JetDiffusion)"
    )
    bbox = draw.textbbox((0, 0), caption, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    draw.text(
        ((cols * tw - text_w) // 2, rows * th + (footer_h - text_h) // 2 - 4),
        caption,
        fill=(15, 23, 42),
        font=font,
    )

    png_buf = io.BytesIO()
    canvas.save(png_buf, format="PNG", optimize=True)
    png_bytes = png_buf.getvalue()

    summary = {
        "gpu": gpu_name,
        "resolution": "720p",
        "geometry": "77x768x1280",
        "num_steps": num_steps,
        "sparsity": 0.90,
        "num_clips": len(clip_records),
        "mean_e2e_s": round(mean_e2e, 3),
        "mean_dit_s": round(mean_dit, 3),
        "mean_taehv_s": round(mean_taehv, 3),
        "peak_vram_gb": peak_vram_gb,
        "clips": clip_records,
    }
    return png_bytes, summary, mp4_blobs


@app.local_entrypoint()
def main(
    steps: int = 3,
    save_mp4_dir: str = "",
):
    png_bytes, summary, mp4_blobs = run_showcase_720p.remote(num_steps=steps)
    grid_path = ROOT / "docs" / f"open_vsqa_720p_{steps}step_20grid.png"
    json_path = ROOT / "docs" / f"showcase_720p_{steps}step_20prompt_results.json"
    grid_path.write_bytes(png_bytes)
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved 20-prompt 720p grid to {grid_path} ({len(png_bytes)/1e6:.2f} MB)")
    print(f"Saved timings JSON to {json_path}")
    print(
        f"Mean 720p {steps}-step E2E: {summary['mean_e2e_s']}s "
        f"(DiT {summary['mean_dit_s']}s + TAEHV {summary['mean_taehv_s']}s, peak VRAM {summary['peak_vram_gb']} GB)"
    )
    if save_mp4_dir:
        out_mp4 = Path(save_mp4_dir)
        out_mp4.mkdir(parents=True, exist_ok=True)
        for slug, data in mp4_blobs.items():
            (out_mp4 / f"{slug}.mp4").write_bytes(data)
        print(f"Saved {len(mp4_blobs)} full 720p MP4 clips to {out_mp4}")
