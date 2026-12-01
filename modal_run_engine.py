"""
End-to-End 14B 720p & 480p Benchmark + Quality Parity Verification on Modal RTX-PRO-6000 (~$0.15).

Runs our complete Open-VSQA v5A + Fused NVFP4 Blackwell engine (`engine/lightwan22_engine.py`)
on cached `LightWan2.2-A14B` NVFP4+Sparse weights + `TAEHV`:
  1. Compiles `kernels/vsqa_sm120.cu` (914.9 TFLOPS) and `kernels/dit_ops_sm120.cu`.
  2. Warmup + clean end-to-end timing at:
       - 720p (77 x 768 x 1280, N=76,800), 3 steps (JetDiffusion Table 22 matched!) & 4 steps
       - 480p (61 x 448 x 896,  N=25,088), 3 steps & 4 steps (real-time streaming mode!)
  3. Stage-by-stage timing breakdown (sa_qkv, sa_prep, sa_vsqa, sa_out, cross_attn, ffn, taehv).
  4. Quality Parity Check: compares Open-VSQA (90% sparse NVFP4) vs Dense FA2 on the EXACT SAME
     `LightWan2.2-A14B` checkpoint & seed (computes PSNR, cosine similarity, and saves side-by-side
     contact sheet PNG + MP4 videos so we can inspect them visually!).

Usage:
  modal run modal_run_engine.py
"""

from pathlib import Path
import modal

app = modal.App("stream-renders-itself-e2e-engine")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)

ROOT = Path(__file__).parent
VSQA_CU = ROOT / "kernels" / "vsqa_sm120.cu"
DIT_OPS_CU = ROOT / "kernels" / "dit_ops_sm120.cu"
ENGINE_PY = ROOT / "engine" / "lightwan22_engine.py"

# Reuses the exact cached image from modal_baseline_and_quality.py!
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
    )
)


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=900,
    volumes={"/cache": vol},
)
def run_e2e_benchmark(
    vsqa_src: str,
    dit_ops_src: str,
    engine_src: str,
    prompt: str = (
        "A cinematic tracking shot of a neon-lit cyberpunk street in Tokyo during gentle rain, "
        "reflections shimmering on wet asphalt, a futuristic tram gliding past glowing shopfronts, "
        "photorealistic 35mm film."
    ),
    seed: int = 42,
) -> dict:
    import importlib.util
    import json
    import math
    import os
    import tempfile
    import time

    import imageio.v3 as iio
    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    from torch.utils.cpp_extension import load

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, "
          f"{props.total_memory / 1024**3:.1f} GB)")

    # 1. Compile both CUDA extensions into persistent cache dir on volume (instant on future runs!)
    build_root = "/cache/compiled_sm120_v5"
    os.makedirs(build_root, exist_ok=True)

    def compile_ext(name: str, src: str):
        bdir = os.path.join(build_root, name)
        os.makedirs(bdir, exist_ok=True)
        cu_path = os.path.join(bdir, f"{name}.cu")
        if not os.path.exists(cu_path) or open(cu_path).read() != src:
            with open(cu_path, "w") as f:
                f.write(src)
        t0 = time.perf_counter()
        mod = load(
            name=name,
            sources=[cu_path],
            extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
            build_directory=bdir,
            verbose=False,
        )
        print(f"Loaded/compiled {name} in {time.perf_counter() - t0:.1f}s")
        return mod

    vsqa_mod = compile_ext("open_vsqa_v6", vsqa_src)
    dit_ops_mod = compile_ext("dit_ops_sm120_v3", dit_ops_src)

    # Load engine module
    eng_path = os.path.join(tempfile.mkdtemp(), "lightwan22_engine.py")
    with open(eng_path, "w") as f:
        f.write(engine_src)
    spec = importlib.util.spec_from_file_location("lightwan22_engine", eng_path)
    eng_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng_mod)

    engine = eng_mod.OpenVSQAVideoEngine(vsqa_mod, dit_ops_mod)
    out_dir = "/cache/e2e_outputs"
    os.makedirs(out_dir, exist_ok=True)

    # 2. Warmup on 480p (fast, ~2s)
    print("\n--- Warmup (480p, 3 steps) ---")
    _, warm_m = engine.generate(prompt, resolution="480p", num_steps=3, sparsity=0.90, seed=seed)
    print(f"Warmup 480p 3-step: e2e={warm_m['e2e_s']}s (DiT={warm_m['dit_total_s']}s, TAEHV={warm_m['taehv_s']}s)")

    # 3. Clean Timed Runs: 480p (3-step & 4-step) + 720p (3-step & 4-step)
    results = {"gpu": props.name, "arch": f"sm_{props.major}{props.minor}", "runs": {}}

    for res_name, n_steps in [("480p", 3), ("480p", 4), ("720p", 3), ("720p", 4)]:
        tag = f"vsqa_{res_name}_{n_steps}step"
        print(f"\n--- Clean Timed Run: {tag} (90% sparse Open-VSQA v5A + NVFP4 Linears + TAEHV) ---")
        frames, m = engine.generate(
            prompt, resolution=res_name, num_steps=n_steps, sparsity=0.90, seed=seed,
            use_dense_attn=False, profile_stages=False,
        )
        iio.imwrite(f"{out_dir}/{tag}.mp4", frames, fps=16)
        results["runs"][tag] = m
        print(f"  frames stats: shape={frames.shape} min={frames.min()} max={frames.max()} mean={frames.mean():.1f} std={frames.std():.1f}")
        print(json.dumps(m, indent=2))
        if tag == "vsqa_720p_3step":
            frames_720_vsqa3 = frames
        elif tag == "vsqa_720p_4step":
            frames_720_vsqa4 = frames
        elif tag == "vsqa_480p_4step":
            frames_480_vsqa4 = frames

    # 4. Detailed Stage Breakdown for 720p 3-step (1 profiled pass)
    print("\n--- Profiled Stage Breakdown: 720p 3-step ---")
    _, prof_m = engine.generate(
        prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=seed,
        use_dense_attn=False, profile_stages=True,
    )
    results["profile_720p_3step"] = prof_m["stage_breakdown_ms"]
    print("Stage breakdown (ms across all 3 steps = 120 layers):")
    for k, v in prof_m["stage_breakdown_ms"].items():
        print(f"  {k:18s}: {v:8.1f} ms total  ({v / 120.0:6.2f} ms/layer)")

    # 5. Quality Parity Check: Dense FA2 vs Open-VSQA v6 on the EXACT SAME checkpoint (720p 4-step & 480p 4-step)
    print("\n--- Quality Parity Control: Dense FA2 on LightWan2.2-A14B (720p, 4-step) ---")
    frames_720_dense4, dense_m = engine.generate(
        prompt, resolution="720p", num_steps=4, sparsity=0.0, seed=seed,
        use_dense_attn=True, profile_stages=False,
    )
    iio.imwrite(f"{out_dir}/dense_fa2_720p_4step.mp4", frames_720_dense4, fps=16)
    results["runs"]["dense_fa2_720p_4step"] = dense_m
    print(f"Dense FA2 720p 4-step: e2e={dense_m['e2e_s']}s (DiT={dense_m['dit_total_s']}s)")

    print("\n--- Quality Parity Control: Dense FA2 on LightWan2.2-A14B (480p, 4-step) ---")
    frames_480_dense4, dense480_m = engine.generate(
        prompt, resolution="480p", num_steps=4, sparsity=0.0, seed=seed,
        use_dense_attn=True, profile_stages=False,
    )
    iio.imwrite(f"{out_dir}/dense_fa2_480p_4step.mp4", frames_480_dense4, fps=16)
    results["runs"]["dense_fa2_480p_4step"] = dense480_m
    print(f"Dense FA2 480p 4-step: e2e={dense480_m['e2e_s']}s (DiT={dense480_m['dit_total_s']}s)")

    print("\n--- Extra Quality Check: Open-VSQA v6 85% sparse (480p, 4-step) ---")
    frames_480_s85, m_480_s85 = engine.generate(
        prompt, resolution="480p", num_steps=4, sparsity=0.85, seed=seed,
        use_dense_attn=False, profile_stages=False,
    )
    results["runs"]["vsqa_480p_4step_s85"] = m_480_s85
    print(f"Open-VSQA v6 480p 4-step (85% sparse): e2e={m_480_s85['e2e_s']}s (RT={m_480_s85['realtime_factor']}x)")

    def calc_metrics(ref_u8: np.ndarray, test_u8: np.ndarray) -> dict:
        n = min(len(ref_u8), len(test_u8))
        r = ref_u8[:n].astype(np.float32) / 255.0
        t = test_u8[:n].astype(np.float32) / 255.0
        mse = float(np.mean((r - t) ** 2))
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))
        cos = float(np.sum(r * t) / (np.linalg.norm(r) * np.linalg.norm(t) + 1e-10))
        return {"psnr_db": round(psnr, 2), "cosine": round(cos, 4), "mae": round(float(np.mean(np.abs(r - t))), 4)}

    parity_720_4 = calc_metrics(frames_720_dense4, frames_720_vsqa4)
    parity_720_3 = calc_metrics(frames_720_dense4, frames_720_vsqa3)
    parity_480_90 = calc_metrics(frames_480_dense4, frames_480_vsqa4)
    parity_480_85 = calc_metrics(frames_480_dense4, frames_480_s85)
    results["quality_parity"] = {
        "vsqa_720p_4step_vs_dense_4step": parity_720_4,
        "vsqa_720p_3step_vs_dense_4step": parity_720_3,
        "vsqa_480p_4step_s90_vs_dense_4step": parity_480_90,
        "vsqa_480p_4step_s85_vs_dense_4step": parity_480_85,
    }
    print(f"\nQuality Parity (Open-VSQA v6 vs Dense FA2 on LightWan2.2-A14B):")
    print(f"  720p 4-step (90% sparse) vs Dense 4-step: {parity_720_4}")
    print(f"  720p 3-step (90% sparse) vs Dense 4-step: {parity_720_3}")
    print(f"  480p 4-step (90% sparse) vs Dense 4-step: {parity_480_90}")
    print(f"  480p 4-step (85% sparse) vs Dense 4-step: {parity_480_85}")

    # Build visual comparison contact sheet PNG
    rows = [
        (f"Dense FA2 720p 4-step ({dense_m['e2e_s']}s)", frames_720_dense4),
        (f"Open-VSQA v6 720p 4-step 90% ({results['runs']['vsqa_720p_4step']['e2e_s']}s | PSNR {parity_720_4['psnr_db']}dB, cos {parity_720_4['cosine']})", frames_720_vsqa4),
        (f"Open-VSQA v6 720p 3-step 90% ({results['runs']['vsqa_720p_3step']['e2e_s']}s | vs JetDiffusion 11.64s!)", frames_720_vsqa3),
        (f"Dense FA2 480p 4-step ({dense480_m['e2e_s']}s)", frames_480_dense4),
        (f"Open-VSQA v6 480p 4-step 90% ({results['runs']['vsqa_480p_4step']['e2e_s']}s | PSNR {parity_480_90['psnr_db']}dB, cos {parity_480_90['cosine']})", frames_480_vsqa4),
        (f"Open-VSQA v6 480p 4-step 85% ({m_480_s85['e2e_s']}s | PSNR {parity_480_85['psnr_db']}dB, cos {parity_480_85['cosine']})", frames_480_s85),
    ]
    tw, th, pad = 320, 192, 28
    grid = Image.new("RGB", (tw * 4, (th + pad) * len(rows)), (18, 18, 22))
    draw = ImageDraw.Draw(grid)
    for ri, (label, vid) in enumerate(rows):
        y0 = ri * (th + pad)
        draw.text((8, y0 + 6), label, fill=(240, 244, 250))
        idxs = [0, len(vid) // 3, (2 * len(vid)) // 3, len(vid) - 1]
        for ci, fi in enumerate(idxs):
            im = Image.fromarray(vid[fi]).resize((tw, th), Image.Resampling.BILINEAR)
            grid.paste(im, (ci * tw, y0 + pad))
    sheet_path = f"{out_dir}/e2e_comparison_sheet.png"
    grid.save(sheet_path)
    print(f"Saved visual contact sheet: {sheet_path}")

    with open(f"{out_dir}/e2e_results.json", "w") as f:
        json.dump(results, f, indent=2)
    vol.commit()

    print("\nE2E_RESULTS_JSON_START")
    print(json.dumps(results, indent=2))
    print("E2E_RESULTS_JSON_END")
    return results


@app.local_entrypoint()
def main():
    run_e2e_benchmark.remote(
        VSQA_CU.read_text(),
        DIT_OPS_CU.read_text(),
        ENGINE_PY.read_text(),
    )
