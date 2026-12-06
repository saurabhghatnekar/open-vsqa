"""
Official 16-Dimension VBench Evaluation Suite (946 Prompts) for Open-VSQA on Modal
==================================================================================
Runs the exact official `Vchitect/VBench` 16-dimension evaluation protocol:
  1. Sharded video generation across N parallel RTX PRO 6000 GPUs (resumable on /cache):
       - Official 946 prompts from `VBench_full_info.json`
       - Standard VBench naming: `{prompt}-{seed_idx}.mp4`
       - Supports `--config hybrid_s4_last10` (default), `vsqa_v5_all`, or `bf16_sla`
       - Supports `--seeds 1` (946 videos, ~12 min on 4x RTX-PRO-6000, ~$2.50) or
         `--seeds 5` (full 4,730-video VBench standard protocol, ~$12)
  2. Official 16-dimension `VBench.evaluate()` scoring (all Quality + Semantic dims)
     and exact official normalized Quality / Semantic / Total VBench score calculation.

Usage:
  modal run modal_vbench_official.py --config hybrid_s4_last10 --seeds 1 --shards 4
  modal run modal_vbench_official.py --config hybrid_s4_last10 --seeds 5 --shards 8
  modal run modal_vbench_official.py --score-only --run-tag hybrid_s4_last10_480p_s4_seeds1
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
import modal

app = modal.App("open-vsqa-vbench-official")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

ALL_16_DIMS = [
    # Quality dimensions (7)
    "subject_consistency",
    "background_consistency",
    "temporal_flickering",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
    # Semantic dimensions (9)
    "object_class",
    "multiple_objects",
    "human_action",
    "color",
    "spatial_relationship",
    "scene",
    "appearance_style",
    "temporal_style",
    "overall_consistency",
]

# Official VBench normalization & weighting constants (Vchitect/VBench/scripts/constant.py)
VBENCH_MIN_MAX = {
    "subject_consistency":    (0.1462, 1.0),
    "background_consistency": (0.2615, 1.0),
    "temporal_flickering":    (0.6293, 1.0),
    "motion_smoothness":      (0.7060, 0.9975),
    "dynamic_degree":         (0.0,    1.0),
    "aesthetic_quality":      (0.0,    1.0),
    "imaging_quality":        (0.0,    1.0),
    "object_class":           (0.0,    1.0),
    "multiple_objects":       (0.0,    1.0),
    "human_action":           (0.0,    1.0),
    "color":                  (0.0,    1.0),
    "spatial_relationship":   (0.0,    1.0),
    "scene":                  (0.0,    1.0),
    "appearance_style":       (0.0009, 0.2855),
    "temporal_style":         (0.0,    0.364),
    "overall_consistency":    (0.0,    0.364),
}
QUALITY_DIMS = ALL_16_DIMS[:7]
SEMANTIC_DIMS = ALL_16_DIMS[7:]
DIM_WEIGHT = {d: 1.0 for d in ALL_16_DIMS}
DIM_WEIGHT["dynamic_degree"] = 0.5

# Reuse exact cached generation image from modal_tier2_sharpness_and_vbench.py (zero rebuild!)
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

# Dedicated VBench official evaluation image (Python 3.11 for Modal 2026.10 builder + VBench compat)
eval_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11"
    )
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential", "ninja-build", "wget", "unzip")
    .pip_install("setuptools<75", "wheel", "cython", "numpy<2")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "vbench",
        "opencv-python-headless",
        "decord",
        "imageio[ffmpeg]",
        "pyiqa",
        "timm",
        "einops",
        "av",
        "scipy",
        "easydict",
        "fvcore",
        "iopath",
        "omegaconf",
        "pycocotools",
        "git+https://github.com/openai/CLIP.git",
    )
    .run_commands(
        "ln -sf /usr/bin/g++ /usr/local/bin/clang++ && ln -sf /usr/bin/gcc /usr/local/bin/clang && "
        "CXX=g++ LDSHARED='g++ -pthread -shared' LDCXXSHARED='g++ -pthread -shared' "
        "FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST='8.0' pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'"
    )
)


def _ensure_vbench_full_info() -> str:
    import urllib.request
    meta_dir = "/cache/vbench_meta"
    os.makedirs(meta_dir, exist_ok=True)
    dst = os.path.join(meta_dir, "VBench_full_info.json")
    if not os.path.exists(dst) or os.path.getsize(dst) < 10_000:
        url = "https://raw.githubusercontent.com/Vchitect/VBench/master/vbench/VBench_full_info.json"
        urllib.request.urlretrieve(url, dst)
        vol.commit()
    return dst


@app.function(
    image=gen_image,
    gpu="RTX-PRO-6000",
    timeout=7200,
    volumes={"/cache": vol},
)
def generate_vbench_shard(
    shard_idx: int,
    num_shards: int,
    run_tag: str,
    config_name: str = "hybrid_s4_last10",
    resolution: str = "480p",
    num_steps: int = 4,
    num_seeds: int = 1,
    base_seed: int = 42,
):
    import imageio
    import torch
    from torch.utils.cpp_extension import load

    sys.path.insert(0, "/app")
    from engine.lightwan22_engine import OpenVSQAVideoEngine
    from engine.turbodiffusion_engine import warmup_sla_triton_kernels

    info_path = _ensure_vbench_full_info()
    full_info = json.loads(Path(info_path).read_text())
    # Deduplicate while preserving exact VBench order (946 unique official prompts)
    seen = set()
    prompts = []
    for item in full_info:
        p = item["prompt_en"]
        if p not in seen:
            seen.add(p)
            prompts.append(p)

    # Shard prompts evenly across workers
    my_jobs = []
    for pidx, prompt in enumerate(prompts):
        if pidx % num_shards != shard_idx:
            continue
        for s_idx in range(num_seeds):
            my_jobs.append((pidx, prompt, s_idx))

    out_dir = f"/cache/vbench_videos/{run_tag}"
    os.makedirs(out_dir, exist_ok=True)

    # Filter already-generated videos for clean resumability
    pending = []
    for pidx, prompt, s_idx in my_jobs:
        fname = f"{prompt}-{s_idx}.mp4"
        fpath = os.path.join(out_dir, fname)
        if not os.path.exists(fpath) or os.path.getsize(fpath) < 5_000:
            pending.append((pidx, prompt, s_idx, fpath))

    print(
        f"[Shard {shard_idx}/{num_shards}] total_assigned={len(my_jobs)}, pending={len(pending)} "
        f"({config_name}, {resolution}, {num_steps}-step)",
        flush=True,
    )
    if not pending:
        return {"shard": shard_idx, "generated": 0, "skipped": len(my_jobs), "mean_e2e_s": 0.0}

    build_root = "/cache/compiled_sm120_vbench_v021"
    def _load(name: str, src_path: str):
        bdir = os.path.join(build_root, name)
        os.makedirs(bdir, exist_ok=True)
        cu_dst = os.path.join(bdir, f"{name}.cu")
        src = Path(src_path).read_text()
        if not os.path.exists(cu_dst) or Path(cu_dst).read_text() != src:
            Path(cu_dst).write_text(src)
        return load(
            name=name, sources=[cu_dst],
            extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
            build_directory=bdir, verbose=False,
        )

    vsqa_mod = _load("open_vsqa_v021", "/app/kernels/vsqa_sm120.cu")
    dit_ops_mod = _load("dit_ops_v021", "/app/kernels/dit_ops_sm120.cu")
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

    cfg_map = {
        "bf16_sla":         ("sparse_bf16", 5, None),
        "vsqa_v7_all":      ("vsqa",        5, None),
        "vsqa_v5_all":      ("vsqa",        5, None),  # legacy alias for vsqa_v7 (variant 5)
        "hybrid_s4_last10": ("vsqa",        5, {num_steps - 1: ("vsqa", 30)}),
        "hybrid_s4_last20": ("vsqa",        5, {num_steps - 1: ("vsqa", 20)}),
    }
    amode, vvar, overrides = cfg_map[config_name]

    # Warmup
    engine.generate("warmup", resolution=resolution, num_steps=num_steps, sparsity=0.90, seed=1, attn_mode=amode, vsqa_variant=vvar, step_attn_overrides=overrides)
    torch.cuda.synchronize()

    t_start = time.perf_counter()
    e2e_times = []
    for j_i, (pidx, prompt, s_idx, fpath) in enumerate(pending):
        seed = base_seed + pidx * 10 + s_idx
        frames, m = engine.generate(
            prompt, resolution=resolution, num_steps=num_steps, sparsity=0.90,
            seed=seed, attn_mode=amode, vsqa_variant=vvar, step_attn_overrides=overrides,
        )
        e2e_times.append(m["e2e_s"])
        tmp_path = fpath + ".tmp.mp4"
        with imageio.get_writer(tmp_path, fps=16, codec="libx264", pixelformat="yuv420p", quality=None, ffmpeg_params=["-crf", "17", "-preset", "veryfast"]) as w:
            for fr in frames:
                w.append_data(fr)
        os.replace(tmp_path, fpath)
        if (j_i + 1) % 25 == 0 or (j_i + 1) == len(pending):
            vol.commit()
            elapsed = time.perf_counter() - t_start
            print(
                f"  [Shard {shard_idx}] {j_i + 1}/{len(pending)} done | mean_e2e={sum(e2e_times)/len(e2e_times):.2f}s | elapsed={elapsed/60:.1f}m",
                flush=True,
            )

    return {
        "shard": shard_idx,
        "generated": len(pending),
        "skipped": len(my_jobs) - len(pending),
        "mean_e2e_s": round(sum(e2e_times) / max(len(e2e_times), 1), 3),
    }


@app.function(
    image=eval_image,
    gpu="A100",
    timeout=10800,
    volumes={"/cache": vol},
)
def score_vbench_official(run_tag: str, dimensions: list[str] | None = None):
    import urllib.request

    # Persist VBench model weights on /cache BEFORE importing vbench (evaluated at import time!)
    cache_root = "/cache/vbench_weights"
    os.environ["VBENCH_CACHE_DIR"] = cache_root
    os.makedirs(cache_root, exist_ok=True)
    # Also symlink ~/.cache/vbench -> /cache/vbench_weights so hardcoded paths hit the mirror too
    root_cache_parent = "/root/.cache"
    os.makedirs(root_cache_parent, exist_ok=True)
    root_vbench = os.path.join(root_cache_parent, "vbench")
    if not os.path.exists(root_vbench):
        os.symlink(cache_root, root_vbench)

    # Pre-fetch GRiT weights from HuggingFace mirror (original Azure blob URL is defunct)
    grit_dir = os.path.join(cache_root, "grit_model")
    os.makedirs(grit_dir, exist_ok=True)
    grit_dst = os.path.join(grit_dir, "grit_b_densecap_objectdet.pth")
    if not os.path.exists(grit_dst) or os.path.getsize(grit_dst) < 100_000_000:
        print("Downloading grit_b_densecap_objectdet.pth from OpenGVLab/VBench_Used_Models mirror...", flush=True)
        grit_url = "https://huggingface.co/OpenGVLab/VBench_Used_Models/resolve/main/grit_b_densecap_objectdet.pth"
        tmp_grit = grit_dst + ".part"
        subprocess.run(["wget", "-q", "-O", tmp_grit, grit_url], check=True)
        os.replace(tmp_grit, grit_dst)
        vol.commit()
        print(f"Cached GRiT weights ({os.path.getsize(grit_dst) / (1024**2):.1f} MB) at {grit_dst}", flush=True)

    import torch
    from vbench import VBench

    try:
        import detectron2
        print(f"detectron2 available: {detectron2.__file__}", flush=True)
    except Exception as e:
        print(f"[WARN] detectron2 import failed: {e}", flush=True)

    dims = dimensions or ALL_16_DIMS
    vol.reload()
    video_dir = f"/cache/vbench_videos/{run_tag}"
    out_dir = f"/cache/vbench_scores/{run_tag}"
    os.makedirs(out_dir, exist_ok=True)
    info_path = _ensure_vbench_full_info()

    n_mp4 = len([f for f in os.listdir(video_dir) if f.endswith(".mp4")])
    print(f"Scoring {n_mp4} MP4 videos in {video_dir} across {len(dims)} official VBench dimensions...", flush=True)

    vb = VBench(torch.device("cuda"), info_path, out_dir)
    raw_scores = {}
    norm_scores = {}
    dim_errors = {}

    for d in dims:
        eval_file = os.path.join(out_dir, f"{run_tag}_{d}_eval_results.json")
        # Reuse already-scored dimension JSON from /cache if valid!
        loaded_cached = False
        if os.path.exists(eval_file):
            try:
                ev = json.loads(Path(eval_file).read_text())
                if d in ev:
                    val = ev[d][0] if isinstance(ev[d], list) else ev[d]
                    raw_scores[d] = float(val)
                    v_unit = float(val) / 100.0 if (d == "imaging_quality" and float(val) > 1.0) else float(val)
                    lo, hi = VBENCH_MIN_MAX[d]
                    norm_scores[d] = max(0.0, min(1.0, (v_unit - lo) / (hi - lo)))
                    print(f"  [VBench CACHED] {d}: raw={raw_scores[d]:.5f}, norm={100.0 * norm_scores[d]:.2f}%", flush=True)
                    loaded_cached = True
            except Exception:
                pass
        if loaded_cached:
            continue

        print(f"  [VBench] Evaluating dimension: {d} ...", flush=True)
        try:
            vb.evaluate(
                videos_path=video_dir,
                name=f"{run_tag}_{d}",
                dimension_list=[d],
                local=False,
                read_frame=False,
                mode="vbench_standard",
            )
            if os.path.exists(eval_file):
                ev = json.loads(Path(eval_file).read_text())
                if d in ev:
                    val = ev[d][0] if isinstance(ev[d], list) else ev[d]
                    raw_scores[d] = float(val)
                    v_unit = float(val) / 100.0 if (d == "imaging_quality" and float(val) > 1.0) else float(val)
                    lo, hi = VBENCH_MIN_MAX[d]
                    norm_scores[d] = max(0.0, min(1.0, (v_unit - lo) / (hi - lo)))
                    print(f"    -> {d}: raw={raw_scores[d]:.5f}, norm={100.0 * norm_scores[d]:.2f}%", flush=True)
            vol.commit()
        except Exception as e:
            dim_errors[d] = f"{type(e).__name__}: {str(e)[:240]}"
            print(f"    -> [ERROR] {d}: {dim_errors[d]}", flush=True)

    q_avail = [d for d in QUALITY_DIMS if d in norm_scores]
    s_avail = [d for d in SEMANTIC_DIMS if d in norm_scores]
    q_score = (
        100.0 * sum(norm_scores[d] * DIM_WEIGHT[d] for d in q_avail) / sum(DIM_WEIGHT[d] for d in q_avail)
        if q_avail else None
    )
    s_score = (
        100.0 * sum(norm_scores[d] * DIM_WEIGHT[d] for d in s_avail) / sum(DIM_WEIGHT[d] for d in s_avail)
        if s_avail else None
    )
    total_score = (
        (4.0 * q_score + 1.0 * s_score) / 5.0
        if (q_score is not None and s_score is not None) else None
    )

    summary = {
        "run_tag": run_tag,
        "num_videos": n_mp4,
        "dimensions_evaluated": len(raw_scores),
        "raw_scores": {k: round(v, 5) for k, v in raw_scores.items()},
        "normalized_pct": {k: round(100.0 * v, 2) for k, v in norm_scores.items()},
        "dim_errors": dim_errors,
        "quality_score": round(q_score, 2) if q_score is not None else None,
        "semantic_score": round(s_score, 2) if s_score is not None else None,
        "total_vbench_score": round(total_score, 2) if total_score is not None else None,
    }
    print("\n=== OFFICIAL VBENCH SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    config: str = "hybrid_s4_last10",
    resolution: str = "480p",
    steps: int = 4,
    seeds: int = 1,
    shards: int = 4,
    score_only: bool = False,
    run_tag: str = "",
):
    tag = run_tag or f"{config}_{resolution}_s{steps}_seeds{seeds}"
    gen_stats = None
    if not score_only:
        print(f"Launching {shards} parallel RTX-PRO-6000 shards for VBench ({tag})...")
        handles = [
            generate_vbench_shard.spawn(i, shards, tag, config, resolution, steps, seeds)
            for i in range(shards)
        ]
        gen_stats = [h.get() for h in handles]
        print("Generation stats:", json.dumps(gen_stats, indent=2))

    summary = score_vbench_official.remote(tag)
    out_path = ROOT / "docs" / f"vbench_official_{tag}.json"
    if gen_stats is None and out_path.exists():
        try:
            prev = json.loads(out_path.read_text())
            gen_stats = prev.get("generation")
        except Exception:
            pass
    out = {"run_tag": tag, "generation": gen_stats, "vbench": summary}
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved official VBench report to {out_path}")
