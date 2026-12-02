"""
Tier 1 (9/10 Push) Part 2 — Non-Wan 12B FLUX MMDiT (d=128) + Stock Wan2.1-T2V-1.3B Complete Baselines
(adding SageAttention2++ & Official Hybrid Sage2++/Sage3 from Sage3 README!)
Reuses exact cached cu128 image + cached open_vsqa_univ .so + cached Sage2/Sage3 wheels!
Merges cleanly into docs/track_b_tier1_nonwan_e2e.json alongside the completed CogVideoX-2b (d=64) results.
"""

import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import modal

app = modal.App("open-vsqa-tier1-flux-wan13b")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

# Exact same cu128 image layer as modal_tier1_nonwan_e2e.py (zero rebuild!)
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("git", "ninja-build", "build-essential", "ffmpeg")
    .pip_install(
        "torch==2.11.0",
        "numpy",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "diffusers>=0.33.0",
        "transformers>=4.49.0",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "ftfy",
        "pillow",
        "imageio[ffmpeg]",
        "protobuf",
    )
    .add_local_file(ROOT / "kernels" / "vsqa_sm120.cu", "/app/kernels/vsqa_sm120.cu")
    .add_local_file(ROOT / "engine" / "open_vsqa_ops.py", "/app/engine/open_vsqa_ops.py")
)


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=3600,
    volumes={"/cache": vol},
)
def run_flux_and_wan13b():
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.cpp_extension import load
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor, UMT5EncoderModel

    sys.path.insert(0, "/app")
    from engine.open_vsqa_ops import open_vsqa_attention

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.multi_processor_count} SMs) | Torch {torch.__version__}", flush=True)

    bdir = "/cache/compiled_sm120_univ_cu128/open_vsqa_univ"
    vsqa_mod = load(
        name="open_vsqa_univ", sources=[os.path.join(bdir, "open_vsqa_univ.cu")],
        extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
        build_directory=bdir, verbose=False,
    )

    sage3_fn, sage2_fn = None, None
    w3_dir = "/cache/sage3_wheels_py312_cu128"
    whls3 = [f for f in os.listdir(w3_dir) if f.endswith(".whl")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", os.path.join(w3_dir, whls3[0])], check=True)
    from sageattn3 import sageattn3_blackwell
    sage3_fn = sageattn3_blackwell

    w2_dir = "/cache/sage2_wheels_py312_cu128"
    whls2 = [f for f in os.listdir(w2_dir) if f.endswith(".whl")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", os.path.join(w2_dir, whls2[0])], check=True)
    from sageattention import sageattn
    sage2_fn = sageattn
    print("Loaded cached open_vsqa_univ + SageAttention2++ + SageAttention3!", flush=True)

    orig_sdpa = F.scaled_dot_product_attention
    hook_state = {"mode": "fa2", "calls": 0, "step_idx": 0, "total_steps": 20, "dit_s": 0.0}

    def patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        mode = hook_state["mode"]
        Nq, Nk, D = query.size(2), key.size(2), query.size(3)
        if mode == "fa2" or attn_mask is not None or D not in (64, 128) or Nq < 1024 or Nk < 1024:
            return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)

        eff_mode = mode
        if mode == "hybrid_s2_s3":
            s, tot = hook_state["step_idx"], hook_state["total_steps"]
            eff_mode = "sage2" if (s < 2 or s >= tot - 2) else "sage3"

        hook_state["calls"] += 1
        if eff_mode == "open_vsqa_p16":
            return open_vsqa_attention(vsqa_mod, query, key, value, is_causal=is_causal, smooth_k=True, smooth_v=True, p_scale_mode=16, sm_scale=scale)
        elif eff_mode == "open_vsqa_p64":
            return open_vsqa_attention(vsqa_mod, query, key, value, is_causal=is_causal, smooth_k=True, smooth_v=True, p_scale_mode=64, sm_scale=scale)
        elif eff_mode == "sage2":
            return sage2_fn(query, key, value, tensor_layout="HND", is_causal=is_causal, sm_scale=scale)
        elif eff_mode == "sage3":
            q_c, k_c, v_c = query.contiguous(), key.contiguous(), value.contiguous()
            if q_c.size(1) != k_c.size(1):
                rep = q_c.size(1) // k_c.size(1)
                k_c = k_c.repeat_interleave(rep, dim=1).contiguous()
                v_c = v_c.repeat_interleave(rep, dim=1).contiguous()
            return sage3_fn(q_c, k_c, v_c, is_causal=is_causal)
        return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)

    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device="cuda").view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(-1, -2).contiguous()

    def _tenengrad(arr_u8: np.ndarray) -> float:
        t = torch.from_numpy(arr_u8).to("cuda", dtype=torch.float32)
        if t.ndim == 3:
            t = t.unsqueeze(0)
        g = (0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]).unsqueeze(1)
        gx = F.conv2d(g, sobel_x, padding=1)
        gy = F.conv2d(g, sobel_y, padding=1)
        return float((gx * gx + gy * gy).mean().item())

    def _psnr(a: np.ndarray, b: np.ndarray) -> float:
        mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
        return 99.0 if mse < 1e-8 else round(10.0 * math.log10((255.0 ** 2) / mse), 3)

    results = {}
    flux_images = {}
    wan13_frames = {}

    # =========================================================================
    # 1. Ungated 12B FLUX.1-schnell MMDiT (shuttleai/shuttle-3-diffusion, Apache-2.0, H=24, d=128)
    # =========================================================================
    print("\n=== 1. Non-Wan E2E: 12B FLUX.1 MMDiT (shuttleai/shuttle-3-diffusion, H=24, d=128) ===", flush=True)
    flux_prompts = [
        ("flux_tokyo_neon",    "Cinematic night street photograph of a rainy neon alley in Tokyo with reflections on wet asphalt, 35mm film grain, ultra detailed."),
        ("flux_snow_leopard",  "National Geographic telephoto portrait of a snow leopard on a snowy Himalayan ridge in golden sunrise light, razor sharp fur detail."),
        ("flux_clockwork",     "Extreme macro studio photograph of intricate gleaming brass gears and ruby jewels inside an antique Swiss mechanical pocket watch."),
        ("flux_library",       "Architectural wide-angle photograph of a grand historic wooden library with towering bookshelves, warm brass lamps, and sunbeams."),
        ("flux_espresso",      "High-speed macro photograph of rich golden espresso crema pouring into a crystal glass cup on a dark slate counter."),
        ("flux_astronaut",     "Cinematic IMAX photograph of an astronaut in a weathered white spacesuit standing on rust-red Martian sand dunes under a pale blue sunset."),
    ]
    try:
        from diffusers import FluxPipeline
        from huggingface_hub import snapshot_download

        flux_repo = "shuttleai/shuttle-3-diffusion"
        flux_dir = "/cache/hf/shuttle-3-diffusion"
        if not os.path.exists(os.path.join(flux_dir, "model_index.json")):
            print(f"Downloading {flux_repo} (Apache-2.0 ungated 12B FLUX MMDiT)...", flush=True)
            snapshot_download(flux_repo, local_dir=flux_dir, ignore_patterns=["*.bin", "shuttle-3-diffusion.safetensors", "*.gguf"])
            vol.commit()

        pipe_flux = FluxPipeline.from_pretrained(flux_dir, torch_dtype=torch.bfloat16).to("cuda")
        # Wrap transformer.forward to time pure DiT latency!
        orig_tf_fwd = pipe_flux.transformer.forward
        def timed_tf_fwd(*args, **kwargs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = orig_tf_fwd(*args, **kwargs)
            torch.cuda.synchronize()
            hook_state["dit_s"] += time.perf_counter() - t0
            return out
        pipe_flux.transformer.forward = timed_tf_fwd

        F.scaled_dot_product_attention = patched_sdpa
        flux_backends = ["fa2", "open_vsqa_p16", "open_vsqa_p64", "sage2", "sage3"]
        flux_res = {"model": f"{flux_repo} (12B FLUX.1-schnell MMDiT, H=24, d=128, 4 steps)"}

        for res_lbl, H_img, W_img, p_list in [
            ("1024x1024", 1024, 1024, flux_prompts),
            ("2048x2048", 2048, 2048, flux_prompts[:4]),
        ]:
            flux_images[res_lbl] = {}
            flux_res[res_lbl] = {"per_prompt": [], "summary": {}}
            for bk in flux_backends:
                hook_state["mode"] = bk
                gen = torch.Generator(device="cuda").manual_seed(1)
                _ = pipe_flux("warmup", height=H_img, width=W_img, num_inference_steps=4, guidance_scale=3.5, max_sequence_length=256, generator=gen).images[0]
                torch.cuda.synchronize()

            for idx, (pid, prompt) in enumerate(p_list):
                rec = {"id": pid, "prompt": prompt, "backends": {}}
                flux_images[res_lbl][idx] = {}
                ref_np = None
                for bk in flux_backends:
                    hook_state["mode"] = bk
                    hook_state["calls"] = 0
                    hook_state["dit_s"] = 0.0
                    gen = torch.Generator(device="cuda").manual_seed(100 + idx)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    img = pipe_flux(prompt, height=H_img, width=W_img, num_inference_steps=4, guidance_scale=3.5, max_sequence_length=256, generator=gen).images[0]
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    arr = np.array(img)
                    if bk == "fa2":
                        ref_np = arr
                    rec["backends"][bk] = {
                        "e2e_s": round(dt, 3),
                        "dit_s": round(hook_state["dit_s"], 3),
                        "calls": hook_state["calls"],
                        "tenengrad": round(_tenengrad(arr), 2),
                        "psnr_vs_fa2": 99.0 if bk == "fa2" else _psnr(arr, ref_np),
                    }
                    flux_images[res_lbl][idx][bk] = img
                flux_res[res_lbl]["per_prompt"].append(rec)
                print(
                    f"  [FLUX {res_lbl} {pid:18s}] " +
                    " | ".join(f"{bk}={rec['backends'][bk]['dit_s']:.2f}s(PSNR={rec['backends'][bk]['psnr_vs_fa2']:.1f})" for bk in flux_backends),
                    flush=True,
                )
        F.scaled_dot_product_attention = orig_sdpa
        del pipe_flux
        gc.collect()
        torch.cuda.empty_cache()
        results["flux_mmdit_12b"] = flux_res
    except Exception as e:
        F.scaled_dot_product_attention = orig_sdpa
        print(f"FLUX MMDiT error: {e}", flush=True)
        results["flux_mmdit_12b"] = {"error": str(e)}

    # =========================================================================
    # 2. Stock Wan2.1-T2V-1.3B Complete Baselines (+ Sage2++ & Hybrid Sage2++/Sage3!)
    # =========================================================================
    print("\n=== 2. Stock Wan2.1-T2V-1.3B Complete Baselines (+ Sage2++ & Hybrid Sage2++/Sage3) ===", flush=True)
    wan_prompts = [
        ("tokyo_rain",   "A cinematic tracking shot of a neon-lit cyberpunk street in Tokyo during gentle rain, reflections shimmering on wet asphalt, photorealistic 35mm film."),
        ("snow_leopard", "A snow leopard walking silently along a snowy Himalayan mountain ridge in soft morning light, thick spotted fur rippling in the cold wind, telephoto wildlife documentary."),
        ("ocean_wave",   "A massive glassy turquoise ocean barrel curling in slow motion at sunrise, golden sunlight glowing through translucent water spray, crisp underwater housing shot."),
        ("violinist",    "Close-up cinematic shot of a classical violinist playing passionately on a dimly lit concert hall stage, warm spotlight illuminating rosin dust drifting in the air."),
    ]
    try:
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel

        wan13b_dir = "/cache/hf/Wan2.1-T2V-1.3B-Diffusers"
        wan14b_dir = "/cache/hf/Wan2.1-T2V-14B-Diffusers"
        transformer = WanTransformer3DModel.from_pretrained(wan13b_dir, subfolder="transformer", torch_dtype=torch.bfloat16)
        tokenizer = AutoTokenizer.from_pretrained(wan14b_dir, subfolder="tokenizer")
        text_encoder = UMT5EncoderModel.from_pretrained(wan14b_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16)
        vae = AutoencoderKLWan.from_pretrained(wan14b_dir, subfolder="vae", torch_dtype=torch.float32)
        scheduler = UniPCMultistepScheduler.from_pretrained(wan13b_dir, subfolder="scheduler")
        pipe_wan = WanPipeline(tokenizer=tokenizer, text_encoder=text_encoder, transformer=transformer, vae=vae, scheduler=scheduler).to("cuda")

        orig_wan_fwd = pipe_wan.transformer.forward
        def timed_wan_fwd(*args, **kwargs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = orig_wan_fwd(*args, **kwargs)
            torch.cuda.synchronize()
            hook_state["dit_s"] += time.perf_counter() - t0
            return out
        pipe_wan.transformer.forward = timed_wan_fwd

        F.scaled_dot_product_attention = patched_sdpa
        wan_backends = ["fa2", "open_vsqa_p16", "open_vsqa_p64", "sage2", "sage3", "hybrid_s2_s3"]

        def _step_cb(pipe, step_idx, timestep, callback_kwargs):
            hook_state["step_idx"] = step_idx + 1
            return callback_kwargs

        wan_res = {"model": "Wan2.1-T2V-1.3B-Diffusers (448x896x61, N=25,088, 20 steps, H=12, d=128)", "per_prompt": [], "backends_tested": wan_backends}
        for bk in wan_backends:
            hook_state["mode"] = bk
            hook_state["step_idx"] = 0
            hook_state["total_steps"] = 2
            gen = torch.Generator(device="cuda").manual_seed(1)
            _ = pipe_wan("warmup", height=448, width=896, num_frames=61, num_inference_steps=2, guidance_scale=5.0, generator=gen, callback_on_step_end=_step_cb).frames[0]
            torch.cuda.synchronize()

        for idx, (pid, prompt) in enumerate(wan_prompts):
            rec = {"id": pid, "prompt": prompt, "backends": {}}
            wan13_frames[idx] = {}
            ref_np = None
            for bk in wan_backends:
                hook_state["mode"] = bk
                hook_state["calls"] = 0
                hook_state["dit_s"] = 0.0
                hook_state["step_idx"] = 0
                hook_state["total_steps"] = 20
                gen = torch.Generator(device="cuda").manual_seed(42 + idx)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                vid = pipe_wan(
                    prompt, height=448, width=896, num_frames=61, num_inference_steps=20,
                    guidance_scale=5.0, generator=gen, callback_on_step_end=_step_cb,
                ).frames[0]
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                arr = (np.clip(np.asarray(vid), 0.0, 1.0) * 255.0).round().astype(np.uint8)
                if bk == "fa2":
                    ref_np = arr
                rec["backends"][bk] = {
                    "e2e_s": round(dt, 3),
                    "dit_s": round(hook_state["dit_s"], 3),
                    "calls": hook_state["calls"],
                    "tenengrad": round(_tenengrad(arr), 2),
                    "psnr_vs_fa2": 99.0 if bk == "fa2" else _psnr(arr, ref_np),
                }
                sids = np.linspace(0, len(arr) - 1, 8, dtype=int)
                wan13_frames[idx][bk] = [Image.fromarray(arr[i]) for i in sids]
            wan_res["per_prompt"].append(rec)
            print(
                f"  [Wan2.1-1.3B {pid:14s}] " +
                " | ".join(f"{bk}={rec['backends'][bk]['dit_s']:.2f}s(PSNR={rec['backends'][bk]['psnr_vs_fa2']:.1f})" for bk in wan_backends),
                flush=True,
            )
        F.scaled_dot_product_attention = orig_sdpa
        del pipe_wan
        gc.collect()
        torch.cuda.empty_cache()
        results["wan21_13b_complete"] = wan_res
    except Exception as e:
        F.scaled_dot_product_attention = orig_sdpa
        print(f"Wan2.1-1.3B error: {e}", flush=True)
        results["wan21_13b_complete"] = {"error": str(e)}

    # =========================================================================
    # SCORING: CLIP-L/14 + DINOv2 + Official LAION Aesthetic
    # =========================================================================
    clip_src = "/cache/hf/clip-vit-large-patch14" if os.path.exists("/cache/hf/clip-vit-large-patch14") else "openai/clip-vit-large-patch14"
    clip_l = CLIPModel.from_pretrained(clip_src, torch_dtype=torch.float32).to("cuda").eval()
    clip_l_proc = CLIPProcessor.from_pretrained(clip_src)

    dino_src = "/cache/hf/dinov2-base" if os.path.exists("/cache/hf/dinov2-base") else "facebook/dinov2-base"
    dino = AutoModel.from_pretrained(dino_src, torch_dtype=torch.float32).to("cuda").eval()
    dino_proc = AutoImageProcessor.from_pretrained(dino_src)

    aes_mlp = None
    aes_ckpt = "/cache/vbench_laion_aesthetic_l14.pth"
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

    def _feat(out):
        return out.float() if isinstance(out, torch.Tensor) else out.pooler_output.float()

    def _score_suite(records, img_store, is_video: bool):
        with torch.no_grad():
            for idx, rec in enumerate(records):
                t_in = clip_l_proc(text=[rec["prompt"]], return_tensors="pt", truncation=True, max_length=77).to("cuda")
                t_emb = F.normalize(_feat(clip_l.get_text_features(**t_in)), dim=-1)
                ref_feat = None
                bk_feats = {}
                ref_ten = rec["backends"]["fa2"]["tenengrad"]
                for bk, imgs_obj in img_store[idx].items():
                    imgs = imgs_obj if is_video else [imgs_obj]
                    li = clip_l_proc(images=imgs, return_tensors="pt").to("cuda")
                    lf = F.normalize(_feat(clip_l.get_image_features(**li)), dim=-1)
                    bk_feats[bk] = lf
                    if bk == "fa2":
                        ref_feat = lf
                    rec["backends"][bk]["clip_t2i"] = round((lf @ t_emb.T).mean().item() * 100.0, 3)
                    if aes_mlp is not None:
                        rec["backends"][bk]["laion_aesthetic"] = round(float(aes_mlp(lf).mean().item()), 4)
                    rec["backends"][bk]["ten_ratio_vs_fa2"] = round(rec["backends"][bk]["tenengrad"] / max(1e-8, ref_ten), 4)
                    if is_video:
                        di = dino_proc(images=imgs, return_tensors="pt").to("cuda")
                        df = F.normalize(dino(**di).last_hidden_state[:, 0].float(), dim=-1)
                        s_adj = (df[:-1] * df[1:]).sum(dim=-1)
                        s_anc = (df[0:1] * df[1:]).sum(dim=-1)
                        rec["backends"][bk]["dino_subj"] = round((0.5 * (s_adj + s_anc)).mean().item() * 100.0, 3)
                for bk, lf in bk_feats.items():
                    rec["backends"][bk]["clip_i2i_vs_fa2"] = round((lf * ref_feat).sum(dim=-1).mean().item() * 100.0, 3)

        summary = {}
        bks = list(records[0]["backends"].keys())
        fa2_e2e = np.mean([r["backends"]["fa2"]["e2e_s"] for r in records])
        fa2_dit = np.mean([r["backends"]["fa2"]["dit_s"] for r in records])
        for bk in bks:
            keys = [k for k in records[0]["backends"][bk].keys() if isinstance(records[0]["backends"][bk][k], (int, float))]
            summary[bk] = {k: round(float(np.mean([r["backends"][bk][k] for r in records])), 3) for k in keys}
            summary[bk]["e2e_speedup_vs_fa2"] = round(float(fa2_e2e / summary[bk]["e2e_s"]), 3)
            summary[bk]["dit_speedup_vs_fa2"] = round(float(fa2_dit / summary[bk]["dit_s"]), 3)
        return summary

    if "flux_mmdit_12b" in results and "1024x1024" in results["flux_mmdit_12b"]:
        for res_lbl in ("1024x1024", "2048x2048"):
            s = _score_suite(results["flux_mmdit_12b"][res_lbl]["per_prompt"], flux_images[res_lbl], is_video=False)
            results["flux_mmdit_12b"][res_lbl]["summary"] = s
            print(f"\n--- 12B FLUX MMDiT {res_lbl} SUMMARY ---", flush=True)
            for bk, v in s.items():
                print(f"  {bk:15s}: DiT={v['dit_s']:5.2f}s ({v['dit_speedup_vs_fa2']:.2f}x) | E2E={v['e2e_s']:5.2f}s | PSNR={v['psnr_vs_fa2']:5.2f} | I2I={v['clip_i2i_vs_fa2']:5.2f} | T2I={v['clip_t2i']:5.2f} | TenR={v['ten_ratio_vs_fa2']:.3f}", flush=True)

    if "wan21_13b_complete" in results and "per_prompt" in results["wan21_13b_complete"]:
        s = _score_suite(results["wan21_13b_complete"]["per_prompt"], wan13_frames, is_video=True)
        results["wan21_13b_complete"]["summary"] = s
        print("\n--- Wan2.1-T2V-1.3B (COMPLETE BASELINES) SUMMARY ---", flush=True)
        for bk, v in s.items():
            print(f"  {bk:15s}: DiT={v['dit_s']:5.2f}s ({v['dit_speedup_vs_fa2']:.2f}x) | E2E={v['e2e_s']:5.2f}s | PSNR={v['psnr_vs_fa2']:5.2f} | I2I={v['clip_i2i_vs_fa2']:5.2f} | T2I={v['clip_t2i']:5.2f} | DINO={v.get('dino_subj',0):5.2f} | TenR={v['ten_ratio_vs_fa2']:.3f}", flush=True)

    return results


@app.local_entrypoint()
def main():
    res = run_flux_and_wan13b.remote()
    out_path = ROOT / "docs" / "track_b_tier1_nonwan_e2e.json"
    existing = json.loads(out_path.read_text()) if out_path.exists() else {}
    existing.update(res)
    existing.pop("flux1_schnell", None)
    out_path.write_text(json.dumps(existing, indent=2))
    print(f"Merged FLUX-12B MMDiT + Wan2.1-1.3B Complete Baselines into {out_path}")
