"""
Phase 2: End-to-End Wan2.1-14B 4-Step Baseline + Simulated VSQA (Cube-Sparse + NVFP4) Quality Gate.

Runs on Modal RTX-PRO-6000 (Blackwell sm_120, 96GB VRAM, ~$3.03/hr -> ~$0.30-$0.60 for full smoke test).

What it measures & validates BEFORE writing custom CUDA:
1. Exact per-stage latency breakdown of Wan2.1-14B (4-step LightX2V LoRA, 77x768x1280 or 61x448x896):
   - Text encoding (UMT5)
   - DiT self-attention (attn1), cross-attention (attn2), FFN/linears, norms/overhead
   - Stock Wan 3D VAE vs TAEHV (taew2_1) decode latency
2. Quality Gate (same seed & prompt):
   - Dense BF16 reference
   - Simulated VSQA: cube-pooled (4x8x8 for 720p, 4x4x8 for 480p) top-k sparse attention
     + exact NVFP4 (E2M1, block-16 FP8 E4M3 scales) fake quantization on Q, K, V, P
     - Compares: raw NVFP4 vs K-channel mean-smoothed NVFP4 (free from cube pooling!)
     - Sweeps sparsity: 80%, 85%, 90%
     - Compares NVFP4 PV vs FP8 PV
   - Computes PSNR, frame cosine similarity, MAE vs dense BF16
   - Saves comparison contact sheet PNG + MP4 videos into Modal Volume `/cache/smoke_outputs/`

Usage:
  modal run modal_baseline_and_quality.py --model 14b --resolution 720p
  modal run modal_baseline_and_quality.py --model 1.3b --resolution 480p
"""

import modal

app = modal.App("stream-renders-itself-smoke")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)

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
    timeout=1200,
    volumes={"/cache": vol},
)
def run_smoke_test(
    model: str = "14b",
    resolution: str = "720p",
    steps: int = 4,
    seed: int = 42,
    prompt: str = (
        "A cinematic tracking shot of a neon-lit cyberpunk street in Tokyo during gentle rain, "
        "reflections shimmering on wet asphalt, a futuristic tram gliding past glowing shopfronts, "
        "photorealistic 35mm film."
    ),
    skip_quality_sweep: bool = False,
) -> dict:
    import glob
    import json
    import math
    import os
    import sys
    import time

    import imageio.v3 as iio
    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import AutoencoderKLWan, WanPipeline
    from diffusers.schedulers import UniPCMultistepScheduler

    # ------------------------------------------------------------------
    # 0. Geometry matching JetDiffusion Table 1 / Appendix A.10 exactly
    # ------------------------------------------------------------------
    if resolution == "720p":
        num_frames, height, width = 77, 768, 1280
        latent_t, latent_hp, latent_wp = 20, 48, 80
        cube_dims = (4, 8, 8)  # 300 cubes x 256 tokens = 76,800 tokens
    else:
        num_frames, height, width = 61, 448, 896
        latent_t, latent_hp, latent_wp = 16, 28, 56
        cube_dims = (4, 4, 8)  # 196 cubes x 128 tokens = 25,088 tokens

    expected_tokens = latent_t * latent_hp * latent_wp
    out_dir = f"/cache/smoke_outputs/{model}_{resolution}_{steps}step"
    os.makedirs(out_dir, exist_ok=True)

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs, "
          f"{props.total_memory / 1024**3:.1f} GB)")
    print(f"Config: model={model}, {num_frames}x{height}x{width}, N={expected_tokens}, "
          f"cubes={cube_dims}, steps={steps}, seed={seed}")

    # ------------------------------------------------------------------
    # 1. Exact NVFP4 (E2M1 + block-16 FP8 E4M3 scale) fake quantizer
    #    Compiled once on 2D (-1, 16) blocks for 10x faster simulation.
    # ------------------------------------------------------------------
    @torch.compile(dynamic=True)
    def _nvfp4_quant_blocks(blocks: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
        bf = blocks.float()
        blk_amax = bf.abs().amax(dim=-1, keepdim=True)
        blk_scale_fp32 = (blk_amax / (6.0 * global_scale)).clamp(min=1e-12, max=448.0)
        blk_scale_fp8 = blk_scale_fp32.to(torch.float8_e4m3fn).float()
        eff_scale = (blk_scale_fp8 * global_scale).clamp(min=1e-12)

        scaled = bf / eff_scale
        signs = torch.sign(scaled)
        a = scaled.abs().clamp(max=6.0)
        # Piecewise exact nearest E2M1 in {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
        q_abs = torch.where(
            a < 1.75,
            torch.round(a * 2.0) * 0.5,
            torch.where(
                a < 2.50,
                torch.full_like(a, 2.0),
                torch.where(
                    a < 3.50,
                    torch.full_like(a, 3.0),
                    torch.where(a < 5.00, torch.full_like(a, 4.0), torch.full_like(a, 6.0)),
                ),
            ),
        )
        return (signs * q_abs * eff_scale).to(blocks.dtype)

    def nvfp4_fake_quant(x: torch.Tensor, block_size: int = 16) -> torch.Tensor:
        """Simulates NVIDIA NVFP4 (E2M1 values, per-16-elem FP8 E4M3 scale + global FP32 scale)."""
        orig_shape = x.shape
        assert orig_shape[-1] % block_size == 0
        amax_global = x.abs().amax().float().clamp(min=1e-12)
        global_scale = amax_global / (6.0 * 448.0)
        blocks = x.reshape(-1, block_size)
        return _nvfp4_quant_blocks(blocks, global_scale).view(orig_shape)

    @torch.compile(dynamic=True)
    def fp8_fake_quant(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = amax / 448.0
        q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        return (q * scale).to(x.dtype)

    # ------------------------------------------------------------------
    # 2. Exact VSQA Block-Sparse + NVFP4 Simulator (memory-safe chunked)
    # ------------------------------------------------------------------
    def vsqa_sim_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sparsity: float = 0.90,
        smooth_k: bool = True,
        pv_mode: str = "nvfp4",  # "nvfp4" | "fp8" | "bf16"
        quant_qk: bool = True,
        coarse_alpha: float = 0.0,  # 0.0 = pure fine branch; >0 adds residual coarse cube output
    ) -> torch.Tensor:
        """
        q, k, v: (B, H, N, D) where N = latent_t * latent_hp * latent_wp.
        Reshapes into 3D spatiotemporal cubes, routes top-k cubes via pooled Q/K,
        and computes fine attention in simulated NVFP4 without materializing N x N.
        """
        B, H, N, D = q.shape
        ct, ch, cw = cube_dims
        nt, nh, nw = latent_t // ct, latent_hp // ch, latent_wp // cw
        num_cubes = nt * nh * nw
        cube_size = ct * ch * cw
        assert N == num_cubes * cube_size

        def to_cubes(x):
            # (B, H, T, Hp, Wp, D) -> (B, H, nt, nh, nw, ct, ch, cw, D) -> (B, H, num_cubes, cube_size, D)
            return (
                x.view(B, H, nt, ct, nh, ch, nw, cw, D)
                .permute(0, 1, 2, 4, 6, 3, 5, 7, 8)
                .contiguous()
                .view(B, H, num_cubes, cube_size, D)
            )

        def from_cubes(x):
            return (
                x.view(B, H, nt, nh, nw, ct, ch, cw, D)
                .permute(0, 1, 2, 5, 3, 6, 4, 7, 8)
                .contiguous()
                .view(B, H, N, D)
            )

        q_c = to_cubes(q)
        k_c = to_cubes(k)
        v_c = to_cubes(v)

        # Cube pooling in high precision for routing
        q_pool = q_c.float().mean(dim=3)  # (B, H, num_cubes, D)
        k_pool = k_c.float().mean(dim=3)
        v_pool = v_c.float().mean(dim=3)

        # Free K-channel mean smoothing derived directly from already-pooled k_pool!
        if smooth_k:
            k_mean = k_pool.mean(dim=2, keepdim=True).unsqueeze(3).to(k_c.dtype)  # (B, H, 1, 1, D)
            k_c_for_quant = k_c - k_mean
            k_pool_for_route = k_pool - k_pool.mean(dim=2, keepdim=True)
        else:
            k_c_for_quant = k_c
            k_pool_for_route = k_pool

        scale = 1.0 / math.sqrt(D)
        coarse_scores = torch.matmul(q_pool, k_pool_for_route.transpose(-2, -1)) * scale
        topk = max(1, math.ceil((1.0 - sparsity) * num_cubes))
        _, topk_idx = torch.topk(coarse_scores, k=topk, dim=-1)  # (B, H, num_cubes, topk)

        if coarse_alpha > 0.0:
            coarse_probs = torch.softmax(coarse_scores, dim=-1)
            o_coarse = torch.matmul(coarse_probs, v_pool).to(q.dtype)  # (B, H, num_cubes, D)
        else:
            o_coarse = None

        # Fake-quantize Q, K, V in cube layout
        q_q = nvfp4_fake_quant(q_c) if quant_qk else q_c
        k_q = nvfp4_fake_quant(k_c_for_quant) if quant_qk else k_c_for_quant
        if pv_mode == "nvfp4":
            v_q = nvfp4_fake_quant(v_c)
        elif pv_mode == "fp8":
            v_q = fp8_fake_quant(v_c)
        else:
            v_q = v_c

        # Chunk over heads to stay well inside VRAM even at 76,800 tokens
        out_c = torch.empty_like(q_c)
        head_chunk = 4 if N > 40000 else 12
        for h0 in range(0, H, head_chunk):
            h1 = min(H, h0 + head_chunk)
            hc = h1 - h0
            qh = q_q[:, h0:h1]           # (B, hc, num_cubes, cube_size, D)
            kh = k_q[:, h0:h1]
            vh = v_q[:, h0:h1]
            idxh = topk_idx[:, h0:h1]    # (B, hc, num_cubes, topk)

            # Process query cubes in chunks of 30 to keep peak memory tiny
            q_chunk = 30
            for c0 in range(0, num_cubes, q_chunk):
                c1 = min(num_cubes, c0 + q_chunk)
                cc = c1 - c0
                # Gather selected K/V cubes: (B, hc, cc, topk, cube_size, D)
                sel = idxh[:, :, c0:c1]  # (B, hc, cc, topk)
                flat_sel = sel.reshape(B, hc, cc * topk)
                gather_idx = flat_sel.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, cube_size, D)
                k_sel = torch.gather(kh, 2, gather_idx).view(B, hc, cc, topk * cube_size, D)
                v_sel = torch.gather(vh, 2, gather_idx).view(B, hc, cc, topk * cube_size, D)

                q_blk = qh[:, :, c0:c1]  # (B, hc, cc, cube_size, D)
                # Tensor Core BF16 matmul (operands already E2M1-quantized -> exact product!)
                logits = torch.matmul(q_blk, k_sel.transpose(-2, -1)).float() * scale
                probs = torch.softmax(logits, dim=-1).to(q.dtype)

                if pv_mode == "nvfp4":
                    probs_q = nvfp4_fake_quant(probs)
                elif pv_mode == "fp8":
                    probs_q = fp8_fake_quant(probs)
                else:
                    probs_q = probs

                out_blk = torch.matmul(probs_q, v_sel)
                out_c[:, h0:h1, c0:c1] = out_blk

        if o_coarse is not None:
            out_c = out_c + coarse_alpha * o_coarse.unsqueeze(3)

        return from_cubes(out_c)

    # ------------------------------------------------------------------
    # 3. Load Cached Wan2.1 Pipeline + LightX2V 4-Step LoRA + TAEHV
    # ------------------------------------------------------------------
    model_dir = (
        "/cache/hf/Wan2.1-T2V-1.3B-Diffusers"
        if model == "1.3b"
        else "/cache/hf/Wan2.1-T2V-14B-Diffusers"
    )
    assert os.path.exists(model_dir), f"Cached model not found at {model_dir}. Run modal_cache_weights.py first!"

    t0 = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(model_dir, vae=vae, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    print(f"Loaded {model_dir} to GPU in {time.perf_counter() - t0:.1f}s")

    lora_loaded = None
    if model == "14b" and steps <= 8:
        lora_files = glob.glob("/cache/loras/**/*.safetensors", recursive=True)
        if lora_files:
            lora_path = next((p for p in lora_files if "rank64" in p), lora_files[0])
            print(f"Loading & fusing 4-step distilled LoRA: {lora_path}")
            pipe.load_lora_weights(
                os.path.dirname(lora_path),
                weight_name=os.path.basename(lora_path),
                adapter_name="lightx2v_distill",
            )
            pipe.set_adapters(["lightx2v_distill"], adapter_weights=[1.0])
            pipe.fuse_lora()
            pipe.unload_lora_weights()
            lora_loaded = os.path.basename(lora_path)
            # LightX2V recommends flow shift 5.0 and guidance_scale=1.0
            pipe.scheduler = UniPCMultistepScheduler.from_config(
                pipe.scheduler.config, flow_shift=5.0
            )
        else:
            print("WARNING: No 4-step LoRA found in /cache/loras; running base weights!")

    # Load TAEHV (taew2_1) for side-by-side VAE timing & quality comparison
    sys.path.insert(0, "/cache/taehv")
    from taehv import TAEHV
    taehv = TAEHV("/cache/taehv/taew2_1.pth").to(device="cuda", dtype=torch.bfloat16).eval()

    def decode_taehv(latents_ncthw: torch.Tensor) -> np.ndarray:
        """Decode Diffusers Wan latents (unnormalized) with TAEHV."""
        lf = latents_ncthw.float()
        latents_mean = (
            torch.tensor(pipe.vae.config.latents_mean, device=lf.device, dtype=torch.float32)
            .view(1, pipe.vae.config.z_dim, 1, 1, 1)
        )
        latents_std = (
            torch.tensor(pipe.vae.config.latents_std, device=lf.device, dtype=torch.float32)
            .view(1, pipe.vae.config.z_dim, 1, 1, 1)
        )
        denorm = lf * latents_std + latents_mean
        with torch.no_grad():
            frames_ntchw = taehv.decode_video(denorm.transpose(1, 2).to(torch.bfloat16), parallel=False)
        frames = frames_ntchw[0].clamp(0, 1).permute(0, 2, 3, 1).float().cpu().numpy()
        return (frames * 255.0).round().astype(np.uint8)

    def decode_wan_vae(latents_ncthw: torch.Tensor) -> np.ndarray:
        lf = latents_ncthw.float()
        latents_mean = (
            torch.tensor(pipe.vae.config.latents_mean, device=lf.device, dtype=torch.float32)
            .view(1, pipe.vae.config.z_dim, 1, 1, 1)
        )
        latents_std = (
            torch.tensor(pipe.vae.config.latents_std, device=lf.device, dtype=torch.float32)
            .view(1, pipe.vae.config.z_dim, 1, 1, 1)
        )
        denorm = (lf * latents_std + latents_mean).to(pipe.vae.dtype)
        with torch.no_grad():
            video = pipe.vae.decode(denorm, return_dict=False)[0]
        frames = ((video[0].float() * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 3, 0).cpu().numpy())
        return (frames * 255.0).round().astype(np.uint8)

    # ------------------------------------------------------------------
    # 4. Stage-Level Profiling Hooks on WanTransformer3DModel
    # ------------------------------------------------------------------
    timings = {"attn1_ms": 0.0, "attn2_ms": 0.0, "ffn_ms": 0.0, "dit_total_ms": 0.0}
    hook_state = {"mode": "dense", "sparsity": 0.90, "smooth_k": True, "pv_mode": "nvfp4", "vsqa_calls": 0}
    orig_sdpa = F.scaled_dot_product_attention

    def make_timer_hooks(key: str):
        ev_store = {}
        def pre(mod, inp):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            ev_store[id(mod)] = ev
        def post(mod, inp, out):
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_end.record()
            torch.cuda.synchronize()
            timings[key] += ev_store[id(mod)].elapsed_time(ev_end)
        return pre, post

    # Intercept SDPA inside attn1 only when mode == "vsqa"
    in_attn1 = {"flag": False}

    def patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
        if in_attn1["flag"] and hook_state["mode"] == "vsqa":
            # Verify layout: Diffusers SDPA uses (B, H, N, D)
            if query.shape[2] == expected_tokens:
                hook_state["vsqa_calls"] += 1
                return vsqa_sim_attention(
                    query, key, value,
                    sparsity=hook_state["sparsity"],
                    smooth_k=hook_state["smooth_k"],
                    pv_mode=hook_state["pv_mode"],
                )
        return orig_sdpa(
            query, key, value,
            attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs
        )

    F.scaled_dot_product_attention = patched_sdpa

    # Also patch diffusers attention_dispatch AND transformer_wan direct import if present
    try:
        import diffusers.models.attention_dispatch as attn_disp
        import diffusers.models.transformers.transformer_wan as twan
        orig_dispatch = attn_disp.dispatch_attention_fn

        def patched_dispatch(query, key, value, *args, **kwargs):
            if in_attn1["flag"] and hook_state["mode"] == "vsqa":
                # dispatch_attention_fn receives (B, N, H, D)
                if query.shape[1] == expected_tokens:
                    hook_state["vsqa_calls"] += 1
                    q_bhnd = query.transpose(1, 2).contiguous()
                    k_bhnd = key.transpose(1, 2).contiguous()
                    v_bhnd = value.transpose(1, 2).contiguous()
                    out = vsqa_sim_attention(
                        q_bhnd, k_bhnd, v_bhnd,
                        sparsity=hook_state["sparsity"],
                        smooth_k=hook_state["smooth_k"],
                        pv_mode=hook_state["pv_mode"],
                    )
                    return out.transpose(1, 2).contiguous()
            return orig_dispatch(query, key, value, *args, **kwargs)

        attn_disp.dispatch_attention_fn = patched_dispatch
        if hasattr(twan, "dispatch_attention_fn"):
            twan.dispatch_attention_fn = patched_dispatch
            print("Patched transformer_wan.dispatch_attention_fn + attention_dispatch")
        else:
            print("Patched diffusers.models.attention_dispatch.dispatch_attention_fn")
    except Exception as e:
        print(f"Using F.scaled_dot_product_attention patch ({e})")

    handles = []
    for blk in pipe.transformer.blocks:
        def _attn1_pre(m, i):
            in_attn1["flag"] = True
        def _attn1_post(m, i, o):
            in_attn1["flag"] = False
        handles.append(blk.attn1.register_forward_pre_hook(_attn1_pre))
        handles.append(blk.attn1.register_forward_hook(_attn1_post))

    # ------------------------------------------------------------------
    # 5. Run Dense Baseline with Exact Stage Profiling
    # ------------------------------------------------------------------
    guidance_scale = 1.0 if lora_loaded else 5.0
    negative_prompt = "" if lora_loaded else "blurry, low quality, deformed, static"

    def run_latents(mode: str, profile_stages: bool = False, **vsqa_kwargs):
        hook_state["mode"] = mode
        hook_state["vsqa_calls"] = 0
        for k, v in vsqa_kwargs.items():
            hook_state[k] = v

        prof_handles = []
        if profile_stages:
            for k in timings:
                timings[k] = 0.0
            for blk in pipe.transformer.blocks:
                p1, q1 = make_timer_hooks("attn1_ms")
                p2, q2 = make_timer_hooks("attn2_ms")
                pf, qf = make_timer_hooks("ffn_ms")
                prof_handles.append(blk.attn1.register_forward_pre_hook(p1))
                prof_handles.append(blk.attn1.register_forward_hook(q1))
                prof_handles.append(blk.attn2.register_forward_pre_hook(p2))
                prof_handles.append(blk.attn2.register_forward_hook(q2))
                prof_handles.append(blk.ffn.register_forward_pre_hook(pf))
                prof_handles.append(blk.ffn.register_forward_hook(qf))

        gen = torch.Generator(device="cuda").manual_seed(seed)
        torch.cuda.synchronize()
        t_start = time.perf_counter()

        # Measure text encoding separately
        with torch.no_grad():
            prompt_embeds, neg_embeds = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt if guidance_scale > 1.0 else None,
                do_classifier_free_guidance=(guidance_scale > 1.0),
                device="cuda",
                dtype=torch.bfloat16,
            )
        torch.cuda.synchronize()
        t_text = time.perf_counter() - t_start

        t_dit_start = time.perf_counter()
        with torch.no_grad():
            out = pipe(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=neg_embeds if guidance_scale > 1.0 else None,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=gen,
                output_type="latent",
            )
        torch.cuda.synchronize()
        t_dit = time.perf_counter() - t_dit_start

        for h in prof_handles:
            h.remove()

        num_blocks = len(pipe.transformer.blocks)
        expected_calls = num_blocks * steps * (2 if guidance_scale > 1.0 else 1)
        if mode == "vsqa":
            assert hook_state["vsqa_calls"] == expected_calls, (
                f"VSQA hook fired {hook_state['vsqa_calls']} times, expected {expected_calls}!"
            )
        return out.frames, t_text, t_dit

    # Warmup 1 step-less / quick check? No, run dense baseline directly (with sync hooks for breakdown,
    # then a clean unhooked timing run for exact wall-clock DiT latency).
    print("\n--- Running Dense BF16 Baseline (clean wall-clock timing) ---")
    latents_dense, t_text_s, t_dit_clean_s = run_latents("dense", profile_stages=False)
    print(f"Text encode: {t_text_s:.3f} s | DiT total ({steps} steps): {t_dit_clean_s:.3f} s "
          f"({t_dit_clean_s / steps:.3f} s/step)")

    print("\n--- Running Dense BF16 Stage Breakdown ---")
    _, _, t_dit_prof_s = run_latents("dense", profile_stages=True)
    num_blocks = len(pipe.transformer.blocks)
    nfe = steps * (2 if guidance_scale > 1.0 else 1)
    attn1_per_call = timings["attn1_ms"] / (num_blocks * nfe)
    attn2_per_call = timings["attn2_ms"] / (num_blocks * nfe)
    ffn_per_call = timings["ffn_ms"] / (num_blocks * nfe)
    other_ms = max(0.0, t_dit_clean_s * 1000.0 - (timings["attn1_ms"] + timings["attn2_ms"] + timings["ffn_ms"]))

    print(f"  Self-Attention (attn1):  {timings['attn1_ms']/1000:6.3f} s total  ({attn1_per_call:6.2f} ms/call)")
    print(f"  Cross-Attention (attn2): {timings['attn2_ms']/1000:6.3f} s total  ({attn2_per_call:6.2f} ms/call)")
    print(f"  FFN (linears + act):     {timings['ffn_ms']/1000:6.3f} s total  ({ffn_per_call:6.2f} ms/call)")
    print(f"  Other (AdaLN/Norm/misc): {other_ms/1000:6.3f} s total")

    # Compare Stock Wan VAE vs TAEHV decode
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    frames_dense_wan = decode_wan_vae(latents_dense)
    torch.cuda.synchronize()
    t_vae_wan = time.perf_counter() - t0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    frames_dense_taehv = decode_taehv(latents_dense)
    torch.cuda.synchronize()
    t_vae_taehv = time.perf_counter() - t0

    print(f"  Wan 3D VAE decode:       {t_vae_wan:.3f} s")
    print(f"  TAEHV (taew2_1) decode:  {t_vae_taehv:.3f} s  ({t_vae_wan / max(t_vae_taehv, 1e-4):.1f}x faster)")

    iio.imwrite(f"{out_dir}/dense_bf16_wanvae.mp4", frames_dense_wan, fps=16)
    iio.imwrite(f"{out_dir}/dense_bf16_taehv.mp4", frames_dense_taehv, fps=16)

    def frame_metrics(ref_u8: np.ndarray, test_u8: np.ndarray) -> dict:
        # Match frame counts if TAEHV drops/trims first frames slightly
        n = min(len(ref_u8), len(test_u8))
        r = ref_u8[:n].astype(np.float32) / 255.0
        t = test_u8[:n].astype(np.float32) / 255.0
        mse = float(np.mean((r - t) ** 2))
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))
        mae = float(np.mean(np.abs(r - t)))
        cos = float(np.sum(r * t) / (np.linalg.norm(r) * np.linalg.norm(t) + 1e-10))
        return {"psnr_db": round(psnr, 2), "mae": round(mae, 4), "cosine": round(cos, 4)}

    vae_vs_taehv = frame_metrics(frames_dense_wan, frames_dense_taehv)
    print(f"  TAEHV vs Wan VAE fidelity: {vae_vs_taehv}")

    # ------------------------------------------------------------------
    # 6. Training-Free VSQA (Cube-Sparse + NVFP4) Quality Gate Sweep
    # ------------------------------------------------------------------
    quality_results = {}
    contact_rows = [("Dense BF16 (TAEHV)", frames_dense_taehv)]

    if not skip_quality_sweep:
        sweep = [
            ("sparse85_nvfp4_raw",     dict(sparsity=0.85, smooth_k=False, pv_mode="nvfp4")),
            ("sparse85_nvfp4_ksmooth", dict(sparsity=0.85, smooth_k=True,  pv_mode="nvfp4")),
            ("sparse90_nvfp4_ksmooth", dict(sparsity=0.90, smooth_k=True,  pv_mode="nvfp4")),
            ("sparse90_fp4qk_fp8pv",   dict(sparsity=0.90, smooth_k=True,  pv_mode="fp8")),
        ]
        for tag, cfg in sweep:
            print(f"\n--- Quality Gate: {tag} ({cfg}) ---")
            lat, _, sim_s = run_latents("vsqa", profile_stages=False, **cfg)
            frames_t = decode_taehv(lat)
            iio.imwrite(f"{out_dir}/{tag}.mp4", frames_t, fps=16)

            lat_cos = float(
                F.cosine_similarity(lat.float().flatten(), latents_dense.float().flatten(), dim=0).item()
            )
            m = frame_metrics(frames_dense_taehv, frames_t)
            m["latent_cosine"] = round(lat_cos, 4)
            m["sim_wall_s"] = round(sim_s, 1)
            quality_results[tag] = m
            contact_rows.append((f"{tag} (PSNR {m['psnr_db']}dB)", frames_t))
            print(f"  Metrics vs Dense BF16: {m}")

        # Build a clean 4-frame contact sheet PNG for visual inspection!
        sample_idxs = [0, len(frames_dense_taehv) // 3, (2 * len(frames_dense_taehv)) // 3, len(frames_dense_taehv) - 1]
        tw, th = 320, 192
        pad_top = 28
        grid = Image.new("RGB", (tw * len(sample_idxs), (th + pad_top) * len(contact_rows)), (20, 20, 24))
        draw = ImageDraw.Draw(grid)
        for row_i, (label, vid) in enumerate(contact_rows):
            y0 = row_i * (th + pad_top)
            draw.text((8, y0 + 6), label, fill=(240, 240, 245))
            for col_i, fidx in enumerate(sample_idxs):
                fidx = min(fidx, len(vid) - 1)
                im = Image.fromarray(vid[fidx]).resize((tw, th), Image.Resampling.BILINEAR)
                grid.paste(im, (col_i * tw, y0 + pad_top))
        sheet_path = f"{out_dir}/quality_contact_sheet.png"
        grid.save(sheet_path)
        print(f"\nSaved visual contact sheet: {sheet_path}")

    summary = {
        "gpu": props.name,
        "arch": f"sm_{props.major}{props.minor}",
        "model": model,
        "lora": lora_loaded,
        "geometry": f"{num_frames}x{height}x{width}",
        "tokens": expected_tokens,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "baseline_timings_s": {
            "text_encode_s": round(t_text_s, 3),
            "dit_total_s": round(t_dit_clean_s, 3),
            "dit_per_step_s": round(t_dit_clean_s / steps, 3),
            "attn1_total_s": round(timings["attn1_ms"] / 1000.0, 3),
            "attn1_per_call_ms": round(attn1_per_call, 2),
            "attn2_total_s": round(timings["attn2_ms"] / 1000.0, 3),
            "ffn_total_s": round(timings["ffn_ms"] / 1000.0, 3),
            "other_dit_s": round(other_ms / 1000.0, 3),
            "wan_vae_s": round(t_vae_wan, 3),
            "taehv_s": round(t_vae_taehv, 3),
            "e2e_wan_vae_s": round(t_text_s + t_dit_clean_s + t_vae_wan, 3),
            "e2e_taehv_s": round(t_text_s + t_dit_clean_s + t_vae_taehv, 3),
        },
        "taehv_vs_wan_vae": vae_vs_taehv,
        "vsqa_quality_gate": quality_results,
        "output_dir": out_dir,
    }

    with open(f"{out_dir}/smoke_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    vol.commit()

    print("\nSMOKE_SUMMARY_START")
    print(json.dumps(summary, indent=2))
    print("SMOKE_SUMMARY_END")
    return summary


@app.local_entrypoint()
def main(
    model: str = "14b",
    resolution: str = "720p",
    steps: int = 4,
    seed: int = 42,
    skip_quality_sweep: bool = False,
):
    run_smoke_test.remote(
        model=model,
        resolution=resolution,
        steps=steps,
        seed=seed,
        skip_quality_sweep=skip_quality_sweep,
    )
