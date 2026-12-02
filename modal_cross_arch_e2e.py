"""
Track B — Second Full Model End-to-End Verification (Stock HuggingFace diffusers Wan2.1-T2V-1.3B):
Proves ZERO-KERNEL-EDIT, ZERO-SHOT (training-free!) transfer of Open-VSQA to a completely different:
  - Model size: 1.3B dense single-stage DiT (vs 14B Dual-Expert MoE)
  - Geometry: H=12 heads, D=1536, 30 layers (vs H=40, D=5120, 40 layers)
  - Weight precision: stock BF16 (vs NVFP4 quantized)
  - Framework: stock HuggingFace diffusers `WanPipeline` (vs custom C++ LightWan2.2 engine)
  - Training regime: un-finetuned stock Wan2.1-T2V-1.3B (NO SLA sparse finetuning!)

Compares drop-in attention processors on identical 448x896 61-frame (N=25,088) 20-step UniPC CFG videos:
  1. Stock BF16 FlashAttention-2 (reference)
  2. Official SageAttention3 (Blackwell FP4 dense drop-in)
  3. Open-VSQA v6 Dense (0% sparse, Smooth-K/V + Per-16 P NVFP4 drop-in)
  4. Triton 3.9 BF16 Block-Sparse SLA (75% sparse, zero-shot)
  5. Open-VSQA v6 Sparse (75% sparse, Smooth-K/V + Per-16 P NVFP4 drop-in, zero-shot)
  6. Open-VSQA v6 Sparse (85% sparse, Smooth-K/V + Per-16 P NVFP4 drop-in, zero-shot)
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import modal

app = modal.App("open-vsqa-cross-arch-e2e")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

# Matched CUDA 12.8 toolkit + PyTorch cu128 runtime (shared image with modal_sage3_bench.py!)
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("git", "ninja-build", "build-essential", "ffmpeg")
    .pip_install(
        "torch",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "numpy",
        "diffusers>=0.33.0",
        "transformers>=4.49.0",
        "accelerate",
        "peft",
        "safetensors",
        "sentencepiece",
        "ftfy",
        "imageio[ffmpeg]",
        "pillow",
        "einops",
        "packaging",
    )
    .add_local_file(ROOT / "kernels" / "vsqa_sm120.cu", "/app/kernels/vsqa_sm120.cu")
    .add_local_file(ROOT / "engine" / "lightwan22_engine.py", "/app/engine/lightwan22_engine.py")
    .add_local_file(ROOT / "engine" / "turbodiffusion_engine.py", "/app/engine/turbodiffusion_engine.py")
)


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=2400,
    volumes={"/cache": vol},
)
def run_wan13b_cross_arch():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.cpp_extension import load
    from diffusers import WanPipeline, WanTransformer3DModel
    from diffusers.models.transformers.transformer_wan import _get_qkv_projections, _get_added_kv_projections
    from transformers import AutoTokenizer, UMT5EncoderModel, CLIPModel, CLIPProcessor, AutoImageProcessor, AutoModel

    sys.path.insert(0, "/app")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.multi_processor_count} SMs) | Torch {torch.__version__}", flush=True)

    # 1. Load cached cu128 Open-VSQA extension
    bdir = "/cache/compiled_sm120_cu128/open_vsqa_cu128"
    os.makedirs(bdir, exist_ok=True)
    cu_dst = os.path.join(bdir, "open_vsqa_cu128.cu")
    src = open("/app/kernels/vsqa_sm120.cu").read()
    if not os.path.exists(cu_dst) or open(cu_dst).read() != src:
        with open(cu_dst, "w") as f:
            f.write(src)
    vsqa_mod = load(
        name="open_vsqa_cu128", sources=[cu_dst],
        extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
        build_directory=bdir, verbose=False,
    )

    # 2. Install cached cu128 SageAttention3 wheel if available
    sage3_fn = None
    wheel_cache = "/cache/sage3_wheels_py312_cu128"
    if os.path.isdir(wheel_cache):
        whls = [f for f in os.listdir(wheel_cache) if f.endswith(".whl")]
        if whls:
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", os.path.join(wheel_cache, whls[0])], check=True)
            from sageattn3 import sageattn3_blackwell
            sage3_fn = sageattn3_blackwell
            print(f"Loaded cached SageAttention3 from {whls[0]}", flush=True)

    from engine.turbodiffusion_engine import _sla_attn_fwd, warmup_sla_triton_kernels
    warmup_sla_triton_kernels("cuda")

    # 3. Load stock Wan2.1-T2V-1.3B-Diffusers transformer (reusing cached UMT5-XXL + VAE from 14B!)
    wan13b_dir = "/cache/hf/Wan2.1-T2V-1.3B-Diffusers"
    wan14b_dir = "/cache/hf/Wan2.1-T2V-14B-Diffusers"
    if not os.path.exists(os.path.join(wan13b_dir, "transformer", "config.json")):
        print("Downloading Wan-AI/Wan2.1-T2V-1.3B-Diffusers transformer (~2.8 GB)...", flush=True)
        from huggingface_hub import snapshot_download
        snapshot_download(
            "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            local_dir=wan13b_dir,
            allow_patterns=["transformer/*", "scheduler/*", "model_index.json"],
        )
        vol.commit()

    print("Loading Wan2.1-T2V-1.3B pipeline (BF16)...", flush=True)
    transformer = WanTransformer3DModel.from_pretrained(
        wan13b_dir, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    tokenizer = AutoTokenizer.from_pretrained(wan14b_dir, subfolder="tokenizer")
    text_encoder = UMT5EncoderModel.from_pretrained(
        wan14b_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16
    )
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler
    vae = AutoencoderKLWan.from_pretrained(wan14b_dir, subfolder="vae", torch_dtype=torch.float32)
    scheduler = UniPCMultistepScheduler.from_pretrained(wan13b_dir, subfolder="scheduler")

    pipe = WanPipeline(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        scheduler=scheduler,
    ).to("cuda")
    print(
        f"Wan2.1-T2V-1.3B ready: layers={len(pipe.transformer.blocks)}, "
        f"heads={pipe.transformer.config.num_attention_heads}, head_dim={pipe.transformer.config.attention_head_dim}",
        flush=True,
    )

    # 4. Drop-in Diffusers Wan Attention Processor supporting FA2 / Sage3 / Triton-SLA / Open-VSQA
    class CrossArchAttnProcessor:
        def __init__(self, mode: str = "fa2", sparsity: float = 0.0, timer_list: list = None):
            self.mode = mode
            self.sparsity = sparsity
            self.timer_list = timer_list

        def __call__(
            self,
            attn,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor = None,
            attention_mask: torch.Tensor = None,
            rotary_emb=None,
        ) -> torch.Tensor:
            # Handle both self-attention and cross-attention (only override self-attention!)
            is_cross = encoder_hidden_states is not None
            if is_cross:
                # Default diffusers cross-attention path
                query = attn.to_q(hidden_states)
                key = attn.to_k(encoder_hidden_states)
                value = attn.to_v(encoder_hidden_states)
                if attn.norm_q is not None:
                    query = attn.norm_q(query)
                if attn.norm_k is not None:
                    key = attn.norm_k(key)
                query = query.unflatten(2, (attn.heads, -1)).transpose(1, 2)
                key = key.unflatten(2, (attn.heads, -1)).transpose(1, 2)
                value = value.unflatten(2, (attn.heads, -1)).transpose(1, 2)
                hidden_states = F.scaled_dot_product_attention(
                    query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
                )
                hidden_states = hidden_states.transpose(1, 2).flatten(2, 3).type_as(query)
                hidden_states = attn.to_out[0](hidden_states)
                hidden_states = attn.to_out[1](hidden_states)
                return hidden_states

            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
            if attn.norm_q is not None:
                query = attn.norm_q(query)
            if attn.norm_k is not None:
                key = attn.norm_k(key)

            query = query.unflatten(2, (attn.heads, -1))
            key = key.unflatten(2, (attn.heads, -1))
            value = value.unflatten(2, (attn.heads, -1))

            if rotary_emb is not None:
                def apply_rotary_emb(x, freqs_cos, freqs_sin):
                    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
                    cos = freqs_cos[..., 0::2]
                    sin = freqs_sin[..., 1::2]
                    out = torch.empty_like(x)
                    out[..., 0::2] = x1 * cos - x2 * sin
                    out[..., 1::2] = x1 * sin + x2 * cos
                    return out.type_as(x)
                # diffusers >= 0.33 passes (freqs_cos, freqs_sin) or complex rotary_emb
                if isinstance(rotary_emb, tuple) and len(rotary_emb) == 2:
                    query = apply_rotary_emb(query, rotary_emb[0], rotary_emb[1])
                    key = apply_rotary_emb(key, rotary_emb[0], rotary_emb[1])
                else:
                    # Complex tensor path in older diffusers Wan
                    q_c = torch.view_as_complex(query.float().reshape(*query.shape[:-1], -1, 2))
                    k_c = torch.view_as_complex(key.float().reshape(*key.shape[:-1], -1, 2))
                    query = torch.view_as_real(q_c * rotary_emb).flatten(3).type_as(query)
                    key = torch.view_as_real(k_c * rotary_emb).flatten(3).type_as(key)

            # [B, H, N, D]
            q_h = query.transpose(1, 2).contiguous()
            k_h = key.transpose(1, 2).contiguous()
            v_h = value.transpose(1, 2).contiguous()
            B, H, N, D = q_h.shape
            sm_scale = D ** -0.5

            ev0 = torch.cuda.Event(enable_timing=True) if self.timer_list is not None else None
            if ev0 is not None:
                ev0.record()

            if self.mode == "fa2":
                out_h = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=False)
            elif self.mode == "sage3":
                out_h = sage3_fn(q_h, k_h, v_h, is_causal=False)
            elif self.mode == "triton_sla":
                num_q128 = N // 128
                num_k64 = N // 64
                topk_k64 = max(1, min(num_k64, int(round((1.0 - self.sparsity) * num_k64))))
                q_pool = q_h.view(B * H, num_q128, 128, D).mean(dim=2)
                k_pool = k_h.view(B * H, num_k64, 64, D).mean(dim=2)
                k_pool_c = k_pool - k_pool.mean(dim=1, keepdim=True)
                _, topk_idx = torch.topk(torch.bmm(q_pool, k_pool_c.transpose(-2, -1)), k=topk_k64, dim=-1, sorted=False)
                lut = topk_idx.to(torch.int32).view(B, H, num_q128, topk_k64).contiguous()
                out_h = torch.empty_like(q_h)
                _sla_attn_fwd[(num_q128, B * H)](
                    q_h, k_h, v_h, sm_scale, topk_k64, lut, out_h,
                    L=N, M_BLOCKS=num_q128, D=D, BLOCK_M=128, BLOCK_N=64,
                    num_warps=8, num_stages=3,
                )
            elif self.mode == "open_vsqa":
                num_q128 = N // 128
                num_k64 = N // 64
                topk_k64 = max(1, min(num_k64, int(round((1.0 - self.sparsity) * num_k64))))
                q_c = q_h.view(B * H, num_k64, 64, D).contiguous()
                k_s = (k_h - k_h.mean(dim=2, keepdim=True)).view(B * H, num_k64, 64, D).contiguous()
                v_mean = v_h.mean(dim=2).view(B * H, D).contiguous()
                v_s = (v_h - v_mean.view(B, H, 1, D)).view(B * H, num_k64, 64, D).contiguous()
                q_fp4, q_sf, q_pool64, k_fp4, k_sf, k_pool64 = vsqa_mod.fused_pool_quant_qk_pair(q_c, k_s)
                v_fp4, v_sf = vsqa_mod.quant_transpose_v_nvfp4(v_s)
                if self.sparsity <= 0.0:
                    topk_idx = torch.arange(num_k64, dtype=torch.int32, device=q_h.device).view(1, 1, num_k64).expand(B * H, num_q128, num_k64).contiguous()
                else:
                    q_pool128 = q_pool64.view(B * H, num_q128, 2, D).mean(dim=2)
                    k_pool_c = k_pool64 - k_pool64.mean(dim=1, keepdim=True)
                    _, topk_idx = torch.topk(torch.bmm(q_pool128, k_pool_c.transpose(-2, -1)), k=topk_k64, dim=-1, sorted=False)
                    topk_idx = topk_idx.to(torch.int32).contiguous()
                out_bh = vsqa_mod.vsqa_v6_sla_128x64(
                    q_fp4, q_sf, k_fp4, k_sf, v_fp4.squeeze(2), v_sf.squeeze(2), v_mean, topk_idx, sm_scale
                )
                out_h = out_bh.view(B, H, N, D)
            else:
                raise ValueError(self.mode)

            if ev0 is not None:
                ev1 = torch.cuda.Event(enable_timing=True)
                ev1.record()
                self.timer_list.append((ev0, ev1))

            hidden_states = out_h.transpose(1, 2).flatten(2, 3).type_as(query)
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            return hidden_states

    # Verify native rotary_emb format on 1 quick step first
    def set_attn_mode(mode, sparsity, timer_list):
        proc = CrossArchAttnProcessor(mode=mode, sparsity=sparsity, timer_list=timer_list)
        for blk in pipe.transformer.blocks:
            blk.attn1.set_processor(proc)

    prompt = (
        "A golden retriever puppy running across a sunlit green meadow, shallow depth of field, "
        "cinematic warm natural light, detailed fur texture, 4k photorealistic video."
    )
    neg_prompt = "blurry, low quality, distorted, artifacts, static"

    configs = [
        ("fa2_bf16_dense",     "fa2",        0.00),
        ("sage3_fp4_dense",    "sage3",      0.00),
        ("open_vsqa_dense",    "open_vsqa",  0.00),
        ("triton_sla_sp75",    "triton_sla", 0.75),
        ("open_vsqa_sp75",     "open_vsqa",  0.75),
        ("open_vsqa_sp85",     "open_vsqa",  0.85),
    ]
    if sage3_fn is None:
        configs = [c for c in configs if c[1] != "sage3"]

    # First check default WanPipeline rotary_emb signature cleanly by running 2 steps of fa2
    print("Running 2-step warmup on stock diffusers Wan2.1-T2V-1.3B (448x896, 61 frames -> N=25088)...", flush=True)
    set_attn_mode("fa2", 0.0, None)
    _ = pipe(
        prompt=prompt, negative_prompt=neg_prompt,
        height=448, width=896, num_frames=61, num_inference_steps=2,
        guidance_scale=5.0, generator=torch.Generator("cuda").manual_seed(42),
        output_type="np",
    ).frames[0]

    results = {}
    stored_videos = {}
    for label, mode, sp in configs:
        # Warmup 2 steps
        set_attn_mode(mode, sp, None)
        _ = pipe(
            prompt=prompt, negative_prompt=neg_prompt,
            height=448, width=896, num_frames=61, num_inference_steps=2,
            guidance_scale=5.0, generator=torch.Generator("cuda").manual_seed(42),
            output_type="np",
        )
        torch.cuda.synchronize()

        timers = []
        set_attn_mode(mode, sp, timers)
        t0 = time.perf_counter()
        out = pipe(
            prompt=prompt, negative_prompt=neg_prompt,
            height=448, width=896, num_frames=61, num_inference_steps=20,
            guidance_scale=5.0, generator=torch.Generator("cuda").manual_seed(42),
            output_type="np",
        ).frames[0]
        torch.cuda.synchronize()
        total_s = time.perf_counter() - t0
        attn_total_ms = sum(e0.elapsed_time(e1) for e0, e1 in timers)
        attn_per_call_ms = attn_total_ms / max(1, len(timers))

        frames_u8 = np.clip(out * 255.0, 0, 255).round().astype(np.uint8)
        stored_videos[label] = frames_u8
        results[label] = {
            "mode": mode,
            "sparsity": sp,
            "total_pipe_s": round(total_s, 3),
            "attn_calls": len(timers),
            "attn_total_s": round(attn_total_ms / 1000.0, 3),
            "attn_per_call_ms": round(attn_per_call_ms, 3),
        }
        print(
            f"  [Wan2.1-1.3B {label:16s}] pipe={total_s:6.3f}s | self_attn={attn_total_ms/1000.0:6.3f}s "
            f"({attn_per_call_ms:.3f} ms/call across {len(timers)} calls)",
            flush=True,
        )

    # Free pipeline and score quality parity vs stock BF16 FA2 reference
    del pipe, transformer, text_encoder, vae
    torch.cuda.empty_cache()

    clip_dir = "/cache/hf/clip-vit-large-patch14"
    clip_src = clip_dir if os.path.exists(clip_dir) else "openai/clip-vit-large-patch14"
    clip_model = CLIPModel.from_pretrained(clip_src, torch_dtype=torch.float32).to("cuda").eval()
    clip_proc = CLIPProcessor.from_pretrained(clip_src)

    dino_dir = "/cache/hf/dinov2-base"
    dino_src = dino_dir if os.path.exists(dino_dir) else "facebook/dinov2-base"
    dino_model = AutoModel.from_pretrained(dino_src, torch_dtype=torch.float32).to("cuda").eval()
    dino_proc = AutoImageProcessor.from_pretrained(dino_src)

    ref_vid = stored_videos["fa2_bf16_dense"].astype(np.float32)
    idxs = np.linspace(0, len(ref_vid) - 1, 12, dtype=int)

    with torch.no_grad():
        t_in = clip_proc(text=[prompt], return_tensors="pt", truncation=True, max_length=77).to("cuda")
        t_out = clip_model.get_text_features(**t_in)
        if not isinstance(t_out, torch.Tensor):
            t_out = t_out.pooler_output
        t_emb = F.normalize(t_out.float(), dim=-1)

        clip_embs = {}
        for label, vid in stored_videos.items():
            imgs = [Image.fromarray(vid[i]) for i in idxs]
            i_in = clip_proc(images=imgs, return_tensors="pt").to("cuda")
            i_out = clip_model.get_image_features(**i_in)
            if not isinstance(i_out, torch.Tensor):
                i_out = i_out.pooler_output
            i_emb = F.normalize(i_out.float(), dim=-1)
            clip_embs[label] = i_emb
            t2i = (i_emb @ t_emb.T).mean().item() * 100.0

            d_in = dino_proc(images=imgs, return_tensors="pt").to("cuda")
            d_feat = F.normalize(dino_model(**d_in).last_hidden_state[:, 0].float(), dim=-1)
            subj = (d_feat[:-1] * d_feat[1:]).sum(dim=-1).mean().item() * 100.0

            mse = float(np.mean((vid.astype(np.float32) - ref_vid) ** 2))
            psnr = 99.99 if mse < 1e-6 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))

            results[label]["clip_t2i"] = round(t2i, 2)
            results[label]["vbench_subject_dino"] = round(subj, 2)
            results[label]["psnr_vs_fa2_db"] = round(psnr, 2)

        ref_emb = clip_embs["fa2_bf16_dense"]
        fa2_attn_s = results["fa2_bf16_dense"]["attn_total_s"]
        fa2_pipe_s = results["fa2_bf16_dense"]["total_pipe_s"]
        for label, i_emb in clip_embs.items():
            i2i = (i_emb * ref_emb).sum(dim=-1).mean().item() * 100.0
            results[label]["clip_i2i_vs_fa2"] = round(i2i, 2)
            results[label]["attn_speedup_vs_fa2"] = round(fa2_attn_s / results[label]["attn_total_s"], 2)
            results[label]["pipe_speedup_vs_fa2"] = round(fa2_pipe_s / results[label]["total_pipe_s"], 2)
            print(
                f"  [Quality {label:16s}] AttnSpd={results[label]['attn_speedup_vs_fa2']:5.2f}x | "
                f"PipeSpd={results[label]['pipe_speedup_vs_fa2']:4.2f}x | "
                f"CLIP_T2I={results[label]['clip_t2i']:5.2f} | CLIP_I2I={i2i:5.2f} | "
                f"DINO_Subj={results[label]['vbench_subject_dino']:5.2f} | PSNR={results[label]['psnr_vs_fa2_db']:5.2f}dB",
                flush=True,
            )

    return {
        "hardware": {"gpu_name": props.name, "sm_count": props.multi_processor_count, "torch": torch.__version__},
        "model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers (stock BF16, un-finetuned, 20-step UniPC CFG, 448x896x61, H=12, N=25088)",
        "results": results,
    }


@app.local_entrypoint()
def main():
    res = run_wan13b_cross_arch.remote()
    out_path = ROOT / "docs" / "track_b_wan13b_cross_arch_e2e.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved Wan2.1-1.3B cross-arch E2E results to {out_path}")
