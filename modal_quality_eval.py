"""
Automated 30-Prompt Quality & Speed Evaluation on branch `exp/fairness-fixes-v7`.
Compares `Open-VSQA v7` (sm_120a NVFP4 128x64 SLA + 1-Pass Smooth-K/V + Pad-Fold CA + Per-64 P)
against Fair Native Triton `BF16 Block-Sparse SLA` (`sparse_bf16`, exact BF16 attention)
on the EXACT same 14B NVFP4 weights, prompt, seed, 90% sparsity, TAEHV decoder, and GPU.

Metrics (VBench-aligned subset + pixel/sharpness):
  1. CLIP Text-Image Alignment (ViT-L/14) — semantic prompt adherence (x100)
  2. CLIP Temporal Consistency (ViT-L/14) — frame-to-frame & anchor-to-frame consistency (x100)
  3. CLIP Image-Image Semantic Fidelity — paired v7 vs BF16 feature cosine (x100)
  4. Windowed SSIM — structural similarity between paired clips (same prompt & seed)
  5. Laplacian Sharpness — focus/blur check (ratio v7 / bf16; ~1.00 = zero blur!)
  6. Motion Smoothness — mean inter-frame L1 pixel delta (flicker / freeze check)
  7. Color / Contrast Stats — luminance mean & std
  8. Exact paired E2E & DiT latency across 30 prompts @ 480p 4-step + 4 prompts @ 720p 3-step

Isolated Modal app (`stream-renders-itself-quality-eval`) & isolated `.so` cache (`/cache/compiled_sm120_exp720`).
"""

from pathlib import Path
import modal

app = modal.App("stream-renders-itself-quality-eval")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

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
    .pip_install(
        "diffusers>=0.33.0",
        "transformers>=4.49.0",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "ftfy",
        "pillow",
    )
    .add_local_file(ROOT / "kernels" / "vsqa_sm120.cu", "/app/kernels/vsqa_sm120.cu")
    .add_local_file(ROOT / "kernels" / "dit_ops_sm120.cu", "/app/kernels/dit_ops_sm120.cu")
    .add_local_file(ROOT / "engine" / "lightwan22_engine.py", "/app/engine/lightwan22_engine.py")
    .add_local_file(ROOT / "engine" / "turbodiffusion_engine.py", "/app/engine/turbodiffusion_engine.py")
)

# 30 diverse VBench-style prompts spanning 8 categories (including 3 long >75-token prompts testing L_pad=128!)
PROMPTS_30 = [
    # 1. Urban / Vehicles / Reflections (4)
    ("urban_tokyo_tram", "A cinematic tracking shot of a neon-lit cyberpunk street in Tokyo during gentle rain, reflections shimmering on wet asphalt, a futuristic tram gliding past glowing shopfronts, photorealistic 35mm film."),
    ("urban_venice_canal", "A gondola gliding smoothly down a historic Venice canal at sunset, warm golden light reflecting off rippling turquoise water and weathered terracotta palazzos, crisp cinema photography."),
    ("urban_paris_cafe", "Evening rain outside a warmly lit Parisian corner cafe, umbrellas passing across glistening cobblestones, bokeh streetlamps and steaming coffee cups through the glass window."),
    ("urban_steam_train", "A vintage black steam locomotive crossing a tall stone viaduct in the Scottish Highlands, thick white steam billowing into misty emerald hills, aerial drone tracking shot."),
    # 2. Nature / Landscape / Weather (4)
    ("nature_patagonia", "Golden hour drone sweep across jagged granite peaks of Torres del Paine in Patagonia, dramatic orange clouds racing past snow-capped spires, 35mm film."),
    ("nature_waterfall", "A towering waterfall plunging into a misty emerald canyon pool surrounded by lush ferns, rainbow catching the rising spray in bright morning sunlight, slow motion IMAX."),
    ("nature_aurora", "Vivid emerald and violet northern lights dancing slowly across a starry Arctic sky above snow-covered pine trees and a mirror-still frozen lake in Iceland."),
    ("nature_ocean_wave", "A massive glassy turquoise ocean barrel curling in slow motion at sunrise, golden sunlight glowing through translucent water spray, crisp underwater housing shot."),
    # 3. Animals & Wildlife (4)
    ("animal_snow_leopard", "A snow leopard walking silently along a snowy Himalayan mountain ridge in soft morning light, thick spotted fur rippling in the cold wind, telephoto wildlife documentary."),
    ("animal_hummingbird", "Ultra slow-motion macro shot of an iridescent emerald hummingbird hovering beside a bright red hibiscus flower, tiny droplets of morning dew glistening on petals."),
    ("animal_whale_breach", "A giant humpback whale breaching out of deep blue Pacific ocean waters under dramatic silver clouds, cascading curtains of white foam and spray."),
    ("animal_fox_forest", "A red fox trotting cautiously through an autumn birch forest carpeted in fallen amber leaves, shafts of warm afternoon sunlight filtering through the trees."),
    # 4. Human Action & Portraits (4)
    ("human_violinist", "Close-up cinematic shot of a classical violinist playing passionately on a dimly lit concert hall stage, warm spotlight illuminating rosin dust drifting in the air."),
    ("human_chef_wok", "A street-food chef tossing sizzling noodles in a blazing iron wok at a bustling Taipei night market, sparks and steam rising against colorful glowing lanterns."),
    ("human_dancer_rain", "A contemporary dancer spinning gracefully on a wet rooftop at twilight overlooking a glowing city skyline, silver water droplets flying through warm rim lighting."),
    ("human_potter_wheel", "Close-up of a ceramic artist's clay-covered hands shaping a spinning terracotta vase on a potter's wheel in a sunlit rustic workshop, shallow depth of field."),
    # 5. Sci-Fi / Space / Fantasy (4)
    ("scifi_europa_ice", "Slow cinematic descent over the fractured frozen ice plains of Jupiter's moon Europa, giant banded Jupiter glowing brightly on the dark horizon, ultra-sharp IMAX."),
    ("scifi_astronaut_mars", "An astronaut in a weathered white spacesuit walking across rust-red Martian sand dunes during a pale blue sunset, dust swirling around bootprints."),
    ("scifi_deep_sub", "A bioluminescent research submersible shining twin beams through swirling deep-sea hydrothermal plumes while translucent violet jellyfish drift past."),
    ("scifi_airship_clouds", "A massive gleaming brass and silver airship cruising serenely above sunlit golden cumulus clouds at dusk, spinning propellers and warm cabin windows."),
    # 6. Architecture & Interiors (4)
    ("arch_library", "Slow dolly shot down the center aisle of a grand historic wooden library with towering bookshelves, warm brass desk lamps, and dust motes floating in sunbeams."),
    ("arch_kyoto_shrine", "A tranquil red torii gate pathway winding through a misty Kyoto bamboo grove at dawn, soft shafts of pale light illuminating moss-covered stone lanterns."),
    ("arch_desert_ruins", "Cinematic sweep over ancient sandstone temple columns emerging from windswept golden Sahara dunes under a deep cobalt sky, crisp dramatic shadows."),
    ("arch_glass_atrium", "Time-lapse inside a modern curved glass-and-steel botanical conservatory as sunlight sweeps across lush tropical palms and misty glass domes."),
    # 7. Macro / Food / Physics / Textures (3)
    ("macro_espresso", "Extreme macro slow-motion shot of rich golden-brown espresso crema pouring from a stainless portafilter into a clear glass cup, velvety swirling swirls."),
    ("macro_clockwork", "Macro tracking shot across intricate gleaming brass gears and ruby jewels ticking precisely inside an antique Swiss mechanical pocket watch."),
    ("macro_ink_water", "Vibrant cobalt blue and molten gold liquid ink blooming slowly through crystal-clear water in high-speed studio lighting against a pure black backdrop."),
    # 8. Long Detailed Prompts (>75 tokens — explicitly tests L_pad=128 multi-tile cross-attention!) (3)
    (
        "long_alpine_village",
        "An expansive sweeping aerial helicopter shot gliding slowly over a picturesque snow-blanketed Swiss alpine village nestled deep inside a dramatic steep glacial valley at blue hour, warm amber light glowing softly from timber chalet windows and narrow cobblestone streets, wisps of woodsmoke curling upward from stone chimneys into crisp twilight air, jagged snow-dusted limestone peaks catching the very last pink alpenglow along the distant horizon, ultra-detailed photorealistic 65mm cinema film with rich natural contrast and zero motion blur.",
    ),
    (
        "long_coral_reef",
        "A crystal-clear wide-angle underwater cinema camera drifting smoothly above a vibrant sun-drenched tropical coral reef teeming with shimmering schools of bright yellow tangs, turquoise parrotfish, and delicate orange clownfish weaving between swaying sea anemones, dappled caustic ribbons of bright noon sunlight dancing rhythmically across textured brain corals and white sandy seabed below, tiny silver air bubbles rising slowly toward the rippling mirror-like ocean surface overhead, National Geographic IMAX documentary cinematography.",
    ),
    (
        "long_noir_station",
        "A moody atmospheric tracking shot moving steadily along a rain-swept 1950s European central railway platform at midnight, vintage green passenger carriages resting beside billowing clouds of white locomotive steam backlit by tall glowing art-deco iron streetlamps, a lone traveler in a dark wool trench coat and fedora holding a worn leather suitcase while checking a silver pocket watch beside puddles reflecting warm golden station clock lights, classic 35mm anamorphic film grain and dramatic chiaroscuro lighting.",
    ),
]


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=1800,
    volumes={"/cache": vol},
)
def run_quality_eval(num_prompts: int = 30, num_720p: int = 4):
    import json
    import math
    import os
    import sys
    import time
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageDraw
    from torch.utils.cpp_extension import load
    from transformers import CLIPModel, CLIPProcessor

    sys.path.insert(0, "/app")
    build_root = "/cache/compiled_sm120_exp720"
    os.makedirs(build_root, exist_ok=True)

    def load_ext(name: str, src_path: str):
        bdir = os.path.join(build_root, name)
        os.makedirs(bdir, exist_ok=True)
        cu_dst = os.path.join(bdir, f"{name}.cu")
        src = open(src_path).read()
        if not os.path.exists(cu_dst) or open(cu_dst).read() != src:
            with open(cu_dst, "w") as f:
                f.write(src)
        return load(
            name=name,
            sources=[cu_dst],
            extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
            build_directory=bdir,
            verbose=False,
        )

    t0 = time.perf_counter()
    vsqa_mod = load_ext("open_vsqa_exp720", "/app/kernels/vsqa_sm120.cu")
    dit_ops_mod = load_ext("dit_ops_exp720", "/app/kernels/dit_ops_sm120.cu")
    print(f"Loaded extensions in {time.perf_counter() - t0:.2f}s")
    vol.commit()

    # Load & cache ViT-L/14 CLIP in FP32 (exact VBench semantic/temporal backbone, version-proof)
    clip_dir = "/cache/hf/clip-vit-large-patch14"
    if os.path.exists(os.path.join(clip_dir, "config.json")):
        print(f"Loading cached CLIP ViT-L/14 from {clip_dir}...")
        clip_proc = CLIPProcessor.from_pretrained(clip_dir)
        clip_model = CLIPModel.from_pretrained(clip_dir, torch_dtype=torch.float32).to("cuda").eval()
    else:
        print("Downloading & caching openai/clip-vit-large-patch14...")
        clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float32).to("cuda").eval()
        os.makedirs(clip_dir, exist_ok=True)
        clip_proc.save_pretrained(clip_dir)
        clip_model.save_pretrained(clip_dir)
        vol.commit()

    from engine.lightwan22_engine import OpenVSQAVideoEngine
    from engine.turbodiffusion_engine import warmup_sla_triton_kernels

    engine = OpenVSQAVideoEngine(vsqa_mod, dit_ops_mod)
    t_jit = warmup_sla_triton_kernels("cuda")
    print(f"Pre-warmed Triton SLA kernels in {t_jit:.2f}s")

    # Warmup Open-VSQA v7 once at 480p so cuBLASLt is hot
    engine.generate("warmup scene", resolution="480p", num_steps=3, seed=1)

    def get_umt5_seq_len(prompt: str) -> int:
        toks = engine.tokenizer(
            [prompt],
            padding="max_length",
            max_length=512,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return int(toks.attention_mask.sum().item())

    @torch.no_grad()
    def clip_features(frames_u8: np.ndarray, prompt: str):
        # Sample 8 evenly spaced frames across the clip
        idx = np.linspace(0, len(frames_u8) - 1, 8).round().astype(int)
        pil_imgs = [Image.fromarray(frames_u8[i]) for i in idx]
        inp = clip_proc(
            text=[prompt],
            images=pil_imgs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to("cuda")
        out = clip_model(**inp)
        img_emb = F.normalize(out.image_embeds.float(), dim=-1)  # [8, 768]
        txt_emb = F.normalize(out.text_embeds.float(), dim=-1)   # [1, 768]

        # 1. Text-Image alignment (mean over 8 frames, x100)
        clip_t2i = float((img_emb @ txt_emb.T).mean().item() * 100.0)
        # 2. Temporal consistency: adjacent frames (subject/background consistency proxy, x100)
        clip_temp_adj = float((img_emb[:-1] * img_emb[1:]).sum(dim=-1).mean().item() * 100.0)
        # 3. Anchor-to-all consistency (first frame vs remaining 7 frames, x100)
        clip_temp_anc = float((img_emb[0:1] * img_emb[1:]).sum(dim=-1).mean().item() * 100.0)
        return img_emb, clip_t2i, clip_temp_adj, clip_temp_anc

    @torch.no_grad()
    def video_signal_metrics(frames_u8: np.ndarray):
        # frames_u8: [T, H, W, 3] uint8 -> GPU float32 luminance [T, 1, H, W] in [0, 1]
        ft = torch.from_numpy(frames_u8).to("cuda", dtype=torch.float32) / 255.0
        lum = (0.299 * ft[..., 0] + 0.587 * ft[..., 1] + 0.114 * ft[..., 2]).unsqueeze(1)
        # Laplacian sharpness (variance of 2D Laplacian on [0..255] luminance)
        lap_k = torch.tensor(
            [[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]],
            device="cuda",
            dtype=torch.float32,
        )
        lap = F.conv2d(lum * 255.0, lap_k, padding=1)
        sharpness = float(lap.var(dim=(2, 3)).mean().item())
        # Temporal L1 motion smoothness (mean abs pixel diff between consecutive frames, [0..255])
        frame_diff = float((ft[1:] - ft[:-1]).abs().mean().item() * 255.0)
        # High-frequency temporal flicker (2nd finite difference: |I_{t+1} - 2 I_t + I_{t-1}|)
        flicker = float((ft[2:] - 2.0 * ft[1:-1] + ft[:-2]).abs().mean().item() * 255.0)
        mean_l = float(ft.mean().item() * 255.0)
        std_l = float(ft.std().item() * 255.0)
        return sharpness, frame_diff, flicker, mean_l, std_l

    @torch.no_grad()
    def paired_ssim_psnr(a_u8: np.ndarray, b_u8: np.ndarray):
        # Compute windowed SSIM (11x11 Gaussian) on 8 sampled frames in [0, 1]
        idx = np.linspace(0, len(a_u8) - 1, 8).round().astype(int)
        xa = torch.from_numpy(a_u8[idx]).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        xb = torch.from_numpy(b_u8[idx]).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        mse = float(F.mse_loss(xa, xb).item())
        psnr = 99.0 if mse < 1e-10 else float(-10.0 * math.log10(mse))
        # 11x11 Gaussian kernel
        coords = torch.arange(11, device="cuda", dtype=torch.float32) - 5.0
        g1 = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
        g1 = g1 / g1.sum()
        win = (g1[:, None] * g1[None, :]).view(1, 1, 11, 11).repeat(3, 1, 1, 1)
        mu_a = F.conv2d(xa, win, padding=5, groups=3)
        mu_b = F.conv2d(xb, win, padding=5, groups=3)
        sig_a2 = F.conv2d(xa * xa, win, padding=5, groups=3) - mu_a * mu_a
        sig_b2 = F.conv2d(xb * xb, win, padding=5, groups=3) - mu_b * mu_b
        sig_ab = F.conv2d(xa * xb, win, padding=5, groups=3) - mu_a * mu_b
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)) / (
            (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a2 + sig_b2 + c2)
        )
        return float(ssim_map.mean().item()), psnr

    selected = PROMPTS_30[:num_prompts]
    records_480 = []
    grid_pairs = []  # collect 8 diverse prompts (1 per category) for visual contact sheet
    grid_indices = {0, 4, 8, 12, 16, 20, 24, 27}

    print(f"\n=== Running {len(selected)}-Prompt Paired Quality Eval @ 480p 4-step (v7 vs Triton BF16 SLA) ===")
    for idx, (tag, prompt) in enumerate(selected):
        seed = 100 + idx
        f_v7, m_v7 = engine.generate(prompt, resolution="480p", num_steps=4, sparsity=0.90, seed=seed, attn_mode="vsqa")
        f_bf, m_bf = engine.generate(prompt, resolution="480p", num_steps=4, sparsity=0.90, seed=seed, attn_mode="sparse_bf16")

        emb_v7, t2i_v7, tadj_v7, tanc_v7 = clip_features(f_v7, prompt)
        emb_bf, t2i_bf, tadj_bf, tanc_bf = clip_features(f_bf, prompt)
        clip_i2i = float((emb_v7 * emb_bf).sum(dim=-1).mean().item() * 100.0)

        sh_v7, fd_v7, fl_v7, mn_v7, sd_v7 = video_signal_metrics(f_v7)
        sh_bf, fd_bf, fl_bf, mn_bf, sd_bf = video_signal_metrics(f_bf)
        ssim_v, psnr_v = paired_ssim_psnr(f_v7, f_bf)

        seq_len = get_umt5_seq_len(prompt)
        rec = {
            "idx": idx,
            "tag": tag,
            "seed": seed,
            "umt5_seq_len": seq_len,
            "v7_e2e_s": m_v7["e2e_s"],
            "bf16_e2e_s": m_bf["e2e_s"],
            "speedup_e2e": round(m_bf["e2e_s"] / m_v7["e2e_s"], 3),
            "v7_dit_s": m_v7["dit_total_s"],
            "bf16_dit_s": m_bf["dit_total_s"],
            "speedup_dit": round(m_bf["dit_total_s"] / m_v7["dit_total_s"], 3),
            "v7_clip_t2i": round(t2i_v7, 3),
            "bf16_clip_t2i": round(t2i_bf, 3),
            "delta_clip_t2i": round(t2i_v7 - t2i_bf, 3),
            "v7_clip_temp_adj": round(tadj_v7, 3),
            "bf16_clip_temp_adj": round(tadj_bf, 3),
            "delta_clip_temp_adj": round(tadj_v7 - tadj_bf, 3),
            "v7_clip_temp_anc": round(tanc_v7, 3),
            "bf16_clip_temp_anc": round(tanc_bf, 3),
            "delta_clip_temp_anc": round(tanc_v7 - tanc_bf, 3),
            "clip_i2i_sim": round(clip_i2i, 3),
            "ssim": round(ssim_v, 4),
            "psnr_db": round(psnr_v, 2),
            "v7_sharpness": round(sh_v7, 1),
            "bf16_sharpness": round(sh_bf, 1),
            "sharpness_ratio": round(sh_v7 / max(sh_bf, 1e-6), 4),
            "v7_motion_l1": round(fd_v7, 2),
            "bf16_motion_l1": round(fd_bf, 2),
            "v7_flicker": round(fl_v7, 2),
            "bf16_flicker": round(fl_bf, 2),
            "v7_mean_std": [round(mn_v7, 1), round(sd_v7, 1)],
            "bf16_mean_std": [round(mn_bf, 1), round(sd_bf, 1)],
        }
        records_480.append(rec)
        print(
            f"[{idx+1:02d}/{len(selected)}] {tag:22s} (tok={seq_len:3d}) | "
            f"E2E {m_v7['e2e_s']:.2f}s vs {m_bf['e2e_s']:.2f}s ({rec['speedup_e2e']:.2f}x) | "
            f"CLIP-T2I {t2i_v7:.2f} vs {t2i_bf:.2f} (d={t2i_v7-t2i_bf:+.2f}) | "
            f"Temp {tadj_v7:.2f}/{tadj_bf:.2f} | I2I {clip_i2i:.2f} | SSIM {ssim_v:.3f} | SharpRatio {rec['sharpness_ratio']:.3f}"
        )
        if idx in grid_indices:
            mid = len(f_v7) // 2
            grid_pairs.append((tag, f_v7[mid], f_bf[mid]))

    # Also evaluate 4 diverse prompts at 720p 3-step (includes 1 long >75-token prompt!)
    idx_720 = [0, 4, 8, 27][:num_720p]
    records_720 = []
    print(f"\n=== Running {len(idx_720)}-Prompt Paired Quality Eval @ 720p 3-step (v7 vs Triton BF16 SLA) ===")
    for k, p_idx in enumerate(idx_720):
        tag, prompt = PROMPTS_30[p_idx]
        seed = 200 + p_idx
        f_v7, m_v7 = engine.generate(prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=seed, attn_mode="vsqa")
        f_bf, m_bf = engine.generate(prompt, resolution="720p", num_steps=3, sparsity=0.90, seed=seed, attn_mode="sparse_bf16")

        emb_v7, t2i_v7, tadj_v7, tanc_v7 = clip_features(f_v7, prompt)
        emb_bf, t2i_bf, tadj_bf, tanc_bf = clip_features(f_bf, prompt)
        clip_i2i = float((emb_v7 * emb_bf).sum(dim=-1).mean().item() * 100.0)
        sh_v7, fd_v7, fl_v7, mn_v7, sd_v7 = video_signal_metrics(f_v7)
        sh_bf, fd_bf, fl_bf, mn_bf, sd_bf = video_signal_metrics(f_bf)
        ssim_v, psnr_v = paired_ssim_psnr(f_v7, f_bf)

        seq_len = get_umt5_seq_len(prompt)
        rec = {
            "tag": tag,
            "seed": seed,
            "umt5_seq_len": seq_len,
            "v7_e2e_s": m_v7["e2e_s"],
            "bf16_e2e_s": m_bf["e2e_s"],
            "speedup_e2e": round(m_bf["e2e_s"] / m_v7["e2e_s"], 3),
            "v7_dit_s": m_v7["dit_total_s"],
            "bf16_dit_s": m_bf["dit_total_s"],
            "speedup_dit": round(m_bf["dit_total_s"] / m_v7["dit_total_s"], 3),
            "v7_clip_t2i": round(t2i_v7, 3),
            "bf16_clip_t2i": round(t2i_bf, 3),
            "delta_clip_t2i": round(t2i_v7 - t2i_bf, 3),
            "v7_clip_temp_adj": round(tadj_v7, 3),
            "bf16_clip_temp_adj": round(tadj_bf, 3),
            "delta_clip_temp_adj": round(tadj_v7 - tadj_bf, 3),
            "v7_clip_temp_anc": round(tanc_v7, 3),
            "bf16_clip_temp_anc": round(tanc_bf, 3),
            "delta_clip_temp_anc": round(tanc_v7 - tanc_bf, 3),
            "clip_i2i_sim": round(clip_i2i, 3),
            "ssim": round(ssim_v, 4),
            "psnr_db": round(psnr_v, 2),
            "sharpness_ratio": round(sh_v7 / max(sh_bf, 1e-6), 4),
            "v7_flicker": round(fl_v7, 2),
            "bf16_flicker": round(fl_bf, 2),
        }
        records_720.append(rec)
        print(
            f"[720p {k+1}/{len(idx_720)}] {tag:22s} (tok={seq_len:3d}) | "
            f"E2E {m_v7['e2e_s']:.2f}s vs {m_bf['e2e_s']:.2f}s ({rec['speedup_e2e']:.2f}x) | "
            f"CLIP-T2I {t2i_v7:.2f} vs {t2i_bf:.2f} (d={t2i_v7-t2i_bf:+.2f}) | "
            f"Temp {tadj_v7:.2f}/{tadj_bf:.2f} | I2I {clip_i2i:.2f} | SSIM {ssim_v:.3f} | SharpRatio {rec['sharpness_ratio']:.3f}"
        )

    def summarize(recs):
        def mean_std(key):
            arr = np.array([r[key] for r in recs], dtype=np.float64)
            se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            return {"mean": round(float(arr.mean()), 3), "std": round(float(arr.std()), 3), "se95": round(1.96 * se, 3)}
        return {
            "n_prompts": len(recs),
            "v7_e2e_s": mean_std("v7_e2e_s"),
            "bf16_e2e_s": mean_std("bf16_e2e_s"),
            "speedup_e2e": mean_std("speedup_e2e"),
            "v7_dit_s": mean_std("v7_dit_s"),
            "bf16_dit_s": mean_std("bf16_dit_s"),
            "speedup_dit": mean_std("speedup_dit"),
            "v7_clip_t2i": mean_std("v7_clip_t2i"),
            "bf16_clip_t2i": mean_std("bf16_clip_t2i"),
            "delta_clip_t2i": mean_std("delta_clip_t2i"),
            "v7_clip_temp_adj": mean_std("v7_clip_temp_adj"),
            "bf16_clip_temp_adj": mean_std("bf16_clip_temp_adj"),
            "delta_clip_temp_adj": mean_std("delta_clip_temp_adj"),
            "v7_clip_temp_anc": mean_std("v7_clip_temp_anc"),
            "bf16_clip_temp_anc": mean_std("bf16_clip_temp_anc"),
            "delta_clip_temp_anc": mean_std("delta_clip_temp_anc"),
            "clip_i2i_sim": mean_std("clip_i2i_sim"),
            "ssim": mean_std("ssim"),
            "psnr_db": mean_std("psnr_db"),
            "sharpness_ratio": mean_std("sharpness_ratio"),
            "v7_flicker": mean_std("v7_flicker"),
            "bf16_flicker": mean_std("bf16_flicker"),
        }

    # Save 4x2 labeled side-by-side contact sheet (Left=Open-VSQA v7, Right=Triton BF16 SLA for 8 categories)
    ref_dir = "/cache/exp720_ref"
    os.makedirs(ref_dir, exist_ok=True)
    if len(grid_pairs) >= 8:
        def make_labeled_pair(tag_str, left_u8, right_u8):
            w_each = 400
            h_each = 200
            img_l = Image.fromarray(left_u8).resize((w_each, h_each))
            img_r = Image.fromarray(right_u8).resize((w_each, h_each))
            banner_h = 22
            tile = Image.new("RGB", (w_each * 2 + 4, h_each + banner_h), (18, 22, 30))
            draw = ImageDraw.Draw(tile)
            draw.text((8, 5), f"{tag_str}   |   LEFT: Open-VSQA v7 (NVFP4)   |   RIGHT: Triton BF16 SLA", fill=(235, 240, 250))
            tile.paste(img_l, (0, banner_h))
            tile.paste(img_r, (w_each + 4, banner_h))
            return tile

        tiles = [make_labeled_pair(t, lv, rb) for (t, lv, rb) in grid_pairs[:8]]
        tw, th = tiles[0].size
        pad = 10
        sheet = Image.new("RGB", (tw * 2 + pad, th * 4 + pad * 3), (10, 12, 18))
        for i, tile in enumerate(tiles):
            r, c = divmod(i, 2)
            sheet.paste(tile, (c * (tw + pad), r * (th + pad)))
        sheet.save(os.path.join(ref_dir, "quality_30prompt_grid.png"))

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "clip_backbone": "openai/clip-vit-large-patch14",
        "summary_480p_4step": summarize(records_480),
        "summary_720p_3step": summarize(records_720) if records_720 else None,
        "records_480p_4step": records_480,
        "records_720p_3step": records_720,
    }
    with open(os.path.join(ref_dir, "quality_eval_30prompts.json"), "w") as f:
        json.dump(report, f, indent=2)
    vol.commit()

    print("\n=== 30-PROMPT AUTOMATED QUALITY SUMMARY ===")
    print(json.dumps({"summary_480p_4step": report["summary_480p_4step"], "summary_720p_3step": report["summary_720p_3step"]}, indent=2))
    return report


@app.local_entrypoint()
def main(num_prompts: int = 30, num_720p: int = 4):
    run_quality_eval.remote(num_prompts=num_prompts, num_720p=num_720p)
