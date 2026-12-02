"""
Fast 60-second Causal Scientific Integrity Check & Smooth-K/V Ablation on Qwen2.5-7B-Instruct:
  1. Verifies official `sageattn3_blackwell(..., is_causal=True)` on synthetic causal unit tests
     (both `per_block_mean=True` and `per_block_mean=False`) and inspects its Python wrapper.
  2. Ablates `Smooth-K` and `Smooth-V` independently on real `Qwen/Qwen2.5-7B-Instruct`
     (WikiText-2 N=4096 PPL + 8K NIAH) alongside `sage3(per_block_mean=True/False)` and
     2-layer BF16 anchor (`layers 0 & 27`).
"""

import gc
import inspect
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import modal

app = modal.App("open-vsqa-tier1-llm-ablation")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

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


@app.function(image=image, gpu="RTX-PRO-6000", timeout=600, volumes={"/cache": vol})
def run_llm_ablation():
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/app")
    from engine.open_vsqa_ops import open_vsqa_attention

    bdir = "/cache/compiled_sm120_univ_cu128/open_vsqa_univ"
    vsqa_mod = load(
        name="open_vsqa_univ", sources=[os.path.join(bdir, "open_vsqa_univ.cu")],
        extra_cuda_cflags=["-O3", "-arch=sm_120a", "--use_fast_math"],
        build_directory=bdir, verbose=False,
    )

    w3_dir = "/cache/sage3_wheels_py312_cu128"
    whls = [f for f in os.listdir(w3_dir) if f.endswith(".whl")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", os.path.join(w3_dir, whls[0])], check=True)
    from sageattn3 import sageattn3_blackwell

    print("=== SageAttention3 wrapper source ===", flush=True)
    src_s3 = inspect.getsource(sageattn3_blackwell)
    print(src_s3[:1800], flush=True)

    # 1. Causal unit test: Sage3 (pbm=True/False) vs Open-VSQA (smooth on/off) vs FP32 SDPA
    print("\n=== 1. Causal Unit Test (Gaussian & DC-Outlier, N=1024, H=8, D=128) ===", flush=True)
    unit = {}
    for case, dc in [("gaussian", False), ("dc_outlier", True)]:
        torch.manual_seed(42)
        q = torch.randn((1, 8, 1024, 128), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, 8, 1024, 128), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, 8, 1024, 128), dtype=torch.bfloat16, device="cuda")
        if dc:
            k = k + torch.randn((1, 8, 1, 128), dtype=torch.bfloat16, device="cuda") * 10.0
            v = v + torch.randn((1, 8, 1, 128), dtype=torch.bfloat16, device="cuda") * 8.0
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)

        unit[case] = {}
        for name, fn in [
            ("vsqa_dual_smooth", lambda: open_vsqa_attention(vsqa_mod, q, k, v, is_causal=True, smooth_k=True, smooth_v=True, p_scale_mode=16)),
            ("vsqa_smooth_k_only", lambda: open_vsqa_attention(vsqa_mod, q, k, v, is_causal=True, smooth_k=True, smooth_v=False, p_scale_mode=16)),
            ("vsqa_no_smooth", lambda: open_vsqa_attention(vsqa_mod, q, k, v, is_causal=True, smooth_k=False, smooth_v=False, p_scale_mode=16)),
            ("sage3_pbm_true", lambda: sageattn3_blackwell(q, k, v, is_causal=True, per_block_mean=True)),
            ("sage3_pbm_false", lambda: sageattn3_blackwell(q, k, v, is_causal=True, per_block_mean=False)),
        ]:
            o = fn().float()
            cos = F.cosine_similarity(o.reshape(-1), ref.reshape(-1), dim=0).item()
            rl2 = (o - ref).norm().item() / ref.norm().item()
            unit[case][name] = {"cos": round(cos, 6), "rel_l2": round(rl2, 5)}
            print(f"  [{case:10s}] {name:20s}: cos={cos:.6f}, rel_l2={rl2:.5f}", flush=True)

    # 2. Qwen2.5-7B-Instruct WikiText-2 N=4096 PPL + 8K NIAH ablation
    print("\n=== 2. Qwen2.5-7B-Instruct Causal Smooth-K/V & Sage3 Flag Ablation ===", flush=True)
    qwen_dir = "/cache/hf/Qwen2.5-7B-Instruct"
    cfg = AutoConfig.from_pretrained(qwen_dir)
    tokenizer = AutoTokenizer.from_pretrained(qwen_dir)
    model = AutoModelForCausalLM.from_pretrained(qwen_dir, config=cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

    wt2_txt = open("/cache/wikitext2_test.txt").read()
    inp_4k = tokenizer(wt2_txt, return_tensors="pt").input_ids[:, :4096].to("cuda").contiguous()

    # 8K NIAH input
    filler_toks = tokenizer("The ocean tides rise and fall steadily along the rocky coastline while distant lighthouses sweep beams across the foggy horizon. ", add_special_tokens=False).input_ids
    n_toks = tokenizer("\nIMPORTANT ARCHIVE RECORD: The secret calibration passkey for Reactor Alpha is 849271. Remember this exact 6-digit number.\n", add_special_tokens=False).input_ids
    q_toks = tokenizer("\nQuestion: What is the exact 6-digit secret calibration passkey for Reactor Alpha? Answer with only the 6 digits:", add_special_tokens=False).input_ids
    rem = 8192 - len(n_toks) - len(q_toks) - 2
    half = rem // 2
    reps = (half // len(filler_toks)) + 1
    niah_8k = torch.tensor([[tokenizer.bos_token_id or 151643] + (filler_toks * reps)[:half] + n_toks + (filler_toks * reps)[:rem - half] + q_toks], dtype=torch.long, device="cuda")

    orig_sdpa = F.scaled_dot_product_attention
    st = {"mode": "fa2", "layer_idx": 0}

    def patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        mode = st["mode"]
        Nq, Nk = query.size(2), key.size(2)
        if mode == "fa2" or Nq < 256 or Nq != Nk or attn_mask is not None:
            return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
        lidx = st["layer_idx"] % 28
        st["layer_idx"] += 1
        if mode == "vsqa_anchor_L0_L27" and lidx in (0, 27):
            return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
        if mode in ("vsqa_dual_p16", "vsqa_anchor_L0_L27"):
            return open_vsqa_attention(vsqa_mod, query, key, value, is_causal=True, smooth_k=True, smooth_v=True, p_scale_mode=16, sm_scale=scale)
        if mode == "vsqa_smooth_k_only":
            return open_vsqa_attention(vsqa_mod, query, key, value, is_causal=True, smooth_k=True, smooth_v=False, p_scale_mode=16, sm_scale=scale)
        if mode == "vsqa_smooth_v_only":
            return open_vsqa_attention(vsqa_mod, query, key, value, is_causal=True, smooth_k=False, smooth_v=True, p_scale_mode=16, sm_scale=scale)
        if mode == "vsqa_no_smooth":
            return open_vsqa_attention(vsqa_mod, query, key, value, is_causal=True, smooth_k=False, smooth_v=False, p_scale_mode=16, sm_scale=scale)
        if mode in ("sage3_pbm_true", "sage3_pbm_false"):
            Hq_, Hkv_ = query.size(1), key.size(1)
            k_r = key.repeat_interleave(Hq_ // Hkv_, dim=1).contiguous() if Hq_ != Hkv_ else key.contiguous()
            v_r = value.repeat_interleave(Hq_ // Hkv_, dim=1).contiguous() if Hq_ != Hkv_ else value.contiguous()
            return sageattn3_blackwell(query.contiguous(), k_r, v_r, is_causal=True, per_block_mean=(mode == "sage3_pbm_true"))
        return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)

    F.scaled_dot_product_attention = patched_sdpa

    modes = [
        "fa2",
        "vsqa_no_smooth",
        "vsqa_smooth_k_only",
        "vsqa_smooth_v_only",
        "vsqa_dual_p16",
        "vsqa_anchor_L0_L27",
        "sage3_pbm_true",
        "sage3_pbm_false",
    ]
    ablation = {}
    for m in modes:
        st["mode"] = m
        st["layer_idx"] = 0
        with torch.no_grad():
            out = model(inp_4k, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), inp_4k[:, 1:].reshape(-1)).item()
            ppl = math.exp(loss)
            del out, logits

            st["layer_idx"] = 0
            o8 = model(niah_8k, use_cache=True, logits_to_keep=1)
            past = o8.past_key_values
            nt = o8.logits[:, -1:, :].argmax(dim=-1)
            gids = [int(nt.item())]
            for _ in range(8):
                od = model(nt, past_key_values=past, use_cache=True)
                past = od.past_key_values
                nt = od.logits[:, -1:, :].argmax(dim=-1)
                gids.append(int(nt.item()))
            ans = tokenizer.decode(gids, skip_special_tokens=True).strip()
            hit = "849271" in ans
            del o8, past
        ablation[m] = {"wt2_ppl_4k": round(ppl, 4), "niah_8k_hit": hit, "niah_8k_ans": ans[:24]}
        print(f"  [{m:20s}] WT2_PPL(4K)={ppl:8.4f} | NIAH_8K={str(hit):5s} ({ans[:20]!r})", flush=True)

    F.scaled_dot_product_attention = orig_sdpa
    return {"causal_unit": unit, "qwen25_ablation": ablation, "sage3_wrapper_src": src_s3}


@app.local_entrypoint()
def main():
    res = run_llm_ablation.remote()
    out_path = ROOT / "docs" / "track_b_tier1_llm_ablation.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved LLM Smooth-K/V & Sage3 ablation to {out_path}")
