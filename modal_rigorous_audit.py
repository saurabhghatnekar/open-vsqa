"""
Rigorous Forensic Re-Benchmark for Open-VSQA v0.2.0 on Modal (1x RTX PRO 6000):
  1. Verifies AOT `pip install -e .` + upgraded `pytest` (including AC-only accuracy checks under DC outliers).
  2. Standalone BF16-in/BF16-out Attention Benchmark (256 MB L2 flush, 3 interleaved provider permutations,
     warmup=6..10, rep=12..25) strictly separating:
       - `open_vsqa_p16` (fidelity default, 3-CTA/SM for d=64)
       - `open_vsqa_p64` (max-throughput mode, 3-CTA/SM for d=64)
       - `sage2` (SageAttention2++ 8-bit)
       - `sage3` (SageAttention3 FP4)
       - `fa2`   (PyTorch BF16 SDPA)
  3. Honest Accuracy Audit (Gaussian + mean-removed AC-only error under +10x DC outliers) across all 5 backends.
  4. Real-Prose WikiText-2 Haystack NIAH (zero single-sentence repetition!) on BOTH Qwen2.5-7B-Instruct (YaRN 128K)
     and Meta-Llama-3.1-8B-Instruct (Native 128K), separating `p16`, `p64`, `sage2`, and `fa2`.
  5. Updated single-call C++ `open_vsqa.attention` E2E timing & PSNR on cached FLUX-12B (2048p) and CogVideoX-2b (d=64).
"""

import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
import modal

app = modal.App("open-vsqa-rigorous-audit")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

# Exact same cu128 image layer (zero rebuild!)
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
    .add_local_file(ROOT / "pyproject.toml", "/app/pyproject.toml")
    .add_local_file(ROOT / "setup.py", "/app/setup.py")
    .add_local_file(ROOT / "README.md", "/app/README.md")
    .add_local_file(ROOT / "open_vsqa" / "__init__.py", "/app/open_vsqa/__init__.py")
    .add_local_file(ROOT / "open_vsqa" / "kv_cache.py", "/app/open_vsqa/kv_cache.py")
    .add_local_file(ROOT / "tests" / "test_api_and_cpu.py", "/app/tests/test_api_and_cpu.py")
    .add_local_file(ROOT / "tests" / "test_universal_nvfp4.py", "/app/tests/test_universal_nvfp4.py")
    .add_local_file(ROOT / "docs" / "rigorous_audit_v02.json", "/app/docs/rigorous_audit_v02.json")
    .add_local_file(
        ROOT / "docs" / "vbench_official_hybrid_s4_last10_480p_s4_seeds1.json",
        "/app/docs/vbench_official_hybrid_s4_last10_480p_s4_seeds1.json",
    )
    .add_local_file(ROOT / "docs" / "human_ab_results.json", "/app/docs/human_ab_results.json")
    .add_local_file(ROOT / "kernels" / "vsqa_sm120.cu", "/app/kernels/vsqa_sm120.cu")
    .add_local_file(ROOT / "kernels" / "dit_ops_sm120.cu", "/app/kernels/dit_ops_sm120.cu")
)


def _time_l2_flushed_ms(fn, l2_buf, warmup=6, rep=20):
    import torch
    for _ in range(warmup):
        l2_buf.zero_()
        fn()
    torch.cuda.synchronize()
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        l2_buf.zero_()
        ev_s[i].record()
        fn()
        ev_e[i].record()
    torch.cuda.synchronize()
    return sum(s.elapsed_time(e) for s, e in zip(ev_s, ev_e)) / rep


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=3600,
    volumes={"/cache": vol},
)
def run_rigorous_audit():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.multi_processor_count} SMs, {props.total_memory/(1024**3):.1f} GB) | Torch {torch.__version__}", flush=True)

    # Linker shim + pytest
    for dst, src in [("/usr/local/bin/clang++", "/usr/bin/g++"), ("/usr/local/bin/clang", "/usr/bin/gcc")]:
        if not os.path.exists(dst) and os.path.exists(src):
            os.symlink(src, dst)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest", "wheel"], check=True)

    # 1. AOT install + upgraded pytest (with AC-only assertions)
    print("\n=== 1. AOT Install & Upgraded AC-Checked PyTest ===", flush=True)
    env = os.environ.copy()
    env["CXX"] = "g++"
    env["LDSHARED"] = "g++ -pthread -shared"
    env["LDCXXSHARED"] = "g++ -pthread -shared"
    env["MAX_JOBS"] = "8"
    t0 = time.perf_counter()
    r_pip = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", "/app"],
        env=env, capture_output=True, text=True,
    )
    pip_s = time.perf_counter() - t0
    if r_pip.returncode != 0:
        print("PIP ERR:", r_pip.stderr[-1500:], flush=True)
        raise RuntimeError("pip install failed")
    r_pt = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "/app/tests/test_universal_nvfp4.py"],
        capture_output=True, text=True,
    )
    print(r_pt.stdout, flush=True)
    if r_pt.returncode != 0:
        print("PYTEST ERR:", r_pt.stderr[-1200:], flush=True)
        raise RuntimeError("pytest failed")

    import importlib
    sys.path.insert(0, "/app")
    importlib.invalidate_caches()
    import open_vsqa

    # Load cached Sage2++ and Sage3 wheels
    w3_dir = "/cache/sage3_wheels_py312_cu128"
    whls3 = [f for f in os.listdir(w3_dir) if f.endswith(".whl")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", os.path.join(w3_dir, whls3[0])], check=True)
    from sageattn3 import sageattn3_blackwell as sage3_fn

    w2_dir = "/cache/sage2_wheels_py312_cu128"
    whls2 = [f for f in os.listdir(w2_dir) if f.endswith(".whl")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", os.path.join(w2_dir, whls2[0])], check=True)
    from sageattention import sageattn as sage2_fn

    # =========================================================================
    # 2. Honest Accuracy Audit (Gaussian + AC-Only Error Under +10x DC Outliers)
    # =========================================================================
    print("\n=== 2. Honest Accuracy Audit (Gaussian & AC-Only DC-Outlier Error) ===", flush=True)
    acc_audit = []
    acc_cases = [
        ("d128_bidir_gauss",  8, 8, 1024, 128, False, False),
        ("d128_bidir_dc10x",  8, 8, 1024, 128, False, True),
        ("d128_causal_gauss", 8, 8, 1024, 128, True,  False),
        ("d128_causal_dc10x", 8, 8, 1024, 128, True,  True),
        ("d64_bidir_gauss",   8, 8, 1024,  64, False, False),
        ("d64_bidir_dc10x",   8, 8, 1024,  64, False, True),
        ("d64_causal_gauss",  8, 8, 1024,  64, True,  False),
    ]
    for lbl, Hq, Hkv, N, D, causal, dc in acc_cases:
        torch.manual_seed(42)
        q = torch.randn((1, Hq, N, D), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, Hkv, N, D), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, Hkv, N, D), dtype=torch.bfloat16, device="cuda")
        if dc:
            k = k + torch.randn((1, Hkv, 1, D), dtype=torch.bfloat16, device="cuda") * 10.0
            v = v + torch.randn((1, Hkv, 1, D), dtype=torch.bfloat16, device="cuda") * 8.0
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)
        v_mean = v.float().mean(dim=2, keepdim=True)
        ref_ac = ref - v_mean
        row = {"case": lbl, "D": D, "causal": causal, "dc": dc, "backends": {}}
        for bname, fn in [
            ("fa2_bf16", lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal)),
            ("vsqa_p16", lambda: open_vsqa.attention(q, k, v, is_causal=causal, p_scale_mode=16, use_d64_bn128=False)),
            ("vsqa_p64", lambda: open_vsqa.attention(q, k, v, is_causal=causal, p_scale_mode=64, use_d64_bn128=False)),
            ("sage2",    lambda: sage2_fn(q, k, v, tensor_layout="HND", is_causal=causal)),
            ("sage3",    lambda: sage3_fn(q, k, v, is_causal=causal)),
        ]:
            o = fn().float()
            cos_full = F.cosine_similarity(o.reshape(-1), ref.reshape(-1), dim=0).item()
            rl2_full = (o - ref).norm().item() / ref.norm().item()
            o_ac = o - v_mean
            cos_ac = F.cosine_similarity(o_ac.reshape(-1), ref_ac.reshape(-1), dim=0).item()
            rl2_ac = (o_ac - ref_ac).norm().item() / ref_ac.norm().item()
            row["backends"][bname] = {
                "cos_full": round(cos_full, 6), "rel_l2_full": round(rl2_full, 4),
                "cos_ac": round(cos_ac, 6), "rel_l2_ac": round(rl2_ac, 4),
            }
        acc_audit.append(row)
        print(
            f"  [{lbl:18s}] fa2_bf16(ac={row['backends']['fa2_bf16']['rel_l2_ac']:.3f}) | "
            f"p16(full={row['backends']['vsqa_p16']['rel_l2_full']:.3f}, ac={row['backends']['vsqa_p16']['rel_l2_ac']:.3f}) | "
            f"p64(ac={row['backends']['vsqa_p64']['rel_l2_ac']:.3f}) | "
            f"sage2(ac={row['backends']['sage2']['rel_l2_ac']:.3f}) | "
            f"sage3(ac={row['backends']['sage3']['rel_l2_ac']:.3f}, cos={row['backends']['sage3']['cos_full']:.4f})",
            flush=True,
        )
        del q, k, v, ref
        torch.cuda.empty_cache()

    # =========================================================================
    # 3. Rigorous L2-Flushed, 3-Permutation Standalone BF16-in/out Benchmark
    # =========================================================================
    print("\n=== 3. Rigorous Standalone Benchmark (256 MB L2 Flush, 3 Interleaved Permutations) ===", flush=True)
    l2_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    perm_orders = [
        ["fa2", "sage2", "sage3", "vsqa_p16", "vsqa_p64"],
        ["vsqa_p64", "vsqa_p16", "sage3", "sage2", "fa2"],
        ["sage2", "vsqa_p16", "fa2", "vsqa_p64", "sage3"],
    ]
    cases = [
        ("CogVideoX_d64_17.8K_bidir", 30, 30, 17776,  64,  False),
        ("d64_32K_causal_GQA",        32, 8,  32768,  64,  True),
        ("d64_64K_causal_GQA",        32, 8,  65536,  64,  True),
        ("FLUX_2048p_d128_bidir",     24, 24, 16640,  128, False),
        ("Wan2.1_480p_d128_bidir",    12, 12, 25088,  128, False),
        ("Llama3-8B_8K_causal",       32, 8,  8192,   128, True),
        ("Llama3-8B_32K_causal",      32, 8,  32768,  128, True),
        ("Llama3-8B_64K_causal",      32, 8,  65536,  128, True),
        ("Llama3-8B_128K_causal",     32, 8,  131072, 128, True),
    ]
    standalone_rows = []
    for lbl, Hq, Hkv, N, D, causal in cases:
        flops = (2.0 if causal else 4.0) * Hq * N * N * D
        warmup = 4 if N >= 65536 else 8
        rep = 8 if N >= 131072 else (12 if N >= 65536 else 20)
        q = torch.randn((1, Hq, N, D), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, Hkv, N, D), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, Hkv, N, D), dtype=torch.bfloat16, device="cuda")
        k_r = k.repeat_interleave(Hq // Hkv, dim=1).contiguous() if Hq != Hkv else k
        v_r = v.repeat_interleave(Hq // Hkv, dim=1).contiguous() if Hq != Hkv else v

        fns = {
            "fa2":      lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=(Hq != Hkv)),
            "sage2":    lambda: sage2_fn(q, k, v, tensor_layout="HND", is_causal=causal),
            "sage3":    lambda: sage3_fn(q, k_r, v_r, is_causal=causal),
            "vsqa_p16": lambda: open_vsqa.attention(q, k, v, is_causal=causal, p_scale_mode=16, use_d64_bn128=False),
            "vsqa_p64": lambda: open_vsqa.attention(q, k, v, is_causal=causal, p_scale_mode=64, use_d64_bn128=False),
        }
        round_ms = {name: [] for name in fns}
        for order in perm_orders:
            for name in order:
                ms = _time_l2_flushed_ms(fns[name], l2_buf, warmup=warmup, rep=rep)
                round_ms[name].append(ms)

        med = {name: statistics.median(vals) for name, vals in round_ms.items()}
        tf = {name: flops / (med[name] * 1e9) for name in med}
        row = {
            "label": lbl, "Hq": Hq, "Hkv": Hkv, "N": N, "D": D, "causal": causal,
            "warmup": warmup, "rep": rep,
            "ms": {k_: round(v_, 3) for k_, v_ in med.items()},
            "tflops": {k_: round(v_, 1) for k_, v_ in tf.items()},
            "round_ms": {k_: [round(x, 3) for x in vals] for k_, vals in round_ms.items()},
            "p16_vs_fa2": round(med["fa2"] / med["vsqa_p16"], 2),
            "p16_vs_sage2": round(med["sage2"] / med["vsqa_p16"], 2),
            "p16_vs_sage3": round(med["sage3"] / med["vsqa_p16"], 2),
            "p64_vs_fa2": round(med["fa2"] / med["vsqa_p64"], 2),
            "p64_vs_sage2": round(med["sage2"] / med["vsqa_p64"], 2),
            "p64_vs_sage3": round(med["sage3"] / med["vsqa_p64"], 2),
        }
        standalone_rows.append(row)
        print(
            f"  [{lbl:25s}] p16={med['vsqa_p16']:6.2f}ms({tf['vsqa_p16']:5.1f}T) | "
            f"p64={med['vsqa_p64']:6.2f}ms({tf['vsqa_p64']:5.1f}T) | "
            f"sage2={med['sage2']:6.2f}ms | sage3={med['sage3']:6.2f}ms | fa2={med['fa2']:6.2f}ms "
            f"| p16/s2={row['p16_vs_sage2']}x p64/s2={row['p64_vs_sage2']}x",
            flush=True,
        )
        del q, k, v, k_r, v_r
        gc.collect()
        torch.cuda.empty_cache()

    del l2_buf
    torch.cuda.empty_cache()

    # =========================================================================
    # 4. Real-Prose WikiText-2 Haystack NIAH (Zero Sentence Repetition!)
    # =========================================================================
    print("\n=== 4. Real-Prose WikiText-2 Haystack NIAH (Qwen2.5-7B & Llama-3.1-8B) ===", flush=True)
    wt2_raw = open("/cache/wikitext2_test.txt").read()
    # Strip empty headers and keep continuous natural Wikipedia articles
    wt2_prose = "\n".join(line.strip() for line in wt2_raw.splitlines() if line.strip() and not line.strip().startswith("="))

    orig_sdpa = F.scaled_dot_product_attention
    st = {"mode": "fa2", "calls": 0, "kv_caches": None, "layer_idx": 0, "n_layers": 28}

    def patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        mode = st["mode"]
        Nq, Nk = query.size(2), key.size(2)
        if mode == "vsqa_stream_kv_p16" and st["kv_caches"] is not None:
            lidx = st["layer_idx"] % st["n_layers"]
            st["layer_idx"] += 1
            st["calls"] += 1
            cache = st["kv_caches"][lidx]
            k_in, v_in = key, value
            if k_in.size(1) != cache.num_kv_heads:
                g = k_in.size(1) // cache.num_kv_heads
                k_in = k_in[:, ::g, :, :]
                v_in = v_in[:, ::g, :, :]
            if cache.seqlen == 0:
                return cache.prefill(query, k_in, v_in, is_causal=True, p_scale_mode=16, sm_scale=scale)
            return cache.append_and_attend(
                query, k_in[:, :, -Nq:, :], v_in[:, :, -Nq:, :], is_causal=True, p_scale_mode=16, sm_scale=scale
            )
        if mode == "fa2" or Nq < 256 or Nq != Nk or attn_mask is not None:
            return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
        st["calls"] += 1
        if mode == "vsqa_p16":
            return open_vsqa.attention(query, key, value, is_causal=True, p_scale_mode=16, sm_scale=scale)
        if mode == "vsqa_p64":
            return open_vsqa.attention(query, key, value, is_causal=True, p_scale_mode=64, sm_scale=scale)
        if mode == "vsqa_no_smooth":
            return open_vsqa.attention(query, key, value, is_causal=True, smooth_k=False, smooth_v=False, p_scale_mode=16, sm_scale=scale)
        if mode == "vsqa_smooth_k_only":
            return open_vsqa.attention(query, key, value, is_causal=True, smooth_k=True, smooth_v=False, p_scale_mode=16, sm_scale=scale)
        if mode == "sage2":
            return sage2_fn(query, key, value, tensor_layout="HND", is_causal=True, sm_scale=scale)
        return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)

    def _run_real_prose_niah(model, tok, prose_ids, ctx_len, depth_frac, passkey, mode):
        needle = f"\n\n[ARCHIVAL NOTE: The secret calibration passkey for Reactor Alpha is {passkey}. Remember this exact 6-digit number.]\n\n"
        question = "\n\nQuestion: According to the archival note in the text above, what is the exact 6-digit secret calibration passkey for Reactor Alpha? Answer with only the 6 digits:"
        ntoks = tok(needle, add_special_tokens=False).input_ids
        qtoks = tok(question, add_special_tokens=False).input_ids
        rem = ctx_len - len(ntoks) - len(qtoks) - 2
        pre_n = int(rem * depth_frac)
        post_n = rem - pre_n
        # Slice non-overlapping real Wikipedia tokens (WikiText-2 test is ~250K-300K tokens!)
        if len(prose_ids) >= pre_n + post_n:
            pre_ids = prose_ids[:pre_n]
            post_ids = prose_ids[pre_n : pre_n + post_n]
        else:
            reps = ((pre_n + post_n) // len(prose_ids)) + 2
            pool = prose_ids * reps
            pre_ids = pool[:pre_n]
            post_ids = pool[pre_n : pre_n + post_n]
        bos = tok.bos_token_id if tok.bos_token_id is not None else 151643
        full_ids = torch.tensor([[bos] + pre_ids + ntoks + post_ids + qtoks], dtype=torch.long, device="cuda")

        st["mode"] = mode
        st["calls"] = 0
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            t0 = time.perf_counter()
            out = model(full_ids, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t0
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            past = out.past_key_values
            nt = out.logits[:, -1:, :].argmax(dim=-1)
            gids = [int(nt.item())]
            for _ in range(9):
                od = model(nt, past_key_values=past, use_cache=True)
                past = od.past_key_values
                nt = od.logits[:, -1:, :].argmax(dim=-1)
                gids.append(int(nt.item()))
            ans = tok.decode(gids, skip_special_tokens=True).strip()
            hit = passkey in ans
            del out, past, full_ids
        return {"hit": hit, "prefill_s": round(prefill_s, 3), "peak_gb": round(peak_gb, 2), "ans": ans[:24], "layers": st["calls"]}

    real_prose_niah = {}
    F.scaled_dot_product_attention = patched_sdpa

    for mname, mdir, use_yarn in [
        ("Qwen2.5-7B-Instruct", "/cache/hf/Qwen2.5-7B-Instruct", True),
        ("Meta-Llama-3.1-8B-Instruct", "/cache/hf/Meta-Llama-3.1-8B-Instruct", False),
    ]:
        if not os.path.exists(os.path.join(mdir, "config.json")):
            print(f"Skipping {mname} (not in /cache)", flush=True)
            continue
        cfg = AutoConfig.from_pretrained(mdir)
        if use_yarn:
            rp_old = getattr(cfg, "rope_parameters", None)
            theta_q = getattr(cfg, "rope_theta", None) or (rp_old.get("rope_theta") if isinstance(rp_old, dict) else None) or 1000000.0
            yarn_cfg = {"rope_type": "yarn", "type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768, "rope_theta": float(theta_q)}
            cfg.rope_theta = float(theta_q)
            cfg.rope_scaling = yarn_cfg
            if hasattr(cfg, "rope_parameters"):
                cfg.rope_parameters = dict(yarn_cfg)
            cfg.max_position_embeddings = 131072
        tok = AutoTokenizer.from_pretrained(mdir)
        prose_ids = tok(wt2_prose, add_special_tokens=False).input_ids
        print(f"Loaded {mname} | WikiText-2 unique prose tokens: {len(prose_ids)}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(mdir, config=cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

        # Warmup once on 4K so CUDA graphs/allocators are hot
        _ = _run_real_prose_niah(model, tok, prose_ids, 4096, 0.5, "111111", "fa2")
        _ = _run_real_prose_niah(model, tok, prose_ids, 4096, 0.5, "111111", "vsqa_p16")

        # 4a. WikiText-2 Test PPL (N=4096 & N=8192) comparing fa2 / vsqa_no_smooth / vsqa_smooth_k_only / vsqa_p16 / vsqa_p64 / sage2
        tok_wt2 = tok(wt2_raw, return_tensors="pt").input_ids.to("cuda")
        ppl_res = {}
        for seq_n in [4096, 8192]:
            inp = tok_wt2[:, :seq_n].contiguous()
            ppl_res[f"seq_{seq_n}"] = {}
            for bk in ["fa2", "vsqa_no_smooth", "vsqa_smooth_k_only", "vsqa_p16", "vsqa_p64", "sage2"]:
                st["mode"] = bk
                st["calls"] = 0
                gc.collect()
                torch.cuda.empty_cache()
                with torch.no_grad():
                    t0_p = time.perf_counter()
                    out_p = model(inp, use_cache=False)
                    torch.cuda.synchronize()
                    dt_p = time.perf_counter() - t0_p
                    logits_p = out_p.logits[:, :-1, :].float()
                    loss_p = F.cross_entropy(logits_p.reshape(-1, logits_p.size(-1)), inp[:, 1:].reshape(-1)).item()
                    ppl_v = math.exp(loss_p)
                    del out_p, logits_p
                ppl_res[f"seq_{seq_n}"][bk] = {"ppl": round(ppl_v, 4), "prefill_s": round(dt_p, 3), "layers": st["calls"]}
            print(
                f"  [{mname:26s} WT2 N={seq_n}] " +
                " | ".join(f"{bk}={ppl_res[f'seq_{seq_n}'][bk]['ppl']:.3f}" for bk in ["fa2", "vsqa_no_smooth", "vsqa_smooth_k_only", "vsqa_p16", "vsqa_p64", "sage2"]),
                flush=True,
            )
        # 4b. Real-LLM Streaming Frozen-Anchor NVFP4 KV-Cache Test (Prefill 4K -> Stream 4K..8K in 512-tok chunks + 32 1-tok decodes)
        n_layers = len(model.model.layers)
        h_kv = model.config.num_key_value_heads
        d_head = model.config.hidden_size // model.config.num_attention_heads
        inp_8k = tok_wt2[:, :8192].contiguous()
        stream_res = {}
        for sbk in ["fa2", "vsqa_stream_kv_p16"]:
            st["mode"] = sbk
            st["calls"] = 0
            st["layer_idx"] = 0
            st["n_layers"] = n_layers
            st["kv_caches"] = (
                [open_vsqa.OpenVSQAKVCache(1, h_kv, d_head, max_seqlen=8192, device="cuda") for _ in range(n_layers)]
                if sbk == "vsqa_stream_kv_p16" else None
            )
            gc.collect()
            torch.cuda.empty_cache()
            nll_sum = 0.0
            nll_cnt = 0
            with torch.no_grad():
                # Chunk 0: 0..4096 (freezes Smooth-K/V anchors!)
                out0 = model(inp_8k[:, :4096], use_cache=True)
                past_s = out0.past_key_values
                # Predict token 4096 from last prefill logit
                last_logit = out0.logits[:, -1:, :].float()
                nll_sum += F.cross_entropy(last_logit.reshape(-1, last_logit.size(-1)), inp_8k[:, 4096:4097].reshape(-1), reduction="sum").item()
                nll_cnt += 1
                del out0, last_logit
                # Stream 4096..8160 in 512-token chunks (using ONLY frozen prefill anchors!)
                pos = 4096
                while pos < 8160:
                    nxt = min(pos + 512, 8160)
                    oc = model(inp_8k[:, pos:nxt], past_key_values=past_s, use_cache=True)
                    past_s = oc.past_key_values
                    lg = oc.logits.float()
                    # lg[:, :-1] predicts pos+1..nxt-1; lg[:, -1] predicts nxt
                    tgt = inp_8k[:, pos + 1 : nxt + 1]
                    nll_sum += F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="sum").item()
                    nll_cnt += tgt.numel()
                    del oc, lg
                    pos = nxt
                # Stream final 31 single-token decode steps (8160..8191)
                for p1 in range(8160, 8191):
                    od = model(inp_8k[:, p1 : p1 + 1], past_key_values=past_s, use_cache=True)
                    past_s = od.past_key_values
                    lg = od.logits[:, -1:, :].float()
                    nll_sum += F.cross_entropy(lg.reshape(-1, lg.size(-1)), inp_8k[:, p1 + 1 : p1 + 2].reshape(-1), reduction="sum").item()
                    nll_cnt += 1
                    del od, lg
                del past_s
            entry_s = {"cont_4k_to_8k_ppl": round(math.exp(nll_sum / nll_cnt), 4), "tokens_scored": nll_cnt}
            if st["kv_caches"] is not None:
                kv_mb = sum(c.kv_bytes() for c in st["kv_caches"]) / (1024 ** 2)
                bf_mb = sum(c.bf16_equivalent_bytes() for c in st["kv_caches"]) / (1024 ** 2)
                entry_s["nvfp4_kv_mb"] = round(kv_mb, 2)
                entry_s["bf16_kv_mb"] = round(bf_mb, 2)
                entry_s["kv_compression_ratio"] = round(bf_mb / kv_mb, 2)
                st["kv_caches"] = None
            stream_res[sbk] = entry_s
        print(
            f"  [{mname:26s} Stream Frozen-KV 4K->8K] fa2_ppl={stream_res['fa2']['cont_4k_to_8k_ppl']:.3f} | "
            f"vsqa_frozen_kv_ppl={stream_res['vsqa_stream_kv_p16']['cont_4k_to_8k_ppl']:.3f} "
            f"({stream_res['vsqa_stream_kv_p16']['nvfp4_kv_mb']} MB vs {stream_res['vsqa_stream_kv_p16']['bf16_kv_mb']} MB = "
            f"{stream_res['vsqa_stream_kv_p16']['kv_compression_ratio']}x KV compression!)",
            flush=True,
        )
        del tok_wt2, inp_8k

        mres = {"unique_prose_tokens": len(prose_ids), "wt2_ppl": ppl_res, "streaming_frozen_kv_4k_to_8k": stream_res, "cells": {}}
        test_grid = [
            (8192,   0.50, "849271"),
            (32768,  0.50, "391645"),
            (65536,  0.20, "614820"),
            (65536,  0.50, "720518"),
            (65536,  0.80, "293746"),
            (128000, 0.20, "482915"),
            (128000, 0.50, "583904"),
            (128000, 0.80, "917362"),
        ]
        for clen, dfrac, pk in test_grid:
            ckey = f"{clen}@{int(dfrac*100)}%"
            mres["cells"][ckey] = {}
            for bk in ["fa2", "vsqa_p16", "vsqa_p64", "sage2"]:
                r = _run_real_prose_niah(model, tok, prose_ids, clen, dfrac, pk, bk)
                mres["cells"][ckey][bk] = r
            print(
                f"  [{mname:26s} {ckey:11s}] " +
                " | ".join(
                    f"{bk}={'OK' if mres['cells'][ckey][bk]['hit'] else 'FAIL'}({mres['cells'][ckey][bk]['prefill_s']:.2f}s)"
                    for bk in ["fa2", "vsqa_p16", "vsqa_p64", "sage2"]
                ),
                flush=True,
            )
        mres["scores"] = {
            bk: f"{sum(int(mres['cells'][c][bk]['hit']) for c in mres['cells'])}/{len(test_grid)}"
            for bk in ["fa2", "vsqa_p16", "vsqa_p64", "sage2"]
        }
        print(f"  => {mname} Real-Prose NIAH Scores: {mres['scores']}", flush=True)
        real_prose_niah[mname] = mres
        del model
        gc.collect()
        torch.cuda.empty_cache()

    F.scaled_dot_product_attention = orig_sdpa

    # =========================================================================
    # 5. Updated Single-Call C++ `open_vsqa.attention` E2E on Cached FLUX & CogVideoX
    # =========================================================================
    print("\n=== 5. Updated Single-Call C++ `open_vsqa.attention` on FLUX-12B (2048p) & CogVideoX-2b (d=64) ===", flush=True)
    nonwan_cpp_e2e = {}

    def _psnr(a, b):
        mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
        return 99.0 if mse < 1e-8 else round(10.0 * math.log10((255.0 ** 2) / mse), 3)

    hstate = {"mode": "fa2", "calls": 0}
    def patched_dit_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        mode = hstate["mode"]
        Nq, Nk, D = query.size(2), key.size(2), query.size(3)
        if mode == "fa2" or attn_mask is not None or D not in (64, 128) or Nq < 1024 or Nk < 1024:
            return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
        hstate["calls"] += 1
        if mode == "vsqa_p16":
            return open_vsqa.attention(query, key, value, is_causal=is_causal, p_scale_mode=16, sm_scale=scale, use_d64_bn128=False)
        if mode == "vsqa_p64":
            return open_vsqa.attention(query, key, value, is_causal=is_causal, p_scale_mode=64, sm_scale=scale, use_d64_bn128=False)
        if mode == "sage2":
            return sage2_fn(query, key, value, tensor_layout="HND", is_causal=is_causal, sm_scale=scale)
        if mode == "sage3":
            q_c, k_c, v_c = query.contiguous(), key.contiguous(), value.contiguous()
            if q_c.size(1) != k_c.size(1):
                rep = q_c.size(1) // k_c.size(1)
                k_c = k_c.repeat_interleave(rep, dim=1).contiguous()
                v_c = v_c.repeat_interleave(rep, dim=1).contiguous()
            return sage3_fn(q_c, k_c, v_c, is_causal=is_causal)
        return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)

    # Check cached FLUX path
    flux_dir = None
    for cand in ["/cache/hf/shuttle-3-diffusion", "/cache/hf/FLUX.1-schnell"]:
        if os.path.exists(os.path.join(cand, "model_index.json")):
            flux_dir = cand
            break
    if flux_dir:
        from diffusers import FluxPipeline
        print(f"Testing C++ open_vsqa.attention on cached FLUX ({flux_dir}) @ 2048x2048...", flush=True)
        pipe_flux = FluxPipeline.from_pretrained(flux_dir, torch_dtype=torch.bfloat16).to("cuda")
        F.scaled_dot_product_attention = patched_dit_sdpa
        bks = ["fa2", "vsqa_p16", "vsqa_p64", "sage2", "sage3"]
        for bk in bks:
            hstate["mode"] = bk
            gen = torch.Generator(device="cuda").manual_seed(1)
            _ = pipe_flux("warmup", height=2048, width=2048, num_inference_steps=4, guidance_scale=0.0, generator=gen).images[0]
            torch.cuda.synchronize()
        flux_prompts = [
            "Cinematic night street photograph of a rainy neon alley in Tokyo with reflections on wet asphalt, 35mm film grain.",
            "National Geographic telephoto portrait of a snow leopard on a snowy Himalayan ridge in golden sunrise light.",
        ]
        flux_runs = []
        for pi, pr in enumerate(flux_prompts):
            entry = {"prompt": pr, "backends": {}}
            ref_arr = None
            for bk in bks:
                hstate["mode"] = bk
                hstate["calls"] = 0
                gen = torch.Generator(device="cuda").manual_seed(100 + pi)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                img = pipe_flux(pr, height=2048, width=2048, num_inference_steps=4, guidance_scale=0.0, generator=gen).images[0]
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                arr = np.array(img)
                if bk == "fa2":
                    ref_arr = arr
                entry["backends"][bk] = {"e2e_s": round(dt, 3), "psnr_vs_fa2": 99.0 if bk == "fa2" else _psnr(arr, ref_arr), "calls": hstate["calls"]}
            flux_runs.append(entry)
            print("  [FLUX 2048p C++] " + " | ".join(f"{bk}={entry['backends'][bk]['e2e_s']:.2f}s(PSNR={entry['backends'][bk]['psnr_vs_fa2']:.1f})" for bk in bks), flush=True)
        nonwan_cpp_e2e["flux_2048p"] = {
            "model_dir": flux_dir,
            "runs": flux_runs,
            "mean_e2e_s": {bk: round(statistics.mean(r["backends"][bk]["e2e_s"] for r in flux_runs), 3) for bk in bks},
            "mean_psnr": {bk: round(statistics.mean(r["backends"][bk]["psnr_vs_fa2"] for r in flux_runs), 2) for bk in bks},
        }
        F.scaled_dot_product_attention = orig_sdpa
        del pipe_flux
        gc.collect()
        torch.cuda.empty_cache()

    cog_dir = "/cache/hf/CogVideoX-2b"
    if os.path.exists(os.path.join(cog_dir, "model_index.json")):
        from diffusers import CogVideoXPipeline
        print(f"Testing C++ open_vsqa.attention (3-CTA d=64) on cached CogVideoX-2b...", flush=True)
        pipe_cog = CogVideoXPipeline.from_pretrained(cog_dir, torch_dtype=torch.bfloat16).to("cuda")
        F.scaled_dot_product_attention = patched_dit_sdpa
        bks = ["fa2", "vsqa_p16", "vsqa_p64", "sage2", "sage3"]
        for bk in bks:
            hstate["mode"] = bk
            gen = torch.Generator(device="cuda").manual_seed(1)
            _ = pipe_cog("warmup", num_frames=49, num_inference_steps=2, guidance_scale=6.0, generator=gen).frames[0]
            torch.cuda.synchronize()
        cog_prompts = [
            "A cinematic tracking shot of a neon-lit street in Tokyo during gentle rain, reflections shimmering on wet asphalt.",
            "A towering waterfall plunging into a misty emerald canyon pool surrounded by lush ferns in bright morning sunlight.",
        ]
        cog_runs = []
        for pi, pr in enumerate(cog_prompts):
            entry = {"prompt": pr, "backends": {}}
            ref_arr = None
            for bk in bks:
                hstate["mode"] = bk
                hstate["calls"] = 0
                gen = torch.Generator(device="cuda").manual_seed(200 + pi)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out_pil = pipe_cog(pr, num_frames=49, num_inference_steps=25, guidance_scale=6.0, generator=gen).frames[0]
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                arr = np.stack([np.array(im) for im in out_pil], axis=0)
                if bk == "fa2":
                    ref_arr = arr
                entry["backends"][bk] = {"e2e_s": round(dt, 3), "psnr_vs_fa2": 99.0 if bk == "fa2" else _psnr(arr, ref_arr), "calls": hstate["calls"]}
            cog_runs.append(entry)
            print("  [CogVideoX-2b C++ 3-CTA] " + " | ".join(f"{bk}={entry['backends'][bk]['e2e_s']:.2f}s(PSNR={entry['backends'][bk]['psnr_vs_fa2']:.1f})" for bk in bks), flush=True)
        nonwan_cpp_e2e["cogvideox_2b"] = {
            "runs": cog_runs,
            "mean_e2e_s": {bk: round(statistics.mean(r["backends"][bk]["e2e_s"] for r in cog_runs), 3) for bk in bks},
            "mean_psnr": {bk: round(statistics.mean(r["backends"][bk]["psnr_vs_fa2"] for r in cog_runs), 2) for bk in bks},
        }
        F.scaled_dot_product_attention = orig_sdpa
        del pipe_cog
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "hardware": {"gpu_name": props.name, "sm_count": props.multi_processor_count, "torch": torch.__version__},
        "package_ci": {"pip_install_s": round(pip_s, 1), "pytest_passed_with_ac_checks": True},
        "accuracy_audit": acc_audit,
        "standalone_l2flushed_3perm": standalone_rows,
        "real_prose_wikitext2_niah": real_prose_niah,
        "nonwan_cpp_e2e": nonwan_cpp_e2e,
    }


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=900,
)
def run_pytest_ci():
    import importlib
    import torch

    os.chdir("/app")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.multi_processor_count} SMs, sm_{props.major}{props.minor}), PyTorch {torch.__version__}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest", "wheel"], check=True)
    env = os.environ.copy()
    env["CC"] = "gcc"
    env["CXX"] = "g++"
    env["LDSHARED"] = "g++ -pthread -shared"
    env["LDCXXSHARED"] = "g++ -pthread -shared"
    env["MAX_JOBS"] = "8"
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", "."], env=env, check=True)
    pip_s = time.perf_counter() - t0
    print(f"AOT pip install -e . succeeded in {pip_s:.1f}s", flush=True)
    sys.path.insert(0, "/app")
    importlib.invalidate_caches()
    import open_vsqa._C  # noqa: F401
    import open_vsqa._dit_ops  # noqa: F401
    print("Verified AOT extensions open_vsqa._C and open_vsqa._dit_ops loaded cleanly.", flush=True)
    subprocess.run([sys.executable, "-m", "pytest", "-v", "tests/"], check=True)
    return {"gpu": props.name, "sm": f"sm_{props.major}{props.minor}", "torch": torch.__version__, "pip_install_s": round(pip_s, 1)}


@app.local_entrypoint()
def main(pytest_only: bool = False):
    if pytest_only:
        res = run_pytest_ci.remote()
        print("Blackwell CI PASS:", json.dumps(res, indent=2))
        return
    res = run_rigorous_audit.remote()
    out_path = ROOT / "docs" / "rigorous_audit_v02.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Saved rigorous audit results to {out_path}")
