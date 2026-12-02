"""
Option C (9.5/10 Push) — Full Verification on Modal (1x RTX-PRO-6000):
  1. End-to-end `pip install --no-build-isolation -e .` + `pytest -v tests/test_universal_nvfp4.py`
     (verifying AOT packaging + all 12 unit tests including d=64 BN=128, causal, GQA, sparse).
  2. Upgraded Kernel Microbenchmarks:
     - d=64 BN=128 vs d=64 BN=64 (3 CTA/SM) vs SageAttention2++ vs SageAttention3 vs FA2
     - Single-call C++ fused `open_vsqa.attention` speedup on FLUX 2048p, Wan2.1, CogVideoX, 8K-128K LLMs
  3. Full 20-Cell Needle-in-a-Haystack Heatmap (5 depths: 10/30/50/70/90% x 4 lengths: 8K/32K/64K/128K)
     on `Qwen/Qwen2.5-7B-Instruct` (Open-VSQA vs BF16 FA2).
  4. Second LLM Family: `NousResearch/Meta-Llama-3.1-8B-Instruct` (native 128K context, Hq=32, Hkv=8, d=128, 32 layers):
     - WikiText-2 Test PPL (N=4096 & N=8192) + Smooth-K/V ablation
     - 8K / 32K / 64K / 128K NIAH exact retrieval, E2E prefill speedup, and real 8B peak VRAM wall vs SageAttention3!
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

app = modal.App("open-vsqa-tier3-option-c")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

# Exact same cu128 image layer (zero image rebuild! Only adds pytest at runtime if missing)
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
    .add_local_file(ROOT / "tests" / "test_universal_nvfp4.py", "/app/tests/test_universal_nvfp4.py")
    .add_local_file(ROOT / "kernels" / "vsqa_sm120.cu", "/app/kernels/vsqa_sm120.cu")
    .add_local_file(ROOT / "kernels" / "dit_ops_sm120.cu", "/app/kernels/dit_ops_sm120.cu")
)


def _bench_ms(fn, warmup=2, iters=6):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=3600,
    volumes={"/cache": vol},
)
def run_option_c():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.multi_processor_count} SMs, {props.total_memory/(1024**3):.1f} GB) | Torch {torch.__version__}", flush=True)

    # Linker shim for Modal python3.12 sysconfig + install pytest
    for dst, src in [("/usr/local/bin/clang++", "/usr/bin/g++"), ("/usr/local/bin/clang", "/usr/bin/gcc")]:
        if not os.path.exists(dst) and os.path.exists(src):
            os.symlink(src, dst)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest"], check=True)

    # 1. Real AOT `pip install --no-build-isolation -e /app` + `pytest`!
    print("\n=== 1. AOT Package Install (`pip install -e .`) & PyTest Suite ===", flush=True)
    env = os.environ.copy()
    env["CXX"] = "g++"
    env["LDSHARED"] = "g++ -pthread -shared"
    env["LDCXXSHARED"] = "g++ -pthread -shared"
    env["MAX_JOBS"] = "8"
    t_pip = time.perf_counter()
    # Install editable package cleanly (builds open_vsqa._C and open_vsqa._dit_ops!)
    r_pip = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", "/app"],
        env=env, capture_output=True, text=True,
    )
    pip_s = time.perf_counter() - t_pip
    print(f"pip install -e /app exited {r_pip.returncode} in {pip_s:.1f}s", flush=True)
    if r_pip.returncode != 0:
        print("PIP STDERR:", r_pip.stderr[-1800:], flush=True)
        raise RuntimeError("pip install -e /app failed!")

    r_pt = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "/app/tests/test_universal_nvfp4.py"],
        capture_output=True, text=True,
    )
    print(r_pt.stdout, flush=True)
    if r_pt.returncode != 0:
        print("PYTEST STDERR:", r_pt.stderr[-1200:], flush=True)
        raise RuntimeError("pytest failed!")

    import importlib
    sys.path.insert(0, "/app")
    importlib.invalidate_caches()
    import open_vsqa
    print(f"Imported open_vsqa v{open_vsqa.__version__} (AOT _C loaded: {hasattr(open_vsqa.load_extension(), 'open_vsqa_forward_bf16')})", flush=True)

    # Load cached SageAttention2++ & SageAttention3 wheels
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

    # =========================================================================
    # 2. Upgraded Kernel Microbenchmarks (d=64 BN=128 vs BN=64 + Fused C++ E2E!)
    # =========================================================================
    print("\n=== 2. Upgraded d=64 (BN=128 vs BN=64 3-CTA) & Fused C++ E2E Microbenchmarks ===", flush=True)
    d64_and_fused_bench = []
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
    for lbl, Hq, Hkv, N, D, causal in cases:
        flops = (2.0 if causal else 4.0) * Hq * N * N * D
        q = torch.randn((1, Hq, N, D), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, Hkv, N, D), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, Hkv, N, D), dtype=torch.bfloat16, device="cuda")

        ms_p64_bn128 = _bench_ms(lambda: open_vsqa.attention(q, k, v, is_causal=causal, p_scale_mode=64, use_d64_bn128=True), warmup=1, iters=5)
        ms_p16_bn128 = _bench_ms(lambda: open_vsqa.attention(q, k, v, is_causal=causal, p_scale_mode=16, use_d64_bn128=True), warmup=1, iters=5)
        ms_p64_bn64 = None
        if D == 64:
            ms_p64_bn64 = _bench_ms(lambda: open_vsqa.attention(q, k, v, is_causal=causal, p_scale_mode=64, use_d64_bn128=False), warmup=1, iters=5)
        ms_fa2 = _bench_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=(Hq != Hkv)), warmup=1, iters=4)
        ms_s2 = _bench_ms(lambda: sage2_fn(q, k, v, tensor_layout="HND", is_causal=causal), warmup=1, iters=4)
        k_r = k.repeat_interleave(Hq // Hkv, dim=1).contiguous() if Hq != Hkv else k
        v_r = v.repeat_interleave(Hq // Hkv, dim=1).contiguous() if Hq != Hkv else v
        ms_s3 = _bench_ms(lambda: sage3_fn(q, k_r, v_r, is_causal=causal), warmup=1, iters=4)
        del k_r, v_r

        best_ms = min(ms_p64_bn128, ms_p64_bn64) if ms_p64_bn64 else ms_p64_bn128
        row = {
            "label": lbl, "Hq": Hq, "Hkv": Hkv, "N": N, "D": D, "causal": causal,
            "vsqa_p64_bn128_ms": round(ms_p64_bn128, 3),
            "vsqa_p64_bn128_tflops": round(flops / (ms_p64_bn128 * 1e9), 1),
            "vsqa_p16_bn128_ms": round(ms_p16_bn128, 3),
            "vsqa_p64_bn64_3cta_ms": round(ms_p64_bn64, 3) if ms_p64_bn64 else None,
            "vsqa_p64_bn64_3cta_tflops": round(flops / (ms_p64_bn64 * 1e9), 1) if ms_p64_bn64 else None,
            "fa2_ms": round(ms_fa2, 3),
            "sage2_ms": round(ms_s2, 3),
            "sage3_ms": round(ms_s3, 3),
            "best_vs_fa2": round(ms_fa2 / best_ms, 2),
            "best_vs_sage2": round(ms_s2 / best_ms, 2),
            "best_vs_sage3": round(ms_s3 / best_ms, 2),
        }
        d64_and_fused_bench.append(row)
        print(
            f"  [{lbl:26s}] VSQA_p64={ms_p64_bn128:6.2f}ms ({row['vsqa_p64_bn128_tflops']:5.1f}T) "
            f"| p16={ms_p16_bn128:6.2f}ms" + (f" | bn64_3cta={ms_p64_bn64:6.2f}ms ({row['vsqa_p64_bn64_3cta_tflops']:5.1f}T)" if ms_p64_bn64 else "") +
            f" | Sage2={ms_s2:6.2f}ms | Sage3={ms_s3:6.2f}ms | FA2={ms_fa2:6.2f}ms ({row['best_vs_fa2']}x)",
            flush=True,
        )
        del q, k, v
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # 3. Full 20-Cell NIAH Heatmap on Qwen/Qwen2.5-7B-Instruct (5 depths x 4 lengths)
    # =========================================================================
    print("\n=== 3. 20-Cell Needle-in-a-Haystack Heatmap on Qwen2.5-7B-Instruct (8K -> 128K) ===", flush=True)
    qwen_dir = "/cache/hf/Qwen2.5-7B-Instruct"
    cfg_q = AutoConfig.from_pretrained(qwen_dir)
    rp_old = getattr(cfg_q, "rope_parameters", None)
    theta_q = getattr(cfg_q, "rope_theta", None) or (rp_old.get("rope_theta") if isinstance(rp_old, dict) else None) or 1000000.0
    yarn_cfg = {"rope_type": "yarn", "type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768, "rope_theta": float(theta_q)}
    cfg_q.rope_theta = float(theta_q)
    cfg_q.rope_scaling = yarn_cfg
    if hasattr(cfg_q, "rope_parameters"):
        cfg_q.rope_parameters = dict(yarn_cfg)
    cfg_q.max_position_embeddings = 131072

    tok_q = AutoTokenizer.from_pretrained(qwen_dir)
    model_q = AutoModelForCausalLM.from_pretrained(qwen_dir, config=cfg_q, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

    orig_sdpa = F.scaled_dot_product_attention
    st = {"mode": "fa2", "calls": 0}

    def patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        mode = st["mode"]
        Nq, Nk = query.size(2), key.size(2)
        if mode == "fa2" or Nq < 256 or Nq != Nk or attn_mask is not None:
            return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
        st["calls"] += 1
        if mode == "open_vsqa_p16":
            return open_vsqa.attention(query, key, value, is_causal=True, smooth_k=True, smooth_v=True, p_scale_mode=16, sm_scale=scale)
        if mode == "open_vsqa_p64":
            return open_vsqa.attention(query, key, value, is_causal=True, smooth_k=True, smooth_v=True, p_scale_mode=64, sm_scale=scale)
        if mode == "open_vsqa_no_smooth":
            return open_vsqa.attention(query, key, value, is_causal=True, smooth_k=False, smooth_v=False, p_scale_mode=16, sm_scale=scale)
        if mode == "sage2":
            return sage2_fn(query, key, value, tensor_layout="HND", is_causal=True, sm_scale=scale)
        if mode == "sage3":
            Hq_, Hkv_ = query.size(1), key.size(1)
            k_r = key.repeat_interleave(Hq_ // Hkv_, dim=1).contiguous() if Hq_ != Hkv_ else key.contiguous()
            v_r = value.repeat_interleave(Hq_ // Hkv_, dim=1).contiguous() if Hq_ != Hkv_ else value.contiguous()
            return sage3_fn(query.contiguous(), k_r, v_r, is_causal=True)
        return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)

    F.scaled_dot_product_attention = patched_sdpa

    def _run_niah_cell(model, tok, ctx_len, depth_frac, passkey, mode):
        filler = "The ocean tides rise and fall steadily along the rocky coastline while distant lighthouses sweep beams across the foggy horizon. "
        ftoks = tok(filler, add_special_tokens=False).input_ids
        needle = f"\nIMPORTANT ARCHIVE RECORD: The secret calibration passkey for Reactor Alpha is {passkey}. Remember this exact 6-digit number.\n"
        question = "\nQuestion: What is the exact 6-digit secret calibration passkey for Reactor Alpha? Answer with only the 6 digits:"
        ntoks = tok(needle, add_special_tokens=False).input_ids
        qtoks = tok(question, add_special_tokens=False).input_ids
        rem = ctx_len - len(ntoks) - len(qtoks) - 2
        pre_n = int(rem * depth_frac)
        post_n = rem - pre_n
        reps = (max(pre_n, post_n) // len(ftoks)) + 2
        bos = tok.bos_token_id if tok.bos_token_id is not None else 151643
        full_ids = torch.tensor([[bos] + (ftoks * reps)[:pre_n] + ntoks + (ftoks * reps)[:post_n] + qtoks], dtype=torch.long, device="cuda")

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

    lengths = [8192, 32768, 65536, 128000]
    depths  = [0.10, 0.30, 0.50, 0.70, 0.90]
    passkeys = [
        ["194827", "285930", "374615", "461928", "592841"],
        ["618293", "749102", "832654", "950174", "164829"],
        ["273948", "384059", "495160", "506271", "617382"],
        ["728493", "839504", "940615", "152736", "263847"],
    ]
    qwen_heatmap = {"lengths": lengths, "depths": depths, "open_vsqa_p64": {}, "fa2": {}}
    vsqa_hits, fa2_hits = 0, 0
    for li, clen in enumerate(lengths):
        qwen_heatmap["open_vsqa_p64"][str(clen)] = {}
        qwen_heatmap["fa2"][str(clen)] = {}
        for di, dfrac in enumerate(depths):
            pk = passkeys[li][di]
            r_v = _run_niah_cell(model_q, tok_q, clen, dfrac, pk, "open_vsqa_p64")
            r_f = _run_niah_cell(model_q, tok_q, clen, dfrac, pk, "fa2")
            qwen_heatmap["open_vsqa_p64"][str(clen)][f"{int(dfrac*100)}%"] = r_v
            qwen_heatmap["fa2"][str(clen)][f"{int(dfrac*100)}%"] = r_f
            vsqa_hits += int(r_v["hit"])
            fa2_hits += int(r_f["hit"])
            print(
                f"  [Qwen2.5 NIAH {clen:6d} @ {int(dfrac*100):2d}%] VSQA={'PASS' if r_v['hit'] else 'FAIL'} ({r_v['prefill_s']:.2f}s) | "
                f"FA2={'PASS' if r_f['hit'] else 'FAIL'} ({r_f['prefill_s']:.2f}s)",
                flush=True,
            )
    qwen_heatmap["summary"] = {"open_vsqa_p64_score": f"{vsqa_hits}/20", "fa2_score": f"{fa2_hits}/20"}
    print(f"Qwen2.5-7B 20-Cell NIAH Heatmap: Open-VSQA = {vsqa_hits}/20 | BF16 FA2 = {fa2_hits}/20", flush=True)

    F.scaled_dot_product_attention = orig_sdpa
    del model_q
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # 4. Second LLM Family: Meta-Llama-3.1-8B-Instruct (Native 128K Context!)
    # =========================================================================
    print("\n=== 4. Second LLM Family: Meta-Llama-3.1-8B-Instruct (Native 128K, 32 layers, GQA 32:8) ===", flush=True)
    llama_dir = "/cache/hf/Meta-Llama-3.1-8B-Instruct"
    if not os.path.exists(os.path.join(llama_dir, "config.json")):
        from huggingface_hub import snapshot_download
        for repo_id in ["NousResearch/Meta-Llama-3.1-8B-Instruct", "unsloth/Meta-Llama-3.1-8B-Instruct"]:
            try:
                print(f"Downloading {repo_id} to {llama_dir}...", flush=True)
                snapshot_download(repo_id, local_dir=llama_dir, allow_patterns=["*.safetensors", "*.json", "*.txt"])
                vol.commit()
                break
            except Exception as e:
                print(f"Download {repo_id} failed: {e}", flush=True)

    tok_l = AutoTokenizer.from_pretrained(llama_dir)
    model_l = AutoModelForCausalLM.from_pretrained(llama_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    print(f"Loaded Llama-3.1-8B-Instruct ({len(model_l.model.layers)} layers, Hq={model_l.config.num_attention_heads}, Hkv={model_l.config.num_key_value_heads})", flush=True)

    F.scaled_dot_product_attention = patched_sdpa
    wt2_txt = open("/cache/wikitext2_test.txt").read()
    tok_wt2 = tok_l(wt2_txt, return_tensors="pt").input_ids.to("cuda")

    llama_ppl = {}
    for seq_n in [4096, 8192]:
        inp = tok_wt2[:, :seq_n].contiguous()
        llama_ppl[f"seq_{seq_n}"] = {}
        for bk in ["fa2", "open_vsqa_no_smooth", "open_vsqa_p16", "open_vsqa_p64", "sage2", "sage3"]:
            st["mode"] = bk
            st["calls"] = 0
            gc.collect()
            torch.cuda.empty_cache()
            with torch.no_grad():
                t0 = time.perf_counter()
                out = model_l(inp, use_cache=False)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                logits = out.logits[:, :-1, :].float()
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), inp[:, 1:].reshape(-1)).item()
                ppl = math.exp(loss)
                del out, logits
            llama_ppl[f"seq_{seq_n}"][bk] = {"ppl": round(ppl, 4), "prefill_s": round(dt, 3), "layers": st["calls"]}
            print(f"  [Llama-3.1-8B WT2 N={seq_n}] {bk:20s}: PPL={ppl:8.4f} | prefill={dt:.3f}s | layers={st['calls']}", flush=True)

    # Llama-3.1-8B 8K / 32K / 64K / 128K NIAH & Peak VRAM comparison (including Sage3 at Hq=32!)
    llama_niah = {}
    for clen, pk in [(8192, "849271"), (32768, "391645"), (65536, "720518"), (128000, "583904")]:
        llama_niah[f"ctx_{clen}"] = {}
        for bk in ["fa2", "open_vsqa_p16", "open_vsqa_p64", "sage2", "sage3"]:
            try:
                r = _run_niah_cell(model_l, tok_l, clen, 0.50, pk, bk)
                llama_niah[f"ctx_{clen}"][bk] = r
                print(
                    f"  [Llama-3.1-8B NIAH {clen:6d}] {bk:15s}: hit={str(r['hit']):5s} | prefill={r['prefill_s']:6.3f}s | peak={r['peak_gb']:5.2f}GB | ans={r['ans']!r}",
                    flush=True,
                )
            except Exception as e:
                llama_niah[f"ctx_{clen}"][bk] = {"hit": False, "error": str(e)[:160]}
                print(f"  [Llama-3.1-8B NIAH {clen:6d}] {bk:15s}: ERR {str(e)[:120]}", flush=True)

    F.scaled_dot_product_attention = orig_sdpa
    return {
        "hardware": {"gpu_name": props.name, "sm_count": props.multi_processor_count, "torch": torch.__version__},
        "package_ci": {"pip_install_s": round(pip_s, 1), "pytest_passed": True},
        "d64_and_fused_microbench": d64_and_fused_bench,
        "qwen25_7b_20cell_niah_heatmap": qwen_heatmap,
        "llama31_8b_ppl": llama_ppl,
        "llama31_8b_niah": llama_niah,
    }


@app.local_entrypoint()
def main():
    res = run_option_c.remote()
    out_path = ROOT / "docs" / "track_b_tier3_option_c.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Saved Option C verification results to {out_path}")
