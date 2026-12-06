"""
ICML / NeurIPS Standard Public LLM Benchmark Suite for Open-VSQA on Modal (RTX PRO 6000)
========================================================================================
Evaluates Meta-Llama-3.1-8B-Instruct (32/32 layers FP4) and Qwen2.5-7B-Instruct (28/28 layers FP4):
  1. Adaptive Smooth-V Gate Diagnostic & WikiText-2 4K/8K PPL Ablation:
       - Measures per-layer V DC/AC ratio (||mu_V|| / ||V - mu_V||) across both models
       - Compares BF16 FA2, Sage2++, Open-VSQA P16 (fixed Smooth-V), Smooth-K only,
         and Adaptive Smooth-V Gate (tau in {0.25, 0.50})
  2. Standard `lm-eval-harness` Zero-Shot Downstream Benchmarks (FULL datasets, zero subsampling):
       - `arc_challenge` (1,172)
       - `winogrande` (1,267)
       - `lambada_openai` (5,153)
       - `piqa` (1,838)
       Comparing BF16 FA2 vs. SageAttention2++ vs. Open-VSQA (P16, adaptive gate)
  3. Standard RULER Long-Context Suite (8K / 32K / 64K / 128K on WikiText-2 real prose):
       - S-NIAH-1 (passkey), S-NIAH-2 (number), MK-NIAH-1 (4-key distractor), VT (4-hop variable tracking)
       Comparing BF16 FA2 vs. SageAttention2++ vs. Open-VSQA (P16 & P64)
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

app = modal.App("open-vsqa-icml-llm-eval")
vol = modal.Volume.from_name("stream-renders-itself-cache", create_if_missing=True)
ROOT = Path(__file__).parent

# Reuse exact cached cu128 / torch 2.11.0 image layer from modal_rigorous_audit.py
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
    .add_local_file(ROOT / "kernels" / "vsqa_sm120.cu", "/app/kernels/vsqa_sm120.cu")
    .add_local_file(ROOT / "kernels" / "dit_ops_sm120.cu", "/app/kernels/dit_ops_sm120.cu")
)


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    timeout=7200,
    volumes={"/cache": vol},
)
def run_icml_llm_eval(only_model: str = ""):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HOME"] = "/cache/hf_cache"
    os.environ["HF_DATASETS_CACHE"] = "/cache/hf_datasets"

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory/(1024**3):.1f} GB) | Torch {torch.__version__}", flush=True)

    for dst, src in [("/usr/local/bin/clang++", "/usr/bin/g++"), ("/usr/local/bin/clang", "/usr/bin/gcc")]:
        if not os.path.exists(dst) and os.path.exists(src):
            os.symlink(src, dst)

    # Install open_vsqa + cached Sage2++ + lm-eval
    env = os.environ.copy()
    env["CXX"] = "g++"
    env["LDSHARED"] = "g++ -pthread -shared"
    env["LDCXXSHARED"] = "g++ -pthread -shared"
    env["MAX_JOBS"] = "8"
    r_pip = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", "/app"],
        env=env, capture_output=True, text=True,
    )
    if r_pip.returncode != 0:
        raise RuntimeError(f"pip install failed: {r_pip.stderr[-1200:]}")

    sys.path.insert(0, "/app")
    import open_vsqa

    w2_dir = "/cache/sage2_wheels_py312_cu128"
    whls2 = [f for f in os.listdir(w2_dir) if f.endswith(".whl")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", os.path.join(w2_dir, whls2[0])], check=True)
    from sageattention import sageattn as sage2_fn

    print("Installing lm-eval...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lm-eval", "datasets<4.0"], check=True)
    import transformers
    if not hasattr(transformers, "AutoModelForVision2Seq"):
        transformers.AutoModelForVision2Seq = getattr(
            transformers, "AutoModelForImageTextToText", transformers.AutoModelForCausalLM
        )
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    wt2_raw = open("/cache/wikitext2_test.txt").read()
    wt2_prose = "\n".join(line.strip() for line in wt2_raw.splitlines() if line.strip() and not line.strip().startswith("="))

    orig_sdpa = F.scaled_dot_product_attention
    st = {
        "mode": "fa2",
        "min_nq": 16,
        "tau": 0.25,
        "vsqa_calls": 0,
        "total_calls": 0,
        "smooth_v_on": 0,
        "smooth_v_off": 0,
        "dc_ac_ratios": [],
        "collect_dc_ac": False,
    }

    def patched_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        st["total_calls"] += 1
        mode = st["mode"]
        Nq, Nk = query.size(2), key.size(2)

        if st["collect_dc_ac"] and Nq == Nk and Nq >= 256:
            vf = value.float()
            vm = vf.mean(dim=2, keepdim=True)
            dc = vm.norm().item()
            ac = (vf - vm).norm().item() + 1e-8
            st["dc_ac_ratios"].append(dc / ac)

        if mode == "fa2" or Nq < st["min_nq"] or Nq != Nk or attn_mask is not None or not is_causal:
            return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)

        st["vsqa_calls"] += 1
        if mode == "sage2":
            return sage2_fn(query, key, value, tensor_layout="HND", is_causal=True, sm_scale=scale)
        if mode == "vsqa_p16":
            return open_vsqa.attention(query, key, value, is_causal=True, p_scale_mode=16, sm_scale=scale)
        if mode == "vsqa_p64":
            return open_vsqa.attention(query, key, value, is_causal=True, p_scale_mode=64, sm_scale=scale)
        if mode == "vsqa_sk_only":
            return open_vsqa.attention(query, key, value, is_causal=True, smooth_k=True, smooth_v=False, p_scale_mode=16, sm_scale=scale)
        if mode == "vsqa_adaptive":
            vf = value.float()
            vm = vf.mean(dim=2, keepdim=True)
            ratio = vm.norm().item() / ((vf - vm).norm().item() + 1e-8)
            use_sv = ratio > st["tau"]
            if use_sv:
                st["smooth_v_on"] += 1
            else:
                st["smooth_v_off"] += 1
            return open_vsqa.attention(query, key, value, is_causal=True, smooth_k=True, smooth_v=use_sv, p_scale_mode=16, sm_scale=scale)
        return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)

    F.scaled_dot_product_attention = patched_sdpa

    def eval_wikitext_ppl(model, enc_ids, seq_len, mode, tau=0.25, n_windows=8):
        st["mode"] = mode
        st["min_nq"] = 256
        st["tau"] = tau
        st["smooth_v_on"] = 0
        st["smooth_v_off"] = 0
        nlls = []
        with torch.no_grad():
            for w in range(n_windows):
                chunk = enc_ids[:, w * seq_len : (w + 1) * seq_len].to("cuda")
                if chunk.size(1) < seq_len:
                    break
                out = model(chunk, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = chunk[:, 1:]
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
                nlls.append(loss.item())
                del out, logits
        ppl = math.exp(sum(nlls) / len(nlls))
        return {
            "ppl": round(ppl, 4),
            "smooth_v_on": st["smooth_v_on"],
            "smooth_v_off": st["smooth_v_off"],
        }

    def run_ruler_suite(model, tok, prose_ids, mode):
        """Standard RULER 4-task suite (S-NIAH-1, S-NIAH-2, MK-NIAH-1, VT) at 8K/32K/64K/128K."""
        st["mode"] = mode
        st["min_nq"] = 256
        bos = tok.bos_token_id if tok.bos_token_id is not None else 151643

        def _build_haystack(pre_n, post_n, offset=0):
            need = pre_n + post_n + offset
            pool = prose_ids * ((need // len(prose_ids)) + 2)
            return pool[offset : offset + pre_n], pool[offset + pre_n : offset + pre_n + post_n]

        def _eval_one(ctx_len, task_type, depth_frac, seed_idx):
            if task_type == "S-NIAH-1":
                target = f"cobalt-{410 + seed_idx * 37}"
                needle = f"\n\nThe special magic passkey is: {target}. Remember this exact passkey.\n\n"
                q_str = "\n\nWhat is the special magic passkey mentioned in the text above? Answer with only the passkey:"
            elif task_type == "S-NIAH-2":
                target = f"{731942 + seed_idx * 1357}"
                needle = f"\n\nOne of the special magic numbers for sapphire-vault is: {target}.\n\n"
                q_str = "\n\nWhat is the special magic number for sapphire-vault mentioned in the text above? Answer with only the 6-digit number:"
            elif task_type == "MK-NIAH-1":
                target = f"{582910 + seed_idx * 2461}"
                needle = (
                    f"\n\nOne of the special magic numbers for amber-key is: {119204 + seed_idx * 111}.\n"
                    f"One of the special magic numbers for crimson-key is: {target}.\n"
                    f"One of the special magic numbers for emerald-key is: {847123 + seed_idx * 222}.\n"
                    f"One of the special magic numbers for obsidian-key is: {392817 + seed_idx * 333}.\n\n"
                )
                q_str = "\n\nWhat is the special magic number for crimson-key mentioned in the text above? Answer with only the 6-digit number:"
            else:  # VT (4-hop variable tracking)
                target = f"{64829 + seed_idx * 173}"
                needle = (
                    f"\n\nMemorize the following variable assignments:\n"
                    f"VAR alpha = {target}\n"
                    f"VAR beta = alpha\n"
                    f"VAR gamma = beta\n"
                    f"VAR delta = gamma\n\n"
                )
                q_str = "\n\nBased on the variable assignments in the text above, what is the exact numeric value of VAR delta? Answer with only the number:"

            ntoks = tok(needle, add_special_tokens=False).input_ids
            qtoks = tok(q_str, add_special_tokens=False).input_ids
            rem = ctx_len - len(ntoks) - len(qtoks) - 2
            pre_n = int(rem * depth_frac)
            post_n = rem - pre_n
            pre_ids, post_ids = _build_haystack(pre_n, post_n, offset=seed_idx * 1024)
            full_ids = torch.tensor([[bos] + pre_ids + ntoks + post_ids + qtoks], dtype=torch.long, device="cuda")

            gc.collect()
            torch.cuda.empty_cache()
            with torch.no_grad():
                t0 = time.perf_counter()
                out = model(full_ids, use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
                prefill_s = time.perf_counter() - t0
                past = out.past_key_values
                nt = out.logits[:, -1:, :].argmax(dim=-1)
                gids = [int(nt.item())]
                for _ in range(12):
                    od = model(nt, past_key_values=past, use_cache=True)
                    past = od.past_key_values
                    nt = od.logits[:, -1:, :].argmax(dim=-1)
                    gids.append(int(nt.item()))
                ans = tok.decode(gids, skip_special_tokens=True).strip()
                hit = target in ans
                del out, past, full_ids
            return hit, prefill_s

        tasks = ["S-NIAH-1", "S-NIAH-2", "MK-NIAH-1", "VT"]
        lengths = [8192, 32768, 65536, 131072]
        depths = [0.2, 0.5, 0.8]
        by_len = {}
        by_task = {t: {"hits": 0, "total": 0} for t in tasks}
        total_hits = 0
        total_n = 0

        for ctx in lengths:
            hits_l = 0
            n_l = 0
            times_l = []
            for ti, tname in enumerate(tasks):
                for di, dfrac in enumerate(depths):
                    hit, ps = _eval_one(ctx, tname, dfrac, ti * 10 + di)
                    hits_l += int(hit)
                    n_l += 1
                    times_l.append(ps)
                    by_task[tname]["hits"] += int(hit)
                    by_task[tname]["total"] += 1
                    total_hits += int(hit)
                    total_n += 1
            by_len[str(ctx)] = {
                "hits": hits_l, "total": n_l,
                "acc_pct": round(100.0 * hits_l / n_l, 1),
                "mean_prefill_s": round(sum(times_l) / len(times_l), 3),
            }
            print(f"    RULER [{mode:10s}] {ctx//1024:3d}K: {hits_l}/{n_l} ({by_len[str(ctx)]['acc_pct']}%) | mean_prefill={by_len[str(ctx)]['mean_prefill_s']}s", flush=True)

        return {
            "overall_hits": total_hits,
            "overall_total": total_n,
            "overall_acc_pct": round(100.0 * total_hits / total_n, 1),
            "by_length": by_len,
            "by_task": {k: {**v, "acc_pct": round(100.0 * v["hits"] / v["total"], 1)} for k, v in by_task.items()},
        }

    results = {}
    for mname, mdir, use_yarn in [
        ("Meta-Llama-3.1-8B-Instruct", "/cache/hf/Meta-Llama-3.1-8B-Instruct", False),
        ("Qwen2.5-7B-Instruct", "/cache/hf/Qwen2.5-7B-Instruct", True),
    ]:
        if only_model and only_model != mname:
            continue
        print(f"\n================ {mname} ================", flush=True)
        tok = AutoTokenizer.from_pretrained(mdir)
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
        model = AutoModelForCausalLM.from_pretrained(
            mdir, config=cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
        )
        model.eval()

        # 1. Measure per-layer V DC/AC ratio on 4K WikiText-2
        enc_ids = tok(wt2_prose, return_tensors="pt", add_special_tokens=False).input_ids
        st["mode"] = "fa2"
        st["dc_ac_ratios"] = []
        st["collect_dc_ac"] = True
        with torch.no_grad():
            _ = model(enc_ids[:, :4096].to("cuda"), use_cache=False)
        st["collect_dc_ac"] = False
        ratios = st["dc_ac_ratios"]
        dc_ac_summary = {
            "min": round(min(ratios), 4),
            "median": round(float(np.median(ratios)), 4),
            "mean": round(float(np.mean(ratios)), 4),
            "max": round(max(ratios), 4),
            "frac_gt_0.25": round(sum(r > 0.25 for r in ratios) / len(ratios), 3),
            "frac_gt_0.50": round(sum(r > 0.50 for r in ratios) / len(ratios), 3),
        }
        print(f"  Per-layer V DC/AC ratio: {dc_ac_summary}", flush=True)

        # 2. Adaptive Smooth-V Gate PPL Ablation (4K & 8K)
        ppl_ablation = {}
        for ctx in (4096, 8192):
            ppl_ablation[str(ctx)] = {}
            for lbl, mode, tau in [
                ("fa2_bf16", "fa2", 0.0),
                ("sage2", "sage2", 0.0),
                ("vsqa_p16_fixed_sv", "vsqa_p16", 0.0),
                ("vsqa_p16_sk_only", "vsqa_sk_only", 0.0),
                ("vsqa_p16_adaptive_0.25", "vsqa_adaptive", 0.25),
                ("vsqa_p16_adaptive_0.50", "vsqa_adaptive", 0.50),
            ]:
                r = eval_wikitext_ppl(model, enc_ids, ctx, mode, tau=tau, n_windows=8 if ctx == 4096 else 4)
                ppl_ablation[str(ctx)][lbl] = r
                print(f"  WT2 PPL {ctx//1024}K [{lbl:22s}]: {r}", flush=True)

        # 3. Standard lm-eval-harness Zero-Shot Benchmarks (FULL datasets)
        print(f"  Running FULL lm-eval-harness (arc_challenge, winogrande, lambada_openai, piqa)...", flush=True)
        lmeval_res = {}
        hflm = HFLM(pretrained=model, tokenizer=tok, batch_size=32)
        for lbl, mode in [
            ("fa2_bf16", "fa2"),
            ("sage2", "sage2"),
            ("vsqa_p16", "vsqa_p16"),
            ("vsqa_p16_adaptive_0.25", "vsqa_adaptive"),
        ]:
            st["mode"] = mode
            st["min_nq"] = 16
            st["tau"] = 0.25
            st["vsqa_calls"] = 0
            st["total_calls"] = 0
            t0 = time.perf_counter()
            ev = lm_eval.simple_evaluate(
                model=hflm,
                tasks=["arc_challenge", "winogrande", "lambada_openai", "piqa"],
                batch_size=32,
                log_samples=False,
            )
            dt = time.perf_counter() - t0
            metrics = {}
            for tname, tdict in ev["results"].items():
                acc = tdict.get("acc_norm,none", tdict.get("acc,none"))
                metrics[tname] = round(100.0 * float(acc), 2) if acc is not None else None
            avg = round(sum(v for v in metrics.values() if v is not None) / len(metrics), 2)
            lmeval_res[lbl] = {
                "tasks": metrics,
                "average": avg,
                "elapsed_s": round(dt, 1),
                "fp4_call_frac": round(st["vsqa_calls"] / max(1, st["total_calls"]), 4),
            }
            print(f"  lm-eval [{lbl:22s}]: {metrics} | avg={avg}% | fp4_frac={lmeval_res[lbl]['fp4_call_frac']} ({dt:.1f}s)", flush=True)

        # 4. Standard RULER Long-Context Suite (8K / 32K / 64K / 128K)
        print(f"  Running RULER 4-task suite (8K/32K/64K/128K)...", flush=True)
        prose_ids = enc_ids[0].tolist()
        ruler_res = {}
        for mode in ("fa2", "sage2", "vsqa_p16", "vsqa_p64"):
            ruler_res[mode] = run_ruler_suite(model, tok, prose_ids, mode)

        results[mname] = {
            "v_dc_ac_ratio": dc_ac_summary,
            "wikitext2_ppl_ablation": ppl_ablation,
            "lm_eval_zero_shot": lmeval_res,
            "ruler_long_context": ruler_res,
        }
        del model, hflm
        gc.collect()
        torch.cuda.empty_cache()

    return results


@app.local_entrypoint()
def main(only_model: str = ""):
    res = run_icml_llm_eval.remote(only_model=only_model)
    out_path = ROOT / "docs" / "icml_llm_eval.json"
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        prev.update(res)
        res = prev
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Saved ICML LLM evaluation results to {out_path}")
