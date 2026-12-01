#!/usr/bin/env python3
"""
Automated RSI (Recursive Self-Improvement) Kernel Optimization Harness for Open-VSQA (sm_120a).

Design principle ("let agents work with a fixed judge"):
  - The judge (`bench_vsqa.py`) is IMMUTABLE during an optimization sweep:
    1. Exact FP32 reference correctness check on BOTH uniform AND sharp-peaked sparse attention
       (hard gate: uniform_cos > 0.98, sharp_cos > 0.98, zero NaNs).
    2. Median CUDA-event latency on exact JetDiffusion workloads:
       - Wan2.1-1.3B 480p (H=12, C=196, CS=128, topk=20)
       - Wan2.1-14B  720p (H=40, C=300, CS=256, topk=30)
  - Each candidate mutation is compiled with `-arch=sm_120a -Xptxas -v` on Modal RTX-PRO-6000,
    evaluated by the fixed judge, accepted ONLY if it passes correctness AND strictly improves
    720p fine latency (or total latency), and logged automatically to `docs/rsi_history.json`.

Usage:
  # Evaluate current kernel and record baseline/current best:
  python3 rsi_optimize.py --eval-only

  # Run an automated parameter/flag sweep against the fixed Modal judge:
  python3 rsi_optimize.py --sweep
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
KERNEL_PATH = ROOT / "kernels" / "vsqa_sm120.cu"
BENCH_PATH = ROOT / "bench_vsqa.py"
HISTORY_PATH = ROOT / "docs" / "rsi_history.json"


def run_fixed_judge() -> tuple[dict, str]:
    """Run the immutable Modal fixed judge (`bench_vsqa.py`) and parse structured JSON + PTX stats."""
    cmd = ["modal", "run", str(BENCH_PATH)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    full_out = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"Judge failed (rc={proc.returncode}):\n{full_out[-2000:]}")

    m = re.search(r"JUDGE_V3_JSON_START\s*(\{.*?\})\s*JUDGE_V3_JSON_END", full_out, re.S)
    if not m:
        raise RuntimeError(f"Could not parse JUDGE_V3_JSON block from judge output:\n{full_out[-1500:]}")
    result = json.loads(m.group(1))

    # Extract register usage & spill bytes from ptxas -v output
    regs = re.findall(r"Used (\d+) registers, used \d+ barriers(?:, (\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads)?", full_out)
    ptx_summary = []
    for r in regs:
        reg_cnt = int(r[0])
        spill_st = int(r[2]) if r[2] else 0
        spill_ld = int(r[3]) if r[3] else 0
        ptx_summary.append({"regs": reg_cnt, "spill_stores": spill_st, "spill_loads": spill_ld})
    result["ptx_stats"] = ptx_summary
    return result, full_out


def best_passing_variant(judge_res: dict) -> dict | None:
    """Return the fastest 720p variant that passes the fixed correctness gate."""
    corr = judge_res["correctness"]
    w14 = judge_res["benchmarks"]["wan14b_720p"]
    w13 = judge_res["benchmarks"]["wan1.3b_480p"]

    best = None
    for vname, cinfo in corr.items():
        if not cinfo.get("pass", False):
            continue
        v14 = w14["variants"].get(vname)
        v13 = w13["variants"].get(vname)
        if not v14:
            continue
        cand = {
            "variant": vname,
            "uniform_cos": cinfo["uniform_cos"],
            "sharp_cos": cinfo["sharp_cos"],
            "720p_fine_ms": v14["fine_ms"],
            "720p_total_ms": v14["total_ms"],
            "720p_tflops": v14["tflops"],
            "720p_speedup_vs_fa2": v14["speedup_vs_fa2"],
            "480p_fine_ms": v13["fine_ms"] if v13 else None,
            "480p_total_ms": v13["total_ms"] if v13 else None,
            "480p_tflops": v13["tflops"] if v13 else None,
        }
        if best is None or cand["720p_fine_ms"] < best["720p_fine_ms"]:
            best = cand
    return best


def load_history() -> list[dict]:
    if HISTORY_PATH.exists():
        return json.loads(HISTORY_PATH.read_text())
    return []


def save_history(hist: list[dict]) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(hist, indent=2) + "\n")


# Safe, targeted source-level micro-architecture mutations for RSI exploration
CANDIDATE_MUTATIONS: list[dict] = [
    {
        "name": "cta_min_blocks_1_for_4w",
        "description": "Allow 1 CTA/SM launch bound for 4-warp variants to test lower register pressure vs occupancy",
        "find": "vsqa_v5_2q_1bar_kernel<4, 3, 2><<<grid, 128>>>",
        "replace": "vsqa_v5_2q_1bar_kernel<4, 3, 1><<<grid, 128>>>",
    },
    {
        "name": "disable_unroll_softmax_inner",
        "description": "Relax inner softmax loop unrolling to reduce I-cache pressure",
        "find": "            #pragma unroll\n            for (int nt = 0; nt < 8; ++nt) {\n                // Directly in (0, 6.0]",
        "replace": "            #pragma unroll 4\n            for (int nt = 0; nt < 8; ++nt) {\n                // Directly in (0, 6.0]",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed-judge RSI optimization loop for Open-VSQA.")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate current kernels/vsqa_sm120.cu without mutating")
    parser.add_argument("--sweep", action="store_true", help="Run candidate mutation sweep against fixed Modal judge")
    parser.add_argument("--label", default="current", help="Label for this evaluation entry")
    args = parser.parse_args()

    history = load_history()
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()

    print(f"[RSI] Evaluating baseline/current kernel `{KERNEL_PATH.name}` via fixed Modal judge...")
    base_res, _ = run_fixed_judge()
    best = best_passing_variant(base_res)
    if best is None:
        print("[RSI] ERROR: Current kernel failed fixed correctness judge!", file=sys.stderr)
        sys.exit(1)

    print(
        f"[RSI] Baseline PASS: {best['variant']} | "
        f"720p fine={best['720p_fine_ms']:.3f} ms ({best['720p_tflops']:.1f} TFLOPS, total={best['720p_total_ms']:.3f} ms) | "
        f"cos=({best['uniform_cos']}, {best['sharp_cos']})"
    )
    history.append({
        "timestamp": ts,
        "label": args.label,
        "accepted": True,
        "best": best,
        "ptx_stats": base_res.get("ptx_stats", []),
    })
    save_history(history)

    if args.eval_only or not args.sweep:
        return

    original_src = KERNEL_PATH.read_text()
    best_ms = best["720p_fine_ms"]

    for mut in CANDIDATE_MUTATIONS:
        name = mut["name"]
        if mut["find"] not in original_src:
            print(f"[RSI] Skipping `{name}` (target pattern not present in current kernel)")
            continue

        print(f"\n[RSI] Trying mutation `{name}`: {mut['description']}")
        candidate_src = original_src.replace(mut["find"], mut["replace"], 1)
        KERNEL_PATH.write_text(candidate_src)

        accepted = False
        cand_best = None
        err_msg = None
        try:
            res, _ = run_fixed_judge()
            cand_best = best_passing_variant(res)
            if cand_best and cand_best["720p_fine_ms"] < best_ms - 0.05:
                accepted = True
                best_ms = cand_best["720p_fine_ms"]
                original_src = candidate_src
                print(f"[RSI] ACCEPTED `{name}`! New best 720p fine: {best_ms:.3f} ms ({cand_best['720p_tflops']:.1f} TFLOPS)")
            else:
                ms_str = f"{cand_best['720p_fine_ms']:.3f} ms" if cand_best else "FAILED_JUDGE"
                print(f"[RSI] REJECTED `{name}` ({ms_str} vs best {best_ms:.3f} ms). Reverting.")
                KERNEL_PATH.write_text(original_src)
        except Exception as exc:
            err_msg = str(exc)
            print(f"[RSI] FAILED `{name}`: {exc}. Reverting.")
            KERNEL_PATH.write_text(original_src)

        history.append({
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "label": name,
            "description": mut["description"],
            "accepted": accepted,
            "best": cand_best,
            "error": err_msg,
        })
        save_history(history)

    print(f"\n[RSI] Sweep complete. Best verified 720p fine latency: {best_ms:.3f} ms. History saved to {HISTORY_PATH}")


if __name__ == "__main__":
    main()
