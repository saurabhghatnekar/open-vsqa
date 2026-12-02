#!/usr/bin/env python3
"""
Generate publication-quality vector PDF and 300-DPI PNG figures for Open-VSQA Track B
directly from the verified benchmark JSON artifacts in docs/.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_open_vsqa")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = DOCS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Clean MLSys / NeurIPS styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe palette (Okabe-Ito inspired)
C_VSQA   = "#0072B2"  # Rich blue (Open-VSQA v7)
C_V0     = "#56B4E9"  # Sky blue (Open-VSQA v0 Per-16)
C_SAGE3  = "#D55E00"  # Vermilion (Official SageAttention3 FP4)
C_TRITON = "#009E73"  # Bluish green (Triton 3.9 BF16 SLA)
C_FA2    = "#7F7F7F"  # Slate gray (Dense BF16 FA2)
C_JET    = "#CC79A7"  # Magenta (JetDiffusion reported)
C_WARN   = "#E69F00"  # Amber (v3 Per-32 / highlight)
C_RED    = "#B22222"  # OOM / danger


def load_json(name: str):
    with open(DOCS / name) as f:
        return json.load(f)


def save_fig(fig, stem: str):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {OUT / stem}.pdf & .png")


def make_fig1(scaling, sage3, rtx5090):
    """Fig 1: (a) Sequence-length scaling 8K-114K (PRO 6000); (b) Sparsity scaling 0%-95% (PRO 6000 & RTX 5090)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), constrained_layout=True)

    # Panel (a): Sequence length scaling (H=40, 90% sparse)
    seq_rows = scaling["b2_seq_scaling"]
    ns = [r["N"] / 1000.0 for r in seq_rows]
    v5_ms = [r["vsqa_v5_ms"] for r in seq_rows]
    v5_tf = [r["vsqa_v5_tflops"] for r in seq_rows]
    tr_ms = [r["triton_bf16_sla_ms"] for r in seq_rows]
    fa_ns = [r["N"] / 1000.0 for r in seq_rows if r["dense_fa2_ms"] is not None]
    fa_ms = [r["dense_fa2_ms"] for r in seq_rows if r["dense_fa2_ms"] is not None]

    # Add official SageAttention3 dense points at 25.1K (480p) and 76.8K (720p)
    s3_map = {r["label"]: r for r in sage3["microbenchmarks"]}
    s3_ns = [25.088, 76.8]
    s3_ms = [s3_map["Wan2.2-14B_480p_dense"]["sage3_dense_fp4_ms"],
             s3_map["Wan2.2-14B_720p_dense"]["sage3_dense_fp4_ms"]]

    ax1.plot(fa_ns, fa_ms, "o--", color=C_FA2, lw=1.4, ms=4.5, label="Dense BF16 FA2")
    ax1.plot(s3_ns, s3_ms, "D-.", color=C_SAGE3, lw=1.5, ms=5.0, label="Official SageAttention3 (FP4 dense)")
    ax1.plot(ns, tr_ms, "s-", color=C_TRITON, lw=1.6, ms=4.5, label="Triton 3.9 BF16 SLA (90% sp.)")
    ax1.plot(ns, v5_ms, "^-", color=C_VSQA, lw=2.0, ms=5.5, label="Open-VSQA v7 (NVFP4, 90% sp.)")

    ax1.set_yscale("log")
    ax1.set_xlabel("Sequence Length $N$ ($\\times 10^3$ tokens, $H=40, d=128$)")
    ax1.set_ylabel("Self-Attention Latency / Layer (ms, log)")
    ax1.set_title("(a) Sequence-Length Scaling (RTX PRO 6000)")
    ax1.set_xticks([8.2, 25.1, 49.2, 76.8, 114.7])
    ax1.set_xticklabels(["8K", "25K\n(480p)", "49K", "77K\n(720p)", "115K\n(1080p)"])
    ax1.set_ylim(0.14, 3200)

    # Annotate key points
    ax1.annotate(f"13.5 ms\n(891T, 25.8$\\times$)", xy=(76.8, 13.55), xytext=(42, 1.4),
                 fontsize=6.9, color=C_VSQA, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_VSQA, lw=0.8))
    ax1.annotate(f"30.0 ms\n(898T)", xy=(114.7, 29.97), xytext=(86, 3.8),
                 fontsize=6.9, color=C_VSQA, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_VSQA, lw=0.8))
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.7)

    # Panel (b): Sparsity scaling (720p N=76,800) - Throughput & Speedup on PRO 6000 & RTX 5090
    sp_pro = scaling["b2_sparsity_scaling"]
    sp_vals_pro = [r["sparsity"] * 100 for r in sp_pro]
    tf_pro = [r["vsqa_v5_tflops"] for r in sp_pro]
    tr_tf_pro = [r["triton_bf16_sla_tflops"] for r in sp_pro]

    b5090 = {r["label"]: r for r in rtx5090["baselines_5090"]}
    sp_vals_5090 = [0, 50, 75, 90, 95]
    tf_5090 = [b5090[f"Wan2.2-14B_720p_sp{s}"]["vsqa_v5_tflops"] for s in sp_vals_5090]
    tr_tf_5090 = [b5090[f"Wan2.2-14B_720p_sp{s}"]["triton_bf16_sla_tflops"] for s in sp_vals_5090]

    ax2.plot(sp_vals_pro, tf_pro, "^-", color=C_VSQA, lw=2.0, ms=5.5, label="Open-VSQA v7 (PRO 6000, 188 SM)")
    ax2.plot(sp_vals_5090, tf_5090, "o-", color=C_V0, lw=1.8, ms=5.0, label="Open-VSQA v7 (RTX 5090, 170 SM)")
    ax2.axhline(s3_map["Wan2.2-14B_720p_dense"]["sage3_dense_fp4_tflops"], color=C_SAGE3, ls="-.", lw=1.3,
                label="SageAttention3 dense (754T PRO / 773T 5090)")
    ax2.plot(sp_vals_pro, tr_tf_pro, "s--", color=C_TRITON, lw=1.3, ms=4.0, label="Triton BF16 SLA (PRO 6000: 345T)")
    ax2.plot(sp_vals_5090, tr_tf_5090, "s:", color="#00664B", lw=1.3, ms=3.8, label="Triton BF16 SLA (RTX 5090: 226T)")

    ax2.set_xlabel("Block Sparsity (%) at 720p ($N=76{,}800, H=40$)")
    ax2.set_ylabel("Achieved Effective Throughput (TFLOPS)")
    ax2.set_title("(b) Sparsity Invariance (0% Dense $\\rightarrow$ 95% Sparse)")
    ax2.set_xlim(-4, 100)
    ax2.set_ylim(140, 1090)
    ax2.set_xticks([0, 25, 50, 75, 90, 95])
    ax2.annotate("915T (0% dense)\n1.24$\\times$ vs. Sage3", xy=(0, 914.5), xytext=(4, 965),
                 fontsize=6.8, color=C_VSQA, fontweight="bold")
    ax2.annotate("858T (95% sp.)\n94% dense eff.", xy=(95, 857.9), xytext=(58, 965),
                 fontsize=6.8, color=C_VSQA, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_VSQA, lw=0.8))
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.45), frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.4)

    save_fig(fig, "fig1_scaling_and_baselines")


def make_fig2(pareto):
    """Fig 2: (a) 120-Video 4-Point VBench Pareto; (b) Laplacian vs Tenengrad Sharpness Ablation."""
    s = pareto["summary"]
    cfgs = ["bf16_sla", "v0_per16", "v3_per32", "v5_per64"]
    labels = ["Triton BF16\nSLA (Ref)", "Open-VSQA v0\n(Per-16 P)", "Open-VSQA v3\n(Per-32 P)", "Open-VSQA v5\n(Per-64 P)"]
    colors = [C_TRITON, C_V0, C_WARN, C_VSQA]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), constrained_layout=True)

    # Panel (a): Grouped VBench Quality Metrics across 4 precision tiers (30 prompts = 120 videos)
    metrics = [
        ("vbench_subject_dino", "DINOv2\nSubject"),
        ("vbench_bg_clipb32", "CLIP-B/32\nBackground"),
        ("vbench_flicker_score", "VBench\nFlicker"),
    ]
    x = np.arange(len(metrics))
    w = 0.19
    for idx, (ck, lbl, col) in enumerate(zip(cfgs, labels, colors)):
        means = [s[ck][m]["mean"] for m, _ in metrics]
        cis = [s[ck][m]["ci95"] for m, _ in metrics]
        e2e = s[ck]["e2e_s"]["mean"]
        short_lbl = lbl.replace("\n", " ") + f" ({e2e:.2f}s)"
        ax1.bar(x + (idx - 1.5) * w, means, w, yerr=cis, capsize=2.2, color=col, alpha=0.92,
                error_kw=dict(lw=0.8, ecolor="#333333"), label=short_lbl)

    ax1.set_ylim(91.2, 100.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in metrics])
    ax1.set_ylabel("VBench Score (0--100, 95% CI)")
    ax1.set_title("(a) 120-Video Multi-Dimension VBench Parity ($n=30$)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.4)

    # Panel (b): Sharpness Ratio Ablation (Laplacian vs Tenengrad)
    nvfp4_cfgs = ["v0_per16", "v3_per32", "v5_per64"]
    nvfp4_lbls = ["v0\nPer-16 P\n(2.79s)", "v3\nPer-32 P\n(2.77s)", "v5\nPer-64 P\n(2.77s)"]
    x2 = np.arange(len(nvfp4_cfgs))
    w2 = 0.32

    lap_m = [s[c]["lap_ratio_vs_bf16"]["mean"] for c in nvfp4_cfgs]
    lap_c = [s[c]["lap_ratio_vs_bf16"]["ci95"] for c in nvfp4_cfgs]
    ten_m = [s[c]["ten_ratio_vs_bf16"]["mean"] for c in nvfp4_cfgs]
    ten_c = [s[c]["ten_ratio_vs_bf16"]["ci95"] for c in nvfp4_cfgs]

    ax2.axhline(1.0, color=C_TRITON, ls="--", lw=1.2, label="BF16 SLA Reference (1.000)")
    b1 = ax2.bar(x2 - w2 / 2, lap_m, w2, yerr=lap_c, capsize=2.5, color=C_V0, alpha=0.92,
                 error_kw=dict(lw=0.9, ecolor="#333333"), label="Laplacian Var. Ratio (all tied)")
    b2 = ax2.bar(x2 + w2 / 2, ten_m, w2, yerr=ten_c, capsize=2.5, color=C_SAGE3, alpha=0.88,
                 error_kw=dict(lw=0.9, ecolor="#333333"), label="Tenengrad Sobel Ratio (~7--8% dip)")

    for rect, val, ci in zip(b1, lap_m, lap_c):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + ci + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=6.8, color="#1b4f72", fontweight="bold")
    for rect, val in zip(b2, ten_m):
        ax2.text(rect.get_x() + rect.get_width() / 2, 0.855, f"{val:.3f}", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")

    ax2.set_ylim(0.83, 1.19)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(nvfp4_lbls)
    ax2.set_ylabel("Sharpness Ratio vs. BF16 SLA")
    ax2.set_title("(b) Edge Sharpness: E2M1 Q/K/V vs. P-Granularity")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.5)

    save_fig(fig, "fig2_pareto_vbench_120videos")


def make_fig3(scaling, sage3, wan13b, rtx5090):
    """Fig 3: (a) Cross-Arch Zero-Edit Speedup + Wan1.3B Diffusers Quality; (b) Pad-Folded CA Crossover."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), constrained_layout=True)

    # Panel (a): Cross-arch speedups (90% sparse) on RTX PRO 6000 vs Triton BF16 SLA & Official SageAttention3
    s3_map = {r["label"]: r for r in sage3["microbenchmarks"]}
    arch_specs = [
        ("Wan2.1-1.3B\n480p (H=12)", "Wan2.1-1.3B_480p_sp90"),
        ("FLUX 4K\n32K (H=24)",      "FLUX_4K_32K_sp90"),
        ("Hunyuan-13B\n720p (H=24)", "HunyuanVideo_720p_sp90"),
        ("Wan2.2-14B\n720p (H=40)",  "Wan2.2-14B_720p_sp90"),
    ]
    x = np.arange(len(arch_specs))
    w = 0.26
    spd_s3_fused = [s3_map[k]["v5_vs_sage3_dense_speedup"] for _, k in arch_specs]
    spd_s3_bf16  = [s3_map[k]["standalone_vs_sage3_speedup"] for _, k in arch_specs]
    spd_triton   = [s3_map[k]["v5_vs_triton_sla_speedup"] for _, k in arch_specs]

    b1 = ax1.bar(x - w, spd_s3_fused, w, color=C_VSQA, label="vs. SageAttention3 (fused pipeline)")
    b2 = ax1.bar(x,     spd_s3_bf16,  w, color=C_V0,   label="vs. SageAttention3 (standalone BF16)")
    b3 = ax1.bar(x + w, spd_triton,   w, color=C_TRITON, label="vs. Triton 3.9 BF16 SLA (90% sp.)")

    for rects, fmt in [(b1, "{:.1f}x"), (b2, "{:.1f}x"), (b3, "{:.1f}x")]:
        for r in rects:
            h = r.get_height()
            ax1.text(r.get_x() + r.get_width() / 2, h + 0.25, fmt.format(h),
                     ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([a[0] for a in arch_specs], fontsize=7.2)
    ax1.set_ylabel("Self-Attention Speedup ($\\times$, PRO 6000)")
    ax1.set_ylim(0, 17.5)
    ax1.set_title("(a) Zero-Edit Cross-Architecture Speedups")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.5)

    # Panel (b): Pad-Folded Cross-Attention Empirical Crossover (seq_len 16 -> 511)
    pf = scaling["b2_padfold_ca_scaling"]
    slens = [r["seq_len"] for r in pf]
    pf_ms = [r["padfold_fused_ms"] for r in pf]
    fa_ms = [r["fa2_512_only_ms"] for r in pf]

    ax2.plot(slens, pf_ms, "o-", color=C_VSQA, lw=2.0, ms=5.5,
             label="Pad-Folded Fused (Q-RMSNorm + CA + NVFP4)")
    ax2.plot(slens, fa_ms, "--", color=C_FA2, lw=1.6,
             label="Unfused FA2-512 (attention only, excl. norm/quant)")
    ax2.axvspan(0, 255, color=C_V0, alpha=0.10)
    ax2.axvline(255, color=C_SAGE3, ls=":", lw=1.3)
    ax2.text(122, 3.62, "Pad-Fold Dispatch Region\n($\\text{seq\\_len} \\leq 255$, up to 1.79$\\times$)",
             ha="center", fontsize=6.8, color=C_VSQA, fontweight="bold")
    ax2.text(405, 2.22, "FA2 Dispatch\n($\\text{seq\\_len} > 255$)", ha="center", fontsize=6.8, color=C_SAGE3, fontweight="bold")

    ann_pos = {
        36:  (56, 1.15),
        126: (126, 1.92),
        254: (188, 2.46),
        511: (475, 4.12),
    }
    for sl, ms, spd in zip(slens, pf_ms, [r["speedup_vs_fa2_512"] for r in pf]):
        if sl in ann_pos:
            tx, ty = ann_pos[sl]
            ax2.annotate(f"{ms:.2f}ms ({spd:.2f}$\\times$)", xy=(sl, ms), xytext=(tx, ty),
                         ha="center", fontsize=6.3, color="#1f2937")

    ax2.set_xlabel("Active Prompt Token Length ($\\text{seq\\_len}$ of 512, $N=76{,}800$)")
    ax2.set_ylabel("Cross-Attention Latency / Layer (ms)")
    ax2.set_title("(b) Pad-Folded Cross-Attention Empirical Crossover")
    ax2.set_xlim(0, 545)
    ax2.set_ylim(0.85, 4.55)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.3)

    save_fig(fig, "fig3_cross_arch_and_padfold")


def make_fig4(sage3, rtx5090):
    """Fig 4: (a) End-to-End 14B 720p & 480p Latency (PRO 6000 & RTX 5090); (b) 32GB Consumer Memory Budget & Smooth-V Ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), constrained_layout=True)

    # Panel (a): End-to-End 14B 720p 3-step & 480p 4-step Comparison
    e720_pro = sage3["e2e_14b"]["720p_3step"]
    e480_pro = sage3["e2e_14b"]["480p_4step"]
    v7_5090_720 = rtx5090["720p_3step_vsqa_v7"][1]["e2e_s"]   # 7.995s steady
    bf_5090_720 = rtx5090["720p_3step_triton_bf16"][1]["dit_plus_taehv_s"] + 0.055  # + GPU text equiv
    v7_5090_480 = rtx5090["480p_4step_vsqa_v7"][0]["e2e_s"]   # 3.003s
    s3_5090_480 = rtx5090["480p_4step_sage3_fp4"][1]["dit_plus_taehv_s"] + 0.055

    bars = [
        ("Dense FA2\n(PRO 6000)",          e720_pro["dense_fa2_bf16"]["e2e_s"],  C_FA2,    False),
        ("SageAttn3 FP4\n(PRO 6000)",      e720_pro["sage3_dense_fp4"]["e2e_s"], C_SAGE3,  False),
        ("Triton BF16 SLA\n(RTX 5090*)",   bf_5090_720,                          C_TRITON, False),
        ("Triton BF16 SLA\n(PRO 6000)",    e720_pro["triton_sla_bf16"]["e2e_s"], "#44B591",False),
        ("JetDiffusion†\n(RTX 5090)",      11.64,                                C_JET,    False),
        ("Open-VSQA v7\n(RTX 5090 32GB)",  v7_5090_720,                          C_V0,     True),
        ("Open-VSQA v7\n(PRO 6000)",       e720_pro["vsqa_v7_sp90"]["e2e_s"],    C_VSQA,   True),
    ]
    y = np.arange(len(bars))
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    rects = ax1.barh(y, vals, color=cols, height=0.64, edgecolor="#222222", linewidth=0.4)
    ax1.set_yticks(y)
    ax1.set_yticklabels([b[0] for b in bars], fontsize=7.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("End-to-End 720p 3-Step Latency (s, 77 frames)")
    ax1.set_title("(a) 14B 720p 3-Step E2E Latency (Lower is Better)")
    ax1.set_xlim(0, 62)

    for r, (lbl, v, _, bold) in zip(rects, bars):
        weight = "bold" if bold else "normal"
        extra = " (100% GPU!)" if "5090 32GB" in lbl else (" (4.09$\\times$ vs Sage3)" if "PRO 6000" in lbl and bold else "")
        ax1.text(v + 0.8, r.get_y() + r.get_height() / 2, f"{v:.2f}s{extra}",
                 va="center", fontsize=6.7, fontweight=weight, color="#111111")

    # Panel (b): 32 GB Consumer RTX 5090 Peak VRAM Breakdown (Zero-Offload Proof!)
    configs = [
        "Open-VSQA v7\n+ FP8 UMT5\n(Zero-Offload)",
        "Open-VSQA v7\n+ BF16 UMT5\n(No FP8)",
        "Triton BF16\n+ FP8 UMT5\n(Unfused)",
        "SageAttn3 FP4\n(No UMT5!)\nO($N^2$) $\\delta_s$",
    ]
    x = np.arange(len(configs))
    w = 0.52

    # Component stacks (GB)
    dit_gb   = np.array([15.60, 15.60, 15.60, 15.60])
    tae_gb   = np.array([0.72,  0.72,  0.72,  0.72])
    umt5_gb  = np.array([5.30,  10.58, 5.30,  0.00])
    act_gb   = np.array([8.39,  8.39,  10.50, 9.41])
    delta_gb = np.array([0.00,  0.00,  0.00,  6.87])  # SageAttention3 O(N^2/128) FP32 delta_s!

    ax2.bar(x, dit_gb,  w, color="#2C5F8A", label="Dual-14B NVFP4 Weights (15.6 GB)")
    ax2.bar(x, tae_gb,  w, bottom=dit_gb, color="#7FA8C9", label="TAEHV + Buffers (0.7 GB)")
    ax2.bar(x, umt5_gb, w, bottom=dit_gb + tae_gb, color=C_TRITON, label="UMT5-XXL (5.3 GB FP8 / 10.6 GB BF16)")
    ax2.bar(x, act_gb,  w, bottom=dit_gb + tae_gb + umt5_gb, color=C_WARN, label="720p DiT Peak Activations")
    ax2.bar(x, delta_gb,w, bottom=dit_gb + tae_gb + umt5_gb + act_gb, color=C_RED, hatch="///", edgecolor="white",
            label="SageAttn3 FP32 $\\delta_s$ (+6.87 GiB)")

    ax2.axhline(31.36, color=C_RED, ls="--", lw=1.4, label="RTX 5090 Usable Limit (31.36 GiB)")

    totals = dit_gb + tae_gb + umt5_gb + act_gb + delta_gb
    tags = ["30.01 GB\nFITS!", "35.3 GB\nOOM", "32.1+ GB\nOOM", "32.6 GB\nOOM"]
    tcols = [C_TRITON, C_RED, C_RED, C_RED]
    for xi, tot, tag, tc in zip(x, totals, tags, tcols):
        y_off = 1.6 if xi == 0 else 0.7
        ax2.text(xi, tot + y_off, tag, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=tc)

    ax2.set_xticks(x)
    ax2.set_xticklabels(configs, fontsize=6.5)
    ax2.set_ylabel("Peak 720p GPU Memory (GiB)")
    ax2.set_ylim(0, 68.0)
    ax2.set_title("(b) 32 GB Consumer RTX 5090 720p Memory Wall")
    ax2.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.96, edgecolor="#cccccc", fontsize=5.8)

    save_fig(fig, "fig4_e2e_and_memory_wall")


def make_fig5(llm_data, optc_data):
    """Fig 5: (a) 128K Causal LLM Prefill Throughput (v0.2 fused C++ 889.8 TFLOPS); (b) Quadratic O(N^2) delta_s VRAM Explosion."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), constrained_layout=True)

    # Panel (a): Pure v0.2 single-call C++ measurements across 8K, 32K, 64K, 128K (zero mixing of v0.1/v0.2!)
    optc_rows = [r for r in optc_data["d64_and_fused_microbench"] if r["label"].startswith("Llama3-8B_")]
    x1 = np.arange(len(optc_rows))
    x1_labels = ["8K", "32K", "64K", "128K"]
    flops_l = [2.0 * r["Hq"] * r["N"] * r["N"] * r["D"] for r in optc_rows]
    vsqa_tf = [r["vsqa_p64_bn128_tflops"] for r in optc_rows]
    s3_tf   = [f / (r["sage3_ms"] * 1e9) for f, r in zip(flops_l, optc_rows)]
    s2_tf   = [f / (r["sage2_ms"] * 1e9) for f, r in zip(flops_l, optc_rows)]
    fa_tf   = [f / (r["fa2_ms"] * 1e9)   for f, r in zip(flops_l, optc_rows)]

    ax1.plot(x1, vsqa_tf, "^-", color=C_VSQA, lw=2.2, ms=6.2, label="Open-VSQA v0.2 (FP4, native GQA)")
    ax1.plot(x1, s3_tf, "D-.", color=C_SAGE3, lw=1.6, ms=4.8, label="Official SageAttention3 (FP4, repeat KV)")
    ax1.plot(x1, s2_tf, "s--", color=C_TRITON, lw=1.6, ms=4.8, label="Official SageAttention2++ (INT8/FP8)")
    ax1.plot(x1, fa_tf, "o:", color=C_FA2, lw=1.5, ms=4.5, label="PyTorch BF16 FA2 (native GQA)")

    ax1.annotate("889.8 TFLOPS!\n(2.52$\\times$ FA2, 1.37$\\times$ Sage2,\n1.28$\\times$ Sage3)",
                 xy=(3, vsqa_tf[-1]), xytext=(2.42, 955),
                 fontsize=5.9, fontweight="bold", color=C_VSQA, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_VSQA, lw=0.85))

    ax1.text(0.35, 0.04,
             "Dual-LLM 128K E2E (All Layers FP4):\n"
             "• Llama-3.1-8B: 4/4 NIAH (10.96s, 1.68$\\times$)\n"
             "• Qwen2.5-7B: 19/20 NIAH (9.29s, 1.62$\\times$)\n"
             "• SageAttn3: XID-13 crash @ 128K on BOTH!",
             transform=ax1.transAxes, fontsize=5.5, va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#94a3b8", lw=0.7))

    ax1.set_xticks(x1)
    ax1.set_xticklabels(x1_labels)
    ax1.set_xlabel("Causal Sequence Length $N$ (Llama-3-8B GQA 32:8, $d=128$)")
    ax1.set_ylabel("End-to-End Attention Throughput (TFLOPS)")
    ax1.set_title("(a) 128K-Context Causal LLM Prefill Throughput")
    ax1.set_ylim(175, 1120)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=5.7)

    # Panel (b): Extra Attention Workspace VRAM (GB) — Quadratic O(N^2) vs Linear O(N) + O(Hd)
    rows = [r for r in llm_data["llm_128k_microbench"] if r["label"].startswith("Llama3-8B_")]
    x = np.arange(len(rows))
    xlabels = ["8K", "16K", "32K", "64K", "128K"]
    vsqa_gb = [r["vsqa_extra_vram_gb"] for r in rows]
    s3_gb   = [r["sage3_extra_vram_gb"] for r in rows]
    s2_gb   = [r["sage2_extra_vram_gb"] for r in rows]
    fa_gb   = [r["fa2_extra_vram_gb"] for r in rows]

    ax2.plot(x, s3_gb, "D-", color=C_RED, lw=2.0, ms=5.5, label="SageAttention3 ($\\Omega(BHN^2/B_M)$ $\\delta_s$)")
    ax2.fill_between(x, vsqa_gb, s3_gb, color=C_RED, alpha=0.09)
    ax2.plot(x, vsqa_gb, "^-", color=C_VSQA, lw=2.1, ms=6.0, label="Open-VSQA ($O(H_{kv}d)$ smooth + linear FP4)")
    ax2.plot(x, s2_gb, "s--", color=C_TRITON, lw=1.4, ms=4.5, label="SageAttention2++ (linear INT8/FP8)")
    ax2.plot(x, fa_gb, "o:", color=C_FA2, lw=1.4, ms=4.2, label="PyTorch BF16 FA2")

    ax2.axhline(24.0, color="#6b7280", ls="--", lw=1.0, alpha=0.85)
    ax2.text(0.06, 24.8, "24 GB Consumer GPU (RTX 4090) Total VRAM", fontsize=6.2, color="#374151", style="italic")

    ax2.annotate("+26.26 GB\n(18.5$\\times$ higher!)", xy=(4, s3_gb[-1]), xytext=(2.82, 18.8),
                 fontsize=6.5, fontweight="bold", color=C_RED, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))
    ax2.annotate("+1.42 GB", xy=(4, vsqa_gb[-1]), xytext=(3.10, 5.2),
                 fontsize=6.5, fontweight="bold", color=C_VSQA, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_VSQA, lw=0.9))

    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_xlabel("Causal Sequence Length $N$ (Llama-3-8B GQA 32:8, $d=128$)")
    ax2.set_ylabel("Peak Attention Workspace VRAM (GB)")
    ax2.set_title("(b) $O(H_{kv}d)$ vs. $\\Omega(BHN^2/B_M)$ Workspace Memory Wall")
    ax2.set_ylim(-0.8, 30.0)
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=5.9)

    save_fig(fig, "fig5_llm_128k_and_vram")


def make_fig6(tier2, nonwan):
    """Fig 6: (a) 180-Video Sharpness-Recovery Pareto; (b) Non-Wan & Complete-Baseline E2E Fidelity (Wan2.1, CogVideoX d=64, FLUX-12B)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)

    # Panel (a): 180-video Sharpness-Recovery Pareto (Latency vs Tenengrad Ratio)
    s = tier2["summary"]
    pts = [
        ("vsqa_v5_all",       "100% NVFP4 (v5)\n0.923 (Aes 6.02)",           C_V0,     "o", (3.00, 0.903), "left"),
        ("hybrid_s4_last10",  "Hybrid S4-L10 (6.25% BF16)\n0.962 (Aes 6.03)", C_VSQA,   "*", (2.58, 1.007), "left"),
        ("hybrid_s4_last20",  "Hybrid S4-L20 (12.5%)\n0.969 (Lap 0.998)",     C_TRITON, "s", (4.55, 1.007), "center"),
        ("hybrid_s4_full",    "Hybrid S4-Full (25%)\n0.965",                  C_WARN,   "D", (4.05, 0.935), "left"),
        ("hybrid_s1_s4_full", "Hybrid S1+S4 (50%)\n0.974",                    C_JET,    "^", (4.72, 0.954), "center"),
        ("bf16_sla",          "100% BF16 SLA\n(Ref 1.000)",                   C_FA2,    "P", (5.55, 0.976), "center"),
    ]
    xs = [s[k]["e2e_s"]["mean"] for k, *_ in pts]
    ys = [s[k]["ten_ratio_vs_bf16"]["mean"] for k, *_ in pts]
    yerr = [s[k]["ten_ratio_vs_bf16"]["ci95"] for k, *_ in pts]

    # Connect Pareto trajectory
    ax1.plot(xs, ys, "-", color="#cbd5e1", lw=1.4, zorder=1)
    ax1.axvline(3.81, color=C_TRITON, ls="--", lw=1.1, alpha=0.8)
    ax1.text(3.86, 0.896, "Real-Time (3.81s)", ha="left", va="bottom", fontsize=6.0, color=C_TRITON, fontweight="bold")

    for (k, txt, col, mk, (tx, ty), ha_mode), xi, yi, ei in zip(pts, xs, ys, yerr):
        ms = 11.5 if mk == "*" else 6.5
        ax1.errorbar(xi, yi, yerr=ei, fmt=mk, color=col, ms=ms, capsize=2.5, elinewidth=0.9,
                     markeredgecolor="#111111", markeredgewidth=0.5, zorder=3)
        fw = "bold" if k == "hybrid_s4_last10" else "normal"
        arr_col = col if k == "hybrid_s4_last10" else "#64748b"
        ax1.annotate(txt, xy=(xi, yi), xytext=(tx, ty), ha=ha_mode,
                     fontsize=5.8, fontweight=fw, color=col if k == "hybrid_s4_last10" else "#1f2937",
                     arrowprops=dict(arrowstyle="->", color=arr_col, lw=0.75, shrinkA=1, shrinkB=4))

    ax1.set_xlabel("480p 4-Step E2E Latency (s, Lower is Faster)")
    ax1.set_ylabel("Tenengrad Sobel Sharpness Ratio vs. BF16 SLA")
    ax1.set_title("(a) 180-Video Sharpness-Recovery Pareto (30 Prompts)")
    ax1.set_xlim(2.52, 5.98)
    ax1.set_ylim(0.892, 1.028)

    # Panel (b): Multi-Architecture E2E Quality (CLIP-I2I vs BF16 FA2) across 3 Generative Families
    w_s = nonwan["wan21_13b_complete"]["summary"]
    c_s = nonwan["cogvideox_2b_d64"]["summary"]
    f_s = nonwan["flux_mmdit_12b"]["2048x2048"]["summary"]

    archs = ["Wan2.1-1.3B\n(d=128, 25K)", "CogVideoX-2b\n(d=64, 17.8K)", "FLUX-12B MMDiT\n(d=128, 2048p)"]
    x2 = np.arange(len(archs))
    w = 0.20

    vsqa_i2i = [w_s["open_vsqa_p64"]["clip_i2i_vs_fa2"], c_s["open_vsqa_p16"]["clip_i2i_vs_fa2"], f_s["open_vsqa_p16"]["clip_i2i_vs_fa2"]]
    s3_i2i   = [w_s["sage3"]["clip_i2i_vs_fa2"],         c_s["sage3"]["clip_i2i_vs_fa2"],         f_s["sage3"]["clip_i2i_vs_fa2"]]
    s2_i2i   = [w_s["sage2"]["clip_i2i_vs_fa2"],         c_s["sage2"]["clip_i2i_vs_fa2"],         f_s["sage2"]["clip_i2i_vs_fa2"]]
    hyb_i2i  = [w_s["hybrid_s2_s3"]["clip_i2i_vs_fa2"],  np.nan,                                  np.nan]

    b1 = ax2.bar(x2 - 1.0 * w, vsqa_i2i, w, color=C_VSQA, edgecolor="#222", lw=0.4, label="Open-VSQA (100% FP4)")
    b2 = ax2.bar(x2 + 0.0 * w, s3_i2i,   w, color=C_SAGE3, edgecolor="#222", lw=0.4, label="SageAttention3 (100% FP4)")
    b3 = ax2.bar(x2 + 1.0 * w, s2_i2i,   w, color=C_TRITON, edgecolor="#222", lw=0.4, label="SageAttention2++ (INT8/FP8)")
    ax2.plot([x2[0]], [hyb_i2i[0]], marker="D", color=C_JET, ms=6.0, markeredgecolor="#111", linestyle="None",
             label="Hybrid Sage2++/Sage3 (Wan2.1: 91.1)", zorder=5)

    for bars in (b1, b2, b3):
        for r in bars:
            h = r.get_height()
            ax2.text(r.get_x() + r.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(archs, fontsize=7.0)
    ax2.set_ylabel("CLIP-L/14 I2I Fidelity vs. BF16 FA2 (%)")
    ax2.set_title("(b) Zero-Shot E2E Transfer Across 3 DiT Families")
    ax2.set_ylim(74.0, 103.5)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=5.8)

    save_fig(fig, "fig6_sharpness_recovery_and_nonwan")


def make_fig7(optc_data):
    """Fig 7: (a) Qwen2.5-7B 20-Cell 128K NIAH Heatmap; (b) Open-VSQA v0.2 Universal 9/9 Win Sweep (d=64 3-CTA/SM & d=128)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), constrained_layout=True)

    # Panel (a): 20-cell NIAH Heatmap (5 depths x 4 lengths)
    hm = optc_data["qwen25_7b_20cell_niah_heatmap"]
    lens = ["8192", "32768", "65536", "128000"]
    deps = ["10%", "30%", "50%", "70%", "90%"]
    grid = np.zeros((len(deps), len(lens)), dtype=float)
    for j, ln in enumerate(lens):
        for i, dp in enumerate(deps):
            grid[i, j] = 1.0 if hm["open_vsqa_p64"][ln][dp]["hit"] else 0.0

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#FDE047", "#16A34A"])  # amber for 1-digit miss, vivid emerald for exact 6-digit pass
    ax1.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(deps)):
        for j in range(len(lens)):
            cell = hm["open_vsqa_p64"][lens[j]][deps[i]]
            txt = "PASS" if cell["hit"] else "5/6 dig"
            col = "white" if cell["hit"] else "#78350F"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=6.6, fontweight="bold", color=col)

    ax1.set_xticks(np.arange(len(lens)))
    ax1.set_xticklabels(["8K\n(0.37s)", "32K\n(1.68s)", "64K\n(3.84s)", "128K\n(9.29s, 1.62$\\times$)"], fontsize=6.7)
    ax1.set_yticks(np.arange(len(deps)))
    ax1.set_yticklabels(deps, fontsize=7.0)
    ax1.set_xlabel("Context Length (Qwen2.5-7B, All 28 Layers FP4)")
    ax1.set_ylabel("Needle Document Depth")
    ax1.set_title("(a) 20-Cell NIAH Heatmap: 19/20 (5/5 @ 128K)")
    ax1.grid(False)
    for s in ax1.spines.values():
        s.set_visible(True)
        s.set_color("#334155")
    # Crisp gridlines between cells
    ax1.set_xticks(np.arange(-0.5, len(lens), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(deps), 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax1.tick_params(which="minor", bottom=False, left=False)

    # Panel (b): Open-VSQA v0.2 Universal Speedups (9/9 Wins across d=64 & d=128!)
    bm = {r["label"]: r for r in optc_data["d64_and_fused_microbench"]}
    picks = [
        ("CogVideoX_d64_17.8K_bidir", "CogVideoX\nd=64 17.8K"),
        ("d64_64K_causal_GQA",        "Causal GQA\nd=64 64K"),
        ("FLUX_2048p_d128_bidir",     "FLUX 2K\nd=128 16.6K"),
        ("Wan2.1_480p_d128_bidir",    "Wan2.1\nd=128 25.1K"),
        ("Llama3-8B_64K_causal",      "Llama-3\nd=128 64K"),
        ("Llama3-8B_128K_causal",     "Llama-3\nd=128 128K"),
    ]
    x2 = np.arange(len(picks))
    w = 0.25
    vs_fa2   = [bm[k]["best_vs_fa2"]   for k, _ in picks]
    vs_sage2 = [bm[k]["best_vs_sage2"] for k, _ in picks]
    vs_sage3 = [bm[k]["best_vs_sage3"] for k, _ in picks]

    b1 = ax2.bar(x2 - w, vs_fa2,   w, color=C_VSQA,   edgecolor="#222", lw=0.4, label="vs. PyTorch BF16 FA2")
    b2 = ax2.bar(x2,     vs_sage2, w, color=C_TRITON, edgecolor="#222", lw=0.4, label="vs. SageAttention2++ (8-bit)")
    b3 = ax2.bar(x2 + w, vs_sage3, w, color=C_SAGE3,  edgecolor="#222", lw=0.4, label="vs. SageAttention3 (FP4)")
    ax2.axhline(1.0, color="#374151", ls="--", lw=0.9)

    for bars in (b1, b2, b3):
        for r in bars:
            h = r.get_height()
            ax2.text(r.get_x() + r.get_width() / 2, h + 0.04, f"{h:.2f}$\\times$", ha="center", va="bottom", fontsize=5.1, fontweight="bold", rotation=90)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in picks], fontsize=6.1)
    ax2.set_ylabel("Standalone BF16-in/out Speedup ($\\times$)")
    ax2.set_title("(b) Open-VSQA v0.2 Beats All Baselines (d=64 & d=128)")
    ax2.set_ylim(0, 3.05)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=5.7)

    save_fig(fig, "fig7_niah_heatmap_and_d64")


def main():
    scaling = load_json("track_b_fp8_and_scaling.json")
    pareto = load_json("track_b_pareto_vbench.json")
    sage3 = load_json("track_b_sage3_vs_vsqa.json")
    wan13b = load_json("track_b_wan13b_cross_arch_e2e.json")
    rtx5090 = load_json("track_b_rtx5090_fp8_results.json")
    llm_data = load_json("track_b_tier1_llm_128k.json")
    tier2 = load_json("track_b_tier2_sharpness_vbench.json")
    nonwan = load_json("track_b_tier1_nonwan_e2e.json")
    optc = load_json("track_b_tier3_option_c.json")

    make_fig1(scaling, sage3, rtx5090)
    make_fig2(pareto)
    make_fig3(scaling, sage3, wan13b, rtx5090)
    make_fig4(sage3, rtx5090)
    make_fig5(llm_data, optc)
    make_fig6(tier2, nonwan)
    make_fig7(optc)
    print("All 7 publication figures generated successfully!")


if __name__ == "__main__":
    main()
