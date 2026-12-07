"""Plot Open-VSQA SM100 (NVIDIA B200) Hill-Climbing Trajectory (v1 -> v10).

Reads docs/b200_sm100_hillclimb_log.json (100% verbatim hardware measurements)
and outputs publication-grade PNG & PDF figures matching docs/figures/fig1..fig7:
  - docs/figures/fig8_b200_hillclimb.png (300 DPI)
  - docs/figures/fig8_b200_hillclimb.pdf
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).parent
LOG_PATH = ROOT / "docs" / "b200_sm100_hillclimb_log.json"
OUT_PNG = ROOT / "docs" / "figures" / "fig8_b200_hillclimb.png"
OUT_PDF = ROOT / "docs" / "figures" / "fig8_b200_hillclimb.pdf"


def main():
    data = json.loads(LOG_PATH.read_text())
    iters = data["iterations"]
    base = data["baselines_and_rooflines"]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#111111",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.45), dpi=300)
    fig.subplots_adjust(left=0.048, right=0.946, top=0.84, bottom=0.19, wspace=0.24)

    # =========================================================================
    # PANEL (a): 720p 90% Sparse Attention Hill-Climbing (ms, Lower is Better)
    # =========================================================================
    ax = axes[0]
    xs = np.arange(len(iters))
    ms_all = [it["attn_720p_sp90_p64_ms"] for it in iters]
    tfl_all = [it["attn_720p_sp90_p64_tflops"] for it in iters]
    labels = [it["short_label"] for it in iters]

    kept_idx = [i for i, it in enumerate(iters) if it["status"] != "reverted"]
    rev_idx  = [i for i, it in enumerate(iters) if it["status"] == "reverted"]

    # Light connector showing full chronological exploration path
    ax.plot(xs, ms_all, color="#B0BEC5", lw=1.2, ls=":", zorder=1)
    best_it = iters[kept_idx[-1]]
    best_ver = best_it["version"]
    # Bold Pareto frontier across kept improvements
    ax.plot(
        [xs[i] for i in kept_idx],
        [ms_all[i] for i in kept_idx],
        color="#0072B2", lw=2.6, zorder=3, label=f"Kept frontier (v1→{best_ver})",
    )
    ax.scatter(
        [xs[i] for i in kept_idx[:-1]],
        [ms_all[i] for i in kept_idx[:-1]],
        color="#0072B2", s=58, zorder=4, edgecolors="white", linewidths=0.9,
    )
    # Highlight best point + realistic N(0,1) activation scale point
    ax.scatter(
        [xs[kept_idx[-1]]], [ms_all[kept_idx[-1]]],
        color="#009E73", s=135, marker="*", zorder=6, edgecolors="#004D40", linewidths=0.8,
        label=f"{best_ver} Best ({best_it['attn_720p_sp90_p64_ms']:.2f} ms · {best_it['attn_720p_sp90_p64_tflops']:.0f} T)",
    )
    if best_it.get("attn_720p_sp90_n01_p64_ms") is not None:
        n01_ms = best_it["attn_720p_sp90_n01_p64_ms"]
        n01_tfl = best_it["attn_720p_sp90_n01_p64_tflops"]
        ax.scatter(
            [xs[kept_idx[-1]]], [n01_ms],
            color="#A7F3D0", s=58, marker="D", zorder=6, edgecolors="#00664B", linewidths=1.1,
            label=f"{best_ver} N(0,1) ({n01_ms:.2f} ms · {n01_tfl:.0f} T)",
        )
    # Reverted negative ablations
    rev_lbls = ", ".join(iters[i]["version"] for i in rev_idx)
    ax.scatter(
        [xs[i] for i in rev_idx],
        [ms_all[i] for i in rev_idx],
        color="#D55E00", s=72, marker="X", zorder=5, edgecolors="white", linewidths=0.7,
        label=f"Reverted ablation ({rev_lbls})",
    )

    # Reference horizontal lines
    ax.axhline(base["jetdiffusion_gb300_720p_sp90_attn_ms"], color="#CC79A7", ls="--", lw=1.6, zorder=2)
    ax.text(
        0.05, base["jetdiffusion_gb300_720p_sp90_attn_ms"] + 0.45,
        "JetDiffusion GB300 (9.98 ms, 2× SFU)", color="#8C3F6C", fontsize=7.8, fontweight="bold",
    )
    sfu_floor = base["b200_silicon_rooflines_720p_sp90_ms"]["pure_ex2_f32_plus_e2m1x2_1cta_sm_measured_ms"]
    ax.axhline(sfu_floor, color="#555555", ls="-.", lw=1.3, zorder=2)
    ax.text(
        0.05, sfu_floor + 0.42,
        f"B200 1-CTA ex2+e2m1 SFU floor ({sfu_floor:.2f} ms)", color="#444444", fontsize=7.4,
    )

    # Point annotations (carefully placed for zero overlap across 11 iterations)
    ann_offsets = {
        0: (0.0, 1.65, "center"),
        1: (0.0, -2.45, "center"),
        2: (0.0, 1.50, "center"),
        3: (-0.05, -2.55, "center"),
        4: (0.0, 1.50, "center"),
        5: (0.0, -2.45, "center"),
        6: (0.05, 2.35, "center"),
        7: (-0.25, -2.10, "center"),
        8: (-0.35, 2.95, "center"),
        9: (0.15, 2.55, "center"),
        10: (-0.42, -3.95, "center"),
    }
    for i, it in enumerate(iters):
        dx, dy, ha = ann_offsets.get(i, (0.0, 1.6, "center"))
        col = "#D55E00" if it["status"] == "reverted" else ("#007755" if it["status"] == "best" else "#004C7A")
        if it["status"] == "best" and it.get("attn_720p_sp90_n01_p64_ms") is not None:
            txt = f"{ms_all[i]:.2f}ms ({tfl_all[i]:.0f}T)\n{it['attn_720p_sp90_n01_p64_ms']:.2f}ms N(0,1)"
        else:
            txt = f"{ms_all[i]:.2f}ms\n({tfl_all[i]:.0f}T)"
        ax.text(
            xs[i] + dx, ms_all[i] + dy, txt, fontsize=6.6, fontweight="bold", color=col, ha=ha, va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88) if it["status"] == "best" else None,
        )

    ax.set_title(f"(a) B200 720p 90% Sparse Attention (v1→{best_ver})", fontsize=10.8, fontweight="bold", pad=10)
    ax.set_ylabel("Latency (ms, L2-flushed · Lower is Better)", fontsize=9.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylim(3.9, 33.8)
    ax.set_xlim(-0.6, len(iters) - 0.15)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # =========================================================================
    # PANEL (b): B200 14B 720p 3-Step E2E Stacked Latency Breakdown (s)
    # =========================================================================
    ax = axes[1]
    e2e_entries = [
        ("Triton\nBF16 SLA", None, base["b200_triton_bf16_sla_720p_3step_dit_s"], 0.203, base["b200_triton_bf16_sla_720p_3step_e2e_s"], "#777777"),
    ]
    for it in iters:
        if it["status"] != "reverted" and it["e2e_720p_3step_warm_best_s"] is not None:
            prof = it["profile_720p_3step_ms"]
            sa_s = prof["sa_vsqa_ms"] / 1000.0
            other_dit_s = max(0.0, it["e2e_720p_3step_dit_s"] - sa_s)
            io_s = it["e2e_720p_3step_taehv_s"] + it["e2e_720p_3step_text_s"]
            tot_s = it["e2e_720p_3step_warm_best_s"]
            e2e_entries.append((it["version"], sa_s, other_dit_s, io_s, tot_s, "#0072B2" if it["status"] != "best" else "#009E73"))

    bx = np.arange(len(e2e_entries))
    bw = 0.56
    for i, (lbl, sa_s, oth_s, io_s, tot_s, col) in enumerate(e2e_entries):
        if sa_s is None:
            ax.bar(i, oth_s, width=bw, color="#7F8C8D", edgecolor="#222222", lw=0.7)
            ax.bar(i, io_s, bottom=oth_s, width=bw, color="#BDC3C7", edgecolor="#222222", lw=0.7)
        else:
            c_sa = "#009E73" if i == len(e2e_entries) - 1 else "#0072B2"
            ax.bar(i, sa_s, width=bw, color=c_sa, edgecolor="#222222", lw=0.7)
            ax.bar(i, oth_s, bottom=sa_s, width=bw, color="#56B4E9", edgecolor="#222222", lw=0.7)
            ax.bar(i, io_s, bottom=sa_s + oth_s, width=bw, color="#E69F00", edgecolor="#222222", lw=0.7)
            ax.text(i, sa_s * 0.5, f"{sa_s:.2f}s", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
        rt = base["clip_realtime_threshold_s"] / tot_s
        top_lbl = f"{tot_s:.2f}s\n({rt:.2f}×RT)"
        y_off = 0.12 if i != 2 else 0.18
        ax.text(
            i, tot_s + y_off, top_lbl, ha="center", va="bottom",
            fontsize=7.4, fontweight="bold",
            color="#007755" if i == len(e2e_entries) - 1 else "#111111",
        )

    # Real-time & JetDiffusion GB300 reference lines (placed in open right whitespace)
    ax.axhline(base["clip_realtime_threshold_s"], color="#2E7D32", ls=":", lw=1.5, zorder=2)
    ax.text(
        len(e2e_entries) - 0.55, base["clip_realtime_threshold_s"] + 0.14,
        "Real-Time (4.81s)", color="#2E7D32", fontsize=7.8, ha="right", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
    )
    ax.axhline(base["jetdiffusion_gb300_720p_3step_e2e_s"], color="#CC79A7", ls="--", lw=1.7, zorder=2)
    ax.text(
        len(e2e_entries) - 0.55, base["jetdiffusion_gb300_720p_3step_e2e_s"] + 0.12,
        "JetDiffusion GB300\n(4.11s)", color="#8C3F6C", fontsize=7.5, ha="right", va="bottom", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88),
    )

    ax.set_title("(b) B200 14B 720p 3-Step E2E Latency", fontsize=10.8, fontweight="bold", pad=10)
    ax.set_ylabel("End-to-End 77-Frame 720p Latency (s)", fontsize=9.5)
    ax.set_xticks(bx)
    ax.set_xticklabels([e[0] for e in e2e_entries], fontsize=8.3)
    ax.set_ylim(0, 7.65)
    ax.set_xlim(-0.55, len(e2e_entries) - 0.42)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    leg_patches = [
        mpatches.Patch(facecolor="#0072B2", edgecolor="#222222", lw=0.6, label=f"Open-VSQA Self-Attn (v1–{iters[kept_idx[-2]]['version']})"),
        mpatches.Patch(facecolor="#009E73", edgecolor="#222222", lw=0.6, label=f"Open-VSQA Self-Attn ({best_ver} Best)"),
        mpatches.Patch(facecolor="#56B4E9", edgecolor="#222222", lw=0.6, label="Other NVFP4 DiT (QKV/CA/FFN)"),
        mpatches.Patch(facecolor="#E69F00", edgecolor="#222222", lw=0.6, label="Text Enc + TAEHV Decode"),
    ]
    ax.legend(handles=leg_patches, loc="upper right", fontsize=7.1, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # =========================================================================
    # PANEL (c): Throughput Climb (Sparse & Dense TFLOPS) + Register Reduction
    # =========================================================================
    ax = axes[2]
    kept_iters = [iters[i] for i in kept_idx]
    kx = np.arange(len(kept_iters))
    k_lbls = [it["version"] for it in kept_iters]
    sp_tfl = [it["attn_720p_sp90_p64_tflops"] for it in kept_iters]
    dn_tfl = [it["attn_720p_dense_p64_tflops"] for it in kept_iters]
    regs   = [it["regs_p64"] for it in kept_iters]

    w = 0.36
    b1 = ax.bar(kx - w / 2, sp_tfl, width=w, color="#0072B2", edgecolor="#222222", lw=0.7, label="720p 90% Sparse (TFLOPS)")
    b2 = ax.bar(kx + w / 2, dn_tfl, width=w, color="#009E73", edgecolor="#222222", lw=0.7, label="720p Dense (TFLOPS)")
    for rect, val in zip(b1, sp_tfl):
        ax.text(rect.get_x() + rect.get_width() / 2 - 0.03, val + 18, f"{val:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#004C7A")
    for rect, val in zip(b2, dn_tfl):
        ax.text(rect.get_x() + rect.get_width() / 2 + 0.03, val + 18, f"{val:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#00664B")

    ax.axhline(1000.0, color="#666666", ls=":", lw=1.2)
    ax.text(1.7, 1028, "1.0 PFLOPS", fontsize=7.6, color="#444444", fontweight="bold", ha="center")
    cudnn_tfl = base["b200_cudnn_926_dense_bf16_tflops"]
    ax.axhline(cudnn_tfl, color="#7B1FA2", ls="--", lw=1.2, alpha=0.85)
    ax.text(2.55, cudnn_tfl + 28, f"cuDNN 9.26 Dense BF16 ({cudnn_tfl:.0f}T)", fontsize=7.2, color="#6A1B9A", fontweight="bold", ha="center")

    ax2 = ax.twinx()
    ax2.plot(kx, regs, color="#D55E00", lw=2.3, marker="o", ms=6.2, markeredgecolor="white", markeredgewidth=0.9, label="Registers / thread (0 B spills)", zorder=5)
    reg_offsets = [
        (0.0, 18),
        (0.0, 22),
        (0.0, -22),
        (0.0, -22),
        (0.0, -22),
        (0.0, -22),
        (0.0, 22),
        (0.0, -22),
    ]
    for i, r in enumerate(regs):
        dx, dy = reg_offsets[i] if i < len(reg_offsets) else (0.0, -21)
        ax2.text(
            kx[i] + dx, r + dy, f"{r}r", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#A83E00", zorder=6,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#D55E00", lw=0.65, alpha=0.94),
        )

    ax.set_title("(c) B200 Throughput Climb & Register Drop", fontsize=10.8, fontweight="bold", pad=10)
    ax.set_ylabel("Measured Throughput (TFLOPS, Higher is Better)", fontsize=9.2)
    ax2.set_ylabel("PTX Registers / Thread (0 B Spills)", fontsize=9.2, color="#B84A00", labelpad=8)
    ax2.tick_params(axis="y", colors="#B84A00")
    ax.set_xticks(kx)
    ax.set_xticklabels(k_lbls, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, max(dn_tfl) * 1.24)
    ax2.set_ylim(40, 325)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.0, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    best_dn_pflops = best_it["attn_720p_dense_p64_tflops"] / 1000.0
    n01_str = f" ({best_it['attn_720p_sp90_n01_p64_ms']:.2f} ms N(0,1))" if best_it.get("attn_720p_sp90_n01_p64_ms") else ""
    fig.suptitle(
        f"Open-VSQA SM100 (NVIDIA B200) tcgen05 Kernel Hill-Climbing: "
        f"{iters[0]['attn_720p_sp90_p64_ms']:.2f} → {best_it['attn_720p_sp90_p64_ms']:.2f} ms{n01_str} · "
        f"{best_dn_pflops:.2f} PFLOPS Dense · "
        f"{best_it['e2e_720p_3step_warm_best_s']:.2f} s 720p 3-Step E2E ({best_it['e2e_720p_3step_rt_factor']:.2f}× RT)",
        fontsize=11.4, fontweight="bold", y=0.955,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(f"Saved {OUT_PNG} and {OUT_PDF}")


if __name__ == "__main__":
    main()
