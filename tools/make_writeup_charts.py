#!/usr/bin/env python3
"""Generate publication-grade PNG charts for WRITEUP.md from verified Kaggle run JSONs in local/."""
from __future__ import annotations

import json
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "docs", "assets")

# Clean editorial palette
SLATE = "#0F172A"
MUTED = "#475569"
LIGHT = "#94A3B8"
GRID = "#E2E8F0"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
RED = "#DC2626"
PURPLE = "#7C3AED"


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(True, linestyle="--", linewidth=0.6, color=GRID, zorder=0)
    ax.set_axisbelow(True)


def _geo2(steady_r: float, tiny_r: float) -> float:
    return math.sqrt(steady_r * tiny_r)


def chart_1_trajectory_and_ceiling():
    """Fig 1: Version score/p95 trajectory + service-v12 proximity to 0 ms arrival-schedule ceiling."""
    v5 = json.load(open(os.path.join(ROOT, "local/stand-v5/score.json")))
    p5 = json.load(open(os.path.join(ROOT, "local/probes-5/stand-out/drive/score.json")))
    v10_dev = json.load(open(os.path.join(ROOT, "local/dev-v10/stand-out/drive/score.json")))
    v12 = json.load(open(os.path.join(ROOT, "local/dev-v12/stand-out/drive/score.json")))
    v8 = json.load(open(os.path.join(ROOT, "local/service-v8/stand-out/drive/score.json")))
    s10 = json.load(open(os.path.join(ROOT, "local/service-v10/stand-out/drive/score.json")))
    s12 = json.load(open(os.path.join(ROOT, "local/service-v12/stand-out/drive/score.json")))
    s21 = json.load(open(os.path.join(ROOT, "local/service-v21/stand-out/drive/score.json")))
    v6_log = open(os.path.join(ROOT, "local/service-v6/soup-multi-lora-service.log")).read()
    m6 = re.search(r"'score': ([\d.]+).*?'tiebreak_fast_p95': ([\d.]+)", v6_log)
    v6_score, v6_p95 = float(m6.group(1)), float(m6.group(2))

    drive21 = json.load(open(os.path.join(ROOT, "local/service-v21/stand-out/drive/drive.json")))
    ceil_ratios = {}
    for name, sc in drive21["scenarios"].items():
        rm = sc["reference_metrics"]
        m = sc["metrics"]
        max_arr = max(j["arrival_s"] for j in sc["jobs"].values())
        ceil_ratios[name] = (m["n_jobs"] / (max_arr * 2 / 3600.0)) / rm["in_sla_per_gpu_hour"]
    geo_ceil = math.exp(sum(math.log(v) for v in ceil_ratios.values()) / 4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.1), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Trajectory
    labels = ["Soup\nRef", "Pass\nGate", "v5\nstatic", "probes-5\nfill 2048", "v6\npull+steal", "dev-v10\ngated", "dev-v12\nTriton", "v8\ntile 512", "v10\nsplit+VCE", "v12\nprev", "v21\nfinal"]
    scores = [1.0, 1.2, v5["score"], p5["score"], v6_score, v10_dev["score"], v12["score"], v8["score"], s10["score"], s12["score"], s21["score"]]
    p95s = [None, None, v5["tiebreak_fast_p95"], p5["tiebreak_fast_p95"], v6_p95, v10_dev["tiebreak_fast_p95"], v12["tiebreak_fast_p95"], v8["tiebreak_fast_p95"], s10["tiebreak_fast_p95"], s12["tiebreak_fast_p95"], s21["tiebreak_fast_p95"]]
    colors = [LIGHT, "#CBD5E1", "#64748B", AMBER, BLUE, "#60A5FA", "#38BDF8", "#0284C7", "#0EA5E9", "#14B8A6", TEAL]

    x = np.arange(len(labels))
    bars = ax1.bar(x, scores, width=0.54, color=colors, edgecolor="none", zorder=3)
    ax1.axhline(geo_ceil, color=RED, linestyle="--", linewidth=1.3, zorder=4)
    ax1.text(0.05, geo_ceil + 0.048, f"0 ms GPU Arrival-Schedule Ceiling = {geo_ceil:.3f}", color=RED, fontsize=8.3, fontweight="bold")
    for idx, (bar, sc_val) in enumerate(zip(bars, scores)):
        fw = "bold" if idx == len(bars) - 1 else "normal"
        col = TEAL if idx == len(bars) - 1 else SLATE
        y_t = min(sc_val + 0.025, geo_ceil - 0.13) if sc_val > geo_ceil - 0.12 else sc_val + 0.025
        ax1.text(bar.get_x() + bar.get_width() / 2, y_t, f"{sc_val:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight=fw, color=col,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.45), zorder=5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2)
    ax1.set_ylim(0, 2.38)
    ax1.set_ylabel("Open-Seed Competition Score (higher is better)", fontsize=9, color=SLATE)
    ax1.set_title("A. Progression Toward Arrival-Schedule Ceiling", fontsize=10.5, fontweight="bold", color=SLATE, loc="left", pad=10)
    _style_ax(ax1)

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["left"].set_visible(False)
    ax1b.spines["right"].set_color("#CBD5E1")
    vx = [i for i, p in enumerate(p95s) if p is not None]
    vp = [p for p in p95s if p is not None]
    ax1b.plot(vx, vp, color=PURPLE, marker="o", markersize=5.3, linewidth=1.9, label="Mean Fast p95 slowdown", zorder=5)
    for xi, pi in zip(vx, vp):
        off = -0.17 if pi > 1.5 else (0.14 if xi == vx[-2] else 0.11)
        ax1b.text(xi, pi + off, f"{pi:.3f}", ha="center", fontsize=7.2, color=PURPLE,
                  fontweight="bold" if xi == vx[-1] else "normal",
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.9), zorder=6)
    ax1b.set_ylim(0, 2.38)
    ax1b.set_ylabel("Mean Fast p95 Slowdown (lower is better)", fontsize=8.8, color=PURPLE)
    ax1b.tick_params(axis="y", colors=PURPLE, labelsize=8)

    # Panel B: Scenario arrival ceiling % & service-v21 vs v5
    scs = ["steady", "burst", "hetero", "tiny"]
    sc_names = ["Steady\n(40 jobs)", "Burst\n(56 jobs)", "Hetero\n(30 jobs)", "Tiny\n(60 jobs)"]
    y = np.arange(len(scs))
    pct_v5 = [100.0 * v5["ratios"][s] / ceil_ratios[s] for s in scs]
    pct_v21 = [100.0 * s21["ratios"][s] / ceil_ratios[s] for s in scs]

    ax2.barh(y + 0.17, pct_v5, height=0.32, color="#94A3B8", label="service-v5 (1.821)", zorder=3)
    ax2.barh(y - 0.17, pct_v21, height=0.32, color=TEAL, label=f"service-v21 ({s21['score']:.3f})", zorder=3)
    ax2.axvline(100.0, color=RED, linestyle="--", linewidth=1.2, zorder=4)
    ax2.text(100.5, -0.58, "100% = 0 ms arrival floor", color=RED, fontsize=8.0, fontweight="bold")
    for yi, p5v, p21v, s in zip(y, pct_v5, pct_v21, scs):
        ax2.text(p5v + 0.6, yi + 0.17, f"{p5v:.1f}% ({v5['ratios'][s]:.2f}×)", va="center", fontsize=7.8, color=MUTED)
        ax2.text(p21v + 0.6, yi - 0.17, f"{p21v:.1f}% ({s21['ratios'][s]:.3f}×)", va="center", fontsize=8, fontweight="bold", color=TEAL)

    ax2.set_yticks(y)
    ax2.set_yticklabels(sc_names, fontsize=8.5)
    ax2.set_ylim(-0.75, 3.65)
    ax2.invert_yaxis()
    ax2.set_xlim(75, 116)
    ax2.set_xlabel("% of Theoretical 0 ms GPU Arrival-Schedule Ceiling Achieved", fontsize=9, color=SLATE)
    ax2.set_title("B. Per-Scenario Proximity to Physical Arrival Limit", fontsize=10.5, fontweight="bold", color=SLATE, loc="left", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.2)
    _style_ax(ax2)

    fig.suptitle("Score Trajectory & Arrival-Schedule Ceiling Analysis (2× Tesla T4, Open Seed)", fontsize=12.5, fontweight="bold", color=SLATE, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "01_trajectory_and_ceiling.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def chart_2_pareto_frontier():
    """Fig 2: Steady x Tiny geo mean vs max/mean Fast p95 — Co-scheduling trap vs kernel+pull-queue."""
    fill_runs = json.load(open(os.path.join(ROOT, "local/sweep-fill/sweep.json")))["runs"]
    gap_runs = json.load(open(os.path.join(ROOT, "local/sweep-gap/sweep.json")))["runs"]
    v10_runs = json.load(open(os.path.join(ROOT, "local/dev-v10/sweep/suite.json")))["runs"]
    v12_runs = json.load(open(os.path.join(ROOT, "local/dev-v12/sweep/suite.json")))["runs"]
    v5 = json.load(open(os.path.join(ROOT, "local/stand-v5/score.json")))
    v8 = json.load(open(os.path.join(ROOT, "local/service-v8/stand-out/drive/score.json")))
    d8 = json.load(open(os.path.join(ROOT, "local/service-v8/stand-out/drive/drive.json")))

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=220)
    fig.patch.set_facecolor("white")

    # Co-scheduling sweeps (naive batch sharing)
    fx, fy, fl = [], [], []
    for r in fill_runs:
        if r["fill"] > 0:
            fx.append(0.5 * (r["steady"]["p95"] + r["tiny"]["p95"]))
            fy.append(_geo2(r["steady"]["ratio"], r["tiny"]["ratio"]))
            fl.append(f"fill={r['fill']}")
    for r in gap_runs:
        if r["gap"] > 0 and r["repeat"] == 1:
            fx.append(0.5 * (r["steady"]["p95"] + r["tiny"]["p95"]))
            fy.append(_geo2(r["steady"]["ratio"], r["tiny"]["ratio"]))
            fl.append(f"gap={r['gap']}")
    c_top = [r for r in v10_runs if r["fast_fill_to"] > 0][0]
    fx.append(0.5 * (c_top["steady"]["p95"] + c_top["tiny"]["p95"]))
    fy.append(_geo2(c_top["steady"]["ratio"], c_top["tiny"]["ratio"]))
    fl.append("fast_fill_to=384")

    ax.scatter(fx, fy, color=RED, marker="X", s=85, label="Co-scheduling fast + batch (rejected: p95 blows up)", zorder=4)
    offsets = {"fill=1024": (0.04, 0.005), "fill=2048": (-0.23, -0.015), "fill=4096": (-0.22, -0.015),
               "gap=512": (0.04, -0.007), "gap=1024": (-0.04, -0.014), "fast_fill_to=384": (0.20, -0.014)}
    for xi, yi, li in zip(fx, fy, fl):
        dx, dy = offsets.get(li, (0.03, 0.0))
        if li == "fast_fill_to=384":
            ax.annotate(li, xy=(xi, yi), xytext=(xi + dx, yi + dy), fontsize=8, color=RED,
                        arrowprops=dict(arrowstyle="->", color=RED, lw=0.9, shrinkB=4))
        else:
            ax.text(xi + dx, yi + dy, li, fontsize=7.8, color=RED)

    # Pure fast evolution (architecture + kernel optimization)
    d8_p95_st = 0.5 * (d8["scenarios"]["steady"]["metrics"]["fast_slowdown_p95"] + d8["scenarios"]["tiny"]["metrics"]["fast_slowdown_p95"])
    s12 = json.load(open(os.path.join(ROOT, "local/service-v12/stand-out/drive/score.json")))
    d12 = json.load(open(os.path.join(ROOT, "local/service-v12/stand-out/drive/drive.json")))
    d12_p95_st = 0.5 * (d12["scenarios"]["steady"]["metrics"]["fast_slowdown_p95"] + d12["scenarios"]["tiny"]["metrics"]["fast_slowdown_p95"])
    s21 = json.load(open(os.path.join(ROOT, "local/service-v21/stand-out/drive/score.json")))
    d21 = json.load(open(os.path.join(ROOT, "local/service-v21/stand-out/drive/drive.json")))
    d21_p95_st = 0.5 * (d21["scenarios"]["steady"]["metrics"]["fast_slowdown_p95"] + d21["scenarios"]["tiny"]["metrics"]["fast_slowdown_p95"])
    v10_best = [r for r in v10_runs if r["name"] == "cfg-a-4096"][0]
    v12_best = [r for r in v12_runs if r["name"] == "cfg-edf-4096"][0]

    arch_pts = [
        (0.5 * (fill_runs[0]["steady"]["p95"] + fill_runs[0]["tiny"]["p95"]), _geo2(fill_runs[0]["steady"]["ratio"], fill_runs[0]["tiny"]["ratio"]), "v5 base (fill=0)"),
        (0.5 * (v10_best["steady"]["p95"] + v10_best["tiny"]["p95"]), _geo2(v10_best["steady"]["ratio"], v10_best["tiny"]["ratio"]), "dev-v10 (pull+steal+gated bmm)"),
        (0.5 * (v12_best["steady"]["p95"] + v12_best["tiny"]["p95"]), _geo2(v12_best["steady"]["ratio"], v12_best["tiny"]["ratio"]), "dev-v12 (Triton CE, EDF)"),
        (d8_p95_st, _geo2(v8["ratios"]["steady"], v8["ratios"]["tiny"]), "service-v8 (Triton CE + tile=512)"),
        (d12_p95_st, _geo2(s12["ratios"]["steady"], s12["ratios"]["tiny"]), "service-v12 (VocabCE+SGMV+Split)"),
        (d21_p95_st, _geo2(s21["ratios"]["steady"], s21["ratios"]["tiny"]), "service-v21 (xformers+AdapCE+SHM)"),
    ]
    ax.scatter([p[0] for p in arch_pts[:-1]], [p[1] for p in arch_pts[:-1]], color=BLUE, s=75, zorder=5, label="Pure fast + kernel/scheduler upgrades")
    ax.scatter([arch_pts[-1][0]], [arch_pts[-1][1]], color=TEAL, marker="*", s=240, zorder=6, label="Final submission (service-v21)")

    # Connect evolution arrow
    ax.annotate("", xy=(d21_p95_st, arch_pts[-1][1]), xytext=(arch_pts[0][0], arch_pts[0][1]),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.6, ls="--", shrinkA=6, shrinkB=10), zorder=3)

    ann_pos = {
        "v5 base (fill=0)": (0.76, 1.760, "left"),
        "dev-v10 (pull+steal+gated bmm)": (0.71, 1.825, "left"),
        "dev-v12 (Triton CE, EDF)": (0.71, 1.805, "left"),
        "service-v8 (Triton CE + tile=512)": (0.76, 1.864, "left"),
        "service-v12 (VocabCE+SGMV+Split)": (0.72, 1.883, "left"),
        "service-v21 (xformers+AdapCE+SHM)": (0.68, 1.908, "left"),
    }
    for xi, yi, li in arch_pts:
        tx, ty, ha = ann_pos[li]
        col = TEAL if "service-v21" in li else SLATE
        fw = "bold" if "service-v21" in li else "normal"
        ax.annotate(f"{li} ({yi:.3f}×, p95={xi:.2f})", xy=(xi, yi), xytext=(tx, ty),
                    ha=ha, fontsize=7.9, color=col, fontweight=fw,
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.85, shrinkB=4))

    ax.axvspan(0.85, 2.7, color="#FEE2E2", alpha=0.25, zorder=1)
    ax.axvline(0.85, color=RED, linestyle=":", linewidth=1.0, zorder=2)
    ax.text(0.87, 1.725, "Unsafe fast latency zone\n(Tiny p95 approaches 3× SLA cliff)", color=RED, fontsize=8, style="italic")

    ax.set_xlim(0.42, 2.65)
    ax.set_ylim(1.71, 1.925)
    ax.set_xlabel("Mean Fast-Job Slowdown p95 Across Steady & Tiny (lower = better UX & tie-break)", fontsize=9, color=SLATE)
    ax.set_ylabel("Steady × Tiny Geometric Mean Ratio (higher = better throughput)", fontsize=9, color=SLATE)
    ax.set_title("Breaking the Fast-Latency vs Throughput Pareto Frontier Without Co-Scheduling", fontsize=11.5, fontweight="bold", color=SLATE, pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.3)
    _style_ax(ax)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "02_pareto_frontier.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def chart_3_v12_timeline():
    """Fig 3: Live 186-job arrival->finish waterfall across all 4 scenarios in service-v21."""
    d21 = json.load(open(os.path.join(ROOT, "local/service-v21/stand-out/drive/drive.json")))
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.8), dpi=220)
    fig.patch.set_facecolor("white")

    order = [("steady", "Steady (40 jobs: 1.691×)"),
             ("burst", "Burst (56 jobs: 3.168×, 99.3% of ceiling)"),
             ("hetero", "Hetero (30 jobs: 1.243×, 98.8% of ceiling)"),
             ("tiny", "Tiny (60 jobs: 2.164×, bs=1..2)")]

    for ax, (sc_key, title) in zip(axes.flat, order):
        sc = d21["scenarios"][sc_key]
        jobs = sorted(sc["jobs"].values(), key=lambda j: (j["arrival_s"], j["finish_s"]))
        max_arr = max(j["arrival_s"] for j in jobs)
        makespan = sc["metrics"]["makespan_s"]

        for idx, j in enumerate(jobs):
            col = BLUE if j["tier"] == "fast" else "#94A3B8"
            lw = 2.1 if j["tier"] == "fast" else 1.4
            ax.plot([j["arrival_s"], j["finish_s"]], [idx, idx], color=col, linewidth=lw, alpha=0.92, zorder=3)
            ax.scatter([j["finish_s"]], [idx], color=col, s=10 if j["tier"] == "fast" else 6, zorder=4)

        ax.axvline(max_arr, color=AMBER, linestyle="--", linewidth=1.2, zorder=5)
        ax.axvline(makespan, color=TEAL, linestyle="-", linewidth=1.2, zorder=5)
        ax.text(max_arr - 4, len(jobs) * 0.12, f"last arrival\n{max_arr:.1f} s", ha="right", fontsize=7.5, color=AMBER, fontweight="bold")
        ax.text(makespan + 3, len(jobs) * 0.84, f"done\n{makespan:.1f} s", ha="left", fontsize=7.5, color=TEAL, fontweight="bold")

        ax.set_xlim(-8, max(makespan, max_arr) * 1.13)
        ax.set_ylim(-1.5, len(jobs) + 1)
        ax.set_title(title, fontsize=10, fontweight="bold", color=SLATE, loc="left")
        ax.set_xlabel("Scenario Elapsed Time (s)", fontsize=8.5, color=SLATE)
        ax.set_ylabel("Job Index (arrival-sorted)", fontsize=8.5, color=SLATE)
        _style_ax(ax)

    # Shared legend at top
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=BLUE, lw=2.2, label="Fast tier (preempt + elastic split, 0.479 mean p95)"),
        Line2D([0], [0], color="#94A3B8", lw=2.0, label="Batch tier (LRSF > 120 s slack, EDF ≤ 120 s)"),
        Line2D([0], [0], color=AMBER, lw=1.3, ls="--", label="Last job arrival (max_arr)"),
        Line2D([0], [0], color=TEAL, lw=1.3, ls="-", label="Scenario completion (makespan)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle("service-v21 Live Execution Timeline Across All 186 Jobs (2× Tesla T4)", fontsize=12.5, fontweight="bold", color=SLATE, y=1.01)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT_DIR, "03_v12_timeline_waterfall.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def chart_4_kernels_and_quality():
    """Fig 4: T4 kernel/split speedup measurements (v18 Phase 1) + 186-adapter quality loss deltas (service-v21)."""
    b22 = json.load(open(os.path.join(ROOT, "local/dev-p1_1/bench.json")))
    b23 = json.load(open(os.path.join(ROOT, "local/dev-p1_2/bench.json")))
    q21 = json.load(open(os.path.join(ROOT, "local/service-v21/stand-out/drive/quality.json")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Exact ms kernel & SHM elastic split microbenchmarks on Tesla T4
    va_pad = b22["v18_varlen_attn"]["padded_28l_ms"]
    va_xf = [r["ms_28l"] for r in b22["v18_varlen_attn"]["backends"] if r["backend"] == "xformers"][0]
    va_tri = [r["ms_28l"] for r in b22["v18_varlen_attn"]["backends"] if r["backend"] == "triton"][0]
    het_off = [r["iter_ms"] for r in b22["v18_varlen_attn"]["hetero_e2e"] if r["backend"] == "off"][0]
    het_xf = [r["iter_ms"] for r in b22["v18_varlen_attn"]["hetero_e2e"] if r["backend"] == "xformers"][0]
    sp_0 = [r["single_ms"] for r in b23["v18_shm_split"] if r["regime"] == "steady_bs8" and r["ipc_mode"] == "shm"][0]
    sp_q = [r["split_ms"] for r in b23["v18_shm_split"] if r["regime"] == "steady_bs8" and r["ipc_mode"] == "queue"][0]
    sp_s = [r["split_ms"] for r in b23["v18_shm_split"] if r["regime"] == "steady_bs8" and r["ipc_mode"] == "shm"][0]

    cats = [
        "VarlenAttn (28L)\nSDPA vs xformers",
        "Hetero E2E Iter\nSDPA vs xformers",
        "Elastic Split (bs=8)\nQueue vs SHM",
        "Triton Varlen (28L)\nSDPA vs 32x32",
    ]
    before = [va_pad, het_off, sp_q, va_pad]
    after = [va_xf, het_xf, sp_s, va_tri]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2 - 0.02, before, width=w, color="#64748B", label="Baseline / Before", zorder=3)
    after_cols = [TEAL, TEAL, TEAL, RED]
    b2 = ax1.bar(x + w / 2 + 0.02, after, width=w, color=after_cols, zorder=3)

    tags = [
        f"4.18× attn\n(−{va_pad - va_xf:.0f} ms)",
        "+21.2% E2E\n(4,757 tok/s)",
        f"−{sp_q - sp_s:.0f} ms IPC\n(1.63× vs {sp_0:.0f}ms)",
        "2.98× slower\n(Rejected)",
    ]
    for bar1, bar2, tag, col in zip(b1, b2, tags, after_cols):
        ax1.text(bar1.get_x() + bar1.get_width() / 2 - 0.01, bar1.get_height() + 24, f"{bar1.get_height():.1f}", ha="center", fontsize=7.5, color=MUTED)
        ax1.text(bar2.get_x() + bar2.get_width() / 2 + 0.02, bar2.get_height() + 24, f"{bar2.get_height():.1f}\n{tag}", ha="center", fontsize=7.3, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.6)
    ax1.set_ylim(0, 2150)
    ax1.set_ylabel("Measured Tesla T4 Latency (ms)", fontsize=9, color=SLATE)
    ax1.set_title("A. Turing Kernel & SHM Split Benchmarks (v18 Phase 1)", fontsize=10.3, fontweight="bold", color=SLATE, loc="left", pad=10)
    _style_ax(ax1)

    # Panel B: 186-adapter quality validation loss delta distribution (service-v21)
    scs = ["steady", "burst", "hetero", "tiny"]
    rng = np.random.default_rng(7)
    for idx, sc in enumerate(scs):
        if sc == "burst":
            ds = [v["delta"] for k, v in q21["per_job"].items() if k.startswith(("bu", "bf"))]
        else:
            ds = [v["delta"] for k, v in q21["per_job"].items() if k.startswith(sc[:2])]
        jitter = rng.uniform(-0.16, 0.16, size=len(ds))
        ax2.scatter(np.full(len(ds), idx) + jitter, ds, color=BLUE, alpha=0.58, s=18, zorder=3)
        mean_d = q21["by_scenario"][sc]["mean_delta"]
        ax2.plot([idx - 0.25, idx + 0.25], [mean_d, mean_d], color=SLATE, linewidth=2.2, zorder=4)
        ax2.text(idx, -0.049, f"μ={mean_d:+.4f}", ha="center", fontsize=7.8, fontweight="bold", color=SLATE)

    ax2.axhline(0.0, color="#64748B", linewidth=0.9, zorder=2)
    ax2.axhline(0.01, color=AMBER, linestyle="--", linewidth=1.1, label="Scenario mean cap (+0.010)", zorder=2)
    ax2.axhline(0.10, color=RED, linestyle="--", linewidth=1.2, label="Per-adapter fail cap (+0.100)", zorder=2)
    ax2.set_xticks(range(len(scs)))
    ax2.set_xticklabels(["Steady\n(n=40)", "Burst\n(n=56)", "Hetero\n(n=30)", "Tiny\n(n=60)"], fontsize=8.5)
    ax2.set_ylim(-0.056, 0.114)
    ax2.set_ylabel("Validation Loss Δ vs PEFT Reference (loss − ref)", fontsize=9, color=SLATE)
    ax2.set_title("B. service-v21 Quality Parity Across All 186 Adapters", fontsize=10.3, fontweight="bold", color=SLATE, loc="left", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8)
    _style_ax(ax2)

    fig.suptitle("Turing (T4) Kernel Microbenchmarks & 186-Adapter Quality Verification (max Δ ≤ 0.044)", fontsize=12.2, fontweight="bold", color=SLATE, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "04_t4_kernels_and_quality.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def chart_0_thumbnail():
    """Generate exact 560x280 px Kaggle card/thumbnail image."""
    fig = plt.figure(figsize=(5.6, 2.8), dpi=100)
    fig.patch.set_facecolor(SLATE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_facecolor(SLATE)
    ax.axis("off")

    # Top accent stripe
    ax.add_patch(FancyBboxPatch((0.0, 0.965), 1.0, 0.035, boxstyle="square,pad=0", facecolor=TEAL, edgecolor="none"))
    ax.add_patch(FancyBboxPatch((0.62, 0.965), 0.38, 0.035, boxstyle="square,pad=0", facecolor=BLUE, edgecolor="none"))

    # Badge
    ax.add_patch(FancyBboxPatch((0.045, 0.81), 0.56, 0.095, boxstyle="round,pad=0.008,rounding_size=0.025",
                                facecolor="#1E293B", edgecolor="#334155", linewidth=0.9))
    ax.text(0.325, 0.858, "2x TESLA T4  ·  QWEN3-0.6B  ·  SERVICE-V21",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#2DD4BF")

    # Title & subtitle
    ax.text(0.045, 0.705, "Packed Multi-LoRA Fine-Tuning Service",
            ha="left", va="center", fontsize=14.0, fontweight="bold", color="white")
    ax.text(0.045, 0.595, "xformers Varlen · Adaptive CE · TritonSGMV · SHM Split · Preempt",
            ha="left", va="center", fontsize=8.0, color="#94A3B8")

    # Three KPI cards on bottom-left
    kpis = [
        (0.045, "1.948", "Open-Seed Score", "#2DD4BF"),
        (0.242, "97.0%", "0 ms Arrival Ceiling", "#60A5FA"),
        (0.439, "0.479", "Fast p95 Slowdown", "#C084FC"),
    ]
    for kx, val, lbl, col in kpis:
        ax.add_patch(FancyBboxPatch((kx, 0.175), 0.175, 0.31, boxstyle="round,pad=0.008,rounding_size=0.025",
                                    facecolor="#1E293B", edgecolor="#334155", linewidth=0.9))
        ax.text(kx + 0.0875, 0.365, val, ha="center", va="center", fontsize=14.8, fontweight="bold", color=col)
        ax.text(kx + 0.0875, 0.232, lbl, ha="center", va="center", fontsize=6.5, color="#CBD5E1")

    # Mini progression chart on right
    ax.add_patch(FancyBboxPatch((0.648, 0.175), 0.307, 0.355, boxstyle="round,pad=0.008,rounding_size=0.025",
                                facecolor="#1E293B", edgecolor="#334155", linewidth=0.9))
    ax.text(0.801, 0.492, "Score vs Ceiling (2.01)", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#E2E8F0")

    mini_vals = [("Ref", 1.000, "#64748B"), ("v5", 1.821, BLUE), ("v12", 1.933, "#38BDF8"), ("v21", 1.948, "#2DD4BF")]
    base_y, max_h = 0.225, 0.215
    ceil_y = base_y + max_h * (2.009 / 2.25)
    ax.plot([0.668, 0.935], [ceil_y, ceil_y], linestyle="--", linewidth=0.9, color="#F87171", zorder=3)
    for i, (name, val, col) in enumerate(mini_vals):
        bx = 0.684 + i * 0.062
        bh = max_h * (val / 2.25)
        ax.add_patch(FancyBboxPatch((bx, base_y), 0.042, bh, boxstyle="round,pad=0,rounding_size=0.008",
                                    facecolor=col, edgecolor="none", zorder=2))
        ax.text(bx + 0.021, base_y - 0.024, name, ha="center", va="center", fontsize=6.2, color="#94A3B8")
        ax.text(bx + 0.021, base_y + bh * 0.55 if val > 1.7 else base_y + bh + 0.017,
                f"{val:.2f}", ha="center", va="center", fontsize=5.8,
                fontweight="bold" if name == "v21" else "normal",
                color=SLATE if name == "v21" else ("white" if val > 1.7 else "#CBD5E1"), zorder=4)

    # Bottom footer
    ax.text(0.045, 0.072, "186/186 SLA · 0 Ovf/OOM · 7.2 GB Peak · 501.6s / 496.6s GPU · 345 SHM Splits",
            ha="left", va="center", fontsize=7.0, color="#94A3B8")

    out_path = os.path.join(OUT_DIR, "00_thumbnail_560x280.png")
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def _draw_arch_box(ax, x, y, w, h, title, body, fc="#FFFFFF", ec="#CBD5E1", title_col=SLATE, body_col=MUTED, lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    ax.text(x + w / 2, y + h - 0.045, title, ha="center", va="top",
            fontsize=9.3, fontweight="bold", color=title_col, zorder=3)
    ax.text(x + w / 2, y + (h - 0.065) / 2, body, ha="center", va="center",
            fontsize=7.9, color=body_col, linespacing=1.38, zorder=3)


def _draw_arch_arrow(ax, p1, p2, label="", col=MUTED, rad=0.0, lw=1.6, ls="-", l_off=(0, 0.028), arrowstyle="-|>"):
    arr = FancyArrowPatch(p1, p2, connectionstyle=f"arc3,rad={rad}",
                          arrowstyle=arrowstyle, mutation_scale=13,
                          linewidth=lw, linestyle=ls, color=col, zorder=4)
    ax.add_patch(arr)
    if label:
        mx = (p1[0] + p2[0]) / 2 + l_off[0]
        my = (p1[1] + p2[1]) / 2 + l_off[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.4, fontweight="bold", color=col,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.2), zorder=5)


def chart_5_architecture_diagram():
    """Fig 5: Clean system architecture diagram for Kaggle Writeup (replaces Mermaid)."""
    fig = plt.figure(figsize=(13.2, 6.5), dpi=220)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.94])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.975, "Dual-GPU Packed Multi-LoRA Architecture & SHM Elastic Split Pipeline (service-v21)",
            ha="center", va="top", fontsize=12.8, fontweight="bold", color=SLATE)
    ax.text(0.50, 0.932, "Pull-queue dispatch, xformers varlen attention, Adaptive CE, zero-clone TritonSGMV, and SplitShmPool",
            ha="center", va="top", fontsize=8.8, color=MUTED)

    # Column 1: Client + Ingress
    _draw_arch_box(ax, 0.02, 0.43, 0.155, 0.34, "Harness / Clients",
                   "HTTP + Bearer Auth\n\nPOST /v1/jobs\nGET /v1/jobs/{id}\nGET .../adapter\nGET /v1/stats",
                   fc="#F8FAFC", ec="#94A3B8")

    # Column 2: Coordinator & Queues
    _draw_arch_box(ax, 0.215, 0.59, 0.195, 0.27, "FastAPI Coordinator (api.py)",
                   "• Bound validation & uuid4 + token\n• Uniform 404 isolation boundary\n• 4-thread Soup Formatter\n  (soup-cli==0.78.0 parity)",
                   fc="#EFF6FF", ec=BLUE, title_col=BLUE, lw=1.5)
    _draw_arch_box(ax, 0.215, 0.21, 0.195, 0.30, "Central Priority Queues",
                   "pending_fast (EDF)\n→ Preemptive dispatch + evict idle\n   paused batch behind fast (+ _rr)\n\npending_batch (Lazy Pull)\n→ Pull ≤ 6144 tok/step when idle\n→ LRSF (>120s slack) → EDF",
                   fc="#F0FDFA", ec=TEAL, title_col=TEAL, lw=1.5)

    # Column 3: Workers + Packed Engine
    _draw_arch_box(ax, 0.47, 0.55, 0.315, 0.32, "Worker 0 · cuda:0 (501.6s busy, 7.20 GB)",
                   "Frozen fp16 Qwen3-0.6B (1× per GPU) + Contiguous [28,…] fp32 LoRA\n"
                   "• Base Fusion: qkv_proj & gate_up_proj + compiled RMS / RoPE / SiLU\n"
                   "• xformers Varlen Attn (4.18×) + Zero-Clone TritonSGMV (r≤32) | BMM\n"
                   "• Adaptive CE (triton≤512, VocabCE 8K >512) + torch RNG (−3.6 GB VRAM)\n"
                   "• Per-adapter AdamW + GradScaler (scale=4096, 0 overflows)",
                   fc="#FFFFFF", ec=SLATE, title_col=SLATE, lw=1.6)
    _draw_arch_box(ax, 0.47, 0.14, 0.315, 0.32, "Worker 1 · cuda:1 (496.6s busy, 7.14 GB)",
                   "Frozen fp16 Qwen3-0.6B (1× per GPU) + Contiguous [28,…] fp32 LoRA\n"
                   "• Base Fusion: qkv_proj & gate_up_proj + compiled RMS / RoPE / SiLU\n"
                   "• xformers Varlen Attn (4.18×) + Zero-Clone TritonSGMV (r≤32) | BMM\n"
                   "• Adaptive CE (triton≤512, VocabCE 8K >512) + torch RNG (−3.6 GB VRAM)\n"
                   "• Per-adapter AdamW + GradScaler (scale=4096, 0 overflows)",
                   fc="#FFFFFF", ec=SLATE, title_col=SLATE, lw=1.6)

    # Column 4: Export Store
    _draw_arch_box(ax, 0.845, 0.37, 0.135, 0.30, "PEFT .tar Export",
                   "/tmp/soup-adapters\n\nStrictly 2 root files:\n• adapter_config.json\n• adapter_model.\n  safetensors\n\nImmediate GPU free",
                   fc="#FAF5FF", ec=PURPLE, title_col=PURPLE, lw=1.5)

    # Arrows
    _draw_arch_arrow(ax, (0.175, 0.67), (0.215, 0.71), "Jobs", col=BLUE, l_off=(0, 0.03))
    _draw_arch_arrow(ax, (0.3125, 0.59), (0.3125, 0.51), "Enqueue", col=SLATE, l_off=(0.042, 0.0))
    _draw_arch_arrow(ax, (0.41, 0.43), (0.47, 0.68), "Fast / Pull", col=TEAL, l_off=(-0.015, 0.045))
    _draw_arch_arrow(ax, (0.41, 0.30), (0.47, 0.27), "Fast / Pull", col=TEAL, l_off=(-0.004, -0.038))
    _draw_arch_arrow(ax, (0.6275, 0.55), (0.6275, 0.46),
                     "48 Steals + 345 SplitShmPool Steps (≥1280 tok → 2 GPUs, 1.63×)",
                     col=AMBER, ls="--", lw=1.8, l_off=(0.0, 0.0), arrowstyle="<|-|>")
    _draw_arch_arrow(ax, (0.785, 0.69), (0.845, 0.57), "Write .tar", col=PURPLE, l_off=(0.002, 0.042))
    _draw_arch_arrow(ax, (0.785, 0.29), (0.845, 0.46), "Write .tar", col=PURPLE, l_off=(0.002, -0.042))

    # Clean orthogonal return bus below Worker 1 so nothing overlaps any box
    bus_x = [0.9125, 0.9125, 0.0975, 0.0975]
    bus_y = [0.37, 0.055, 0.055, 0.422]
    ax.plot(bus_x[:-1], bus_y[:-1], color=MUTED, linewidth=1.6, zorder=4)
    _draw_arch_arrow(ax, (0.0975, 0.055), (0.0975, 0.43), "", col=MUTED, lw=1.6)
    ax.text(0.505, 0.055, "GET /v1/jobs/{id}/adapter (Bearer-checked 2-file PEFT .tar download)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=MUTED,
            bbox=dict(facecolor="white", edgecolor="#CBD5E1", boxstyle="round,pad=0.35"), zorder=5)

    out_path = os.path.join(OUT_DIR, "05_architecture_diagram.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    chart_0_thumbnail()
    chart_1_trajectory_and_ceiling()
    chart_2_pareto_frontier()
    chart_3_v12_timeline()
    chart_4_kernels_and_quality()
    chart_5_architecture_diagram()
    for fn in sorted(os.listdir(OUT_DIR)):
        p = os.path.join(OUT_DIR, fn)
        print("Wrote", p, os.path.getsize(p), "bytes")


if __name__ == "__main__":
    main()
