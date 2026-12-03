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
    """Fig 1: Version score/p95 trajectory + v8 proximity to 0 ms arrival-schedule ceiling."""
    v5 = json.load(open(os.path.join(ROOT, "local/stand-v5/score.json")))
    p5 = json.load(open(os.path.join(ROOT, "local/probes-5/stand-out/drive/score.json")))
    v10 = json.load(open(os.path.join(ROOT, "local/dev-v10/stand-out/drive/score.json")))
    v12 = json.load(open(os.path.join(ROOT, "local/dev-v12/stand-out/drive/score.json")))
    v8 = json.load(open(os.path.join(ROOT, "local/service-v8/stand-out/drive/score.json")))
    v6_log = open(os.path.join(ROOT, "local/service-v6/soup-multi-lora-service.log")).read()
    m6 = re.search(r"'score': ([\d.]+).*?'tiebreak_fast_p95': ([\d.]+)", v6_log)
    v6_score, v6_p95 = float(m6.group(1)), float(m6.group(2))

    drive8 = json.load(open(os.path.join(ROOT, "local/service-v8/stand-out/drive/drive.json")))
    ceil_ratios = {}
    for name, sc in drive8["scenarios"].items():
        rm = sc["reference_metrics"]
        m = sc["metrics"]
        max_arr = max(j["arrival_s"] for j in sc["jobs"].values())
        ceil_ratios[name] = (m["n_jobs"] / (max_arr * 2 / 3600.0)) / rm["in_sla_per_gpu_hour"]
    geo_ceil = math.exp(sum(math.log(v) for v in ceil_ratios.values()) / 4)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Trajectory
    labels = ["Soup\nRef", "Pass\nGate", "v5\n(static)", "probes-5\n(fill 2048)", "v6\n(pull+steal)", "dev-v10\n(gated)", "dev-v12\n(Triton)", "v8\n(+tile 512)"]
    scores = [1.0, 1.2, v5["score"], p5["score"], v6_score, v10["score"], v12["score"], v8["score"]]
    p95s = [None, None, v5["tiebreak_fast_p95"], p5["tiebreak_fast_p95"], v6_p95, v10["tiebreak_fast_p95"], v12["tiebreak_fast_p95"], v8["tiebreak_fast_p95"]]
    colors = [LIGHT, "#CBD5E1", "#64748B", AMBER, BLUE, "#60A5FA", "#38BDF8", TEAL]

    x = np.arange(len(labels))
    bars = ax1.bar(x, scores, width=0.58, color=colors, edgecolor="none", zorder=3)
    ax1.axhline(geo_ceil, color=RED, linestyle="--", linewidth=1.3, zorder=4)
    ax1.text(0.05, geo_ceil + 0.045, f"0 ms GPU Arrival-Schedule Ceiling = {geo_ceil:.3f}", color=RED, fontsize=8.3, fontweight="bold")
    for idx, (bar, sc_val) in enumerate(zip(bars, scores)):
        fw = "bold" if idx == len(bars) - 1 else "normal"
        col = TEAL if idx == len(bars) - 1 else SLATE
        ax1.text(bar.get_x() + bar.get_width() / 2, sc_val + 0.025, f"{sc_val:.3f}", ha="center", va="bottom", fontsize=7.9, fontweight=fw, color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(0, 2.32)
    ax1.set_ylabel("Open-Seed Competition Score (higher is better)", fontsize=9, color=SLATE)
    ax1.set_title("A. Progression Toward Arrival-Schedule Ceiling", fontsize=10.5, fontweight="bold", color=SLATE, loc="left", pad=10)
    _style_ax(ax1)

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["left"].set_visible(False)
    ax1b.spines["right"].set_color("#CBD5E1")
    vx = [i for i, p in enumerate(p95s) if p is not None]
    vp = [p for p in p95s if p is not None]
    ax1b.plot(vx, vp, color=PURPLE, marker="o", markersize=5.5, linewidth=1.9, label="Mean Fast p95 slowdown", zorder=5)
    for xi, pi in zip(vx, vp):
        off = 0.11 if pi < 1.5 else -0.15
        ax1b.text(xi, pi + off, f"{pi:.3f}", ha="center", fontsize=7.5, color=PURPLE,
                  fontweight="bold" if xi == vx[-1] else "normal",
                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.0), zorder=6)
    ax1b.set_ylim(0, 2.32)
    ax1b.set_ylabel("Mean Fast p95 Slowdown (lower is better)", fontsize=8.8, color=PURPLE)
    ax1b.tick_params(axis="y", colors=PURPLE, labelsize=8)

    # Panel B: Scenario arrival ceiling % & v8 vs v5
    scs = ["steady", "burst", "hetero", "tiny"]
    sc_names = ["Steady\n(40 jobs)", "Burst\n(56 jobs)", "Hetero\n(30 jobs)", "Tiny\n(60 jobs)"]
    y = np.arange(len(scs))
    pct_v5 = [100.0 * v5["ratios"][s] / ceil_ratios[s] for s in scs]
    pct_v8 = [100.0 * v8["ratios"][s] / ceil_ratios[s] for s in scs]

    ax2.barh(y + 0.17, pct_v5, height=0.32, color="#94A3B8", label="service-v5 (1.821)", zorder=3)
    ax2.barh(y - 0.17, pct_v8, height=0.32, color=TEAL, label="service-v8 (1.927)", zorder=3)
    ax2.axvline(100.0, color=RED, linestyle="--", linewidth=1.2, zorder=4)
    ax2.text(100.5, -0.58, "100% = 0 ms arrival floor", color=RED, fontsize=8.0, fontweight="bold")
    for yi, p5v, p8v, s in zip(y, pct_v5, pct_v8, scs):
        ax2.text(p5v + 0.6, yi + 0.17, f"{p5v:.1f}% ({v5['ratios'][s]:.2f}×)", va="center", fontsize=7.8, color=MUTED)
        ax2.text(p8v + 0.6, yi - 0.17, f"{p8v:.1f}% ({v8['ratios'][s]:.2f}×)", va="center", fontsize=8, fontweight="bold", color=TEAL)

    ax2.set_yticks(y)
    ax2.set_yticklabels(sc_names, fontsize=8.5)
    ax2.set_ylim(-0.75, 3.65)
    ax2.invert_yaxis()
    ax2.set_xlim(75, 114)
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
               "gap=512": (0.04, -0.007), "gap=1024": (-0.04, -0.014), "fast_fill_to=384": (0.19, 0.001)}
    for xi, yi, li in zip(fx, fy, fl):
        dx, dy = offsets.get(li, (0.03, 0.0))
        if li == "fast_fill_to=384":
            ax.annotate(li, xy=(xi, yi), xytext=(xi + dx, yi + dy), fontsize=8, color=RED,
                        arrowprops=dict(arrowstyle="->", color=RED, lw=0.9, shrinkB=4))
        else:
            ax.text(xi + dx, yi + dy, li, fontsize=7.8, color=RED)

    # Pure fast evolution (architecture + kernel optimization)
    d8_p95_st = 0.5 * (d8["scenarios"]["steady"]["metrics"]["fast_slowdown_p95"] + d8["scenarios"]["tiny"]["metrics"]["fast_slowdown_p95"])
    v10_best = [r for r in v10_runs if r["name"] == "cfg-a-4096"][0]
    v12_best = [r for r in v12_runs if r["name"] == "cfg-edf-4096"][0]

    arch_pts = [
        (0.5 * (fill_runs[0]["steady"]["p95"] + fill_runs[0]["tiny"]["p95"]), _geo2(fill_runs[0]["steady"]["ratio"], fill_runs[0]["tiny"]["ratio"]), "v5 base (fill=0)"),
        (0.5 * (v10_best["steady"]["p95"] + v10_best["tiny"]["p95"]), _geo2(v10_best["steady"]["ratio"], v10_best["tiny"]["ratio"]), "dev-v10 (pull+steal+gated bmm)"),
        (0.5 * (v12_best["steady"]["p95"] + v12_best["tiny"]["p95"]), _geo2(v12_best["steady"]["ratio"], v12_best["tiny"]["ratio"]), "dev-v12 (Triton CE, EDF)"),
        (d8_p95_st, _geo2(v8["ratios"]["steady"], v8["ratios"]["tiny"]), "service-v8 (Triton CE + tile=512)"),
    ]
    ax.scatter([p[0] for p in arch_pts[:-1]], [p[1] for p in arch_pts[:-1]], color=BLUE, s=75, zorder=5, label="Pure fast + kernel/scheduler upgrades")
    ax.scatter([arch_pts[-1][0]], [arch_pts[-1][1]], color=TEAL, marker="*", s=240, zorder=6, label="Locked submission (service-v8)")

    # Connect evolution arrow
    ax.annotate("", xy=(d8_p95_st, arch_pts[-1][1]), xytext=(arch_pts[0][0], arch_pts[0][1]),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.6, ls="--", shrinkA=6, shrinkB=10), zorder=3)

    ann_pos = {
        "v5 base (fill=0)": (0.76, 1.760, "left"),
        "dev-v10 (pull+steal+gated bmm)": (0.72, 1.853, "left"),
        "dev-v12 (Triton CE, EDF)": (0.72, 1.831, "left"),
        "service-v8 (Triton CE + tile=512)": (0.58, 1.894, "left"),
    }
    for xi, yi, li in arch_pts:
        tx, ty, ha = ann_pos[li]
        col = TEAL if "v8" in li else SLATE
        fw = "bold" if "v8" in li else "normal"
        ax.annotate(f"{li} ({yi:.3f}×, p95={xi:.2f})", xy=(xi, yi), xytext=(tx, ty),
                    ha=ha, fontsize=7.9, color=col, fontweight=fw,
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.85, shrinkB=4))

    ax.axvspan(0.85, 2.7, color="#FEE2E2", alpha=0.25, zorder=1)
    ax.axvline(0.85, color=RED, linestyle=":", linewidth=1.0, zorder=2)
    ax.text(0.87, 1.725, "Unsafe fast latency zone\n(Tiny p95 approaches 3× SLA cliff)", color=RED, fontsize=8, style="italic")

    ax.set_xlim(0.42, 2.65)
    ax.set_ylim(1.71, 1.915)
    ax.set_xlabel("Mean Fast-Job Slowdown p95 Across Steady & Tiny (lower = better UX & tie-break)", fontsize=9, color=SLATE)
    ax.set_ylabel("Steady × Tiny Geometric Mean Ratio (higher = better throughput)", fontsize=9, color=SLATE)
    ax.set_title("Breaking the Fast-Latency vs Throughput Pareto Frontier Without Co-Scheduling", fontsize=11.5, fontweight="bold", color=SLATE, pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.3)
    _style_ax(ax)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "02_pareto_frontier.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def chart_3_v8_timeline():
    """Fig 3: Live 186-job arrival->finish waterfall across all 4 scenarios in service-v8."""
    d8 = json.load(open(os.path.join(ROOT, "local/service-v8/stand-out/drive/drive.json")))
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.8), dpi=220)
    fig.patch.set_facecolor("white")

    order = [("steady", "Steady (40 jobs: 1.645×)"),
             ("burst", "Burst (56 jobs: 3.166×, batch clears 63 s early)"),
             ("hetero", "Hetero (30 jobs: 1.240×, 4.6 s tail)"),
             ("tiny", "Tiny (60 jobs: 2.132×, bs=1..2)")]

    for ax, (sc_key, title) in zip(axes.flat, order):
        sc = d8["scenarios"][sc_key]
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
        Line2D([0], [0], color=BLUE, lw=2.2, label="Fast tier (immediate priority, 0.517 mean p95)"),
        Line2D([0], [0], color="#94A3B8", lw=2.0, label="Batch tier (LRSF > 120 s slack, EDF ≤ 120 s)"),
        Line2D([0], [0], color=AMBER, lw=1.3, ls="--", label="Last job arrival (max_arr)"),
        Line2D([0], [0], color=TEAL, lw=1.3, ls="-", label="Scenario completion (makespan)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle("service-v8 Live Execution Timeline Across All 186 Jobs (2× Tesla T4)", fontsize=12.5, fontweight="bold", color=SLATE, y=1.01)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT_DIR, "03_v8_timeline_waterfall.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def chart_4_kernels_and_quality():
    """Fig 4: T4 kernel speedup measurements (v11-v13) + 186-adapter quality loss deltas (v8)."""
    b11 = json.load(open(os.path.join(ROOT, "local/dev-v11/bench.json")))
    b13 = json.load(open(os.path.join(ROOT, "local/dev-v13/bench.json")))
    q8 = json.load(open(os.path.join(ROOT, "local/service-v8/stand-out/drive/quality.json")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Normalized / exact ms kernel microbenchmarks
    ce_base = [r["ms"] for r in b11["ce_probe"]["chunks"] if r["ce_chunk"] == 256][0]
    ce_tri = [r["ms"] for r in b11["ce_probe"]["triton_chunks"] if r["triton_chunk"] == 1024][0]
    t128 = [r["iter_ms"] for r in b13["v13_tiny_tiles"] if r["tile_max"] == 128][0]
    t512 = [r["iter_ms"] for r in b13["v13_tiny_tiles"] if r["tile_max"] == 512][0]
    attn_pad = b11["attn_probe"]["padded_28layers_ms"]
    attn_bias = b11["attn_probe"]["packed_bias_28layers_ms"]

    cats = [
        "ChunkedCE (2048 tok)\nPyTorch 256 vs Triton 1024",
        "Tiny N=8 Shared Step\ntile_max 128 vs 512",
        "Hetero Attention (28L)\nPadded SDPA vs Packed Bias",
    ]
    before = [ce_base, t128, attn_pad]
    after = [ce_tri, t512, attn_bias]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2 - 0.02, before, width=w, color="#64748B", label="Baseline / Before", zorder=3)
    after_cols = [TEAL, TEAL, RED]
    b2 = ax1.bar(x + w / 2 + 0.02, after, width=w, color=after_cols, zorder=3)

    tags = [f"−{100*(1 - ce_tri/ce_base):.0f}% (1.83×)", f"−{100*(1 - t512/t128):.1f}%\n(+8.6% tok/s)", f"+{100*(attn_bias/attn_pad - 1):.0f}%\n(Rejected)"]
    for bar1, bar2, tag, col in zip(b1, b2, tags, after_cols):
        ax1.text(bar1.get_x() + bar1.get_width() / 2 - 0.02, bar1.get_height() + 14, f"{bar1.get_height():.1f} ms", ha="center", fontsize=7.6, color=MUTED)
        ax1.text(bar2.get_x() + bar2.get_width() / 2 + 0.03, bar2.get_height() + 14, f"{bar2.get_height():.1f} ms\n{tag}", ha="center", fontsize=7.6, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8)
    ax1.set_ylim(0, 890)
    ax1.set_ylabel("Measured Tesla T4 Kernel / Iter Latency (ms)", fontsize=9, color=SLATE)
    ax1.set_title("A. Tesla T4 Kernel Wins & Rejected Bets (dev-v11 / dev-v13)", fontsize=10.3, fontweight="bold", color=SLATE, loc="left", pad=10)
    _style_ax(ax1)

    # Panel B: 186-adapter quality validation loss delta distribution
    scs = ["steady", "burst", "hetero", "tiny"]
    rng = np.random.default_rng(7)
    for idx, sc in enumerate(scs):
        if sc == "burst":
            ds = [v["delta"] for k, v in q8["per_job"].items() if k.startswith(("bu", "bf"))]
        else:
            ds = [v["delta"] for k, v in q8["per_job"].items() if k.startswith(sc[:2])]
        jitter = rng.uniform(-0.16, 0.16, size=len(ds))
        ax2.scatter(np.full(len(ds), idx) + jitter, ds, color=BLUE, alpha=0.55, s=18, zorder=3)
        mean_d = q8["by_scenario"][sc]["mean_delta"]
        ax2.plot([idx - 0.25, idx + 0.25], [mean_d, mean_d], color=SLATE, linewidth=2.2, zorder=4)
        ax2.text(idx, -0.039, f"μ={mean_d:+.4f}", ha="center", fontsize=7.8, fontweight="bold", color=SLATE)

    ax2.axhline(0.0, color="#64748B", linewidth=0.9, zorder=2)
    ax2.axhline(0.01, color=AMBER, linestyle="--", linewidth=1.1, label="Scenario mean cap (+0.010)", zorder=2)
    ax2.axhline(0.10, color=RED, linestyle="--", linewidth=1.2, label="Per-adapter fail cap (+0.100)", zorder=2)
    ax2.set_xticks(range(len(scs)))
    ax2.set_xticklabels(["Steady\n(n=40)", "Burst\n(n=56)", "Hetero\n(n=30)", "Tiny\n(n=60)"], fontsize=8.5)
    ax2.set_ylim(-0.046, 0.114)
    ax2.set_ylabel("Validation Loss Δ vs PEFT Reference (loss − ref)", fontsize=9, color=SLATE)
    ax2.set_title("B. service-v8 Quality Parity Across All 186 Adapters", fontsize=10.3, fontweight="bold", color=SLATE, loc="left", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8)
    _style_ax(ax2)

    fig.suptitle("Turing (T4) Kernel Microbenchmarks & 186-Adapter Quality Verification", fontsize=12.5, fontweight="bold", color=SLATE, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "04_t4_kernels_and_quality.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    chart_1_trajectory_and_ceiling()
    chart_2_pareto_frontier()
    chart_3_v8_timeline()
    chart_4_kernels_and_quality()
    for fn in sorted(os.listdir(OUT_DIR)):
        p = os.path.join(OUT_DIR, fn)
        print("Wrote", p, os.path.getsize(p), "bytes")


if __name__ == "__main__":
    main()
