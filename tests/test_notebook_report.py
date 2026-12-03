"""Tests for Kaggle submission notebook generation, Markdown/HTML theme safety, and clean logging."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from tools.notebook_report import render_hero_banner_html, render_scorecard_markdown, run_clean_stand


def _assert_valid_markdown_tables(text: str) -> None:
    lines = text.splitlines()
    in_table = False
    expected_cols = None
    for line in lines:
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            # No literal pipes inside inline backtick code spans
            for code_span in re.findall(r"`([^`]+)`", s):
                assert "|" not in code_span, f"unescaped pipe inside backticks: {code_span!r}"
            cols = len(s.split("|")) - 2
            if not in_table:
                in_table = True
                expected_cols = cols
            else:
                assert cols == expected_cols, f"row column count mismatch ({cols} != {expected_cols}): {s}"
        else:
            in_table = False
            expected_cols = None


def test_full_notebook_markdown_tables_and_structure(tmp_path):
    """All Markdown cells in --mode full have consistent table column counts and TOC anchors."""
    subprocess.run(
        [sys.executable, "tools/make_notebook.py", "--commit", "deadbeef", "--user", "u", "--mode", "full", "--out", str(tmp_path)],
        check=True,
    )
    nb = json.loads((tmp_path / "soup-multi-lora-service" / "notebook.ipynb").read_text())
    md_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"]
    joined = "\n".join(md_cells)
    for anchor in ("#overview", "#architecture", "#harness", "#scorecard", "#audit"):
        assert anchor in joined
    for cell_md in md_cells:
        _assert_valid_markdown_tables(cell_md)


def test_hero_banner_and_scorecard_markdown_theme_safety(tmp_path):
    """Hero HTML banner avoids HTML tables (theme-proof), while scenario scorecard uses valid Markdown."""
    stand = tmp_path / "stand"
    (stand / "drive").mkdir(parents=True)
    (stand / "iso").mkdir(parents=True)
    (stand / "ready.txt").write_text("ready after 45 s\n")
    (stand / "drive" / "score.json").write_text(json.dumps({
        "score": 1.9285,
        "tiebreak_fast_p95": 0.547,
        "gates": {"api": True, "quality": True, "isolation": True, "all_four_scenarios": True},
    }))
    (stand / "drive" / "drive.json").write_text(json.dumps({
        "scenarios": {
            "steady": {
                "metrics": {
                    "n_jobs": 40, "in_sla": 40, "makespan_s": 238.4, "gpu_hours": 0.1324,
                    "in_sla_per_gpu_hour": 302.1, "ratio_vs_reference": 1.659,
                    "fast_slowdown_p50": 0.352, "fast_slowdown_p95": 0.472, "batch_max_wait_s": 19.9,
                },
                "reference_metrics": {"in_sla_per_gpu_hour": 182.1},
                "jobs": {"st-00": {"arrival_s": 222.5, "finish_s": 238.4, "tier": "fast"}},
            }
        },
        "stats": {"counters": {"done": 187, "split_steps": 181, "migrations": 59}, "workers": {"0": {"overflows": 0, "oom": 0}}},
    }))
    (stand / "drive" / "quality.json").write_text(json.dumps({
        "by_scenario": {"steady": {"mean_delta": -0.0003, "max_delta": 0.0227, "pass": True}},
    }))
    (stand / "iso" / "isolation.json").write_text(json.dumps({"pass": True}))

    hero = render_hero_banner_html(str(stand))
    assert "<table" not in hero.lower()
    assert "Score 1.9285" in hero
    assert "PASS · ALL FOUR SCENARIOS" in hero

    md_table = render_scorecard_markdown(str(stand))
    _assert_valid_markdown_tables(md_table)
    assert "Steady (40 jobs)" in md_table
    assert "**1.659×**" in md_table


def test_run_clean_stand_filters_noise_and_logs_all(tmp_path, capsys):
    """run_clean_stand saves raw output to harness.log while printing only clean milestone lines."""
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "run_stand.sh").write_text(
        "#!/usr/bin/env bash\n"
        "echo 'Fetching 10 files: 100%|###| 10/10 [00:00<00:00, 99it/s]'\n"
        "echo 'Warning: You are sending unauthenticated requests to the HF Hub.'\n"
        "echo 'ready after 45 s'\n"
        "echo '06:15:05 [steady] in SLA 40/40'\n"
    )
    out = tmp_path / "out"
    run_clean_stand(str(tmp_path / "sol"), str(out), str(kit))

    captured = capsys.readouterr().out
    assert "ready after 45 s" in captured
    assert "[steady] in SLA 40/40" in captured
    assert "Fetching 10 files" not in captured
    assert "unauthenticated requests" not in captured

    raw = (out / "harness.log").read_text()
    assert "Fetching 10 files" in raw
    assert "ready after 45 s" in raw
