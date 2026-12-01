import pytest

from tools.sweep_pick import geo, ok, pick


def row(fill, steady_ratio, tiny_ratio, steady_p95=0.70, tiny_p95=0.70, sla=True):
    n = 40
    return {
        "name": f"fill-{fill}",
        "fill": fill,
        "iter_tokens": 4096,
        "steady": {"n": n, "in_sla": n if sla else n - 1, "ratio": steady_ratio, "p95": steady_p95},
        "tiny": {"n": 60, "in_sla": 60 if sla else 59, "ratio": tiny_ratio, "p95": tiny_p95},
    }


def test_pick_prefers_the_higher_geo_mean_inside_the_p95_gate():
    slow = row(4096, 1.90, 2.20, steady_p95=1.20)
    modest = row(1024, 1.70, 2.05, steady_p95=0.80)
    chosen = pick([slow, modest])
    assert chosen["fill"] == 1024
    assert ok(modest) and not ok(slow)


def test_pick_falls_back_to_the_highest_ratio_when_every_p95_is_over():
    chosen = pick([row(1024, 1.60, 1.90, steady_p95=1.1), row(2048, 1.80, 2.10, tiny_p95=1.2)])
    assert chosen["fill"] == 2048
    assert geo(chosen) > geo(row(1024, 1.60, 1.90))


def test_pick_rejects_an_empty_sweep():
    with pytest.raises(RuntimeError):
        pick([{"error": "drive failed"}])
