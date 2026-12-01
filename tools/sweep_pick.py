"""Choose the batch-fill setting with the higher Steady x Tiny geometric mean.

A run counts only when both scenarios finished every job in SLA and both fast p95 values stay at or
below the cap. If none do, the highest ratio is still returned so a follow-up drive can run.
"""


def geo(row):
    return (row["steady"]["ratio"] * row["tiny"]["ratio"]) ** 0.5


def ok(row, p95=0.90):
    if row.get("error"):
        return False
    for name in ("steady", "tiny"):
        s = row[name]
        if s["in_sla"] != s["n"] or s["p95"] > p95:
            return False
    return True


def pick(rows, p95=0.90):
    usable = [r for r in rows if not r.get("error")]
    if not usable:
        raise RuntimeError("no finished runs")
    pool = [r for r in usable if ok(r, p95)] or usable
    return max(pool, key=geo)
