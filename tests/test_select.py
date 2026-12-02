from service.engine import JobRun
from service.worker import _pick_stealable, fast_has_slack, select

SHAPES = {"q_proj": (8, 8)}


def job(jid, tier, n=4, bs=4, deadline=0):
    rows = [([1, 2, 3, 4], [-100, -100, 3, 4])] * n
    return JobRun({"id": jid, "tier": tier, "deadline": deadline, "arrival": 0, "r": 4, "alpha": 8,
                   "targets": ["q_proj"], "lr": 1e-4, "epochs": 1, "batch_size": bs, "seed": 1, "rows": rows})


def test_fast_iteration_excludes_batch():
    jobs = [job("b", "batch", deadline=10), job("f", "fast", deadline=100)]
    sel = select(jobs, iter_tokens=10_000, resident=0, budget=10**12, shapes=SHAPES, n_layers=1)
    assert [j.id for j in sel] == ["f"]


def test_batch_runs_when_no_fast_is_waiting():
    jobs = [job("b2", "batch", deadline=20), job("b1", "batch", deadline=5)]
    sel = select(jobs, iter_tokens=10_000, resident=0, budget=10**12, shapes=SHAPES, n_layers=1)
    assert [j.id for j in sel] == ["b1", "b2"]


def test_token_budget_limits_the_iteration():
    jobs = [job(f"f{i}", "fast", n=8, bs=4, deadline=i) for i in range(4)]
    sel = select(jobs, iter_tokens=20, resident=0, budget=10**12, shapes=SHAPES, n_layers=1)
    assert len(sel) == 1 and sel[0].id == "f0"


def test_fill_includes_batch_after_fast():
    jobs = [job("b", "batch", deadline=10), job("f", "fast", deadline=100)]
    sel = select(jobs, iter_tokens=10_000, resident=0, budget=10**12, shapes=SHAPES, n_layers=1, batch_fill=100)
    assert [j.id for j in sel] == ["f", "b"]


def test_oversized_batch_step_is_skipped():
    big = job("b", "batch", n=8, bs=8, deadline=1)  # one step of 32 tokens
    fast = job("f", "fast", deadline=100)           # one step of 16 tokens
    sel = select([big, fast], iter_tokens=10_000, resident=0, budget=10**12, shapes=SHAPES, n_layers=1,
                 batch_fill=20)
    assert [j.id for j in sel] == ["f"]


def test_gap_runs_only_while_every_fast_job_has_slack():
    now, slack = 1_000.0, 45.0
    roomy = job("f", "fast", deadline=now + 60)
    tight = job("g", "fast", deadline=now + 30)
    edge = job("e", "fast", deadline=now + 45)  # more than 45 s is required, so 45 s is not enough
    batch = job("b", "batch", deadline=now + 10)
    assert fast_has_slack([roomy, batch], now, slack)
    assert not fast_has_slack([roomy, tight], now, slack)
    assert not fast_has_slack([edge], now, slack)
    assert not fast_has_slack([batch], now, slack)
    assert not fast_has_slack([], now, slack)


def test_full_fast_iteration_leaves_no_room():
    fast = [job(f"f{i}", "fast", n=8, bs=4, deadline=i) for i in range(3)]
    batch = job("b", "batch", deadline=0)
    sel = select(fast + [batch], iter_tokens=20, resident=0, budget=10**12, shapes=SHAPES, n_layers=1,
                 batch_fill=10_000)
    assert [j.id for j in sel] == ["f0"]


def test_lrsf_orders_most_steps_first_when_slack_is_high():
    now = 1_000.0
    short = job("short", "batch", n=8, bs=4, deadline=now + 200)   # 2 steps, earlier deadline
    long = job("long", "batch", n=24, bs=4, deadline=now + 250)    # 6 steps, later deadline
    sel = select([short, long], iter_tokens=10_000, resident=0, budget=10**12, shapes=SHAPES, n_layers=1,
                 now=now, lrsf_slack=120.0)
    assert [j.id for j in sel] == ["long", "short"]


def test_lrsf_falls_back_to_edf_when_any_job_near_deadline():
    now = 1_000.0
    urgent = job("urgent", "batch", n=8, bs=4, deadline=now + 90)  # <= 120s slack
    long = job("long", "batch", n=24, bs=4, deadline=now + 300)
    sel = select([long, urgent], iter_tokens=10_000, resident=0, budget=10**12, shapes=SHAPES, n_layers=1,
                 now=now, lrsf_slack=120.0)
    assert [j.id for j in sel] == ["urgent", "long"]


def test_pick_stealable_ignores_fast_and_single_job():
    f = job("f", "fast", n=16, bs=4)
    b1 = job("b1", "batch", n=4, bs=4)    # 1 step left -> not stealable
    b2 = job("b2", "batch", n=16, bs=4)   # 4 steps left -> stealable
    assert _pick_stealable({"b2": b2}) is None
    assert _pick_stealable({"f": f, "b1": b1}) is None
    assert _pick_stealable({"f": f, "b1": b1, "b2": b2}).id == "b2"


def test_fast_fill_to_tops_up_only_small_fast_steps():
    small_fast = job("fs", "fast", n=4, bs=4)   # 16 tokens
    big_fast = job("fb", "fast", n=32, bs=32)   # 128 tokens
    batch = job("b", "batch", n=8, bs=4)        # 16 tokens per step
    # Small fast (16) + batch (16) = 32 <= 40 -> topped up
    sel1 = select([small_fast, batch], iter_tokens=10_000, resident=0, budget=10**12,
                  shapes=SHAPES, n_layers=1, fast_fill_to=40)
    assert [j.id for j in sel1] == ["fs", "b"]
    # Big fast (128 > 40) -> batch excluded
    sel2 = select([big_fast, batch], iter_tokens=10_000, resident=0, budget=10**12,
                  shapes=SHAPES, n_layers=1, fast_fill_to=40)
    assert [j.id for j in sel2] == ["fb"]
