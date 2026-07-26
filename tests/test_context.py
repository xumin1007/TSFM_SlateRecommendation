import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.context import build_context


def test_context_fields_and_consistency():
    c = SimConfig(); w = generate_world(c, 200, 30)
    ctx = build_context(w, c, M=20, rng=np.random.default_rng(0))
    assert ctx.R.shape == (20,) and ctx.scores.shape == (20,)
    assert ctx.log_demand.shape == (200,) and ctx.pref_row.shape == (200,)
    # scores come from the SAME log_demand/pref reward uses, minus interaction, plus noise
    base = c.alpha * ctx.log_demand[ctx.R] + c.beta * ctx.pref_row[ctx.R]
    resid = ctx.scores - base
    assert resid.std() > 0                      # noise present
    assert abs(resid.mean()) < 0.5              # zero-mean-ish noise, not a second demand draw


def test_context_reproducible():
    c = SimConfig(); w = generate_world(c, 100, 10)
    a = build_context(w, c, 15, np.random.default_rng(4))
    b = build_context(w, c, 15, np.random.default_rng(4))
    assert np.array_equal(a.R, b.R) and np.allclose(a.log_demand, b.log_demand) \
        and np.allclose(a.scores, b.scores)
