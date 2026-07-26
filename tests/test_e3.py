import numpy as np

from slatesim.config import SimConfig
from slatesim.context import build_context
from slatesim.e3_experiment import (
    _coverage_interval,
    e3_slate_features,
)
from slatesim.world import generate_world


def test_e3_features_are_observable_and_finite():
    config = SimConfig()
    world = generate_world(config, 40, 10)
    context = build_context(
        world,
        config,
        M=10,
        rng=np.random.default_rng(3),
    )

    features = e3_slate_features(
        world,
        context,
        context.R[:3],
    )

    assert features.ndim == 1
    assert np.isfinite(features).all()


def test_thirty_repetition_coverage_gate_uses_exact_interval():
    lower, upper = _coverage_interval(
        successes=26,
        trials=30,
        confidence_level=0.95,
    )

    assert lower < 0.95 < upper
