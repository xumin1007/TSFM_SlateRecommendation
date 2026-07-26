import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.candidates import sample_candidate_set


def test_candidate_set_distinct_and_sized():
    c = SimConfig(); w = generate_world(c, 300, 5)
    R = sample_candidate_set(w, M=50, rng=np.random.default_rng(3))
    assert R.shape == (50,) and len(set(R.tolist())) == 50 and int(R.max()) < 300


def test_candidate_set_reproducible():
    c = SimConfig(); w = generate_world(c, 300, 5)
    R1 = sample_candidate_set(w, 50, np.random.default_rng(7))
    R2 = sample_candidate_set(w, 50, np.random.default_rng(7))
    assert np.array_equal(R1, R2)
