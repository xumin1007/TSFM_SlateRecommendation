import numpy as np
from slatesim.config import SimConfig, rng_for


def test_defaults_frozen():
    c = SimConfig()
    assert (c.latent_dim, c.n_categories, c.rho_pos) == (16, 20, 0.7)
    assert (c.gamma0, c.epsilon, c.n_mc) == (0.5, 0.1, 4000)
    assert (c.sigma_d, c.complement_fraction) == (0.3, 0.30)
    assert c.reward_regime == "click"


def test_rng_streams_reproducible_and_independent():
    c = SimConfig()
    a1 = rng_for(c, "context").random(3)
    a2 = rng_for(c, "context").random(3)
    b = rng_for(c, "policy").random(3)
    assert np.allclose(a1, a2)          # same stream -> same draws
    assert not np.allclose(a1, b)        # different stream -> different draws
