import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.demand import latent_demand


def test_demand_positive():
    c = SimConfig(); w = generate_world(c, 40, 10)
    d = latent_demand(w, c, np.random.default_rng(0))
    assert d.shape == (40,) and bool((d > 0).all())


def test_demand_tracks_base():
    c = SimConfig(); w = generate_world(c, 500, 5)
    logd = np.log(latent_demand(w, c, np.random.default_rng(1)))
    assert np.corrcoef(logd, w.item_base_demand)[0, 1] > 0.8
