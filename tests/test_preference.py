import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world
from slatesim.preference import preference_row


def test_preference_matches_definition():
    c = SimConfig(); w = generate_world(c, 20, 8); u = 3
    m = preference_row(w, u)
    expected = (
        w.user_factors[u] @ w.item_factors.T
        / np.sqrt(c.latent_dim)
        + w.w_cat[
            w.user_segment[u],
            w.item_category,
        ]
    )
    assert m.shape == (20,) and np.allclose(m, expected)
