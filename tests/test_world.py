import numpy as np
from slatesim.config import SimConfig
from slatesim.world import generate_world


def test_world_shapes_and_ranges():
    c = SimConfig(); w = generate_world(c, n_items=200, n_users=50)
    assert w.item_factors.shape == (200, c.latent_dim)
    assert w.user_factors.shape == (50, c.latent_dim)
    assert w.item_category.shape == (200,) and int(w.item_category.max()) < c.n_categories
    assert w.prices.shape == (200,) and bool((w.prices > 0).all())
    assert w.user_segment.shape == (50,) and int(w.user_segment.max()) < c.n_user_segments
    G = w.category_complement
    assert G.shape == (c.n_categories, c.n_categories)
    assert np.array_equal(G, G.T) and bool((np.diag(G) == 0).all())
    assert set(np.unique(G)).issubset({0, 1})


def test_world_reproducible():
    c = SimConfig()
    w1 = generate_world(c, 30, 10); w2 = generate_world(c, 30, 10)
    assert np.allclose(w1.item_factors, w2.item_factors)
    assert np.array_equal(w1.item_category, w2.item_category)
