import numpy as np

from slatesim.config import SimConfig
from slatesim.interaction import pair_sign, slate_gamma
from slatesim.world import generate_world


def test_pair_sign_same_category_is_substitute():
    config = SimConfig()
    world = generate_world(config, n_items=60, n_users=3)
    same_category = np.where(
        world.item_category == world.item_category[0]
    )[0]

    assert pair_sign(
        world,
        int(same_category[0]),
        int(same_category[1]),
    ) == -1


def test_pair_sign_complement_pair_is_plus_one():
    config = SimConfig()
    world = generate_world(config, n_items=200, n_users=3)
    populated_categories = set(map(int, world.item_category))
    complement_pairs = [
        (int(category_a), int(category_b))
        for category_a, category_b in np.argwhere(
            world.category_complement == 1
        )
        if int(category_a) in populated_categories
        and int(category_b) in populated_categories
    ]
    category_a, category_b = complement_pairs[0]
    item_a = int(np.where(world.item_category == category_a)[0][0])
    item_b = int(np.where(world.item_category == category_b)[0][0])

    assert pair_sign(world, item_a, item_b) == 1


def test_slate_gamma_is_normalized_by_slate_size():
    config = SimConfig()
    world = generate_world(config, n_items=200, n_users=3)
    category_items = np.where(
        world.item_category == world.item_category[0]
    )[0][:3]

    gamma = slate_gamma(
        world,
        slate=category_items,
        gamma0=0.5,
        K=3,
    )

    assert gamma.shape == (3,)
    assert np.allclose(gamma, -0.5)


def test_slate_gamma_is_zero_when_interactions_are_disabled():
    config = SimConfig()
    world = generate_world(config, n_items=50, n_users=3)

    gamma = slate_gamma(
        world,
        slate=np.array([0, 1, 2]),
        gamma0=0.0,
        K=3,
    )

    assert np.allclose(gamma, 0.0)
