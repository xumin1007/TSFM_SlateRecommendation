from slatesim.config import SimConfig
from slatesim.environment import Environment
from slatesim.policies import TopKByScore, UniformPolicy
from slatesim.world import generate_world


def make_env(**kwargs):
    config = SimConfig(**kwargs)
    world = generate_world(config, n_items=200, n_users=40)
    return Environment(
        world=world,
        config=config,
        M=20,
        K=3,
    ), config


def test_dataset_records_complete():
    environment, _ = make_env()

    data = environment.generate_dataset(
        n=300,
        seed_stream="ds1",
    )

    assert len(data) == 300
    record = data[0]
    assert record.slate.shape == (3,)
    assert 0 < record.propensity <= 1
    assert set(record.slate.tolist()).issubset(
        set(record.ctx.R.tolist())
    )
    assert record.clicks.shape == (3,)


def test_shared_contexts_make_policies_comparable():
    environment, config = make_env()
    contexts = environment.make_eval_contexts(
        n=config.n_mc,
        seed_stream="ev",
    )

    top_value, top_se = environment.rollout(
        TopKByScore(K=3),
        contexts,
        seed_stream="top",
    )
    uniform_value, uniform_se = environment.rollout(
        UniformPolicy(K=3),
        contexts,
        seed_stream="uniform",
    )

    assert top_se > 0
    assert uniform_se > 0
    assert top_value > uniform_value
    assert top_se <= 0.02 * max(top_value, 1e-6)


def test_rollout_reproducible_for_same_stream():
    environment, _ = make_env()
    contexts = environment.make_eval_contexts(
        n=500,
        seed_stream="ev",
    )

    first, _ = environment.rollout(
        UniformPolicy(K=3),
        contexts,
        seed_stream="same",
    )
    second, _ = environment.rollout(
        UniformPolicy(K=3),
        contexts,
        seed_stream="same",
    )

    assert first == second


def test_more_contexts_shrink_standard_error():
    environment, _ = make_env()

    _, small_se = environment.rollout(
        UniformPolicy(K=3),
        environment.make_eval_contexts(
            n=500,
            seed_stream="small",
        ),
        seed_stream="policy",
    )
    _, large_se = environment.rollout(
        UniformPolicy(K=3),
        environment.make_eval_contexts(
            n=8000,
            seed_stream="large",
        ),
        seed_stream="policy",
    )

    assert small_se > 0
    assert large_se < small_se
