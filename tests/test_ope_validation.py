from slatesim.config import SimConfig
from slatesim.environment import Environment
from slatesim.validation.ope import run_pi_equals_mu_null_test
from slatesim.world import generate_world


def test_pi_equals_mu_null_test_passes_frozen_gate():
    config = SimConfig()
    world = generate_world(
        config,
        n_items=200,
        n_users=40,
    )
    environment = Environment(
        world,
        config,
        M=20,
        K=3,
    )

    report = run_pi_equals_mu_null_test(
        environment
    )

    assert report.all_passed, report.failures
