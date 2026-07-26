from slatesim.config import SimConfig
from slatesim.environment import Environment
from slatesim.validation.level1 import run_level1
from slatesim.world import generate_world


def test_level1_passes_default_environment():
    config = SimConfig()
    world = generate_world(
        config,
        n_items=200,
        n_users=40,
    )
    environment = Environment(
        world,
        config,
        M=6,
        K=2,
    )

    report = run_level1(environment)

    assert report.all_passed, report.failures
