import numpy as np

from slatesim.interaction_policy import (
    enumerate_local_slates,
)
from slatesim.simulator_local_policy import (
    exponential_tilt_probabilities,
    exact_logger_probabilities,
)


def test_exact_logger_distribution_is_normalized() -> None:
    slates = enumerate_local_slates(5, 3)
    probabilities = exact_logger_probabilities(
        np.asarray([0.1, -0.2, 0.5, 0.0, 0.4]),
        slates,
        epsilon=0.1,
        temperature=1.0,
    )

    assert np.isclose(probabilities.sum(), 1.0)
    assert (probabilities > 0.0).all()


def test_exponential_tilt_becomes_more_local_as_beta_grows() -> None:
    logger = np.asarray([0.2, 0.3, 0.5])
    q_values = np.asarray([0.0, 1.0, 2.0])
    targets, q_mean, scale = (
        exponential_tilt_probabilities(
            logger,
            q_values,
            betas=(0.5, 10.0),
        )
    )
    total_variation = 0.5 * np.abs(
        targets - logger
    ).sum(axis=1)

    assert targets.shape == (2, 3)
    assert np.allclose(targets.sum(axis=1), 1.0)
    assert total_variation[1] < total_variation[0]
    assert np.isclose(q_mean, np.sum(logger * q_values))
    assert scale > 0.0
