import numpy as np

from slatesim.rl4rs import (
    RL4RSItemInfo,
    RL4RSResponsePanel,
    RL4RSSlateLog,
)
from slatesim.rl4rs_ope import (
    RL4RSOPEConfig,
    joint_log_probability,
    run_rl4rs_slate_ope,
)


def test_joint_probability_and_logger_null_are_exact(
    tmp_path,
) -> None:
    periods = 10
    rows_per_period = 4
    rows = periods * rows_per_period
    timestamps = np.repeat(
        np.arange(periods) * 3_600,
        rows_per_period,
    )
    slate = np.tile(np.arange(1, 10), (rows, 1))
    feedback = np.tile(
        np.asarray([1, 0, 0, 0, 1, 0, 0, 0, 1]),
        (rows, 1),
    )
    log = RL4RSSlateLog(
        timestamp=timestamps,
        session_id=np.arange(rows),
        sequence_id=np.ones(rows, dtype=int),
        exposed_items=slate,
        feedback=feedback,
        behavior_policy_id=np.zeros(rows, dtype=int),
    )
    info = RL4RSItemInfo(
        item_ids=np.arange(1, 10),
        item_vectors=np.eye(9),
        prices=np.arange(1, 10, dtype=float),
        locations=np.repeat((1, 2, 3), 3),
        special=np.zeros(9, dtype=int),
    )
    panel = RL4RSResponsePanel(
        bin_start=np.arange(periods) * 3_600,
        item_ids=np.arange(1, 10),
        exposures=np.full((periods, 9), rows_per_period),
        purchases=np.tile(
            feedback[0] * rows_per_period,
            (periods, 1),
        ),
        revenue=np.zeros((periods, 9)),
        bin_seconds=3_600,
    )
    predictions = np.full((periods, 9), 0.25)
    step = np.tile(
        np.asarray(
            [
                1 / 3,
                1 / 2,
                1,
                1 / 3,
                1 / 2,
                1,
                1 / 3,
                1 / 2,
                1,
            ]
        ),
        (rows, 1),
    )
    assert np.allclose(
        np.exp(joint_log_probability(step)),
        (1 / 6) ** 3,
    )

    table, _ = run_rl4rs_slate_ope(
        log,
        step,
        panel,
        predictions,
        info,
        test_start=8,
        output_root=tmp_path,
        config=RL4RSOPEConfig(
            temperatures=(1.0,),
            minimum_ess=1,
            minimum_ess_fraction=0.01,
            target_mc_slates=4,
            maximum_interaction_training_rows=20,
        ),
    )
    null = table.loc[
        table["policy"] == "Logging-mu-null"
    ]
    assert np.allclose(null["ess"], 8)
    assert np.allclose(null["maximum_weight"], 1)
    assert np.allclose(null["estimate"], 15.0)
