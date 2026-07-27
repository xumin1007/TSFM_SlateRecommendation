from pathlib import Path

import numpy as np

from slatesim.rl4rs import (
    RL4RSItemInfo,
    audit_rl4rs_slate,
    build_response_panel,
    choose_time_bin_seconds,
    load_rl4rs_item_info,
    load_rl4rs_slate,
    parse_rl4rs_line,
    sample_sequential_slate,
    sequential_slate_log_probability,
    sequential_slate_step_probabilities,
)


def sample_line(
    timestamp: int = 3_600,
    session: int = 7,
) -> str:
    return (
        f"{timestamp}@{session}@1@"
        "1,2,3,4,5,6,7,8,9@"
        "1,0,0,0,1,0,0,0,1@"
        "10,11@0.1,0.2@0.0;0.1@3\n"
    )


def tiny_item_info() -> RL4RSItemInfo:
    return RL4RSItemInfo(
        item_ids=np.arange(1, 10),
        item_vectors=np.zeros((9, 2)),
        prices=np.arange(1, 10, dtype=float),
        locations=np.repeat((1, 2, 3), 3),
        special=np.zeros(9, dtype=int),
    )


def test_parse_and_load_rl4rs_without_parsing_large_features(
    tmp_path: Path,
) -> None:
    parsed = parse_rl4rs_line(sample_line())
    assert parsed[0:3] == (3_600, 7, 1)
    assert parsed[-1] == 3
    assert parsed[3].tolist() == list(range(1, 10))

    path = tmp_path / "slate.csv"
    path.write_text(
        "timestamp@session@sequence@items@feedback@x@y@z@policy\n"
        + sample_line()
        + sample_line(7_200, 8),
        encoding="utf-8",
    )
    log = load_rl4rs_slate(path)
    assert len(log) == 2
    assert log.exposed_items.shape == (2, 9)
    assert log.feedback.sum() == 6


def test_item_info_panel_and_audit(tmp_path: Path) -> None:
    path = tmp_path / "item_info.csv"
    path.write_text(
        "item_id item_vec price location special_item\n"
        + "\n".join(
            f"{item} 0.1,0.2 {item}.0 {(item - 1) // 3 + 1} 0"
            for item in range(1, 10)
        )
        + "\n",
        encoding="utf-8",
    )
    info = load_rl4rs_item_info(path)
    log_path = tmp_path / "slate.csv"
    log_path.write_text(
        sample_line() + sample_line(7_200, 8),
        encoding="utf-8",
    )
    log = load_rl4rs_slate(log_path)
    panel = build_response_panel(
        log,
        info,
        bin_seconds=3_600,
    )
    audit = audit_rl4rs_slate(log, info)

    assert panel.purchases.shape == (2, 9)
    assert panel.purchases.sum() == 6
    assert np.isclose(panel.revenue.sum(), 30.0)
    assert audit["location_violation_fraction"] == 0.0
    assert audit["duplicate_slate_fraction"] == 0.0


def test_masked_pl_probability_is_normalized_for_tiny_layers() -> None:
    info = tiny_item_info()
    scores = np.zeros(10)
    slate = np.arange(1, 10)
    log_probability = sequential_slate_log_probability(
        slate,
        scores,
        info,
    )
    assert np.isclose(
        np.exp(log_probability),
        (1.0 / 6.0) ** 3,
    )
    step_probabilities = sequential_slate_step_probabilities(
        slate,
        scores,
        info,
    )
    assert np.isclose(
        step_probabilities.prod(),
        np.exp(log_probability),
    )

    rng = np.random.default_rng(9)
    sampled = sample_sequential_slate(
        scores,
        info,
        rng,
    )
    assert sampled.shape == (9,)
    assert np.unique(sampled).size == 9
    assert np.array_equal(
        info.locations[sampled - 1],
        np.repeat((1, 2, 3), 3),
    )


def test_time_bins_preserve_natural_day_alignment() -> None:
    timestamps = np.asarray(
        [0, 130 * 86_400 - 1],
        dtype=np.int64,
    )
    assert choose_time_bin_seconds(timestamps) == 86_400
