from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import logsumexp


RL4RS_ZENODO_RECORD = "6622390"
RL4RS_ARCHIVE_MD5 = "a9fe3e7045b66c4ee3ee708afbf5c363"
RL4RS_ARCHIVE_SIZE = 1_978_389_921
RL4RS_SLATE_SIZE = 9


@dataclass(frozen=True)
class RL4RSSlateLog:
    timestamp: np.ndarray
    session_id: np.ndarray
    sequence_id: np.ndarray
    exposed_items: np.ndarray
    feedback: np.ndarray
    behavior_policy_id: np.ndarray

    def __len__(self) -> int:
        return int(self.timestamp.size)


@dataclass(frozen=True)
class RL4RSItemInfo:
    item_ids: np.ndarray
    item_vectors: np.ndarray
    prices: np.ndarray
    locations: np.ndarray
    special: np.ndarray


@dataclass(frozen=True)
class RL4RSResponsePanel:
    bin_start: np.ndarray
    item_ids: np.ndarray
    exposures: np.ndarray
    purchases: np.ndarray
    revenue: np.ndarray
    bin_seconds: int

    @property
    def purchase_rate(self) -> np.ndarray:
        return np.divide(
            self.purchases,
            self.exposures,
            out=np.full_like(
                self.purchases,
                np.nan,
                dtype=float,
            ),
            where=self.exposures > 0,
        )


def parse_rl4rs_line(
    line: str,
) -> tuple[int, int, int, np.ndarray, np.ndarray, int]:
    """Parse only fields needed by the V1 experiment.

    The two large feature fields remain unparsed. This follows the
    official nine-field ``@``-delimited raw format without training a
    replacement behavior model.
    """
    prefix = line.rstrip("\n").split("@", 5)
    if len(prefix) != 6:
        raise ValueError("RL4RS row must contain nine @ fields")
    timestamp, session_id, sequence_id, items, feedback, remainder = (
        prefix
    )
    behavior = remainder.rsplit("@", 1)
    if len(behavior) != 2:
        raise ValueError("RL4RS row is missing behavior policy ID")
    exposed = np.fromstring(items, sep=",", dtype=np.int64)
    response = np.fromstring(feedback, sep=",", dtype=np.int64)
    if (
        exposed.size != RL4RS_SLATE_SIZE
        or response.size != RL4RS_SLATE_SIZE
    ):
        raise ValueError("RL4RS-Slate rows must contain nine items")
    if (
        (exposed <= 0).any()
        or not np.isin(response, (0, 1)).all()
    ):
        raise ValueError("invalid RL4RS item ID or binary feedback")
    return (
        int(timestamp),
        int(session_id),
        int(sequence_id),
        exposed,
        response,
        int(behavior[1]),
    )


def load_rl4rs_slate(
    path: Path,
    limit: int | None = None,
) -> RL4RSSlateLog:
    path = Path(path)
    capacity = 100_000 if limit is None else max(1, limit)
    timestamp = np.empty(capacity, dtype=np.int64)
    session_id = np.empty(capacity, dtype=np.int64)
    sequence_id = np.empty(capacity, dtype=np.int16)
    exposed_items = np.empty(
        (capacity, RL4RS_SLATE_SIZE),
        dtype=np.int16,
    )
    feedback = np.empty(
        (capacity, RL4RS_SLATE_SIZE),
        dtype=np.int8,
    )
    behavior_policy_id = np.empty(capacity, dtype=np.int16)

    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line or not line[0].isdigit():
                continue
            if limit is not None and count >= limit:
                break
            if count == capacity:
                next_capacity = capacity * 2
                timestamp.resize(next_capacity, refcheck=False)
                session_id.resize(next_capacity, refcheck=False)
                sequence_id.resize(next_capacity, refcheck=False)
                exposed_items.resize(
                    (next_capacity, RL4RS_SLATE_SIZE),
                    refcheck=False,
                )
                feedback.resize(
                    (next_capacity, RL4RS_SLATE_SIZE),
                    refcheck=False,
                )
                behavior_policy_id.resize(
                    next_capacity,
                    refcheck=False,
                )
                capacity = next_capacity
            parsed = parse_rl4rs_line(line)
            timestamp[count] = parsed[0]
            session_id[count] = parsed[1]
            sequence_id[count] = parsed[2]
            exposed_items[count] = parsed[3]
            feedback[count] = parsed[4]
            behavior_policy_id[count] = parsed[5]
            count += 1
    if count == 0:
        raise ValueError("RL4RS file contains no data rows")
    return RL4RSSlateLog(
        timestamp=timestamp[:count].copy(),
        session_id=session_id[:count].copy(),
        sequence_id=sequence_id[:count].copy(),
        exposed_items=exposed_items[:count].copy(),
        feedback=feedback[:count].copy(),
        behavior_policy_id=behavior_policy_id[:count].copy(),
    )


def save_rl4rs_slate_npz(
    log: RL4RSSlateLog,
    path: Path,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        timestamp=log.timestamp,
        session_id=log.session_id,
        sequence_id=log.sequence_id,
        exposed_items=log.exposed_items,
        feedback=log.feedback,
        behavior_policy_id=log.behavior_policy_id,
    )
    return path


def load_rl4rs_slate_npz(path: Path) -> RL4RSSlateLog:
    with np.load(path) as bundle:
        return RL4RSSlateLog(
            timestamp=bundle["timestamp"],
            session_id=bundle["session_id"],
            sequence_id=bundle["sequence_id"],
            exposed_items=bundle["exposed_items"],
            feedback=bundle["feedback"],
            behavior_policy_id=(
                bundle["behavior_policy_id"]
            ),
        )


def save_response_panel_npz(
    panel: RL4RSResponsePanel,
    path: Path,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        bin_start=panel.bin_start,
        item_ids=panel.item_ids,
        exposures=panel.exposures,
        purchases=panel.purchases,
        revenue=panel.revenue,
        bin_seconds=np.asarray(panel.bin_seconds),
    )
    return path


def load_response_panel_npz(
    path: Path,
) -> RL4RSResponsePanel:
    with np.load(path) as bundle:
        return RL4RSResponsePanel(
            bin_start=bundle["bin_start"],
            item_ids=bundle["item_ids"],
            exposures=bundle["exposures"],
            purchases=bundle["purchases"],
            revenue=bundle["revenue"],
            bin_seconds=int(bundle["bin_seconds"]),
        )


def load_rl4rs_item_info(path: Path) -> RL4RSItemInfo:
    import pandas as pd

    frame = pd.read_csv(
        path,
        sep=r"\s+",
        dtype={
            "item_id": int,
            "item_vec": str,
            "price": float,
            "location": int,
            "special_item": int,
        },
    )
    required = {
        "item_id",
        "item_vec",
        "price",
        "location",
        "special_item",
    }
    if set(frame.columns) != required:
        raise ValueError("unexpected RL4RS item_info schema")
    vectors = np.stack(
        [
            np.fromstring(value, sep=",", dtype=float)
            for value in frame["item_vec"]
        ]
    )
    item_ids = frame["item_id"].to_numpy(dtype=int)
    prices = frame["price"].to_numpy(dtype=float)
    locations = frame["location"].to_numpy(dtype=int)
    special = frame["special_item"].to_numpy(dtype=int)
    if (
        np.unique(item_ids).size != item_ids.size
        or not np.isfinite(vectors).all()
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
        or not np.isin(locations, (1, 2, 3)).all()
    ):
        raise ValueError("invalid RL4RS item metadata")
    return RL4RSItemInfo(
        item_ids=item_ids,
        item_vectors=vectors,
        prices=prices,
        locations=locations,
        special=special,
    )


def choose_time_bin_seconds(
    timestamps: np.ndarray,
    target_periods: int = 168,
) -> int:
    timestamps = np.asarray(timestamps, dtype=np.int64)
    if timestamps.ndim != 1 or timestamps.size < 2:
        raise ValueError("at least two timestamps are required")
    span = int(timestamps.max() - timestamps.min() + 1)
    # Preserve interpretable daily/weekly seasonality. Sub-day bins
    # divide 24 hours exactly; longer bins are whole-day multiples.
    candidate_hours = np.asarray(
        [1, 2, 3, 4, 6, 8, 12, 24, 48, 72, 96, 168],
        dtype=int,
    )
    period_counts = np.ceil(
        span / (candidate_hours * 3_600)
    )
    selected = int(
        candidate_hours[
            np.argmin(
                np.abs(period_counts - target_periods)
            )
        ]
    )
    return selected * 3_600


def build_response_panel(
    log: RL4RSSlateLog,
    item_info: RL4RSItemInfo,
    bin_seconds: int | None = None,
) -> RL4RSResponsePanel:
    if bin_seconds is None:
        bin_seconds = choose_time_bin_seconds(log.timestamp)
    if bin_seconds < 1:
        raise ValueError("bin_seconds must be positive")
    item_ids = np.asarray(item_info.item_ids, dtype=int)
    max_item = int(
        max(item_ids.max(), log.exposed_items.max())
    )
    item_index = np.full(max_item + 1, -1, dtype=int)
    item_index[item_ids] = np.arange(item_ids.size)
    mapped = item_index[log.exposed_items]
    if (mapped < 0).any():
        raise ValueError("log contains items absent from item_info")
    origin = int(
        (log.timestamp.min() // bin_seconds) * bin_seconds
    )
    period_index = (
        (log.timestamp - origin) // bin_seconds
    ).astype(int)
    periods = int(period_index.max()) + 1
    exposures = np.zeros(
        (periods, item_ids.size),
        dtype=np.int64,
    )
    purchases = np.zeros_like(exposures)
    revenue = np.zeros(
        exposures.shape,
        dtype=float,
    )
    price_by_item = np.zeros(max_item + 1, dtype=float)
    price_by_item[item_ids] = item_info.prices
    for position in range(RL4RS_SLATE_SIZE):
        coordinates = (
            period_index,
            mapped[:, position],
        )
        np.add.at(exposures, coordinates, 1)
        np.add.at(
            purchases,
            coordinates,
            log.feedback[:, position],
        )
        np.add.at(
            revenue,
            coordinates,
            log.feedback[:, position]
            * price_by_item[log.exposed_items[:, position]],
        )
    return RL4RSResponsePanel(
        bin_start=origin
        + np.arange(periods, dtype=np.int64) * bin_seconds,
        item_ids=item_ids.copy(),
        exposures=exposures,
        purchases=purchases,
        revenue=revenue,
        bin_seconds=int(bin_seconds),
    )


def audit_rl4rs_slate(
    log: RL4RSSlateLog,
    item_info: RL4RSItemInfo,
) -> dict:
    item_to_location = np.zeros(
        int(item_info.item_ids.max()) + 1,
        dtype=int,
    )
    item_to_location[item_info.item_ids] = item_info.locations
    locations = item_to_location[log.exposed_items]
    expected_locations = np.repeat((1, 2, 3), 3)
    duplicate_rows = np.asarray(
        [
            np.unique(row).size != RL4RS_SLATE_SIZE
            for row in log.exposed_items
        ]
    )
    special_ids = set(
        item_info.item_ids[item_info.special == 2].tolist()
    )
    multiple_special = np.asarray(
        [
            sum(int(item) in special_ids for item in row) > 1
            for row in log.exposed_items
        ]
    )
    return {
        "rows": len(log),
        "unique_sessions": int(
            np.unique(log.session_id).size
        ),
        "unique_items": int(
            np.unique(log.exposed_items).size
        ),
        "timestamp_min": int(log.timestamp.min()),
        "timestamp_max": int(log.timestamp.max()),
        "behavior_policy_ids": [
            int(value)
            for value in np.unique(log.behavior_policy_id)
        ],
        "feedback_rate": float(log.feedback.mean()),
        "duplicate_slate_fraction": float(
            duplicate_rows.mean()
        ),
        "location_violation_fraction": float(
            np.mean(locations != expected_locations)
        ),
        "multiple_special_fraction": float(
            multiple_special.mean()
        ),
    }


def layer_candidates(
    item_info: RL4RSItemInfo,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(
        item_info.item_ids[item_info.locations == location]
        for location in (1, 2, 3)
    )


def sequential_slate_step_probabilities(
    slate: np.ndarray,
    scores: np.ndarray,
    item_info: RL4RSItemInfo,
    temperature: float = 1.0,
    pair_matrix: np.ndarray | None = None,
    interaction_strength: float = 0.0,
) -> np.ndarray:
    """Conditional probabilities of a slate under masked PL.

    ``scores`` is indexed by item ID. The action set follows RL4RS's
    three location masks, removes already selected items, and permits
    at most one official ``special_item == 2`` item.
    """
    slate = np.asarray(slate, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if slate.shape != (RL4RS_SLATE_SIZE,):
        raise ValueError("slate must have nine ordered items")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    candidates = layer_candidates(item_info)
    special = set(
        item_info.item_ids[item_info.special == 2].tolist()
    )
    selected: set[int] = set()
    special_selected = False
    probabilities = np.zeros(
        RL4RS_SLATE_SIZE,
        dtype=float,
    )
    for position, action in enumerate(slate):
        available = [
            int(item)
            for item in candidates[position // 3]
            if int(item) not in selected
            and not (
                special_selected and int(item) in special
            )
        ]
        if action not in available:
            return probabilities
        available_array = np.asarray(available)
        logits = scores[available_array].astype(float)
        if pair_matrix is not None and selected:
            selected_array = np.asarray(
                sorted(selected),
                dtype=int,
            )
            logits = logits + interaction_strength * (
                pair_matrix[
                    np.ix_(available_array, selected_array)
                ].mean(axis=1)
            )
        logits = logits / temperature
        if not np.isfinite(logits).all():
            raise ValueError("policy scores must be finite")
        selected_index = available.index(int(action))
        probabilities[position] = float(
            np.exp(
                logits[selected_index]
                - logsumexp(logits)
            )
        )
        selected.add(int(action))
        special_selected = (
            special_selected or int(action) in special
        )
    return probabilities


def sequential_slate_log_probability(
    slate: np.ndarray,
    scores: np.ndarray,
    item_info: RL4RSItemInfo,
    temperature: float = 1.0,
    pair_matrix: np.ndarray | None = None,
    interaction_strength: float = 0.0,
) -> float:
    """Log probability of a logged nine-item slate under masked PL."""
    probabilities = sequential_slate_step_probabilities(
        slate,
        scores,
        item_info,
        temperature=temperature,
        pair_matrix=pair_matrix,
        interaction_strength=interaction_strength,
    )
    if (probabilities <= 0.0).any():
        return float("-inf")
    return float(np.log(probabilities).sum())


def sample_sequential_slate(
    scores: np.ndarray,
    item_info: RL4RSItemInfo,
    rng: np.random.Generator,
    temperature: float = 1.0,
    pair_matrix: np.ndarray | None = None,
    interaction_strength: float = 0.0,
) -> np.ndarray:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    scores = np.asarray(scores, dtype=float)
    candidates = layer_candidates(item_info)
    special = set(
        item_info.item_ids[item_info.special == 2].tolist()
    )
    selected: list[int] = []
    special_selected = False
    for position in range(RL4RS_SLATE_SIZE):
        available = np.asarray(
            [
                int(item)
                for item in candidates[position // 3]
                if int(item) not in selected
                and not (
                    special_selected and int(item) in special
                )
            ],
            dtype=int,
        )
        logits = scores[available].astype(float)
        if pair_matrix is not None and selected:
            logits = logits + interaction_strength * (
                pair_matrix[
                    np.ix_(
                        available,
                        np.asarray(selected, dtype=int),
                    )
                ].mean(axis=1)
            )
        logits = logits / temperature
        probabilities = np.exp(
            logits - logsumexp(logits)
        )
        action = int(rng.choice(available, p=probabilities))
        selected.append(action)
        special_selected = (
            special_selected or action in special
        )
    return np.asarray(selected, dtype=int)


def greedy_sequential_slate(
    scores: np.ndarray,
    item_info: RL4RSItemInfo,
    pair_matrix: np.ndarray | None = None,
    interaction_strength: float = 0.0,
) -> np.ndarray:
    """Return the deterministic constrained slate for diagnostics."""
    scores = np.asarray(scores, dtype=float)
    candidates = layer_candidates(item_info)
    special = set(
        item_info.item_ids[item_info.special == 2].tolist()
    )
    selected: list[int] = []
    special_selected = False
    for position in range(RL4RS_SLATE_SIZE):
        available = np.asarray(
            [
                int(item)
                for item in candidates[position // 3]
                if int(item) not in selected
                and not (
                    special_selected and int(item) in special
                )
            ],
            dtype=int,
        )
        logits = scores[available].astype(float)
        if pair_matrix is not None and selected:
            logits = logits + interaction_strength * (
                pair_matrix[
                    np.ix_(
                        available,
                        np.asarray(selected, dtype=int),
                    )
                ].mean(axis=1)
            )
        action = int(available[int(np.argmax(logits))])
        selected.append(action)
        special_selected = (
            special_selected or action in special
        )
    return np.asarray(selected, dtype=int)
