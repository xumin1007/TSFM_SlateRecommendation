from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from .data_download import file_sha256
from .rl4rs import (
    RL4RSItemInfo,
    RL4RS_SLATE_SIZE,
    layer_candidates,
)


@dataclass(frozen=True)
class OfficialBehaviorWeights:
    sequence_embedding: np.ndarray
    category_embedding: np.ndarray
    hidden_kernel: np.ndarray
    hidden_bias: np.ndarray
    output_kernel: np.ndarray
    output_bias: np.ndarray
    keras_version: str
    model_config: str


def load_official_behavior_weights(
    checkpoint: Path,
) -> OfficialBehaviorWeights:
    import h5py

    with h5py.File(checkpoint, "r") as bundle:
        root = bundle["model_weights"]
        weights = OfficialBehaviorWeights(
            sequence_embedding=np.asarray(
                root[
                    "embedding_1/embedding_1/embeddings:0"
                ]
            ),
            category_embedding=np.asarray(
                root["embedding/embedding/embeddings:0"]
            ),
            hidden_kernel=np.asarray(
                root[
                    "simulator_obs/simulator_obs/kernel:0"
                ]
            ),
            hidden_bias=np.asarray(
                root[
                    "simulator_obs/simulator_obs/bias:0"
                ]
            ),
            output_kernel=np.asarray(
                root[
                    "simulator_reward/"
                    "simulator_reward/kernel:0"
                ]
            ),
            output_bias=np.asarray(
                root[
                    "simulator_reward/"
                    "simulator_reward/bias:0"
                ]
            ),
            keras_version=str(
                bundle.attrs.get("keras_version", "")
            ),
            model_config=str(
                bundle.attrs.get("model_config", "")
            ),
        )
    if (
        weights.sequence_embedding.shape != (100_000, 128)
        or weights.category_embedding.shape
        != (100_000, 128)
        or weights.hidden_kernel.shape != (384, 64)
        or weights.output_kernel.shape[0] != 64
    ):
        raise ValueError(
            "unexpected official behavior checkpoint shapes"
        )
    return weights


def official_behavior_logits(
    user_histories: list[np.ndarray],
    category_portraits: np.ndarray,
    weights: OfficialBehaviorWeights,
) -> np.ndarray:
    batch = len(user_histories)
    if category_portraits.shape != (batch, 10):
        raise ValueError(
            "category portraits must be batch by 10"
        )
    sequence = np.zeros((batch, 64), dtype=int)
    for row, history in enumerate(user_histories):
        values = np.asarray(history, dtype=int)[-64:]
        sequence[row, -values.size :] = values
    if (
        (sequence < 0).any()
        or sequence.max()
        >= weights.sequence_embedding.shape[0]
        or (category_portraits < 0).any()
        or category_portraits.max()
        >= weights.category_embedding.shape[0]
    ):
        raise ValueError(
            "RL4RS categorical ID exceeds checkpoint embedding"
        )
    first_sequence = weights.sequence_embedding[
        sequence
    ].mean(axis=1)
    second_sequence = np.repeat(
        weights.sequence_embedding[0][None, :],
        batch,
        axis=0,
    )
    category = weights.category_embedding[
        category_portraits
    ].mean(axis=1)
    features = np.column_stack(
        [
            first_sequence,
            second_sequence,
            category,
        ]
    )
    hidden = np.maximum(
        features @ weights.hidden_kernel
        + weights.hidden_bias,
        0.0,
    )
    return (
        hidden @ weights.output_kernel
        + weights.output_bias
    )


def masked_behavior_step_probabilities(
    logits: np.ndarray,
    slates: np.ndarray,
    item_info: RL4RSItemInfo,
) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    slates = np.asarray(slates, dtype=int)
    if (
        slates.ndim != 2
        or slates.shape[1] != RL4RS_SLATE_SIZE
        or logits.shape[0] != slates.shape[0]
        or logits.shape[1] <= item_info.item_ids.max()
    ):
        raise ValueError(
            "behavior logits and slates do not align"
        )
    candidates = layer_candidates(item_info)
    special_ids = item_info.item_ids[
        item_info.special == 2
    ]
    probabilities = np.empty(
        slates.shape,
        dtype=float,
    )
    for position in range(RL4RS_SLATE_SIZE):
        available = candidates[position // 3]
        available_logits = logits[:, available].copy()
        if position:
            selected = slates[:, :position]
            duplicate = np.any(
                selected[:, :, None]
                == available[None, None, :],
                axis=1,
            )
            available_logits[duplicate] = -np.inf
            if special_ids.size:
                special_selected = np.any(
                    np.isin(selected, special_ids),
                    axis=1,
                )
                special_candidate = np.isin(
                    available,
                    special_ids,
                )
                available_logits[
                    special_selected[:, None]
                    & special_candidate[None, :]
                ] = -np.inf
        local_index = {
            int(item): index
            for index, item in enumerate(available)
        }
        try:
            action_index = np.asarray(
                [
                    local_index[int(action)]
                    for action in slates[:, position]
                ]
            )
        except KeyError as error:
            raise ValueError(
                "logged action violates official location mask"
            ) from error
        selected_logit = available_logits[
            np.arange(slates.shape[0]),
            action_index,
        ]
        denominator = logsumexp(
            available_logits,
            axis=1,
        )
        probabilities[:, position] = np.exp(
            selected_logit - denominator
        )
    if (
        not np.isfinite(probabilities).all()
        or (probabilities <= 0.0).any()
        or (probabilities > 1.0).any()
    ):
        raise ValueError(
            "checkpoint reconstruction produced invalid probabilities"
        )
    return probabilities


def official_layer_step_probabilities(
    logits: np.ndarray,
    slates: np.ndarray,
) -> np.ndarray:
    """Reproduce the released ``behavior_model.action_probs``.

    The official code renormalizes the checkpoint softmax within
    output slices 1:40, 40:148 and 148:end. It does not apply the
    later environment duplicate/special-item masks.
    """
    logits = np.asarray(logits, dtype=float)
    slates = np.asarray(slates, dtype=int)
    if (
        slates.ndim != 2
        or slates.shape[1] != RL4RS_SLATE_SIZE
        or logits.shape[0] != slates.shape[0]
        or logits.shape[1] <= 148
    ):
        raise ValueError(
            "behavior logits and slates do not align"
        )
    slices = (
        (1, 40),
        (40, 148),
        (148, logits.shape[1]),
    )
    probabilities = np.empty(slates.shape, dtype=float)
    for position in range(RL4RS_SLATE_SIZE):
        start, end = slices[position // 3]
        actions = slates[:, position]
        if (actions < start).any() or (actions >= end).any():
            raise ValueError(
                "logged action falls outside official layer slice"
            )
        layer_logits = logits[:, start:end]
        selected = layer_logits[
            np.arange(slates.shape[0]),
            actions - start,
        ]
        probabilities[:, position] = np.exp(
            selected - logsumexp(layer_logits, axis=1)
        )
    if (
        not np.isfinite(probabilities).all()
        or (probabilities <= 0.0).any()
        or (probabilities > 1.0).any()
    ):
        raise ValueError(
            "official checkpoint produced invalid probabilities"
        )
    return probabilities


def _parse_behavior_fields(
    line: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fields = line.rstrip("\n").split("@", 7)
    if len(fields) != 8:
        raise ValueError("invalid RL4RS raw row")
    slate = np.fromstring(
        fields[3],
        sep=",",
        dtype=int,
    )
    history = np.fromstring(
        fields[5],
        sep=",",
        dtype=int,
    )
    portrait = np.fromstring(
        fields[6],
        sep=",",
        dtype=float,
    )
    if slate.size != 9 or portrait.size < 10:
        raise ValueError(
            "invalid RL4RS behavior features"
        )
    return (
        slate,
        history,
        portrait[:10].astype(int),
    )


def reconstruct_official_propensities(
    raw_log: Path,
    item_info: RL4RSItemInfo,
    checkpoint: Path,
    output_path: Path,
    audit_path: Path,
    batch_size: int = 4_096,
) -> tuple[np.ndarray, dict]:
    weights = load_official_behavior_weights(checkpoint)
    chunks = []
    slate_batch: list[np.ndarray] = []
    history_batch: list[np.ndarray] = []
    portrait_batch: list[np.ndarray] = []
    rows = 0
    started = perf_counter()

    def flush() -> None:
        nonlocal rows
        if not slate_batch:
            return
        slates = np.stack(slate_batch)
        portraits = np.stack(portrait_batch)
        logits = official_behavior_logits(
            history_batch,
            portraits,
            weights,
        )
        chunks.append(
            official_layer_step_probabilities(
                logits,
                slates,
            ).astype(np.float32)
        )
        rows += len(slate_batch)
        slate_batch.clear()
        history_batch.clear()
        portrait_batch.clear()

    with Path(raw_log).open(encoding="utf-8") as handle:
        for line in handle:
            if not line or not line[0].isdigit():
                continue
            slate, history, portrait = (
                _parse_behavior_fields(line)
            )
            slate_batch.append(slate)
            history_batch.append(history)
            portrait_batch.append(portrait)
            if len(slate_batch) >= batch_size:
                flush()
    flush()
    probabilities = np.vstack(chunks)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        step_probabilities=probabilities,
    )
    audit = {
        "experiment": (
            "RL4RS official logged-policy propensity reconstruction"
        ),
        "rows": rows,
        "steps": 9,
        "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_keras_version": weights.keras_version,
        "checkpoint_output_actions": int(
            weights.output_bias.size
        ),
        "released_item_actions": int(
            item_info.item_ids.size
        ),
        "step_probability": {
            "minimum": float(probabilities.min()),
            "median": float(
                np.median(probabilities)
            ),
            "maximum": float(probabilities.max()),
        },
        "joint_log_probability": {
            "minimum": float(
                np.log(probabilities).sum(axis=1).min()
            ),
            "median": float(
                np.median(
                    np.log(probabilities).sum(axis=1)
                )
            ),
            "maximum": float(
                np.log(probabilities).sum(axis=1).max()
            ),
        },
        "runtime_seconds": perf_counter() - started,
        "probability_reconstruction": (
            "exactly reproduces released behavior_model.py layer "
            "normalization over output slices 1:40, 40:148, "
            "and 148:end; no replacement model was trained"
        ),
        "released_schema_incompatibility": (
            "the third official probability slice includes output "
            "indices through 381 while released item_info ends at "
            "283; historical logs also include duplicate/special "
            "mask violations, so later environment masks cannot be "
            "retroactively imposed without assigning zero "
            "probability to observed actions"
        ),
        "evidence_boundary": (
            "model-checkpoint reconstruction, not a known "
            "randomized assignment probability"
        ),
    }
    audit_path = Path(audit_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return probabilities, audit
