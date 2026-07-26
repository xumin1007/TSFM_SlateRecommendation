from __future__ import annotations

import math

import numpy as np


def perm_count(M: int, K: int) -> int:
    """Return P(M, K), the number of ordered K-slates from M items."""
    return math.perm(M, K)


def _to_local_indices(slate, candidates):
    candidate_positions = {
        int(item): position
        for position, item in enumerate(candidates)
    }
    return [
        candidate_positions[int(item)]
        for item in np.asarray(slate)
    ]


def _pl_probability(local_order, scores, temperature):
    logits = np.asarray(scores) / temperature
    remaining = list(range(len(logits)))
    probability = 1.0

    for selected_index in local_order:
        remaining_logits = logits[remaining]
        shifted = remaining_logits - remaining_logits.max()
        weights = np.exp(shifted)
        selected_position = remaining.index(selected_index)
        probability *= float(
            weights[selected_position] / weights.sum()
        )
        remaining.remove(selected_index)
    return probability


def slate_propensity(
    slate,
    context,
    K,
    epsilon,
    temperature,
) -> float:
    """Return the logger's probability for one complete ordered slate."""
    local_order = _to_local_indices(slate, context.R)
    if len(local_order) != K:
        raise ValueError("slate length must equal K")
    pl_probability = _pl_probability(
        local_order,
        context.scores,
        temperature,
    )
    uniform_probability = 1.0 / perm_count(len(context.R), K)
    return (
        (1.0 - epsilon) * pl_probability
        + epsilon * uniform_probability
    )


def sample_slate(
    context,
    K,
    epsilon,
    temperature,
    rng,
):
    """Sample once from the slate-level PL/uniform mixture."""
    candidate_count = len(context.R)
    if rng.random() < epsilon:
        local_order = list(
            rng.choice(
                candidate_count,
                size=K,
                replace=False,
            )
        )
    else:
        logits = np.asarray(context.scores) / temperature
        remaining = list(range(candidate_count))
        local_order = []
        for _ in range(K):
            remaining_logits = logits[remaining]
            shifted = remaining_logits - remaining_logits.max()
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum()
            selected_position = int(
                rng.choice(
                    len(remaining),
                    p=probabilities,
                )
            )
            local_order.append(remaining.pop(selected_position))

    slate = context.R[local_order]
    propensity = slate_propensity(
        slate,
        context,
        K,
        epsilon,
        temperature,
    )
    return slate, propensity
