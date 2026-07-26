from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import itertools
import math

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class InteractionSurrogate:
    intercept: float
    base_coefficient: float
    price_coefficient: float
    pair_coefficient: float
    oof_rmse: float
    n_records: int

    @property
    def interaction_strength(self) -> float:
        denominator = max(
            abs(self.base_coefficient),
            1e-8,
        )
        return self.pair_coefficient / denominator


def _policy_scores(context) -> np.ndarray:
    return np.asarray(
        (
            context.scores
            if context.policy_scores is None
            else context.policy_scores
        ),
        dtype=float,
    )


def public_relation_matrix(
    world,
    candidates,
) -> np.ndarray:
    candidates = np.asarray(candidates, dtype=int)
    categories = world.item_category[candidates]
    same = categories[:, None] == categories[None, :]
    complement = world.category_complement[
        categories[:, None],
        categories[None, :],
    ]
    return np.where(
        same,
        -1.0,
        complement.astype(float),
    )


@lru_cache(maxsize=32)
def enumerate_local_slates(
    M: int,
    K: int,
) -> np.ndarray:
    if K < 1 or M < K:
        raise ValueError("require M >= K >= 1")
    slates = np.fromiter(
        (
            item
            for slate in itertools.permutations(
                range(M),
                K,
            )
            for item in slate
        ),
        dtype=np.int32,
        count=math.perm(M, K) * K,
    )
    return slates.reshape(-1, K)


def _slate_feature_matrix(
    world,
    context,
    local_slates: np.ndarray,
    examination: np.ndarray,
) -> np.ndarray:
    scores = _policy_scores(context)
    item_ids = context.R[local_slates]
    base = (
        scores[local_slates] * examination
    ).sum(axis=1)
    price = (
        np.log(world.prices[item_ids])
        * examination
    ).sum(axis=1)
    relation = public_relation_matrix(
        world,
        context.R,
    )
    pair = np.zeros(
        local_slates.shape[0],
        dtype=float,
    )
    for left in range(local_slates.shape[1]):
        for right in range(
            left + 1,
            local_slates.shape[1],
        ):
            pair += relation[
                local_slates[:, left],
                local_slates[:, right],
            ]
    return np.column_stack([base, price, pair])


def interaction_slate_features(
    world,
    context,
    slate,
    rho_pos: float,
) -> np.ndarray:
    slate = np.asarray(slate, dtype=int)
    local = {
        int(item): index
        for index, item in enumerate(context.R)
    }
    try:
        local_slate = np.asarray(
            [local[int(item)] for item in slate],
            dtype=int,
        )
    except KeyError as error:
        raise ValueError(
            "slate contains item outside candidate set"
        ) from error
    matrix = _slate_feature_matrix(
        world,
        context,
        local_slate[None, :],
        rho_pos ** np.arange(slate.size),
    )
    return matrix[0]


def _ridge_coefficients(
    features: np.ndarray,
    rewards: np.ndarray,
    penalty: float,
) -> np.ndarray:
    design = np.column_stack(
        [
            np.ones(features.shape[0]),
            features,
        ]
    )
    regularizer = np.eye(
        design.shape[1],
        dtype=float,
    ) * penalty
    regularizer[0, 0] = 0.0
    return np.linalg.solve(
        design.T @ design + regularizer,
        design.T @ rewards,
    )


def fit_interaction_surrogate(
    world,
    records,
    K: int,
    rho_pos: float,
    n_folds: int = 5,
    fold_seed: int = 12345,
    ridge_penalty: float = 1e-6,
) -> InteractionSurrogate:
    n = len(records)
    if n < n_folds or n_folds < 2:
        raise ValueError(
            "interaction fitting requires valid folds"
        )
    features = np.stack(
        [
            interaction_slate_features(
                world,
                record.ctx,
                record.slate,
                rho_pos,
            )
            for record in records
        ]
    )
    rewards = np.asarray(
        [record.reward for record in records],
        dtype=float,
    )
    rng = np.random.default_rng(fold_seed)
    permutation = rng.permutation(n)
    folds = np.empty(n, dtype=int)
    folds[permutation] = np.arange(n) % n_folds
    oof = np.empty(n, dtype=float)
    for fold in range(n_folds):
        held_out = folds == fold
        coefficients = _ridge_coefficients(
            features[~held_out],
            rewards[~held_out],
            ridge_penalty,
        )
        oof[held_out] = (
            coefficients[0]
            + features[held_out]
            @ coefficients[1:]
        )
    coefficients = _ridge_coefficients(
        features,
        rewards,
        ridge_penalty,
    )
    return InteractionSurrogate(
        intercept=float(coefficients[0]),
        base_coefficient=float(coefficients[1]),
        price_coefficient=float(coefficients[2]),
        pair_coefficient=float(coefficients[3]),
        oof_rmse=float(
            np.sqrt(np.mean((oof - rewards) ** 2))
        ),
        n_records=n,
    )


class LearnedInteractionPolicy:
    def __init__(
        self,
        world,
        K: int,
        surrogate: InteractionSurrogate,
        rho_pos: float,
    ):
        self.world = world
        self.K = K
        self.surrogate = surrogate
        self.examination = (
            rho_pos ** np.arange(K)
        )
        self._cache_key = None
        self._local_slates = None
        self._price_feature = None
        self._pair_feature = None

    def sample(self, context, rng=None):
        key = tuple(
            np.asarray(context.R, dtype=int).tolist()
        )
        if key != self._cache_key:
            local_slates = enumerate_local_slates(
                len(context.R),
                self.K,
            )
            item_ids = context.R[local_slates]
            relation = public_relation_matrix(
                self.world,
                context.R,
            )
            pair = np.zeros(
                local_slates.shape[0],
                dtype=float,
            )
            for left in range(self.K):
                for right in range(left + 1, self.K):
                    pair += relation[
                        local_slates[:, left],
                        local_slates[:, right],
                    ]
            self._cache_key = key
            self._local_slates = local_slates
            self._price_feature = (
                np.log(self.world.prices[item_ids])
                * self.examination
            ).sum(axis=1)
            self._pair_feature = pair
        local_slates = self._local_slates
        base_feature = (
            _policy_scores(context)[local_slates]
            * self.examination
        ).sum(axis=1)
        objective = (
            self.surrogate.intercept
            + self.surrogate.base_coefficient
            * base_feature
            + self.surrogate.price_coefficient
            * self._price_feature
            + self.surrogate.pair_coefficient
            * self._pair_feature
        )
        return context.R[
            local_slates[int(np.argmax(objective))]
        ]

    def log_probability(self, slate, context):
        if np.array_equal(
            np.asarray(slate),
            self.sample(context),
        ):
            return 0.0
        return -np.inf


class OracleInteractionPolicy:
    def __init__(
        self,
        world,
        K: int,
        gamma0: float,
        rho_pos: float,
        click_intercept: float = -4.0,
        response_temperature: float = 1.0,
        lambda_u: float = 0.5,
        tau_buy: float = 1.0,
        reward_regime: str = "gmv",
    ):
        self.world = world
        self.K = K
        self.gamma0 = gamma0
        self.examination = (
            rho_pos ** np.arange(K)
        )
        self.click_intercept = click_intercept
        self.response_temperature = (
            response_temperature
        )
        self.lambda_u = lambda_u
        self.tau_buy = tau_buy
        self.reward_regime = reward_regime
        self._cache_key = None
        self._local_slates = None
        self._gamma = None

    def sample(self, context, rng=None):
        key = tuple(
            np.asarray(context.R, dtype=int).tolist()
        )
        if key != self._cache_key:
            local_slates = enumerate_local_slates(
                len(context.R),
                self.K,
            )
            relation = public_relation_matrix(
                self.world,
                context.R,
            )
            gamma = np.zeros(
                local_slates.shape,
                dtype=float,
            )
            if self.K > 1:
                for position in range(self.K):
                    for other in range(self.K):
                        if other == position:
                            continue
                        gamma[:, position] += relation[
                            local_slates[:, position],
                            local_slates[:, other],
                        ]
                gamma *= self.gamma0 / (self.K - 1)
            self._cache_key = key
            self._local_slates = local_slates
            self._gamma = gamma
        local_slates = self._local_slates
        scores = _policy_scores(context)[local_slates]
        utilities = (
            scores
            + self._gamma
            + self.click_intercept
        ) / self.response_temperature
        click_probability = (
            expit(utilities) * self.examination
        )
        if self.reward_regime == "click":
            objective = click_probability.sum(axis=1)
        elif self.reward_regime == "gmv":
            prices = self.world.prices[
                context.R[local_slates]
            ]
            purchase_probability = (
                click_probability
                * expit(
                    utilities
                    - self.lambda_u
                    * np.log(prices)
                    - self.tau_buy
                )
            )
            objective = (
                prices * purchase_probability
            ).sum(axis=1)
        else:
            raise ValueError(
                f"unknown reward regime: "
                f"{self.reward_regime}"
            )
        return context.R[
            local_slates[int(np.argmax(objective))]
        ]

    def log_probability(self, slate, context):
        if np.array_equal(
            np.asarray(slate),
            self.sample(context),
        ):
            return 0.0
        return -np.inf


class SequentialScorePolicy:
    def __init__(
        self,
        K: int,
        temperature: float = 1.0,
        world=None,
        interaction_strength: float = 0.0,
    ):
        if temperature <= 0.0:
            raise ValueError(
                "temperature must be positive"
            )
        self.K = K
        self.temperature = temperature
        self.world = world
        self.interaction_strength = (
            interaction_strength
        )

    def _logits(
        self,
        context,
        remaining: list[int],
        selected: list[int],
    ) -> np.ndarray:
        scores = _policy_scores(context)
        logits = scores[remaining].copy()
        if (
            self.world is not None
            and selected
            and self.interaction_strength != 0.0
            and self.K > 1
        ):
            relation = public_relation_matrix(
                self.world,
                context.R,
            )
            logits += (
                self.interaction_strength
                / (self.K - 1)
                * relation[
                    np.asarray(remaining)[:, None],
                    np.asarray(selected)[None, :],
                ].sum(axis=1)
            )
        return logits / self.temperature

    @staticmethod
    def _probabilities(
        logits: np.ndarray,
    ) -> np.ndarray:
        shifted = logits - logits.max()
        weights = np.exp(shifted)
        return weights / weights.sum()

    def sample(self, context, rng):
        remaining = list(range(len(context.R)))
        selected = []
        for _ in range(self.K):
            probabilities = self._probabilities(
                self._logits(
                    context,
                    remaining,
                    selected,
                )
            )
            offset = int(
                rng.choice(
                    len(remaining),
                    p=probabilities,
                )
            )
            selected.append(remaining.pop(offset))
        return context.R[np.asarray(selected)]

    def log_probability(self, slate, context):
        slate = np.asarray(slate, dtype=int)
        if (
            slate.shape != (self.K,)
            or np.unique(slate).size != self.K
        ):
            return -np.inf
        local = {
            int(item): index
            for index, item in enumerate(context.R)
        }
        remaining = list(range(len(context.R)))
        selected = []
        log_probability = 0.0
        for item in slate:
            local_item = local.get(int(item))
            if (
                local_item is None
                or local_item not in remaining
            ):
                return -np.inf
            logits = self._logits(
                context,
                remaining,
                selected,
            )
            probabilities = self._probabilities(logits)
            offset = remaining.index(local_item)
            log_probability += float(
                np.log(probabilities[offset])
            )
            selected.append(
                remaining.pop(offset)
            )
        return log_probability
