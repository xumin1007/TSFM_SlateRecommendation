# V1 OPE Estimators and Null-Test Plan

> Date: 2026-07-26
>
> Scope: simulator and OBD-compatible scalar IPS, SNIPS, and
> cross-fitted DR. This plan does not add new estimators.

## Goal

Implement one estimator library that consumes logged rewards, logging
propensities, and target-policy probabilities. Use it first for the
simulator `pi=mu` null test, then reuse the same arithmetic for OBD.

## Frozen choices

| Choice | Value |
|---|---:|
| Cross-fitting folds | 5 |
| Fold assignment seed | 12345 |
| Ridge penalty | `1e-6` |
| Stochastic-policy integration | 128 policy samples/context |
| Confidence level | 95% |
| CI method | normal approximation from influence scores |
| Weight clipping | none |
| `pi=mu` logged sample | 4,000 requests |
| `pi=mu` rollout sample | 4,000 shared contexts |
| Null-test gate | absolute error no larger than `1.96 * sqrt(SE_ope^2 + SE_rollout^2)` |

Monte Carlo integration is unnecessary for a deterministic target:
repeated samples collapse to the same slate. For a stochastic target,
the 128-sample approximation and its use must be reported.

## Public interface

`src/slatesim/ope.py` provides:

- `importance_weights(records, target_policy)`;
- `weight_diagnostics(weights)`;
- `ips(records, target_policy)`;
- `snips(records, target_policy)`;
- `dr_from_predictions(records, target_policy, q_logged, q_target)`;
- `cross_fitted_dr(records, target_policy, ...)`.

Each estimator returns an immutable `OPEEstimate` containing the point
estimate, standard error, confidence interval, sample size, and weight
diagnostics.

## Observable reward-model features

The default reward model uses only policy-visible values:

- the logger/forecast score at each displayed position;
- position indicators;
- score sum, mean, standard deviation, minimum, and maximum;
- pairwise score products.

It does not use true demand, true preference, true interaction, or
outcome noise. A caller may supply another public feature function.

## Vertical TDD slices

1. `pi=mu` weights are exactly one and IPS equals logged mean reward.
2. SNIPS matches its defining weighted ratio and exposes ESS/quantiles.
3. DR matches the supplied-prediction formula exactly.
4. Cross-fitted DR is reproducible and never trains on its held-out fold.
5. Simulator `pi=mu` repeated-sample null test recovers independent
   logging-policy rollout within its pre-declared uncertainty.
6. Invalid/non-finite/zero logging propensities fail explicitly.

## Validation and failure policy

- No propensity floor and no hidden clipping.
- Unsupported or malformed inputs raise a clear exception.
- The null test uses independently generated logged samples and rollout
  contexts.
- A failed null test is retained as a plan-validation failure; sample
  size, tolerance, fold count, and model-integration count are not
  changed after viewing the result.

## Deferred

- Bootstrap confidence intervals;
- estimator selection;
- Switch-DR, MIPS, PI, MR, and clipping sensitivity;
- OBD parsing and policy mapping (next plan; estimator arithmetic is
  reused unchanged).
