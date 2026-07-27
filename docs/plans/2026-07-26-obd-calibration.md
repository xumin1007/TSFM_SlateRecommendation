# V1 Open Bandit Dataset External Calibration Plan

> Date: 2026-07-26
>
> Evidence boundary: this is a real one-step contextual-bandit
> calibration of estimator arithmetic. It is not evidence that
> ordered-slate OPE is unbiased.

## Data and primary policy pair

- Source: official ZOZO Open Bandit Dataset full release.
- Campaigns: `all`, `men`, and `women`.
- Behavior policy: Bernoulli Thompson Sampling (`bts`).
- Target policy: uniform random.
- Reward: observed click.
- Target probability: `1 / n_actions`, audited against the random
  policy files and action ranges.
- On-policy reference: the corresponding full random-policy log.

The official ZIP URL, byte size, SHA-256 digest, extraction inventory,
and download date are recorded by the data audit.

## Frozen statistical protocol

| Choice | Value |
|---|---:|
| Repetitions per campaign | 100 |
| BTS rows per repetition | 50,000 |
| Sampling | without replacement inside each repetition |
| Repetition seed | 12345 |
| Cross-fitting folds | 5 |
| Ridge penalty | `1e-6` |
| Confidence level | 95% |
| Weight clipping | none |

The on-policy reference uses every available row in the matching
random-policy campaign. Its standard error is retained. Coverage checks
whether the 95% interval for the OPE-minus-reference difference,
using `sqrt(SE_ope^2 + SE_reference^2)`, contains zero.

## Estimators

- IPS;
- SNIPS;
- cross-fitted DR.

All three use the same array-level arithmetic as the simulator
estimators. The DR reward model uses only action and position one-hot
features. The uniform target expectation is integrated exactly by
averaging the action coefficients; there is no target-policy Monte
Carlo error.

## Outputs

- `artifacts/v1/data_audits/obd.json`;
- `artifacts/v1/tables/table6_obd_calibration.csv`;
- per-repetition estimates used to compute bias, RMSE, coverage, mean
  interval width, ESS, and failure rate.

## Validation

1. Required columns and finite propensities.
2. Action ranges and random-policy probability audit.
3. No reward values outside `{0, 1}`.
4. No propensity clipping.
5. The same estimator formulas pass synthetic and simulator null tests.
6. Results remain labeled as scalar OPE calibration.
