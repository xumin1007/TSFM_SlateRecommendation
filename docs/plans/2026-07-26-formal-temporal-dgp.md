# V1 Formal Temporal Demand DGP and E2/E3 Plan

> Historical plan: the CGPZ calibration and bridge below were
> superseded by `2026-07-26-rl4rs-v1-redesign.md`. The current
> structural DGP retains the same five mechanisms but is calibrated to
> pre-test RL4RS response statistics.

> Date: 2026-07-26
>
> Status: frozen before any formal E2/E3 reward result is run.
>
> Evidence boundary: simulator-internal policy value, plus a CGPZ
> semi-synthetic bridge. Neither is real deployment uplift.

## CGPZ calibration targets

The first 70 CGPZ weeks provide the following empirical anchors:

| Statistic | CGPZ training value |
|---|---:|
| SKU mean-sales log mean / SD | 3.603 / 1.194 |
| SKU mean-sales median | 37.29 |
| SKU mean-sales range | 6.14–901.60 |
| Overall zero fraction | 0.000 |
| SKU lag-1 autocorrelation median | 0.375 |
| SKU lag-4 autocorrelation median | 0.164 |
| Main-page / non-main-page mean-sales ratio | 2.264 |
| Price log mean / SD | 3.387 / 0.872 |
| Within-functionality residual correlation mean | 0.048 |

CGPZ has no training-window zeros, but Appendix A requires an
intermittent long-tail mechanism. The main DGP therefore freezes a
small 3% average inactive-state probability and treats 0–10% as the
Level-2 coverage interval. This is a deliberate mechanism extension,
not a claim that CGPZ itself is zero-inflated.

## Formal temporal DGP

The simulated panel has 200 items, 1,000 users, 20 categories, 100
retained weekly periods, and a 52-week burn-in. Item base log demand
and prices use the CGPZ log-location and log-scale above.

The stable implementation writes the Appendix-A recursion as a
mean-reverting deviation around item base demand:

\[
\ell_{i,t}
=a_i+\rho_d(\ell_{i,t-1}-a_i)
+A_{c_i}\sin(2\pi t/52+\varphi_{c_i})
+\beta_{\rm promo}r_{i,t}
+\kappa_{c_i,t}+\eta_{i,t}.
\]

Frozen values:

| Parameter | Value |
|---|---:|
| Demand AR coefficient \(\rho_d\) | 0.45 |
| Category-shock AR coefficient | 0.50 |
| Category-shock innovation SD | 0.12 |
| Item innovation SD | 0.30 |
| Seasonal amplitude range | 0.10–0.30 |
| Promotion probability | 0.10 |
| Promotion log uplift | \(\log 2\) |
| Mean inactive-state probability | 0.03 |
| Inactive-state item heterogeneity | logit SD 0.75 |

Calibration passes when the simulated summaries cover the declared
CGPZ anchors or intervals for scale, long tail, zero fraction, lag-1
and lag-4 autocorrelation, promotion uplift, and within-category
common movement. A failed target is reported; parameters are not
retuned after observing policy rewards.

## Preference and response calibration

- The user–item inner product is divided by
  `sqrt(latent_dim)`.
- Main response parameters are `alpha=0.35`, `beta=1.0`,
  click intercept `-4.0`, and response temperature `1.0`.
- Position examination is `[1.0, 0.7, 0.49]`.
- Purchase uses price sensitivity `0.5` and threshold `1.0`.
- Main reward is simulator-internal GMV; click count is a diagnostic.
- Level-2 gates require overall per-slot CTR in 2–25%, strictly
  decreasing position CTR, purchase rate below click rate, and fewer
  than 5% of pre-examination click probabilities outside
  `[0.01, 0.99]`.

Calibration history: the initial intercept `-2.8` produced a 34.96%
average per-slot CTR and failed the frozen 25% ceiling. Before any
formal E2/E3 run, only the global intercept was moved to `-4.0`;
the DGP, policy, and interaction parameters were unchanged. The
resulting calibration CTR was 18.95%.

The bridge-validity sensitivity grid is:

- demand coupling `alpha` in `{0.20, 0.35, 0.50}`;
- response temperature in `{0.75, 1.00, 1.25}`.

## Forecast inputs

The structural-DGP sensitivity uses three frozen prediction ladders:
oracle demand, and log-noise levels calibrated to the CGPZ native
Chronos and history-only random-forest WMAPE values. These are
simulator prediction-error controls, not reruns of those models.

The primary CGPZ semi-synthetic bridge uses the actual stored
out-of-sample forecasts from E1, all 44 SKUs, and the actual test-week
sales as demand input. No SKU is duplicated.

## Interaction-aware policies

The deployable learner observes forecast-derived item scores, item
categories, the declared public category-complement graph, positions,
prices, logged slates, and logged GMV. It does not observe true demand,
user preference, the true interaction strength, or expected reward.

For every environment cell it cross-fits a ridge reward surrogate with
base-score, price, position, and public pair-relation features. The
learned pair coefficient is frozen before evaluation. Its deterministic
policy exactly maximizes that observable surrogate over the candidate
set. `InteractionAware-Oracle` uses the same forecast score and price,
substitutes the true interaction strength inside the declared response
function, and exactly maximizes predicted GMV. It is a non-deployable
interaction-information upper comparison. `oracle_M` exactly
maximizes simulator expected reward and carries an exact-enumeration
certificate.

## E2 protocol

Main structural grid, with `K=3`:

- `gamma0` in `{0, 0.25, 0.5, 1.0}`;
- `M` in `{20, 50}`;
- logger exploration in `{0.10, 0.20}`;
- seeds `{101, 202, 303}`;
- 200 shared conditional-mean rollout contexts per seed and cell,
  formed as two users for each of 100 weeks.

The CGPZ bridge uses all 44 items, 30 test weeks, 20 users per week,
and the same three seeds. Main decision policies are deterministic.
Every row reports value, standard error, logger uplift, exact
regret-to-`oracle_M`, learned advantage \(A\), and interaction change
\(I\). The conditional-mean rollout removes outcome Monte Carlo noise
but retains request/context variation.

Compute history: before any structural-grid reward was run, a
single-oracle timing benchmark showed that 600 contexts across the
full exact-surrogate grid would exceed the local compute window. The
structural count was reduced from 600 to 200. The already-frozen CGPZ
bridge remains 600 contexts per seed.

## E3 protocol

E3 uses stochastic, exactly normalized target policies:

- logger null target;
- sequential PL Top-K score target;
- sequential interaction-aware target.

The frozen main cell is `M=20`, `K=3`, `gamma0=0.5`,
`epsilon=0.10`. The overlap pressure cell changes only to `M=50`,
`epsilon=0.01`. For each cell:

- 30 independent repetitions;
- 3,000 logged slates per repetition;
- 20,000 conditional-mean rollout contexts for the reference;
- IPS, SNIPS, and 5-fold cross-fitted DR;
- ridge penalty `1e-6`;
- 8 target-policy samples per context for DR integration;
- no propensity or weight clipping.

Coverage compares the OPE/reference difference using their combined
standard errors. Its exact binomial 95% interval must contain 0.95 to
pass. Failed coverage, low ESS, or non-finite estimates remain in
Table 3 and are not repaired after inspection.

Compute history: the first timing-only E3 attempt used 32 DR
target-policy samples and took about 30 seconds per repetition. It was
stopped after two repetitions, before any aggregate coverage result
existed. The integration count was reduced to 8; all repetition,
log-size, rollout-reference, fold, and no-clipping choices remain
unchanged.

## Outputs

- `artifacts/v1/data_audits/formal_dgp.json`;
- `artifacts/v1/tables/table2_simulator_policy_value.csv`;
- `artifacts/v1/tables/table3_simulator_ope.csv`;
- per-seed, calibration, bridge-sensitivity, rank-correlation, weight,
  and coverage diagnostics under `artifacts/v1/`.
