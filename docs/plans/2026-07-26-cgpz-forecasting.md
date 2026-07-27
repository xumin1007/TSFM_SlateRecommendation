# V1 CGPZ Forecasting and Data-Audit Plan

> Historical plan: CGPZ was removed from the V1 main experiment on
> 2026-07-26. Current prediction and slate experiments use RL4RS-Slate;
> see `2026-07-26-rl4rs-v1-redesign.md`.

> Date: 2026-07-26
>
> Role: real retail demand-prediction anchor and calibration input.
> CGPZ does not identify real slate policy value.

## Data

- Official raw CSV from `demandprediction.github.io`.
- 44 SKUs, 100 weekly observations per SKU.
- Primary split: weeks 1-70 train, weeks 71-100 test.
- Validation for Chronos point-quantile selection: weeks 1-40
  context, weeks 41-70 validation.
- Raw data drive the experiment; the processed CSV is retained only
  for field/preprocessing audit.
- Raw and processed SHA-256 digests are recorded.

## Frozen model roster

### History-only lane

1. Last value.
2. Seasonal naive with a 4-week period.
3. Four-week moving average.
4. Per-SKU damped-trend ETS.
5. Global random forest using SKU, time, lag 1/2/4, and rolling-4
   target features.
6. Zero-shot `autogluon/chronos-2-small`, cross-learning disabled.

### Native future-known lane

1. Global random forest with the history-only features plus listed
   price and main-page status.
2. Zero-shot `autogluon/chronos-2-small` with listed price as the
   future-known covariate, cross-learning disabled.

Price and main-page status are treated as known only in the explicitly
labeled native lane. They never enter history-only models.
The frozen inference package is `chronos-forecasting==2.3.1`, the
current stable release when this experiment began.

## Frozen forecast rules

- Horizon: 30 weeks.
- Tree forecasts are recursive; lag features are updated only with
  prior predictions after the cutoff.
- Every model's point forecast is clipped at zero.
- Chronos quantile grid:
  `0.01, 0.05, 0.10, ..., 0.90, 0.95, 0.99`.
- Chronos point quantile is selected only on weeks 41-70, separately
  by lane, maximizing validation R-squared.
- No test-window hyperparameter selection.
- Fine-tuning is optional in V1 and is not run unless local compute
  supports it without changing the frozen zero-shot comparison.

## Metrics and uncertainty

- WMAPE, R-squared, MAE, and wall-clock runtime.
- Per-SKU WMAPE, R-squared, and MAE.
- Volume tertiles defined from training-period mean sales.
- Paired across-SKU bootstrap intervals for metric differences:
  2,000 resamples, seed 12345.
- Zero/nonzero demand diagnostics.

## Outputs

- `artifacts/v1/data_audits/cgpz.json`;
- `artifacts/v1/forecasts/cgpz_test_forecasts.csv`;
- `artifacts/v1/tables/table1_cgpz_prediction.csv`;
- per-SKU and bootstrap diagnostics.

## Acceptance rules

1. Exactly 44 SKUs and 100 ordered weeks each.
2. The 70/30 split is identical for every model.
3. No future-known covariate appears in the history-only lane.
4. Chronos model ID, package version, model revision, device, and
   selected validation quantile are recorded.
5. A TSFM failure is reported as a failure; it is not replaced after
   looking at test metrics.
