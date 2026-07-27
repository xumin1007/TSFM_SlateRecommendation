# Local Policy Improvement and Local OPE Experiments

> Frozen on 2026-07-27 before inspecting local-policy results.

## Question

The experiment does not ask whether OPE works for arbitrary policies.
It asks whether a policy can be improved and evaluated inside a
controlled neighbourhood of the logging policy.

The reference paper is Liang and Vlassis, *Local Policy Improvement
for Recommender Systems* (arXiv:2212.11431v2). Its LPI objective is a
policy-learning objective, not an OPE estimator:

\[
\max_\pi\ J(\pi)-J(\mu)
-\beta\,E_x D_{\mathrm{KL}}(\pi(\cdot|x)\Vert\mu(\cdot|x)).
\]

The empirical policy update is an advantage-weighted cross-entropy.
The paper reports ranking metrics together with JS divergence. JS is
a distance diagnostic, not a causal value estimate.

## L1: RL4RS local-mixture path

Use the unchanged RL4RS test window and official checkpoint
probabilities. Four endpoints are fixed:

- Forecast-PL, temperatures 1 and 2;
- Interaction-PL, temperatures 1 and 2.

For each endpoint \(\nu\), construct two local policy paths:

1. slate mixture
   \(\pi_\alpha=(1-\alpha)\mu+\alpha\nu\);
2. step mixture, blending the nine conditional action
   distributions at every position.

The frozen grid is

\[
\alpha\in\{0,.001,.002,.005,.01,.02,.05,.1,.2,.5,1\}.
\]

The value estimand is the incremental page GMV
\(\Delta(\pi_\alpha,\mu)=V(\pi_\alpha)-V(\mu)\), not an unrelated
absolute value.

Estimators:

- paired delta IPS;
- paired delta SNIPS/Hájek.

Uncertainty uses the 20 active test days as clusters. Report a
cluster-sandwich interval and a 2,000-replicate day-cluster
bootstrap interval.

Required diagnostics:

- raw mean importance weight and \(|\bar w-1|\);
- ESS and ESS/N;
- maximum and 99.9% weight;
- non-zero weight fraction;
- empirical self-normalized KL, JS, total variation, and
  chi-square distance;
- 95% lower confidence bound for incremental value;
- minimum detectable positive gain, \(1.96\,SE\).

An RL4RS local policy passes the frozen *diagnostic gate* only when
all hold:

- ESS/N at least 20%;
- \(|\bar w-1|\le .05\);
- maximum weight at most 100;
- 99.9% weight at most 10;
- self-normalized JS at most .02;
- self-normalized total variation at most .10.

A conditional positive-LCB flag additionally requires both delta IPS
and delta SNIPS to have positive day-cluster and bootstrap lower
bounds. The flag is not a causal improvement claim because the
RL4RS propensities are checkpoint reconstructions. These thresholds
are engineering diagnostics, not universal theorems.

## L2: simulator LPI truth check

Use an independent RL4RS-calibrated structural simulator:

- \(M=10,\ K=3,\ \gamma_0=.5,\ \epsilon=.10\);
- 20 repetitions;
- 2,000 independent policy-training records;
- 3,000 evaluation records;
- 10,000 independent rollout contexts.

Fit the observable slate reward surrogate on the independent
training log. Enumerate all \(P(10,3)=720\) slates. Define a
paper-style exponential tilt:

\[
\pi_\beta(S|x)
\propto
\mu(S|x)\exp\!\left(
\frac{\widehat Q(x,S)-E_\mu\widehat Q(x,S)}
{\beta\,\operatorname{sd}_\mu(\widehat Q(x,S))}
\right),
\]

with \(\beta\in\{.25,.5,1,2,5,10\}\). Larger beta means a more local
policy.

Compare paired delta IPS, delta SNIPS, and past-trained delta DR.
For every beta report true rollout gain, bias, RMSE, coverage, ESS,
mean/max weights, exact KL/JS/TV, and the estimated penalized LPI
objective.

## Interpretation boundary

Passing distance/overlap gates is necessary but not sufficient for a
real improvement claim. The official RL4RS propensities remain
checkpoint reconstructions rather than known randomized assignment
probabilities. Simulator validity remains simulator-internal.
