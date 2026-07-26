from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ope import OPEEstimate, cross_fitted_dr, ips
from ..policies import LoggingPolicy


@dataclass(frozen=True)
class OPENullReport:
    rollout_value: float
    rollout_standard_error: float
    ips: OPEEstimate
    dr: OPEEstimate
    checks: dict[str, bool]

    @property
    def all_passed(self) -> bool:
        return all(self.checks.values())

    @property
    def failures(self) -> list[str]:
        return [
            name
            for name, passed in self.checks.items()
            if not passed
        ]


def _inside_combined_interval(
    estimate: OPEEstimate,
    reference: float,
    reference_standard_error: float,
) -> bool:
    combined_standard_error = np.sqrt(
        estimate.standard_error**2
        + reference_standard_error**2
    )
    return bool(
        abs(estimate.value - reference)
        <= 1.96 * combined_standard_error
    )


def run_pi_equals_mu_null_test(
    environment,
) -> OPENullReport:
    n = environment.config.n_mc
    if n != 4000:
        raise ValueError(
            "the frozen pi=mu gate requires n_mc=4000"
        )
    target = LoggingPolicy(
        environment.config,
        environment.K,
    )
    contexts = environment.make_eval_contexts(
        n=n,
        seed_stream="ope-null-rollout",
    )
    rollout_value, rollout_standard_error = (
        environment.rollout(
            target,
            contexts,
            seed_stream="ope-null-target",
        )
    )
    records = environment.generate_dataset(
        n=n,
        seed_stream="ope-null-log",
    )
    ips_estimate = ips(records, target)
    dr_estimate = cross_fitted_dr(
        records,
        target,
    )
    return OPENullReport(
        rollout_value=rollout_value,
        rollout_standard_error=(
            rollout_standard_error
        ),
        ips=ips_estimate,
        dr=dr_estimate,
        checks={
            "ips_recovers_logging_value": (
                _inside_combined_interval(
                    ips_estimate,
                    rollout_value,
                    rollout_standard_error,
                )
            ),
            "dr_recovers_logging_value": (
                _inside_combined_interval(
                    dr_estimate,
                    rollout_value,
                    rollout_standard_error,
                )
            ),
        },
    )
