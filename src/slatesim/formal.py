from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from .config import SimConfig, rng_for
from .demand import (
    TemporalDemandConfig,
    level2_demand_checks,
    simulate_temporal_demand,
    temporal_demand_summary,
)
from .validation.level2 import run_response_calibration
from .world import generate_world


CGPZ_CALIBRATION_TARGETS = {
    "item_mean_log_mean": 3.6032697701768943,
    "item_mean_log_sd": 1.1942824971614399,
    "item_mean_median": 37.292857142857144,
    "item_mean_range": [
        6.142857142857143,
        901.6,
    ],
    "zero_fraction": 0.0,
    "median_lag1_autocorrelation": (
        0.375204426350768
    ),
    "median_lag4_autocorrelation": (
        0.1638415594942082
    ),
    "main_page_sales_ratio": (
        2.2640876179115637
    ),
    "price_log_mean": 3.3872518444290876,
    "price_log_sd": 0.8722292873536105,
    "within_category_correlation": (
        0.04765022967497648
    ),
}


def formal_sim_config(
    master_seed: int = 12345,
    alpha: float = 0.35,
    response_temperature: float = 1.0,
    epsilon: float = 0.10,
) -> SimConfig:
    return SimConfig(
        item_base_logmean=(
            CGPZ_CALIBRATION_TARGETS[
                "item_mean_log_mean"
            ]
        ),
        item_base_logsd=(
            CGPZ_CALIBRATION_TARGETS[
                "item_mean_log_sd"
            ]
        ),
        price_logmean=(
            CGPZ_CALIBRATION_TARGETS[
                "price_log_mean"
            ]
        ),
        price_logsd=(
            CGPZ_CALIBRATION_TARGETS[
                "price_log_sd"
            ]
        ),
        alpha=alpha,
        beta=1.0,
        click_intercept=-4.0,
        response_temperature=(
            response_temperature
        ),
        gamma0=0.5,
        lambda_u=0.5,
        tau_buy=1.0,
        rho_pos=0.7,
        sigma_log=0.5,
        epsilon=epsilon,
        temperature=1.0,
        reward_regime="gmv",
        master_seed=master_seed,
        oracle_max_slates=200_000,
    )


def build_formal_world_and_panel(
    config: SimConfig,
    demand_config: TemporalDemandConfig | None = None,
):
    selected_demand = (
        TemporalDemandConfig()
        if demand_config is None
        else demand_config
    )
    world = generate_world(
        config,
        n_items=200,
        n_users=1_000,
    )
    panel = simulate_temporal_demand(
        world,
        selected_demand,
        rng_for(config, "formal-temporal-demand"),
    )
    return world, panel, selected_demand


def run_formal_calibration(
    output_path: Path,
) -> dict:
    config = formal_sim_config()
    world, panel, demand_config = (
        build_formal_world_and_panel(config)
    )
    demand_summary = temporal_demand_summary(
        panel,
        world,
    )
    demand_checks = level2_demand_checks(
        demand_summary
    )
    response = run_response_calibration(
        world,
        config,
        panel,
        n_contexts=10_000,
        seed=12345,
    )
    audit = {
        "experiment": "V1 formal temporal DGP calibration",
        "created_on": "2026-07-26",
        "cgpz_training_targets": (
            CGPZ_CALIBRATION_TARGETS
        ),
        "simulator_config": asdict(config),
        "temporal_demand_config": asdict(
            demand_config
        ),
        "demand_summary": demand_summary,
        "demand_checks": demand_checks,
        "response_calibration": response,
        "calibration_history": [
            {
                "click_intercept": -2.8,
                "overall_ctr": 0.3496110824133161,
                "passed": False,
                "reason": (
                    "exceeded frozen 25% per-slot "
                    "CTR ceiling"
                ),
            },
            {
                "click_intercept": -4.0,
                "overall_ctr": response[
                    "overall_ctr"
                ],
                "passed": response["all_passed"],
            },
        ],
        "all_passed": (
            all(demand_checks.values())
            and response["all_passed"]
        ),
        "evidence_boundary": (
            "behavioral calibration against CGPZ "
            "summaries; not a fitted real user model"
        ),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    output_path.write_text(
        json.dumps(
            audit,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return audit
