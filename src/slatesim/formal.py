from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from .config import SimConfig, rng_for
from .demand import (
    TemporalDemandConfig,
    simulate_temporal_demand,
    temporal_demand_summary,
)
from .validation.level2 import run_response_calibration
from .world import generate_world


RL4RS_CALIBRATION_TARGETS = {
    "source": "RL4RS-Slate-SL pre-test response panel",
    "item_mean_log_mean": -1.2741411605017996,
    "item_mean_log_sd": 1.0228343709740944,
    "zero_fraction": 0.085646748392062,
    "median_lag1_autocorrelation": (
        0.2693943762714916
    ),
    "median_seasonal_autocorrelation": (
        0.450738027664993
    ),
    "promotion_like_uplift": (
        1.607856822138431
    ),
    "price_log_mean": 3.492435105072102,
    "price_log_sd": 1.0213203276420426,
    "seasonal_period": 7,
    "unobserved_item_period_fraction": (
        0.3819312313128568
    ),
}


def formal_sim_config(
    master_seed: int = 12345,
    alpha: float = 0.35,
    response_temperature: float = 1.10,
    epsilon: float = 0.10,
) -> SimConfig:
    return SimConfig(
        item_base_logmean=(
            RL4RS_CALIBRATION_TARGETS[
                "item_mean_log_mean"
            ]
        ),
        item_base_logsd=(
            RL4RS_CALIBRATION_TARGETS[
                "item_mean_log_sd"
            ]
        ),
        price_logmean=(
            RL4RS_CALIBRATION_TARGETS[
                "price_log_mean"
            ]
        ),
        price_logsd=(
            RL4RS_CALIBRATION_TARGETS[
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
        n_items=283,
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
    target = RL4RS_CALIBRATION_TARGETS
    demand_checks = {
        "item_scale_log_mean": abs(
            demand_summary["item_mean_log_mean"]
            - target["item_mean_log_mean"]
        )
        <= 0.75,
        "item_scale_log_sd": abs(
            demand_summary["item_mean_log_sd"]
            - target["item_mean_log_sd"]
        )
        <= 0.75,
        "zero_fraction": abs(
            demand_summary["zero_fraction"]
            - target["zero_fraction"]
        )
        <= 0.05,
        "lag1_autocorrelation": abs(
            demand_summary[
                "median_lag1_autocorrelation"
            ]
            - target["median_lag1_autocorrelation"]
        )
        <= 0.25,
        "promotion_like_uplift": abs(
            demand_summary["promotion_uplift"]
            - target["promotion_like_uplift"]
        )
        <= 0.50,
        "category_common_correlation": (
            demand_summary[
                "within_category_correlation"
            ]
            >= 0.0
        ),
    }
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
        "rl4rs_training_targets": (
            RL4RS_CALIBRATION_TARGETS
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
                "response_temperature": 1.0,
                "attraction_saturation_fraction": (
                    0.053366666666666666
                ),
                "passed": False,
                "reason": (
                    "exceeded frozen 5% sigmoid "
                    "saturation ceiling after RL4RS "
                    "temporal recalibration"
                ),
            },
            {
                "click_intercept": -4.0,
                "response_temperature": 1.10,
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
            "temporal calibration against RL4RS "
            "exposure-conditioned response summaries; "
            "promotion is a synthetic residual-tail proxy; "
            "the generic response model is not fit to "
            "RL4RS's 54.3% logged feedback rate"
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
