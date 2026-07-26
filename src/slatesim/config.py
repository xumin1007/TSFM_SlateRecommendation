from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np


@dataclass(frozen=True)
class SimConfig:
    latent_dim: int = 16
    n_categories: int = 20
    n_user_segments: int = 5
    alpha: float = 1.0
    beta: float = 1.0
    click_intercept: float = 0.0
    response_temperature: float = 1.0
    rho_pos: float = 0.7
    gamma0: float = 0.5
    lambda_u: float = 0.5
    tau_buy: float = 1.0
    sigma_d: float = 0.3
    sigma_log: float = 0.5
    epsilon: float = 0.1
    temperature: float = 1.0
    item_base_logmean: float = 0.0
    item_base_logsd: float = 1.0
    price_logmean: float = 0.0
    price_logsd: float = 0.5
    w_cat_sd: float = 0.5
    complement_fraction: float = 0.30
    master_seed: int = 12345
    n_mc: int = 4000
    oracle_max_slates: int = 20000
    reward_regime: str = "click"  # "click" | "gmv"


def rng_for(config: SimConfig, stream: str) -> np.random.Generator:
    h = hashlib.sha256(f"{config.master_seed}:{stream}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))
