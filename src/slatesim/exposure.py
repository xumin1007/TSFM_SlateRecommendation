from __future__ import annotations

import numpy as np


def examination_probs(K: int, rho_pos: float) -> np.ndarray:
    """Return PBM examination probabilities for positions 1 through K."""
    return rho_pos ** np.arange(K)
