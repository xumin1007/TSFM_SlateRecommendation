import numpy as np

from slatesim.exposure import examination_probs


def test_examination_curve():
    e = examination_probs(K=4, rho_pos=0.7)

    assert np.allclose(e, [1.0, 0.7, 0.49, 0.343])
    assert bool((np.diff(e) < 0).all())
