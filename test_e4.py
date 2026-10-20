import numpy as np
from e4 import onset, spearman, wilson


def test_onset_drops_and_stays():
    u, gt5 = np.array([0.01, 0.1, 1.0]), lambda v: v > 5
    assert onset(u, np.array([6, 6, 5]), gt5) == 0.1
    assert onset(u, np.array([6, 5, 6]), gt5) == 0.01     # a dense blip does not count: must stay
    assert onset(u, np.array([5, 6, 6]), gt5) == 0.0      # never at the sparsest point -> below grid


def test_spearman_and_wilson():
    assert spearman([1, 2, 3], [3, 2, 1]) == -1
    assert abs(spearman([1, 2, 3, 4], [1, 1, 2, 2]) - 4 / (2 * 5 ** 0.5)) < 1e-12   # ties averaged
    assert np.isnan(spearman([1, 2, 3], [7, 7, 7]))
    lo, hi = wilson(16, 20)
    assert abs(lo - 0.5840) < 1e-3 and abs(hi - 0.9193) < 1e-3


def test_pooled_single_config_equals_h1():
    """Pooling one config must reproduce that config's own H1 table exactly (needs results/e1/C3)."""
    import glob, pytest
    from e4 import h1, load, pick_lr, pooled
    if not glob.glob("results/e1/C3/*.npz"):
        pytest.skip("no E1 C3 results")
    runs = load("C3")
    assert h1(runs, {a: pick_lr(r) for a, r in runs.items()}, B=20) == h1(*pooled(["C3"]), B=20)
