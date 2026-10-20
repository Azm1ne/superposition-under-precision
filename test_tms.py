"""Hand-checkable tests. Run: .venv/bin/python test_tms.py"""
import math
import torch
import metrics as M
import tms


def W_of(*cols):
    """One instance, columns given as m-vectors -> (1, m, n)."""
    return torch.tensor(cols, dtype=torch.float32).T[None]


def test_metrics_by_hand():
    # Two orthogonal unit features in m = 2: D* = 2/2 = 1, each D_i = 1, no interference.
    W = W_of([1, 0], [0, 1])
    assert torch.allclose(M.d_star(W), torch.tensor([1.0]))
    assert torch.allclose(M.d_i(W), torch.tensor([[1.0, 1.0]]))
    assert M.pos_interference(W).abs().max() < 1e-6
    # Antipodal pair in m = 1 (TMS: D_i = 1/(1+1) = 1/2), D* = 1/2, zero positive interference.
    W = W_of([1], [-1])
    assert torch.allclose(M.d_i(W), torch.tensor([[0.5, 0.5]]))
    assert torch.allclose(M.d_star(W), torch.tensor([0.5]))
    assert M.pos_interference(W).abs().max() < 1e-6
    # Zero column: D_i = 0, not represented.
    W = W_of([1, 0], [0, 0])
    assert M.d_i(W)[0, 1] == 0 and M.n_represented(W)[0] == 1
    # Two features at 60 degrees: positive coherence = cos 60 = 0.5.
    W = W_of([1, 0], [0.5, math.sqrt(3) / 2])
    assert abs(M.max_pos_coherence(W)[0] - 0.5) < 1e-6


def test_pentagon():
    pent = W_of(*[[math.cos(2 * math.pi * k / 5), math.sin(2 * math.pi * k / 5)] for k in range(5)])
    assert M.is_pentagon(pent)[0]
    square_plus = W_of([1, 0], [0, 1], [-1, 0], [0, -1], [0.7, 0.7])
    assert not M.is_pentagon(square_plus)[0]


def test_phases():
    assert M.phase_c1(W_of([1], [0]))[0] == 0    # extra dropped
    assert M.phase_c1(W_of([0], [1]))[0] == 1    # extra dedicated
    assert M.phase_c1(W_of([1], [-1]))[0] == 2   # antipodal superposition
    assert M.phase_c1(W_of([0.6], [1]))[0] == 3  # same sign: not antipodal
    lab = lambda *c: M.phase_c4(W_of(*c))[0][0].item()
    assert lab([1, 0], [0, 1], [0, 0]) == 0                            # extra not learned
    assert lab([0, 0], [1, 0], [0, 1]) == 1                            # feature 1 dropped
    assert lab([1, 0], [0, 1], [0, -1]) == 2                           # extra antipodal with 2
    assert lab([1, 0], [-1, 0], [0, 1]) == 3                           # 1,2 antipodal
    tri = [[math.cos(2 * math.pi * k / 3), math.sin(2 * math.pi * k / 3)] for k in range(3)]
    assert lab(*tri) == 4                                              # triangle
    assert lab([1, 0], [1, 0], [0, 1]) != 3      # same direction is NOT antipodal


def test_linear_learns_top_m():
    # TMS: the linear model represents only the top-m features, orthogonally.
    imp = (0.7 ** torch.arange(5.0))[None]
    W, b = tms.train(2, imp, torch.tensor([1.0]), relu=False)  # plan default 10k steps; 3k is not converged
    nrm = M.norms(W)[0]
    assert (nrm[:2] > 0.9).all() and (nrm[2:] < 0.1).all(), nrm


def test_fp32_path_unchanged_and_deterministic():
    # Two runs with one seed agree exactly. (Bit-identity with the 8fdbf31 code E0 ran is
    # checked once against `git show 8fdbf31:tms.py`; see LAB_NOTEBOOK.)
    imp, dens = torch.ones(3, 5), torch.tensor([1.0, 0.1, 0.01])
    W1, b1 = tms.train(2, imp, dens, steps=200, seed=7)
    W2, b2 = tms.train(2, imp, dens, steps=200, seed=7, quant=None)
    assert torch.equal(W1, W2) and torch.equal(b1, b2)


def test_qat_effective_weights_on_lattice():
    from quantlib import ternary_absmean
    q = lambda w: ternary_absmean(w, dims=(-2, -1))
    W, b = tms.train(2, torch.ones(2, 5), torch.tensor([1.0, 0.05]), steps=300, seed=1, quant=q)
    Wq = q(W)
    for k in range(2):                               # each instance: values in gamma_k * {-1, 0, 1}
        g = W[k].abs().mean()
        assert torch.isclose(Wq[k, ..., None], g * torch.tensor([-1.0, 0.0, 1.0])).any(-1).all()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)


def test_warm_start_init_used():
    W0, b0 = torch.randn(2, 2, 5), torch.randn(2, 5)
    W, b = tms.train(2, torch.ones(2, 5), torch.full((2,), 0.1), steps=0, init=(W0, b0))
    assert torch.equal(W, W0) and torch.equal(b, b0)


def test_grid_seed_suffix():
    from e0 import grid
    a, b = grid("C2"), grid("C2-s7")
    assert b[4] == 7 and a[4] != 7 and all(torch.equal(x, y) if torch.is_tensor(x) else x == y for x, y in zip(a[:4], b[:4]))
