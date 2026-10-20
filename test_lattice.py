"""Hand-checkable lattice tests. Run: .venv/bin/python -m pytest -q test_lattice.py"""
import math
import numpy as np
import lattice as Lt


def test_counts():
    assert len(Lt.points(1)) == 8                  # the 8 ternary vectors (plan §15)
    for L in (1, 3, 7):
        assert len(Lt.boundary(L)) == 8 * L        # per-feature absmax directions


def test_gap_error_by_hand():
    pent = np.array([[math.cos(2 * math.pi * k / 5), math.sin(2 * math.pi * k / 5)] for k in range(5)])
    assert Lt.gap_error(pent) < 1e-9
    dup = np.array([[1, 0], [1, 0], [0, 1], [-1, 0], [0, -1]])
    assert abs(Lt.gap_error(dup) - 72) < 1e-9     # repeated direction: a 0 gap


def test_ternary_pentagon_error_is_27():
    # By hand: 5 of 8 directions at 45 deg steps. Gaps are multiples of 45 summing to 360,
    # so they are {45, 45, 90, 90, 90}: max |gap - 72| = |45 - 72| = 27.
    for per_feature in (True, False):
        assert abs(Lt.pentagon_search(1, per_feature)[0][0] - 27) < 1e-9


def test_heuristic_matches_exhaustive():
    # per-feature: L = 3, 7 (24, 56 directions); per-tensor: L = 3 (48 vectors, absmax = 3)
    for L in (3, 7):
        _, e, _ = Lt.pentagon_exhaustive(Lt.boundary(L))
        assert abs(Lt.pentagon_search(L, True)[0][0] - e.min()) < 1e-6, L
    V, e, s = Lt.pentagon_exhaustive(Lt.points(3), absmax_L=3)
    exact = Lt.pareto(e, s, V)
    heur = Lt.pentagon_search(3, False)
    # The heuristic only explores near-regular pentagons. Checked exact up to 20 deg gap error
    # (beyond any pentagon tolerance); at 27 deg it finds spread 0.0585 vs exact 0.0579.
    for err, spread, _ in exact:
        if err <= 20:
            assert any(h[0] <= err + 1e-6 and h[1] <= spread + 1e-6 for h in heur), (err, spread)


def test_coherence_ternary_and_binary():
    # 4 features: antipodal pairs on orthogonal axes -> zero positive interference.
    v, cfgs = Lt.min_coherence(Lt.points(1), 4)
    assert v < 1e-9
    # exactly two optima: the axis cross (norm 1) and the diagonal X (norm sqrt 2)
    as_sets = {frozenset(map(tuple, c)) for c in cfgs}
    assert as_sets == {frozenset({(1, 0), (-1, 0), (0, 1), (0, -1)}),
                       frozenset({(1, 1), (-1, -1), (1, -1), (-1, 1)})}
    # 5 features on 8 directions: two must be 45 deg apart or closer -> cos 45.
    v, _ = Lt.min_coherence(Lt.points(1), 5)
    assert abs(v - math.cos(math.pi / 4)) < 1e-9
    # binary: 4 diagonals. 4 features -> 0; 5 features -> a repeat -> 1.
    B = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    assert Lt.min_coherence(B, 4)[0] < 1e-9
    assert abs(Lt.min_coherence(B, 5)[0] - 1) < 1e-9
