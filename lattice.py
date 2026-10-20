"""E3: which m = 2 feature geometries can a quantized W represent? Geometry only, no training.

Integer vectors q (W_i = scale * q_i). With absmax scaling (int_sym) the largest |entry| maps to L:
  per-tensor : any q_i in [-L, L]^2, but SOME entry of the whole W equals +-L
  per-feature: each column has its own scale, so EACH column has max(|x|, |y|) = L
               -> directions on the boundary of the square, 8L of them
ternary-absmean has the same lattice as L = 1 (scale = mean|W|, no absmax constraint needed).
binary: q_i in {+-1}^2, no zero.
Pentagon error uses the same gap rule as metrics.is_pentagon: max_k |gap_k - 72 deg|.
"""
import itertools
import numpy as np


def points(L):
    """All nonzero integer vectors in [-L, L]^2, shape (N, 2)."""
    r = np.arange(-L, L + 1)
    P = np.stack(np.meshgrid(r, r), -1).reshape(-1, 2)
    return P[(P != 0).any(1)]


def boundary(L):
    """Per-feature absmax directions: max(|x|, |y|) = L. 8L of them."""
    P = points(L)
    return P[np.abs(P).max(1) == L]


def gap_error(V):
    """V (..., 5, 2) -> max_k |gap_k - 72| in degrees (gaps between angle-sorted columns).
    Two features on the same direction give a 0 gap, i.e. error 72."""
    a = np.sort(np.arctan2(V[..., 1], V[..., 0]), -1)
    gaps = np.diff(np.concatenate([a, a[..., :1] + 2 * np.pi], -1), axis=-1)
    return np.abs(np.degrees(gaps) - 72).max(-1)


def norm_spread(V):
    """(max - min) / mean of the column norms."""
    n = np.linalg.norm(V, axis=-1)
    return (n.max(-1) - n.min(-1)) / n.mean(-1)


def pareto(err, spread, V):
    """Configs not beaten on both gap error and norm spread, sorted by gap error."""
    o = np.lexsort((spread, err))
    keep, best = [], np.inf
    for i in o:
        if spread[i] < best - 1e-12:
            keep.append(i)
            best = spread[i]
    return [(float(err[i]), float(spread[i]), V[i].astype(int).tolist()) for i in keep]


def _candidates(L, dphi, per_feature):
    """Heuristic search: ideal regular pentagons over a grid of rotations phi (and radii r for
    per-tensor); each vertex may take any of the lattice points around its target."""
    k = np.radians(72) * np.arange(5)
    phis = np.radians(np.arange(0, 72, dphi))
    if per_feature:                                   # 2 nearest boundary directions per vertex
        D = boundary(L)
        ang = np.arctan2(D[:, 1], D[:, 0])
        o = np.argsort(ang)
        D, ang = D[o], ang[o]
        t = np.angle(np.exp(1j * (phis[:, None] + k)))           # targets in (-pi, pi]
        hi = np.searchsorted(ang, t) % len(ang)
        cand = np.stack([D[hi - 1], D[hi]], -2)                   # (P, 5, 2, 2)
        combos = np.array(list(itertools.product(range(2), repeat=5)))
        return cand[:, np.arange(5), combos].reshape(-1, 5, 2)   # (P*32, 5, 2)
    # per-tensor: radius such that some coordinate reaches L (max coord >= r*cos 9deg)
    rs = np.arange(L - 1, L / np.cos(np.radians(9)) + 1, 0.02 if L < 16 else 0.1)
    tgt = rs[None, :, None, None] * np.stack([np.cos(phis[:, None] + k), np.sin(phis[:, None] + k)], -1)[:, None]
    base = np.floor(tgt)                                          # (P, R, 5, 2)
    off = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    cand = base[..., None, :] + off                               # (P, R, 5, 4, 2)
    combos = np.array(list(itertools.product(range(4), repeat=5)))
    out = []
    for p in range(len(phis)):                                    # chunk over phi to bound memory
        C = cand[p][:, np.arange(5), combos].reshape(-1, 5, 2)
        ok = (np.abs(C).max((1, 2)) == L) & (np.abs(C).max(-1) > 0).all(1)
        out.append(np.unique(C[ok], axis=0))
    return np.unique(np.concatenate(out), axis=0)


def pentagon_search(L, per_feature, dphi=0.25):
    """Pareto frontier of (gap error deg, norm spread) over candidate 5-vector configs.
    ponytail: heuristic, matches exhaustive search up to 20 deg gap error (test_lattice);
    use pentagon_exhaustive if far-from-pentagon configs ever matter."""
    V = _candidates(L, dphi, per_feature).astype(float)
    if per_feature:                                   # norms free: only the gap error matters
        e = gap_error(V)
        i = e.argmin()
        return [(float(e[i]), 0.0, V[i].astype(int).tolist())]
    return pareto(gap_error(V), norm_spread(V), V)


def pentagon_exhaustive(P, absmax_L=None):
    """Every 5-subset of the vector set P (small sets only). Ground truth for the heuristic."""
    idx = np.array(list(itertools.combinations(range(len(P)), 5)))
    V = P[idx].astype(float)
    if absmax_L is not None:
        V = V[np.abs(V).max((1, 2)) == absmax_L]
    return V, gap_error(V), norm_spread(V)


def min_coherence(P, k):
    """Over all k-feature configs drawn from directions P (repeats allowed): the minimum possible
    max positive coherence max_{i != j} max(0, cos theta_ij), and every config achieving it."""
    U = P / np.linalg.norm(P, axis=1, keepdims=True)
    best, arg = np.inf, []
    for c in itertools.combinations_with_replacement(range(len(P)), k):
        C = U[list(c)] @ U[list(c)].T
        v = np.clip(C[~np.eye(k, dtype=bool)], 0, None).max()
        if v < best - 1e-9:
            best, arg = v, [c]
        elif abs(v - best) < 1e-9:
            arg.append(c)
    return float(best), [P[list(c)].tolist() for c in arg]
