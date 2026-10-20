"""Metrics on W of shape (I, m, n): columns W_i are features. All return per-instance values."""
import math
import torch

TAU = 0.5  # plan §5: feature i is represented if ||W_i|| > TAU


def norms(W):
    """||W_i||, shape (I, n)."""
    return W.norm(dim=1)


def n_represented(W, tau=TAU):
    """How many features have ||W_i|| > tau. Shape (I,)."""
    return (norms(W) > tau).sum(-1)


def d_star(W):
    """TMS 'dimensions per feature' D* = m / ||W||_F^2. ~1 with no superposition, <1 with it."""
    return W.shape[1] / (W ** 2).sum((1, 2))


def d_i(W):
    """TMS feature dimensionality D_i = ||W_i||^2 / sum_j (W_i_hat . W_j)^2. 0 for a zero column."""
    nrm = norms(W)
    G = W.transpose(1, 2) @ W                      # (I, n, n), G[i, j] = W_i . W_j
    proj2 = (G ** 2).sum(-1) / nrm.clamp_min(1e-12) ** 2
    return torch.where(nrm > 1e-6, nrm ** 2 / proj2.clamp_min(1e-12), torch.zeros_like(nrm))


def pos_interference(W):
    """P_i = sum_{j != i} max(0, W_i_hat . W_j)^2: overlap the ReLU cannot remove. Shape (I, n)."""
    Wh = W / norms(W).clamp_min(1e-12)[:, None, :]
    G = (Wh.transpose(1, 2) @ W).clamp_min(0) ** 2
    return G.sum(-1) - torch.diagonal(G, dim1=1, dim2=2)


def max_pos_coherence(W, tau=TAU):
    """max over represented i != j of max(0, cos theta_ij). Shape (I,)."""
    Wh = W / norms(W).clamp_min(1e-12)[:, None, :]
    C = (Wh.transpose(1, 2) @ Wh).clamp_min(0)
    rep = norms(W) > tau
    mask = rep[:, :, None] & rep[:, None, :] & ~torch.eye(W.shape[2], dtype=torch.bool)
    return torch.where(mask, C, torch.zeros_like(C)).amax((1, 2))


def is_pentagon(W, tol_deg=10.0, tau=TAU):
    """m = 2 only. True if all 5 columns are represented and the angular gaps between
    consecutive columns (sorted by angle) are all within tol_deg of 72 degrees."""
    assert W.shape[1] == 2 and W.shape[2] == 5
    ang = torch.atan2(W[:, 1], W[:, 0]).sort(-1).values
    gaps = torch.diff(torch.cat([ang, ang[:, :1] + 2 * math.pi], -1), dim=-1)
    ok = (torch.rad2deg(gaps) - 72).abs().amax(-1) < tol_deg
    return ok & (n_represented(W, tau) == 5)


def phase_c1(W, tau=TAU):
    """n = 2, m = 1 (plan §5). 0 = extra feature not represented, 1 = dedicated
    (extra represented, feature 1 dropped), 2 = antipodal superposition (both represented,
    opposite signs), 3 = both represented with the SAME sign (positive interference: a local
    minimum, none of TMS's three phases)."""
    a, b = W[:, 0, 0].abs() > tau, W[:, 0, 1].abs() > tau
    same = W[:, 0, 0] * W[:, 0, 1] > 0
    return torch.where(~b, 0, torch.where(~a, 1, torch.where(same, 3, 2)))


# TMS 'what direction does W ignore' for n = 3, m = 2. Feature 3 (index 2) is the extra one.
C4_LABELS = ["extra not learned", "extra dedicated, drops one", "extra antipodal with one",
             "1,2 antipodal, extra dedicated", "all three joint"]
_C4_DIRS = [[[0, 0, 1]], [[1, 0, 0], [0, 1, 0]], [[0, 1, 1], [1, 0, 1]], [[1, 1, 0]], [[1, 1, 1]]]


def phase_c4(W):
    """n = 3, m = 2. The null direction of W (2x3) is the cross product of its rows.
    Label = canonical direction with the largest |cos| (k is only defined up to overall sign;
    signs *within* k are kept, so a same-direction pair W_a = W_b, null ~ [1,-1,0], does not
    pass as antipodal). Returns (label, |cos| of the match); a low |cos| = ambiguous."""
    k = torch.linalg.cross(W[:, 0], W[:, 1])
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    best = []
    for dirs in _C4_DIRS:
        d = torch.tensor(dirs, dtype=W.dtype)
        best.append((k @ (d / d.norm(dim=-1, keepdim=True)).T).abs().amax(-1))
    cos, label = torch.stack(best, -1).max(-1)
    return label, cos
