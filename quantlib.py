"""Shared weight quantizers (Papers 1-3, plan §4.4). All return the dequantized tensor.

`dims` = the axes one scale is shared over. None = one scale for the whole tensor.
Paper 2, W stacked as (instances, m, n), columns = features:
    per-tensor  dims=(-2, -1)   one scale per instance matrix
    per-feature dims=(-2,)      one scale per column W_i
"""
from functools import partial
import torch

EPS = 1e-8


def _reduce(x, dims, fn):
    return fn(x) if dims is None else fn(x, dim=dims, keepdim=True)


def ste(w, w_hat):
    """Straight-through estimator: forward is exactly w_hat, gradient w.r.t. w is the identity."""
    return w_hat.detach() + (w - w.detach())


def int_sym(W, bits, dims=None):
    """Symmetric INT-b: s = absmax / (2^(b-1) - 1), round, clip to [-L, L], dequantize.
    INT2 has L = 1, i.e. 3 levels: ternary with absmax scale."""
    L = 2 ** (bits - 1) - 1
    s = (_reduce(W.abs(), dims, torch.amax) / L).clamp_min(EPS)
    return s * torch.clamp(torch.round(W / s), -L, L)


def ternary_absmean(W, dims=None):
    """BitNet b1.58: gamma = mean|W|, q = clip(round(W / (gamma + eps)), -1, 1), W_hat = gamma * q."""
    g = _reduce(W.abs(), dims, torch.mean)
    return g * torch.clamp(torch.round(W / (g + EPS)), -1, 1)


def binary(W, dims=None, center=True):
    """BitNet: W_hat = beta * sign(W - mean W), beta = mean|W|. Never outputs 0 (a tie maps to +beta).
    center=False is Paper 2's per-feature binary (DECISIONS D9): centring a length-2 column
    forces opposite signs, so only 2 of the 4 diagonals would be reachable."""
    beta = _reduce(W.abs(), dims, torch.mean)
    c = W - _reduce(W, dims, torch.mean) if center else W
    return beta * torch.where(c >= 0, 1.0, -1.0)


QUANTIZERS = {
    "fp32": None,
    "int8": partial(int_sym, bits=8),
    "int4": partial(int_sym, bits=4),
    "int3": partial(int_sym, bits=3),
    "int2": partial(int_sym, bits=2),
    "ternary": ternary_absmean,
    "binary": binary,
}
