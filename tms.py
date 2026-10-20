"""Toy Models of Superposition (Elhage et al. 2022), FP32, many instances trained in parallel.

Instance k has its own importance vector imp[k] and feature density dens[k] (= 1 - S),
so one call can sweep a whole sparsity grid or phase diagram.
Model:  h = W x,  x' = ReLU(W^T h + b)   (or linear: x' = W^T h + b).  W is (m, n), tied.
"""
import torch
from quantlib import ste


def sample(batch, dens, n, gen):
    """x_i = 0 with probability S = 1 - dens, else U[0,1]. Returns (batch, I, n)."""
    I = dens.shape[0]
    x = torch.rand(batch, I, n, generator=gen, device=gen.device)
    on = torch.rand(batch, I, n, generator=gen, device=gen.device) < dens[None, :, None]
    return x * on


def forward(W, b, x, relu=True):
    h = torch.einsum("imn,bin->bim", W, x)
    out = torch.einsum("imn,bim->bin", W, h) + b
    return torch.relu(out) if relu else out


def loss_per_instance(W, b, x, imp, relu=True):
    """Importance-weighted MSE, summed over features, averaged over the batch. Shape (I,)."""
    return (imp * (x - forward(W, b, x, relu)) ** 2).sum(-1).mean(0)


def train(m, imp, dens, steps=10_000, batch=1024, lr=1e-3, seed=0, relu=True, quant=None, device="cpu", init=None):
    """imp: (I, n), dens: (I,). Adam, constant lr. Returns the latent W (I,m,n) and b (I,n).
    quant: QAT. The forward pass uses quant(W) via the straight-through estimator; the
    effective (deployed) weights are quant(W). quant=None is FP32 (same RNG stream as E0).
    init=(W0, b0) warm-starts from given weights; the random init is still drawn, so the data stream is unchanged."""
    I, n = imp.shape
    imp, dens = imp.to(device), dens.to(device)
    gen = torch.Generator(device).manual_seed(seed)
    W = (torch.randn(I, m, n, generator=gen, device=device) * (2 / (m + n)) ** 0.5).requires_grad_()
    b = torch.zeros(I, n, device=device, requires_grad=True)
    if init is not None:
        W = init[0].clone().to(device).requires_grad_()
        b = init[1].clone().to(device).requires_grad_()
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        # sum over instances: instances are independent, so each gets its own gradient
        Wq = W if quant is None else ste(W, quant(W))
        loss = loss_per_instance(Wq, b, sample(batch, dens, n, gen), imp, relu).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return W.detach(), b.detach()


@torch.no_grad()
def eval_loss(W, b, imp, dens, relu=True, n_samples=100_000, seed=12345):
    """Loss on fresh samples (plan §5: 100k), in chunks to bound memory."""
    imp, dens = imp.to(W.device), dens.to(W.device)
    gen = torch.Generator(W.device).manual_seed(seed)
    chunk = 1_000  # C5: 1000 x 120 inst x 400 feats x 4 B = 192 MB per tensor; 10k would OOM
    total = sum(loss_per_instance(W, b, sample(chunk, dens, imp.shape[1], gen), imp, relu)
                for _ in range(n_samples // chunk))
    return total / (n_samples // chunk)
