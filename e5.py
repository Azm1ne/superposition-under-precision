"""E5 (D24): do lr decay and weight freezing remove the per-tensor INT3/INT4 QAT deficit?
Same seeds, init and data stream as E1. Usage: python e5.py C2|C3 [--device cuda] [--out DIR] [--steps N]"""
import argparse, math, os, platform, time
import numpy as np
import torch
import tms
from e0 import grid
from e1 import ARMS, COMMIT, LRS, OWNER
from quantlib import ste

SEEDS = {"C2": ["C2", "C2-s7", "C2-s11", "C2-s13", "C2-s17", "C2-s19"], "C3": ["C3", "C3-s7", "C3-s11", "C3-s13"]}
LEVELS = {"int3_tensor": 3, "int4_tensor": 7}        # L of int_sym
SEL_SEED = 54321                                     # lr choice; reported loss uses eval_loss's default seed
M_EMA, F_START, F_END = 0.01, 0.04, 0.01             # Nagel et al. 2022, Table 5 cos(0.04, 0.01); m is ours (D24)


def train(m, imp, dens, arm, lr, seed, decay=False, freeze=False, steps=10_000, batch=1024, device="cpu"):
    """tms.train plus cosine lr decay and iterative weight freezing (Nagel et al. 2022, Alg. 1).
    Returns the latent W, the deployed W_hat, b and the frozen mask."""
    I, n = imp.shape
    imp, dens, q, L = imp.to(device), dens.to(device), ARMS[arm], LEVELS[arm]
    gen = torch.Generator(device).manual_seed(seed)
    W = (torch.randn(I, m, n, generator=gen, device=device) * (2 / (m + n)) ** 0.5).requires_grad_()
    b = torch.zeros(I, n, device=device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    frozen, fcode = torch.zeros_like(W, dtype=torch.bool), torch.zeros_like(W)

    def scale_codes():
        s = W.detach().abs().amax((-2, -1), keepdim=True) / L
        return s, torch.where(frozen, fcode, torch.round(q(W.detach()) / s))

    _, code = scale_codes()
    ema, f, last = code.clone(), torch.zeros_like(W), torch.zeros_like(W)
    for t in range(steps):
        c = 0.5 * (1 + math.cos(math.pi * t / steps))        # 1 -> 0
        if decay:
            opt.param_groups[0]["lr"] = lr * c
        Wq = q(W)
        if freeze:                                           # frozen in the integer domain: the scale may still move
            Wq = torch.where(frozen, fcode * scale_codes()[0], Wq)
        loss = tms.loss_per_instance(ste(W, Wq), b, tms.sample(batch, dens, n, gen), imp).sum()
        opt.zero_grad()
        loss.backward()
        old = W.detach().clone() if freeze else None
        opt.step()
        if freeze:
            with torch.no_grad():
                W.copy_(torch.where(frozen, old, W))         # frozen weights get no update
                new = scale_codes()[1]
                d = new - code
                osc = (d != 0) & (torch.sign(d) != torch.sign(last))
                f = M_EMA * osc + (1 - M_EMA) * f
                hit = (f > F_END + (F_START - F_END) * c) & ~frozen
                fcode = torch.where(hit, torch.round(ema), fcode)
                frozen |= hit
                code = torch.where(frozen, fcode, new)
                ema = M_EMA * code + (1 - M_EMA) * ema
                last = torch.where(d != 0, d, last)
    What = q(W.detach())
    if freeze:
        s, code = scale_codes()
        What = code * s
    return W.detach(), What, b.detach(), frozen


def run(base, out, device="cpu", steps=10_000):
    os.makedirs(out, exist_ok=True)
    dev = torch.cuda.get_device_name(0) if device == "cuda" else platform.machine()
    jobs = [(base, "int3_tensor", "none", 3e-4)]             # sanity against E1 (D24)
    jobs += [(c, a, r, lr) for c in SEEDS[base] for a in LEVELS for r in ("cosine", "cosfreeze") for lr in LRS]
    for config, arm, remedy, lr in jobs:
        path = f"{out}/{config}_{arm}_{remedy}_lr{lr:g}.npz"
        if os.path.exists(path):
            continue
        n, m, imp, dens, seed = grid(config)
        t0 = time.time()
        W, What, b, frozen = train(m, imp, dens, arm, lr, seed, remedy != "none", remedy == "cosfreeze", steps, device=device)
        loss, sel = tms.eval_loss(What, b, imp, dens), tms.eval_loss(What, b, imp, dens, seed=SEL_SEED)
        np.savez_compressed(path, W_latent=W.cpu().numpy(), W_eff=What.cpu().numpy(), b=b.cpu().numpy(),
                            frozen=frozen.cpu().numpy(), imp=imp.numpy(), dens=dens.numpy(), loss=loss.cpu().numpy(),
                            loss_sel=sel.cpu().numpy(), config=config, arm=arm, remedy=remedy, lr=lr, seed=seed,
                            steps=steps, batch=1024, commit=COMMIT, owner=OWNER, torch=torch.__version__,
                            python=platform.python_version(), device=dev, wall_s=round(time.time() - t0, 1))
        print(f"{config} {arm} {remedy} lr={lr:g}: {time.time() - t0:.0f}s, median loss {loss.median():.4g}, "
              f"frozen {frozen.float().mean():.2f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", choices=SEEDS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--out", default="results/e5")
    a = p.parse_args()
    run(a.base, a.out, a.device, a.steps)
