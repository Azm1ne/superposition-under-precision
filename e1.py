"""E1: QAT sweep. Every arm x lr on the E0 grids (same seed per config -> paired comparisons:
all arms share the init and the data stream). Usage: python e1.py C2 [--device cuda] [--steps N]
Outputs one .npz per (config, arm, lr) in results/e1/ (Kaggle: /kaggle/working), with provenance."""
import argparse, csv, fcntl, os, platform, subprocess, sys, time
from functools import partial
import numpy as np
import torch
import metrics as M
import tms
from e0 import grid
from quantlib import binary, int_sym, ternary_absmean

LRS = [3e-4, 1e-3, 3e-3]                        # plan §4.2: sweep per precision, pick by loss
T, F = (-2, -1), (-2,)                           # per-tensor (per instance matrix), per-feature (column)
ARMS = {"fp32": None}
for b in (8, 6, 5, 4, 3, 2):
    ARMS[f"int{b}_tensor"] = partial(int_sym, bits=b, dims=T)
    ARMS[f"int{b}_feature"] = partial(int_sym, bits=b, dims=F)
ARMS["ternary_tensor"] = partial(ternary_absmean, dims=T)
ARMS["ternary_feature"] = partial(ternary_absmean, dims=F)
ARMS["binary_tensor"] = partial(binary, dims=T)
ARMS["binary_feature"] = partial(binary, dims=F, center=False)   # D9


def git_commit():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    except FileNotFoundError:                    # no git (e.g. Kaggle): caller supplies the SHA
        return "unknown"
    if not r.stdout:
        return "unknown"
    return r.stdout.strip() + ("-dirty" if subprocess.run(["git", "status", "--porcelain", "--", "*.py"],
                                                   capture_output=True, text=True).stdout else "")


COMMIT = os.environ.get("E1_COMMIT") or git_commit()   # Kaggle has no git: the kernel bakes it in
OWNER = os.environ.get("E1_OWNER", "local")


def run(config, out, device="cpu", steps=10_000, arms=None, lrs=LRS):
    n, m, imp, dens, seed = grid(config)
    os.makedirs(out, exist_ok=True)
    dev = torch.cuda.get_device_name(0) if device == "cuda" else (platform.processor() or platform.machine())
    for arm in arms or ARMS:
        q = ARMS[arm]
        for lr in lrs:
            path = f"{out}/{config}_{arm}_lr{lr:g}.npz"
            if os.path.exists(path):                 # resumable: a rerun skips finished cells
                continue
            t0 = time.time()
            W, b = tms.train(m, imp, dens, steps, 1024, lr, seed, quant=q, device=device)
            Weff = W if q is None else q(W)
            loss = tms.eval_loss(Weff, b, imp, dens)
            wall = time.time() - t0
            prov = dict(config=config, arm=arm, lr=lr, seed=seed, steps=steps, batch=1024, commit=COMMIT,
                        owner=OWNER, torch=torch.__version__, python=platform.python_version(),
                        device=dev, threads=torch.get_num_threads(), wall_s=round(wall, 1))
            np.savez_compressed(path, W_latent=W.cpu().numpy(), W_eff=Weff.cpu().numpy(), b=b.cpu().numpy(),
                                imp=imp.numpy(), dens=dens.numpy(), loss=loss.cpu().numpy(),
                                **{k: np.array(v) for k, v in prov.items()})
            Wc = Weff.cpu()
            with open(f"{out}/runs.csv", "a", newline="") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                w = csv.writer(f)
                if f.tell() == 0:
                    w.writerow(list(prov) + ["instance", "density", "imp_extra", "loss", "d_star", "n_rep"])
                ds, nr = M.d_star(Wc), M.n_represented(Wc)
                for k in range(len(dens)):
                    w.writerow(list(prov.values()) + [k, f"{dens[k]:.6g}", f"{imp[k, -1]:.6g}",
                                                      f"{loss[k]:.6g}", f"{ds[k]:.4f}", int(nr[k])])
            print(f"{config} {arm} lr={lr:g}: {wall:.0f}s, median loss {loss.median():.4g}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--out", default="results/e1")
    p.add_argument("--arms", default=None, help="comma list; default all")
    a = p.parse_args()
    run(a.config, a.out, a.device, a.steps, a.arms.split(",") if a.arms else None)
