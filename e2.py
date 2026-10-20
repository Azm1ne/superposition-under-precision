"""E2: PTQ sweep on the E0 FP32 models. For each arm: W_q = quant(W_fp32), no retraining; then
re-fit only the bias with W_q frozen (D5: separates angle damage from bias miscalibration).
Usage: python e2.py C2 [C3 ...] [--arms=int3_tensor,...]. Writes results/e2/{config}_{arm}.npz and results/e2/runs.csv."""
import csv, fcntl, os, platform, sys, time
import numpy as np
import torch
import metrics as M
import tms
from e0 import git_commit
from e1 import ARMS

REFIT_STEPS, REFIT_LR, BATCH = 2000, 1e-3, 1024
OUT = "results/e2"
COMMIT = git_commit()


def refit_bias(Wq, b0, imp, dens, seed):
    """Adam on b only, W_q frozen. Data stream seeded separately from E0 training (seed + 1000)."""
    gen = torch.Generator().manual_seed(seed + 1000)
    b = b0.clone().requires_grad_()
    opt = torch.optim.Adam([b], lr=REFIT_LR)
    for _ in range(REFIT_STEPS):
        loss = tms.loss_per_instance(Wq, b, tms.sample(BATCH, dens, imp.shape[1], gen), imp).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return b.detach()


def run(config, arms=None):
    r = torch.load(f"results/e0/{config}.pt")
    W, b, imp, dens, seed = r["W"], r["b"], r["imp"], r["dens"], r["seed"]
    os.makedirs(OUT, exist_ok=True)
    rep0 = M.norms(W) > M.TAU
    for arm, q in ARMS.items():
        if q is None or (arms and arm not in arms) or os.path.exists(f"{OUT}/{config}_{arm}.npz"):
            continue
        t0 = time.time()
        Wq = q(W)
        loss_ptq = tms.eval_loss(Wq, b, imp, dens)
        b_fit = refit_bias(Wq, b, imp, dens, seed)
        loss_fit = tms.eval_loss(Wq, b_fit, imp, dens)
        rep1 = M.norms(Wq) > M.TAU
        prov = dict(config=config, arm=arm, seed=seed, refit_steps=REFIT_STEPS, refit_lr=REFIT_LR,
                    commit=COMMIT, torch=torch.__version__, python=platform.python_version(),
                    threads=torch.get_num_threads(), wall_s=round(time.time() - t0, 1))
        np.savez_compressed(f"{OUT}/{config}_{arm}.npz", W_q=Wq.numpy(), b_refit=b_fit.numpy(),
                            loss_fp32=r["loss"].numpy(), loss_ptq=loss_ptq.numpy(), loss_refit=loss_fit.numpy(),
                            rep_before=rep0.numpy(), rep_after=rep1.numpy(), dens=dens.numpy(), imp=imp.numpy(),
                            **{k: np.array(v) for k, v in prov.items()})
        with open(f"{OUT}/runs.csv", "a", newline="") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(list(prov) + ["instance", "density", "imp_extra", "loss_fp32", "loss_ptq",
                                         "loss_refit", "n_rep_before", "n_rep_after"])
            for k in range(len(dens)):
                w.writerow(list(prov.values()) + [k, f"{dens[k]:.6g}", f"{imp[k, -1]:.6g}", f"{r['loss'][k]:.6g}",
                                                  f"{loss_ptq[k]:.6g}", f"{loss_fit[k]:.6g}",
                                                  int(rep0[k].sum()), int(rep1[k].sum())])
        print(f"{config} {arm}: {time.time() - t0:.0f}s  median loss fp32 {r['loss'].median():.4g} "
              f"ptq {loss_ptq.median():.4g} refit {loss_fit.median():.4g}", flush=True)


if __name__ == "__main__":
    arms = next((a[len("--arms="):].split(",") for a in sys.argv[1:] if a.startswith("--arms=")), None)
    for c in (a for a in sys.argv[1:] if not a.startswith("--arms=")):
        run(c, arms)
