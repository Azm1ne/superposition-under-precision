"""Exploratory (R13/R17 follow-up): QAT warm-started from the E0 FP32 model instead of a random init.
Same seed, data stream, steps and lrs as E1. Usage: python e1_warm.py C2 int3_tensor,int4_tensor [lr,lr,...]
Writes results/e1_warm/{config}/{config}_{arm}_lr{lr}.npz (same fields as E1)."""
import os, platform, sys, time
import numpy as np
import torch
import tms
from e0 import git_commit
from e1 import ARMS, LRS

COMMIT = git_commit()

if __name__ == "__main__":
    config, arms = sys.argv[1], sys.argv[2].split(",")
    lrs = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else LRS
    r = torch.load(f"results/e0/{config}.pt")
    out = f"results/e1_warm/{config}"
    os.makedirs(out, exist_ok=True)
    for arm in arms:
        for lr in lrs:
            path = f"{out}/{config}_{arm}_lr{lr:g}.npz"
            if os.path.exists(path):
                continue
            t0 = time.time()
            W, b = tms.train(r["W"].shape[1], r["imp"], r["dens"], 10_000, 1024, lr, r["seed"], quant=ARMS[arm],
                             init=(r["W"], r["b"]))
            Weff = ARMS[arm](W)
            loss = tms.eval_loss(Weff, b, r["imp"], r["dens"])
            np.savez_compressed(path, W_latent=W.numpy(), W_eff=Weff.numpy(), b=b.numpy(), imp=r["imp"].numpy(),
                                dens=r["dens"].numpy(), loss=loss.numpy(), config=config, arm=arm, lr=lr,
                                seed=r["seed"], steps=10_000, commit=COMMIT, torch=torch.__version__,
                                python=platform.python_version(), threads=torch.get_num_threads(),
                                cmd=" ".join(sys.argv), init="results/e0/" + config + ".pt",
                                wall_s=round(time.time() - t0, 1))
            print(f"{config} {arm} lr={lr:g} warm: {time.time() - t0:.0f}s, median loss {np.median(loss.numpy()):.4g}", flush=True)
