"""Score warm-start QAT runs (R20, F1) against the E2 PTQ lattice point they started from.
Usage: python diag_warm_score.py C2 int3_tensor 3   (L = 3 for INT3)
Per lr: median loss per density, kept-codes fraction and pentagon fraction at 1-S = 0.05."""
import glob, sys
import numpy as np
import torch
import metrics as M

config, arm, L = sys.argv[1], sys.argv[2], int(sys.argv[3])


def codes(W):
    """Integer lattice codes round(W / (max|W| / L)), per instance (absmax per-tensor)."""
    return np.rint(W / (np.abs(W).max((1, 2), keepdims=True) / L)).astype(int)


e = np.load(f"results/e2/{config}_{arm}.npz")
c0, dens = codes(e["W_q"]), e["dens"]
u, at = np.unique(dens)[::-1], lambda x: np.isclose(dens, x, rtol=1e-3)
print("PTQ raw   " + "  ".join(f"{x:.3g}: {np.median(e['loss_ptq'][at(x)]):.4g}" for x in (u[0], 0.05, u[-1])))
print("PTQ+refit " + "  ".join(f"{x:.3g}: {np.median(e['loss_refit'][at(x)]):.4g}" for x in (u[0], 0.05, u[-1])))
for f in sorted(glob.glob(f"results/e1_warm/{config}/{config}_{arm}_lr*.npz"), key=lambda f: float(np.load(f)["lr"])):
    r = np.load(f)
    assert np.allclose(r["dens"], dens)
    kept = (codes(r["W_eff"]) == c0).all((1, 2))
    pent = M.is_pentagon(torch.from_numpy(r["W_eff"]).float()).numpy()
    print(f"lr {float(r['lr']):g} ({r['commit']}): " + "  ".join(f"{x:.3g}: {np.median(r['loss'][at(x)]):.4g}" for x in (u[0], 0.05, u[-1]))
          + f" | @0.05 kept {kept[at(0.05)].mean():.2f}, pentagon {pent[at(0.05)].mean():.2f} | all kept {kept.sum()}/{len(kept)}")
