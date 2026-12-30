"""Score E5 by DECISIONS D24. Usage: python e5_score.py > results/e5/summary.md"""
import glob
import numpy as np
from e4 import load, load_e2, pick_lr
from e5 import LEVELS, SEEDS
from e1 import LRS

POINT, CUT = {"C2": 0.001, "C3": 1.0}, -0.05
REM = ("cosine", "cosfreeze")


def med(v, d, x):
    return np.median(v[np.isclose(d, x, rtol=1e-3)])


def delta(run, ptq, x):
    q = med(run["loss"], run["dens"], x)
    return (med(ptq["loss_refit"], ptq["dens"], x) - q) / q


def verdict(ds):
    bad = sum(d <= CUT for d in ds)
    return "deficit remains" if bad >= len(ds) - 1 else "deficit removed" if bad <= 1 else "mixed"


if __name__ == "__main__":
    print("# E5: do learning-rate decay and weight freezing remove the per-tensor QAT deficit?")
    for base, seeds in SEEDS.items():
        e1, e2 = {c: load(c) for c in seeds}, {c: load_e2(c) for c in seeds}
        x = POINT[base]
        f = glob.glob(f"results/e5/{base}/{base}_int3_tensor_none_lr0.0003.npz")
        if f:
            a, b = np.load(f[0]), e1[base]["int3_tensor"][3e-4]
            gap = max(abs(med(a["loss"], a["dens"], u) / med(b["loss"], b["dens"], u) - 1) for u in np.unique(a["dens"]))
            print(f"\n{base} sanity: bitwise W_eff equal to E1 = {np.array_equal(a['W_eff'], b['W_eff'])}, "
                  f"max per-density median-loss difference {gap:.2%} (must be < 5%)")
        print(f"\n## {base}, Delta at 1-S = {x:g} (negative: PTQ + re-fit better)\n\n| arm | QAT | "
              + " | ".join(seeds) + " | verdict | mean frozen | picked lr |\n|" + "---|" * (len(seeds) + 5))
        for arm in LEVELS:
            for rem in ("constant lr",) + REM:
                ds, fr, lrs, curves = [], [], [], []
                for c in seeds:
                    if rem == "constant lr":
                        runs, lr = e1[c][arm], pick_lr(e1[c][arm])
                    else:
                        fs = {l: f"results/e5/{base}/{c}_{arm}_{rem}_lr{l:g}.npz" for l in LRS}
                        if not all(glob.glob(p) for p in fs.values()):
                            break
                        runs = {l: np.load(p) for l, p in fs.items()}
                        lr = min(runs, key=lambda l: np.median(runs[l]["loss_sel"]))
                        fr.append(runs[lr]["frozen"].mean())
                    ds.append(delta(runs[lr], e2[c][arm], x))
                    lrs.append(f"{lr:g}")
                    curves.append([delta(runs[lr], e2[c][arm], u) for u in np.unique(runs[lr]["dens"])[::-1]])
                if len(ds) < len(seeds):
                    print(f"| {arm} | {rem} | (runs missing) |")
                    continue
                v = verdict(ds) + (" (scored cell)" if rem == "constant lr" and verdict(ds) == "deficit remains" else "")
                print(f"| {arm} | {rem} | " + " | ".join(f"{d:+.2f}" for d in ds)
                      + f" | {v} | {np.mean(fr) if fr else 0:.2f} | {', '.join(lrs)} |")
                m = np.median(curves, 0)
                print(f"<!-- {arm} {rem} median-over-seeds Delta, dense to sparse: " + " ".join(f"{z:+.2f}" for z in m) + " -->")
