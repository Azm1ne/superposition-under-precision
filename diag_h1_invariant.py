"""D26: scale-invariant onset measure and seed-cluster bootstrap for H1 (C3, seeds 3, 7, 11, 13). Exploratory.
Writes results/e4/h1_invariant.md. No training. Usage: python diag_h1_invariant.py"""
import re
import numpy as np
import torch
import e4, metrics as M

torch.set_num_threads(3)
CFGS = ["C3", "C3-s7", "C3-s11", "C3-s13"]
COMMITTED = "results/e4/pool_C3_C3-s7_C3-s11_C3-s13.md"
REL = "relative count > m"
MEASURES = {**e4.MEASURES, REL: ("nrel", lambda v, m: v > m)}
B = 1000


def n_relative(W):
    """D26: number of columns with ||W_i|| > 0.5 max_j ||W_j||. Unchanged when W is rescaled."""
    n = M.norms(W)
    return (n > 0.5 * n.amax(-1, keepdim=True)).sum(-1)


def rhos(o):
    return {(g, name): e4.spearman([np.log2(2 ** b - 1) for b in e4.INT], [o[f"int{b}_{g}"][name] for b in e4.INT])
            for g in ("tensor", "feature") for name in MEASURES}


def main():
    runs, sel = e4.pooled(CFGS)
    dens = runs["fp32"][0]["dens"]
    m = runs["fp32"][0]["W_eff"].shape[1]
    u = np.unique(dens)
    seed = np.repeat(np.arange(len(CFGS)), len(dens) // len(CFGS))     # e4.pooled concatenates in CFGS order
    groups = [np.flatnonzero(np.isclose(dens, x, rtol=1e-3)) for x in u]
    cells = [[g[seed[g] == s] for s in range(len(CFGS))] for g in groups]
    assert len({len(c) for cs in cells for c in cs}) == 1, "seeds or densities are not balanced"

    vals = {}
    for arm in runs:
        assert np.array_equal(runs[arm][0]["dens"], dens)
        W = torch.from_numpy(runs[arm][0]["W_eff"]).float()
        rel = n_relative(W)
        for c in (0.25, 8.0):                                          # powers of 2: exact in floating point
            assert torch.equal(n_relative(c * W), rel), f"{arm}: measure changed under rescaling"
        vals[arm] = {"nrep": M.n_represented(W).numpy().astype(float), "dstar": M.d_star(W).numpy(),
                     "nrel": rel.numpy().astype(float)}

    def onsets(draw):
        out = {}
        for arm, v in vals.items():
            idx = [draw(k) for k in range(len(u))]
            out[arm] = {name: e4.onset(u, np.array([np.median(v[key][i]) for i in idx]), lambda x: ok(x, m))
                        for name, (key, ok) in MEASURES.items()}
        return out

    point = onsets(lambda k: groups[k])
    rng = np.random.default_rng(0)                                     # (a): same draw order as e4.h1
    boot = {"a": [rhos(onsets(lambda k: rng.choice(groups[k], len(groups[k])))) for _ in range(B)], "b": []}
    rng = np.random.default_rng(0)
    for _ in range(B):                                                 # (b): one draw of seeds for all arms and densities
        S = rng.integers(len(CFGS), size=len(CFGS))
        boot["b"].append(rhos(onsets(lambda k: np.concatenate([rng.choice(cells[k][s], len(cells[k][s])) for s in S]))))

    def ci(kind, key):
        bs = np.array([b[key] for b in boot[kind]])
        ok = bs[~np.isnan(bs)]
        lo, hi = np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan)
        return lo, hi, B - len(ok)

    rho = rhos(point)
    ref = open(COMMITTED).read()
    fails = []
    for (g, name), r in rho.items():
        if name != REL:
            lo, hi, un = ci("a", (g, name))
            line = f"- per-{g}, {name}: rho = {r:.2f}, CI [{lo:.2f}, {hi:.2f}] ({un} undefined resamples)"
            fails += [] if line in ref.splitlines() else [line]
    for arm in point:
        row = f"| {arm} | " + " | ".join(f"{point[arm][n]:.3g}" for n in e4.MEASURES) + " |"
        fails += [] if row in ref.splitlines() else [row]
    check = "PASS" if not fails else "FAIL, lines that differ:\n" + "\n".join(fails)

    L = ["# H1 with a scale-invariant measure and a seed bootstrap (D26, exploratory)", "",
         f"Written by `diag_h1_invariant.py` from {', '.join(CFGS)}; m = {m}, {len(groups[0])} instances per (arm, density). "
         "H1 stays \"not resolved\" (D16/D23).", "",
         f"Check: onsets, rho and instance CIs of the original measures equal `{COMMITTED}`: {check}. "
         "Relative count unchanged for 0.25 W and 8 W on every arm: PASS.", "",
         "Relative count = number of columns with ||W_i|| > 0.5 max_j ||W_j||; superposed when the per-density median is > m.", "",
         "## Onset density per arm (D13; 0 = no onset)", "", "| arm | " + " | ".join(MEASURES) + " |", "|---|" + "---|" * len(MEASURES)]
    for arm in sorted(point, key=lambda a: (a != "fp32", a)):
        L.append(f"| {arm} | " + " | ".join(f"{point[arm][n]:.3g}" for n in MEASURES) + " |")
    L += ["", f"## Spearman rho(log2 levels, onset), INT2-INT8; 95% percentile CIs, {B} resamples, numpy seed 0", "",
          "(a) = instance bootstrap (D16). (b) = seed-cluster bootstrap: 4 seeds drawn with replacement (one draw for all arms and "
          "densities), then instances within each drawn seed and density. With 4 seeds, (b) is coarse. "
          "CIs use the defined resamples only.", "",
          "| scale | measure | rho | CI (a) | undefined (a) | CI (b) | undefined (b) |", "|---|---|---|---|---|---|---|"]
    for key, r in rho.items():
        if key[1] in ("count > m", "D* < 0.95", REL):
            (al, ah, au), (bl, bh, bu) = ci("a", key), ci("b", key)
            L.append(f"| per-{key[0]} | {key[1]} | {'undefined' if np.isnan(r) else f'{r:.2f}'} | [{al:.2f}, {ah:.2f}] | {au} "
                     f"| [{bl:.2f}, {bh:.2f}] | {bu} |")
    L += ["", "## Reading (D26)", ""]
    for g in ("tensor", "feature"):
        lo, hi, un = ci("b", (g, REL))
        if np.isnan(rho[g, REL]):
            same = all(point[f"int{b}_{g}"][REL] == point["fp32"][REL] for b in e4.INT)
            txt = (f"the onset is {'equal to FP32' if same else 'the same'} at every INT, so rho is undefined; that is the result "
                   f"({un} of {B} resamples (b) undefined)")
        elif lo > 0 or hi < 0:
            txt = f"CI (b) excludes 0: the scale-invariant measure points to rho {'> 0 (lattice view)' if lo > 0 else '< 0 (capacity view)'}; {un} undefined resamples"
        else:
            txt = f"CI (b) includes 0: the scale-invariant measure does not point to a direction; {un} undefined resamples"
        L.append(f"- per-{g}: {txt}.")
    open("results/e4/h1_invariant.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    assert not fails, "committed D16 numbers not reproduced"


if __name__ == "__main__":
    main()
