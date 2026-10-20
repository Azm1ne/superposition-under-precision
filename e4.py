"""E4: score E1 against E3 with the D12 rules (fixed before E1 results were seen).
Usage: python e4.py C2  -> results/e4/C2_summary.md, figures/e4_C2_pentagon.{pdf,png}"""
import glob, math, os, re, sys
import numpy as np
import torch
import metrics as M

AXES = {(1, 0), (-1, 0), (0, 1), (0, -1)}
DIAG = {(1, 1), (1, -1), (-1, 1), (-1, -1)}


def wilson(k, n, z=1.96):
    """Wilson 95% interval for k successes out of n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(config):
    """{arm: {lr: npz}} from results/e1/<config>/."""
    out = {}
    for f in glob.glob(f"results/e1/{config}/{config}_*_lr*.npz"):
        arm, lr = re.match(rf".*/{config}_(.+)_lr([0-9.e-]+)\.npz", f).groups()
        out.setdefault(arm, {})[float(lr)] = np.load(f)
    return out


def pick_lr(runs):
    """D12: the lr with the lowest median loss over all instances."""
    return min(runs, key=lambda lr: np.median(runs[lr]["loss"]))


def ternary_shape(W, tau=M.TAU):
    """W (I, 2, 5) ternary effective weights -> per instance 'cross', 'X' or 'other' (D12):
    exactly 4 represented columns (||W_i|| > tau) whose sign patterns are the 4 axis directions
    (cross) or the 4 diagonals (X); the fifth is not represented. Note: per-feature absmean
    ternary can never output an all-zero column (max|x| >= mean|x| rounds to +-1), so 'not
    represented' must be the norm test, not an exact zero."""
    S = np.sign(np.round(W, 9)).astype(int)
    rep = np.linalg.norm(W, axis=1) > tau
    out = []
    for k in range(len(S)):
        dirs = [tuple(S[k][:, i]) for i in range(S.shape[2]) if rep[k, i]]
        four = len(dirs) == 4 and len(set(dirs)) == 4
        out.append("cross" if four and set(dirs) == AXES else "X" if four and set(dirs) == DIAG else "other")
    return np.array(out)


INT = (2, 3, 4, 5, 6, 8)
MEASURES = {"count > m": ("nrep", lambda v, m: v > m), "D* < 0.95": ("dstar", lambda v, m: v < 0.95),
            "D* < 1 (literal D6)": ("dstar", lambda v, m: v < 1)}


def rank(a):
    """Ranks with ties averaged (1-based)."""
    return np.array([(a < v).sum() + ((a == v).sum() + 1) / 2 for v in a])


def spearman(x, y):
    rx, ry = rank(np.asarray(x, float)), rank(np.asarray(y, float))
    return float("nan") if rx.std() == 0 or ry.std() == 0 else float(np.corrcoef(rx, ry)[0, 1])


def onset(u, med, ok):
    """D13: u ascending densities, med the per-density medians. Largest d with ok() at d and at every
    sparser density; 0 if none."""
    k = int(np.cumprod(ok(med)).sum())
    return float(u[k - 1]) if k else 0.0


def h1(runs, sel, B=1000):
    """D13 onsets per arm (point estimate) and Spearman rho(log2 levels, onset) with bootstrap CI."""
    dens = runs["fp32"][sel["fp32"]]["dens"]
    u = np.unique(dens)
    groups = [np.flatnonzero(np.isclose(dens, x, rtol=1e-3)) for x in u]
    vals = {}
    for arm in runs:
        W = torch.from_numpy(runs[arm][sel[arm]]["W_eff"]).float()
        vals[arm] = {"nrep": M.n_represented(W).numpy().astype(float), "dstar": M.d_star(W).numpy()}
    m = runs["fp32"][sel["fp32"]]["W_eff"].shape[1]
    rng = np.random.default_rng(0)

    def onsets(boot):
        out = {}
        for arm, v in vals.items():
            idx = [rng.choice(g, len(g)) if boot else g for g in groups]
            out[arm] = {name: onset(u, np.array([np.median(v[key][i]) for i in idx]), lambda x: ok(x, m))
                        for name, (key, ok) in MEASURES.items()}
        return out

    def rhos(o):
        return {(g, name): spearman([np.log2(2 ** b - 1) for b in INT if f"int{b}_{g}" in o],
                                    [o[f"int{b}_{g}"][name] for b in INT if f"int{b}_{g}" in o])
                for g in ("tensor", "feature") for name in MEASURES}

    point = onsets(False)
    boot = [rhos(onsets(True)) for _ in range(B)]
    lines = ["", f"## H1: onset density per arm (D13: median over instances, drops and stays; m = {m})", "",
             "| arm | " + " | ".join(MEASURES) + " |", "|---|" + "---|" * len(MEASURES)]
    for arm in sorted(point, key=lambda a: (a != "fp32", a)):
        lines.append(f"| {arm} | " + " | ".join(f"{point[arm][n]:.3g}" for n in MEASURES) + " |")
    lines += ["", f"Spearman rho(log2 levels, onset) over INT2-INT8; 95% percentile bootstrap CI, {B} resamples "
              "(D6: rho > 0 = onset at higher density with more levels = lattice view; rho < 0 = capacity view).", ""]
    for key, r in rhos(point).items():
        bs = np.array([b[key] for b in boot])
        ok_ = bs[~np.isnan(bs)]
        ci = f"[{np.percentile(ok_, 2.5):.2f}, {np.percentile(ok_, 97.5):.2f}]" if len(ok_) else "n/a"
        lines.append(f"- per-{key[0]}, {key[1]}: rho = {r:.2f}, CI {ci} ({len(bs) - len(ok_)} undefined resamples)")
    return lines


def pooled(configs):
    """D16: lr per config by D12, then the instances of all configs (seeds) concatenated per arm.
    Returns (runs, sel) in the shape h1() takes."""
    parts = {}
    for c in configs:
        runs = load(c)
        assert runs, f"no E1 results for {c}"
        for arm, r in runs.items():
            parts.setdefault(arm, []).append(r[pick_lr(r)])
    assert all(len(v) == len(configs) for v in parts.values()), "an arm is missing from some config"
    runs = {arm: {0: {k: np.concatenate([z[k] for z in v]) for k in ("W_eff", "dens")}} for arm, v in parts.items()}
    return runs, {arm: 0 for arm in runs}


def h7(config, runs, sel):
    """D13: best-loss (and modal-of-9) phase label per grid cell, per arm, vs FP32."""
    import e0_plot
    labels = M.C4_LABELS if config == "C4" else ["extra not learned", "extra dedicated", "antipodal", "same sign"]
    cells = {}
    for arm in runs:
        r = runs[arm][sel[arm]]
        mode, best, _ = e0_plot.phase_cells(torch.from_numpy(r["W_eff"]).float(), torch.from_numpy(r["loss"]), config)
        cells[arm] = (best.numpy(), mode.numpy())
    lines = ["", "## H7: phase cells per label (best-loss / modal of 9) and agreement with FP32", "",
             "| arm | " + " | ".join(labels) + " | agree w/ fp32 (best / modal) |", "|---|" + "---|" * (len(labels) + 1)]
    for arm in sorted(cells, key=lambda a: (a != "fp32", a)):
        (b, mo), (fb, fm) = cells[arm], cells["fp32"]
        lines.append(f"| {arm} | " + " | ".join(f"{(b == i).sum()} / {(mo == i).sum()}" for i in range(len(labels)))
                     + f" | {(b == fb).mean():.2f} / {(mo == fm).mean():.2f} |")
    return lines


def load_e2(config):
    """{arm: npz} from results/e2/."""
    return {re.match(rf".*/{config}_(.+)\.npz", f).group(1): np.load(f) for f in glob.glob(f"results/e2/{config}_*.npz")}


def h5(e2, B=1000):
    """D14: per-feature loss rate under PTQ vs importance rank; per-feature vs per-tensor rescue."""
    lines = ["", "## H5: features lost under PTQ (FP32 ||W_i|| > tau, PTQ ||W_q_i|| <= tau), D14", "",
             "| arm | rho(i, loss rate) | loss rate per feature i = 0, 1, ... (- = < 10 FP32-represented) |", "|---|---|---|"]
    for arm in sorted(e2):
        r0, r1 = e2[arm]["rep_before"], e2[arm]["rep_after"]
        n0, lost = r0.sum(0), (r0 & ~r1).sum(0)
        keep = n0 >= 10
        rate = np.where(keep, lost / np.maximum(n0, 1), np.nan)
        rho = spearman(np.flatnonzero(keep), rate[keep]) if keep.sum() > 1 else float("nan")
        lines.append(f"| {arm} | {rho:.2f} | " + " ".join("-" if np.isnan(x) else f"{x:.2f}" for x in rate) + " |")
    lines += ["", "Per-feature rescue: pooled loss rate per-tensor minus per-feature (paired instances, "
              f"95% bootstrap CI, {B} resamples):", ""]
    rng = np.random.default_rng(0)
    pooled = lambda a, i: (a["rep_before"][i] & ~a["rep_after"][i]).sum() / max(a["rep_before"][i].sum(), 1)
    for base in [f"int{b}" for b in INT[::-1]] + ["ternary", "binary"]:
        t, f = e2.get(f"{base}_tensor"), e2.get(f"{base}_feature")
        if t is None or f is None:
            continue
        idx = np.arange(len(t["rep_before"]))
        diff = lambda i: pooled(t, i) - pooled(f, i)
        bs = [diff(rng.choice(idx, len(idx))) for _ in range(B)]
        lines.append(f"- {base}: tensor {pooled(t, idx):.3f}, feature {pooled(f, idx):.3f}, diff {diff(idx):+.3f} "
                     f"[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    return lines


def h6(runs, sel, e2):
    """D14: per density, (median PTQ+refit loss - median QAT loss) / median QAT loss; rho over densities."""
    u = np.unique(runs["fp32"][sel["fp32"]]["dens"])[::-1]
    med = lambda v, d, x: np.median(v[np.isclose(d, x, rtol=1e-3)])
    lines = ["", "## H6: QAT-PTQ gap per density (D14; relative gap = (PTQ+refit - QAT) / QAT)", "",
             f"| arm | rho(density, rel gap) | rel gap @ 1-S = {u[0]:.3g} / {u[len(u) // 2]:.3g} / {u[-1]:.3g} "
             "| raw PTQ rel gap, same densities | abs gap (refit), same densities |", "|---|---|---|---|---|"]
    for arm in sorted(a for a in e2 if a in runs):
        q, e = runs[arm][sel[arm]], e2[arm]
        Q = np.array([med(q["loss"], q["dens"], x) for x in u])
        R = np.array([med(e["loss_refit"], e["dens"], x) for x in u])
        P = np.array([med(e["loss_ptq"], e["dens"], x) for x in u])
        rel, raw, k = (R - Q) / Q, (P - Q) / Q, [0, len(u) // 2, -1]
        lines.append(f"| {arm} | {spearman(u, rel):.2f} | " + " / ".join(f"{rel[i]:+.2f}" for i in k) + " | "
                     + " / ".join(f"{raw[i]:+.2f}" for i in k) + " | " + " / ".join(f"{R[i] - Q[i]:.2g}" for i in k) + " |")
    return lines


def main(config):
    base = config.split("-s")[0]                     # "C2-s7" = C2 replicated with seed 7
    runs = load(config)
    if not runs:
        sys.exit(f"no E1 results for {config}")
    sel = {arm: pick_lr(r) for arm, r in runs.items()}
    d = next(iter(runs.values()))[next(iter(sel.values()))]
    dens = d["dens"]
    u = np.unique(dens)[::-1]
    at = lambda x: np.isclose(dens, x, rtol=1e-3)
    lines = [f"# E4 summary: {config} (D12 rules)", "",
             f"Provenance: commit {d['commit']}, account {d['owner']}, {d['device']}, torch {d['torch']}, seed {d['seed']}.", "",
             "| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |", "|---|---|---|---|---|"]
    pent = {}
    for arm in sorted(runs, key=lambda a: (a != "fp32", a)):
        r = runs[arm][sel[arm]]
        W = torch.from_numpy(r["W_eff"]).float()
        if base == "C2":
            p = M.is_pentagon(W).numpy()
            pent[arm] = [p[at(x)].mean() for x in u]
            k, n = p[at(0.05)].sum(), at(0.05).sum()
            lo, hi = wilson(k, n)
            pf = f"{k / n:.2f} [{lo:.2f}, {hi:.2f}]"
        else:
            pf = "n/a"
        nrep = np.median(M.n_represented(W).numpy()[at(0.05)]) if at(0.05).any() else float("nan")
        lines.append(f"| {arm} | {sel[arm]:g} | {np.median(r['loss']):.4g} | {pf} | {nrep:g} |")
    if base == "C2":
        lines += ["", "## H3: observed b* (pentagon frac >= 0.5 at 1-S = 0.05) vs E3 prediction", ""]
        for g, pred in (("feature", 3), ("tensor", 4)):
            ok = [b for b in (2, 3, 4, 5, 6, 8) if f"int{b}_{g}" in pent and pent[f"int{b}_{g}"][int(np.argmin(abs(u - 0.05)))] >= 0.5]
            lines.append(f"- per-{g}: observed b* = {('INT%d' % min(ok)) if ok else 'none <= INT8'}; E3 predicted INT{pred}.")
        lines += ["", "## H2: ternary geometry at 1-S <= 0.05 (cross / X / other)", ""]
        for g in ("tensor", "feature"):
            arm = f"ternary_{g}"
            if arm not in runs:
                continue
            sh = ternary_shape(runs[arm][sel[arm]]["W_eff"])
            for x in [x for x in u if x <= 0.05 + 1e-9]:
                m = at(x)
                c, X = (sh[m] == "cross").sum(), (sh[m] == "X").sum()
                lo, hi = wilson(c + X, m.sum())
                lines.append(f"- {arm} @1-S={x:.3g}: cross {c}, X {X}, other {(sh[m] == 'other').sum()} of {m.sum()}; "
                             f"cross+X = {(c + X) / m.sum():.2f} [{lo:.2f}, {hi:.2f}]")
    lines += ["", "## H4: binary vs ternary median loss", ""]
    for g in ("tensor", "feature"):
        b_, t_ = f"binary_{g}", f"ternary_{g}"
        if b_ in runs and t_ in runs:
            for x in (1.0, 0.05):
                if at(x).any():
                    lb = np.median(runs[b_][sel[b_]]["loss"][at(x)])
                    lt = np.median(runs[t_][sel[t_]]["loss"][at(x)])
                    lines.append(f"- per-{g} @1-S={x:g}: binary {lb:.4g}, ternary {lt:.4g}, rel. gap {(lb - lt) / lt:+.2f}")
    if base in ("C2", "C3", "C5"):
        lines += h1(runs, sel)
    if base in ("C1", "C4"):
        lines += h7(base, runs, sel)
    e2 = load_e2(config)
    if e2:
        lines += h5(e2) + h6(runs, sel, e2)
    os.makedirs("results/e4", exist_ok=True)
    open(f"results/e4/{config}_summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if base == "C2":
        import e0_plot
        plt = e0_plot.plt
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
        for a, g in zip(ax, ("tensor", "feature")):
            arms = ["fp32"] + [f"int{b}_{g}" for b in (8, 6, 5, 4, 3, 2)] + [f"ternary_{g}", f"binary_{g}"]
            cmap = plt.get_cmap("Blues")
            for i, arm in enumerate(a_ for a_ in arms if a_ in pent):
                style = dict(color=e0_plot.INK, lw=1.2, ls="--") if arm == "fp32" else dict(color=cmap(0.95 - 0.09 * i), lw=1.5)
                a.semilogx(u, pent[arm], label=arm.split("_")[0], **style)
            a.invert_xaxis()
            a.set(title=f"QAT per-{g}", xlabel="feature density 1−S")
        ax[0].set_ylabel("fraction pentagon (W_eff)")
        ax[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1), fontsize=7)
        e0_plot.save(fig, f"e4_{config}_pentagon")


if __name__ == "__main__":
    if sys.argv[1] == "pool":                        # D16: python e4.py pool C3 C3-s7 C3-s11 C3-s13
        cfgs = sys.argv[2:]
        lines = [f"# Pooled H1 (D16): {', '.join(cfgs)}"] + h1(*pooled(cfgs))
        os.makedirs("results/e4", exist_ok=True)
        open(f"results/e4/pool_{'_'.join(cfgs)}.md", "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))
    else:
        main(sys.argv[1])
