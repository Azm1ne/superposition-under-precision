"""R1 (length rule on C2 checkpoints) and R7 (rounding-resolution null), session 11.
Criteria fixed in LAB_NOTEBOOK 2026-10-20 14:55 before this ran. Geometry only, no training.
Writes results/e4/r1_r7.md."""
import json, math
import numpy as np
import torch
import e4, lattice as Lt, metrics as M, quantlib as Q

SEEDS = ["C2", "C2-s7", "C2-s11", "C2-s13", "C2-s17", "C2-s19"]
BITS = [2, 3, 4, 5, 6, 8]
THETAS = [5, 7.5, 10, 15]
DIMS = {"tensor": (-2, -1), "feature": (-2,)}
RHO = 0.10


def pent(W, tol, length):
    """Pentagon test of metrics.is_pentagon at tolerance tol; length=True adds spread <= RHO."""
    ok = M.is_pentagon(torch.as_tensor(W).float(), tol_deg=tol).numpy()
    return ok & (spread(W) <= RHO) if length else ok


def spread(W):
    """Column-norm spread of W (..., 2, 5); lattice.norm_spread takes (..., 5, 2)."""
    return Lt.norm_spread(np.swapaxes(W, -1, -2))


def bstar(frac):
    ok = [b for b in BITS if frac[b] >= 0.5]
    return f"INT{min(ok)}" if ok else ">INT8"


def trained(cfg, src, g):
    """{b: W (20, 2, 5)} at 1-S = 0.05, QAT at the D12 lr or PTQ W_q."""
    out = {}
    runs = e4.load(cfg) if src == "QAT" else None
    for b in BITS:
        if src == "QAT":
            r = runs[f"int{b}_{g}"][e4.pick_lr(runs[f"int{b}_{g}"])]
            W, d = r["W_eff"], r["dens"]
        else:
            z = np.load(f"results/e2/{cfg}_int{b}_{g}.npz")
            W, d = z["W_q"], z["dens"]
        out[b] = W[np.isclose(d, 0.05)].astype(np.float64)
    return out


def ideal(n=10_000, seed=0):
    phi = np.random.default_rng(seed).uniform(0, 2 * np.pi / 5, n)
    a = phi[:, None] + 2 * np.pi / 5 * np.arange(5)
    return np.stack([np.cos(a), np.sin(a)], 1)                      # (n, 2, 5), unit columns


def main():
    L = ["# R1 / R7 (session 11): criteria in LAB_NOTEBOOK 2026-10-20 14:55", ""]
    data = {(cfg, src, g): trained(cfg, src, g) for cfg in SEEDS for src in ("QAT", "PTQ") for g in DIMS}

    # ---- R1
    L += ["## R1: per-tensor pentagon with the 10% length rule, C2, 1-S = 0.05", "",
          "spread = (max - min) / mean column norm. Cells: angle-only fraction / length-aware fraction.", ""]
    for g in ("tensor", "feature"):
        L += [f"### per-{g}", "", "| seed | src | " + " | ".join(f"INT{b}" for b in BITS) + " | b* angle | b* length | median spread of angle pentagons INT3 / INT4 |",
              "|---|---|" + "---|" * len(BITS) + "---|---|---|"]
        for src in ("QAT", "PTQ"):
            for cfg in SEEDS:
                Wb = data[cfg, src, g]
                fa = {b: pent(Wb[b], 10, False).mean() for b in BITS}
                fl = {b: pent(Wb[b], 10, True).mean() for b in BITS}
                med = []
                for b in (3, 4):
                    s = spread(Wb[b])[pent(Wb[b], 10, False)]
                    med.append(f"{np.median(s):.3f}" if len(s) else "-")
                L.append(f"| {cfg} | {src} | " + " | ".join(f"{fa[b]:.2f} / {fl[b]:.2f}" for b in BITS)
                         + f" | {bstar(fa)} | {bstar(fl)} | {' / '.join(med)} |")
        L.append("")
    for src in ("QAT", "PTQ"):
        k = sum(bstar({b: pent(data[c, src, 'tensor'][b], 10, True).mean() for b in BITS}) == "INT4" for c in SEEDS)
        n3 = sum(int(pent(data[c, src, 'tensor'][3], 10, True).sum()) for c in SEEDS)
        L.append(f"- **{src} per-tensor b*_len = INT4 on {k} of {len(SEEDS)} seeds.** Sanity: length-aware INT3 pentagons = {n3} of {20 * len(SEEDS)} instances (prediction 0).")
    L.append("")

    # ---- R7
    front = json.load(open("results/e3/frontier.json"))
    P = torch.from_numpy(ideal())
    L += ["## R7: rounding-resolution null (10,000 ideal pentagons, random rotation)", "",
          "Fractions at tolerance theta. null = int_sym of the ideal pentagon; control = ideal + Gaussian noise of the same RMS as that rounding error.", ""]
    null, ctrl = {}, {}
    rng = np.random.default_rng(1)
    for g, dims in DIMS.items():
        for b in BITS:
            Wq = Q.int_sym(P, b, dims=dims).numpy()
            rms = math.sqrt(((Wq - P.numpy()) ** 2).mean())
            Wc = P.numpy() + rng.normal(0, rms, P.shape)
            for th in THETAS:
                null[g, b, th] = (pent(Wq, th, False).mean(), pent(Wq, th, True).mean())
                ctrl[g, b, th] = (pent(Wc, th, False).mean(), pent(Wc, th, True).mean())
            L.append(f"- per-{g} INT{b}: rounding RMS {rms:.4f}; null angle-only frac at 5/7.5/10/15 deg: "
                     + ", ".join(f"{null[g, b, th][0]:.3f}" for th in THETAS)
                     + "; length-aware: " + ", ".join(f"{null[g, b, th][1]:.3f}" for th in THETAS)
                     + "; control angle-only: " + ", ".join(f"{ctrl[g, b, th][0]:.3f}" for th in THETAS))
    L += ["", "| group | rule | theta | lattice b* | null b* | control b* | observed QAT b* (6 seeds) | observed PTQ b* (6 seeds) |",
          "|---|---|---|---|---|---|---|---|"]
    for g in DIMS:
        for length in ((False, True) if g == "tensor" else (False,)):
            for th in THETAS:
                lat = [b for b in BITS if any(e <= th and (s <= RHO or not length) for e, s, _ in front[f"per-{g}"][str(b)])]
                lat = f"INT{min(lat)}" if lat else ">INT8"
                nb = bstar({b: null[g, b, th][int(length)] for b in BITS})
                cb = bstar({b: ctrl[g, b, th][int(length)] for b in BITS})
                obs = {src: [bstar({b: pent(data[c, src, g][b], th, length).mean() for b in BITS}) for c in SEEDS]
                       for src in ("QAT", "PTQ")}
                L.append(f"| per-{g} | {'angle+length' if length else 'angle'} | {th} | {lat} | {nb} | {cb} | "
                         f"{', '.join(obs['QAT'])} | {', '.join(obs['PTQ'])} |")
    open("results/e4/r1_r7.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
