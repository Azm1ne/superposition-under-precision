"""Figures + summary for E0. Reads results/e0/*.pt, writes figures/e0_*.{pdf,png}."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import torch
import metrics as M

IN, OUT = "results/e0", "figures"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # validated (dataviz), fixed order
INK, MUTED = "#0b0b0b", "#52514e"
STICKY = {"1": 1, "3/4": 3 / 4, "2/3": 2 / 3, "1/2": 1 / 2, "2/5": 2 / 5, "3/8": 3 / 8}  # TMS D_i lines
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "lines.linewidth": 2})


def load(name):
    p = f"{IN}/{name}.pt"
    return torch.load(p) if os.path.exists(p) else None


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.pdf")


def by_density(r):
    """unique densities (descending) and, per density, the instance indices."""
    u = r["dens"].unique().flip(0)
    return u, [torch.nonzero(r["dens"] == d).flatten() for d in u]


def c2(r):
    u, idx = by_density(r)
    pent = M.is_pentagon(r["W"])
    show = [1.0, 0.1, 0.05, 0.01, 0.001]
    fig, ax = plt.subplots(1, len(show) + 1, figsize=(7.2, 2.0), gridspec_kw={"width_ratios": [1] * len(show) + [1.8], "wspace": 0.45})
    for a, d in zip(ax, show):
        k = int((u - d).abs().argmin())
        best = idx[k][r["loss"][idx[k]].argmin()]
        W = r["W"][best]
        for i in range(5):
            a.plot([0, W[0, i]], [0, W[1, i]], color=CAT[0], lw=1)
            a.plot(W[0, i], W[1, i], "o", color=CAT[0], ms=4, mec="white", mew=1)
        a.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal", xticks=[], yticks=[])
        a.axis("off")
        a.set_title(f"1−S = {u[k]:.3g}\n" + ("pentagon" if pent[best] else "—"), color=INK, fontsize=7)
    frac = [pent[i].float().mean().item() for i in idx]
    ax[-1].semilogx(u, frac, color=CAT[0], marker="o", ms=3)
    ax[-1].invert_xaxis()
    ax[-1].set(xlabel="feature density 1−S", ylabel="fraction pentagon", ylim=(-0.05, 1.05))
    ax[-1].yaxis.tick_right(); ax[-1].yaxis.set_label_position("right")
    ax[-1].spines[["left"]].set_visible(False); ax[-1].spines[["right"]].set_visible(True)
    fig.suptitle("C2 (n=5, m=2, I=1): best-loss instance per density; pentagon = all gaps 72°±10°", color=INK, y=1.05)
    save(fig, "e0_c2_pentagon")
    k = int((u - 0.05).abs().argmin())
    return f"C2: pentagon fraction at 1−S=0.05: {frac[k]:.2f} of {len(idx[k])}; best-loss is pentagon: {bool(pent[idx[k][r['loss'][idx[k]].argmin()]])}"


def c3(r, lin):
    u, idx = by_density(r)
    nr = M.n_represented(r["W"]).float()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.2))
    q = torch.stack([nr[i].quantile(torch.tensor([0.25, 0.5, 0.75])) for i in idx])
    ax[0].fill_between(u, q[:, 0], q[:, 2], color=CAT[0], alpha=0.2, lw=0)
    ax[0].semilogx(u, q[:, 1], color=CAT[0], label="ReLU (median, IQR)")
    if lin is not None:
        ul, il = by_density(lin)
        ax[0].semilogx(ul, [M.n_represented(lin["W"][i]).float().median() for i in il], color=CAT[1], label="linear")
    ax[0].axhline(5, color=MUTED, lw=0.8, ls=":")
    ax[0].text(u[-1], 4.85, "m = 5", color=MUTED, ha="right", va="top")
    ax[0].invert_xaxis()
    ax[0].set(xlabel="feature density 1−S", ylabel="# represented (‖W_i‖>0.5)", ylim=(4, None))
    ax[0].legend(frameon=False)
    best = torch.stack([M.norms(r["W"][i[r["loss"][i].argmin()]][None])[0] for i in idx])
    im = ax[1].imshow(best, aspect="auto", cmap="Blues", vmin=0, vmax=1.2)
    ax[1].set(xlabel="feature i (importance 0.7^i)", ylabel="1−S",
              yticks=range(0, len(u), 4), yticklabels=[f"{d:.2g}" for d in u[::4]])
    fig.colorbar(im, ax=ax[1], label="‖W_i‖ (best-loss instance)")
    fig.suptitle("C3 (n=20, m=5): superposition emerges as density falls", color=INK)
    save(fig, "e0_c3_represented")
    return (f"C3: median #represented at 1−S=1: {q[0, 1]:.0f}, at {u[-1]:.3g}: {q[-1, 1]:.0f}"
            + ("" if lin is None else f"; linear max #represented over all densities: {int(M.n_represented(lin['W']).max())}"))


def c5(r):
    x = 1 / r["dens"]
    ds = M.d_star(r["W"])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
    ax[0].semilogx(x, ds, "o", color=CAT[0], ms=3, mec="white", mew=0.5)
    ax[1].semilogx(x[:, None].expand(-1, 400).flatten(), M.d_i(r["W"]).flatten(), ".", color=CAT[0], ms=1, alpha=0.15)
    for a, lines in ((ax[0], ["1", "1/2"]), (ax[1], list(STICKY))):
        for s in lines:
            a.axhline(STICKY[s], color=MUTED, lw=0.6, ls=":")
            a.text(x.max() * 1.15, STICKY[s], s, color=MUTED, va="center")
    ax[0].set(xlabel="1/(1−S)", ylabel="D* = m/‖W‖²_F", ylim=(0, 1.1))
    ax[1].set(xlabel="1/(1−S)", ylabel="D_i (all features, all instances)", ylim=(0, 1.1))
    fig.suptitle("C5 (n=400, m=30, I=1): TMS reports D* sticky at 1 and 1/2; D_i lines at ¾ ⅔ ½ ⅖ ⅜", color=INK)
    save(fig, "e0_c5_dstar")
    near = lambda v: ((ds - v).abs() < 0.03).float().mean().item()
    return f"C5: fraction of instances with D* within 0.03 of 1: {near(1):.2f}, of 1/2: {near(0.5):.2f}"


def phase_cells(W, loss, config):
    """C1/C4 grid (20 importances x 20 densities x 10 models) -> per-cell labels (modal of 9, best-loss),
    each (20, 20), plus per-instance |cos| (C4) or None."""
    lab, cos = (M.phase_c1(W), None) if config == "C1" else M.phase_c4(W)
    L = loss.view(400, 10)
    lab = lab.view(400, 10)
    keep = torch.ones_like(L, dtype=torch.bool)
    keep[torch.arange(400), L.argmax(1)] = False                  # TMS: discard highest-loss model
    mode = torch.stack([lab[p][keep[p]].mode().values for p in range(400)]).view(20, 20)
    return mode, lab[torch.arange(400), L.argmin(1)].view(20, 20), cos


def phase(r, config, labels):
    mode, best, cos = phase_cells(r["W"], r["loss"], config)
    imp = r["imp"][::10, -1].view(20, 20)[:, 0]
    dens = r["dens"][::10].view(20, 20)[0]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, grid_, title in ((axs[0], mode, "modal of 9 (TMS: drop worst of 10)"), (axs[1], best, "best-loss model")):
        ax.pcolormesh(dens, imp, grid_, cmap=ListedColormap(CAT[:len(labels)]), vmin=-0.5,
                      vmax=len(labels) - 0.5, shading="nearest", edgecolors="#fcfcfb", linewidth=0.3)
        ax.set(xscale="log", yscale="log", xlabel="feature density 1−S")
        ax.invert_xaxis()
        ax.set_title(title, color=INK, fontsize=8)
    axs[0].set_ylabel("extra feature importance")
    axs[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CAT[i]) for i in range(len(labels))],
                  labels=labels, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.suptitle(f"{config} phase diagram, 10 models per point", color=INK, y=1.06)
    save(fig, f"e0_{config.lower()}_phase")
    counts = {labels[i]: (int((mode == i).sum()), int((best == i).sum())) for i in range(len(labels))}
    extra = "" if cos is None else f"; ambiguous labels (|cos|<0.9): {(cos < 0.9).float().mean():.3f}"
    return f"{config}: grid points per label (modal, best-loss) {counts}{extra}"


def main():
    out = []
    if (r := load("C2")) is not None: out.append(c2(r))
    if (r := load("C3")) is not None: out.append(c3(r, load("C3_linear")))
    if (r := load("C5")) is not None: out.append(c5(r))
    if (r := load("C1")) is not None: out.append(phase(r, "C1", ["extra not learned", "extra dedicated", "antipodal", "same sign (local min)"]))
    if (r := load("C4")) is not None: out.append(phase(r, "C4", M.C4_LABELS))
    print("\n".join(out))


if __name__ == "__main__":
    main()
