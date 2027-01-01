"""Paper figures, all regenerated from saved results (no hand-made schematics).
Usage: python paper_figs.py [name ...]   (no name = all). Writes figures/<name>.{pdf,png}.

House style: the figures4papers conventions as adopted (and partly rejected) by the grokking
project (its plan §9). Their code is CC BY-NC, so nothing is copied, only conventions:
Helvetica-like sans, no top/right spines, frameless legends, neutrals for what recedes, one
saturated accent in diagrams, black-edged hatched bars, vector PDF with TrueType fonts.
Rejected: huge canvases (we draw at print size, text >= 7 pt), cut bar axes, usetex.
"""
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
import e4
import lattice
import metrics as M
from e0_plot import phase_cells

# --- style: one block for every figure -----------------------------------------------------
# IEEEtran conference: \textwidth = 516 pt = 7.14 in, \columnwidth = 252 pt = 3.49 in.
TEXT, COL = 7.14, 3.49
FS, FS_SMALL = 8, 8   # 8 pt everywhere
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL,
    "ytick.labelsize": FS_SMALL, "legend.fontsize": FS_SMALL, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})
# Grokking house palette (validated there with the dataviz validator: all checks pass in this
# order; blue and purple never adjacent). Neutrals for what should recede.
BLUE, RED, TEAL, PURPLE = "#2A64AD", "#B64342", "#1B9AA6", "#9A4D8E"
INK, DARK, MUTE, FAINT = "#272727", "#4D4D4D", "#767676", "#CFCECE"
TINT = {BLUE: "#EAF0F8", RED: "#F7ECEC", TEAL: "#E8F5F6", PURPLE: "#F4EDF3", MUTE: "#F2F2F2"}
OUT = "figures"
C2_SEEDS = ["C2", "C2-s7", "C2-s11", "C2-s13", "C2-s17", "C2-s19"]   # missing seeds are skipped
C3_SEEDS = ["C3", "C3-s7", "C3-s11", "C3-s13"]


def save(fig, name, width):
    """Save at exactly `width` inches (tight bbox), so every font size is the printed size."""
    pad = plt.rcParams["savefig.pad_inches"]
    for _ in range(6):
        fig.canvas.draw()
        w = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * pad
        if abs(w - width) < 0.003:
            break
        fig.set_size_inches(fig.get_figwidth() + width - w, fig.get_figheight())
    assert abs(w - width) < 0.01, f"{name}: text wider than {width} in; wrap it"
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print("wrote", f"{OUT}/{name}.pdf")


def seeds(cfgs):
    """Configs whose E1 pull is complete (all 51 npz); in-flight pulls are skipped."""
    import glob
    return [c for c in cfgs if len(glob.glob(f"results/e1/{c}/{c}_*_lr*.npz")) == 51]


def box(ax, xy, w, h, text, color=MUTE, fs=FS):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=TINT.get(color, "white"), ec=color, lw=1.0))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def arrow(ax, a, b, color=MUTE):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, shrinkA=0, shrinkB=0))


# --- schematics ----------------------------------------------------------------------------
VERDICTS = [  # (hypothesis, plain statement, result, tag); numbers from results/e4 and the paper. Order = H1-H7.
    ("H1", "Fewer levels shift the onset of superposition", "pooled test over 4 seeds is not resolved", "unresolved"),
    ("H2", "Per-tensor ternary keeps 4 features as a cross or X", "6 of 6 seeds", "holds"),
    ("H3", "Per feature: the pentagon returns at INT3", "QAT 5 of 6 seeds, PTQ 6 of 6", "holds"),
    ("H3", "Per tensor: it returns at INT4, equal lengths", "QAT 2 of 6, PTQ 6 of 6 (angles only: 6, 5)", "mixed"),
    ("H4", "Binary catches up with ternary when sparse", "gap larger at density 0.055 than 1, 4 of 4 seeds", "fails"),
    ("H5", "PTQ removes the least important features first", "absmax: yes; per-tensor ternary, binary: reversed", "fails"),
    ("H6", "Quantized training beats PTQ when sparse", "ternary: yes; per-tensor INT3, INT4: reversed", "mixed"),
    ("H7", "Ternary shrinks where 2 features share 1 dim", "per-tensor, 3 of 3 seeds", "holds"),
]


def pipeline():
    """Fig. 1: methodology and results, readable without the paper (figures4papers conventions, no code
    copied). No internal codes (E0-E4, C1-C5) appear; H1-H7 are named in the panel title because the
    Results use them. (a) The study as plain steps, with the model and the quantizers drawn.
    (b) Each pre-registered hypothesis in words, with its verdict written out (greyscale-safe)."""
    H = 2.55   # data units are inches (equal aspect, xlim = TEXT), so boxes are sized to their 8 pt text
    fig = plt.figure(figsize=(TEXT, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set(xlim=(0, TEXT), ylim=(0, H), aspect="equal")
    top = H - 0.02
    ax.text(0.0, top, "(a) What we did", fontsize=FS, weight="bold", va="top")
    # toy model, drawn: n inputs -> m hidden -> n outputs, one shared W
    box(ax, (0.0, 1.0), 0.92, 1.3, "")
    ax.text(0.46, 2.22, "toy model", ha="center", va="top", fontsize=FS, weight="bold", color=INK)
    yin, yh = np.linspace(1.5, 1.98, 5), np.array([1.63, 1.85])
    for y in yin:
        for yy in yh:
            ax.plot([0.18, 0.46], [y, yy], color=BLUE, lw=0.35, alpha=0.5)
            ax.plot([0.46, 0.74], [yy, y], color=BLUE, lw=0.35, alpha=0.5)
    for x, ys, c in ((0.18, yin, MUTE), (0.46, yh, BLUE), (0.74, yin, MUTE)):
        for y in ys:
            ax.add_patch(Circle((x, y), 0.032, fc="white", ec=c, lw=0.7, zorder=3))
    ax.text(0.46, 1.4, "$n$ features\ninto $m < n$\ndimensions", ha="center", va="top", fontsize=FS_SMALL,
            color=INK, linespacing=1.05)
    # quantizers: the 8 named, and the two scale rules drawn on a 2 x 5 weight matrix (a column = one feature).
    # Blue alpha ramp (figures4papers: same hue, varying alpha) = one shade per scale, so it reads in greyscale.
    ax.text(0.0, 0.95, "8 quantizers", fontsize=FS_SMALL, color=INK, weight="bold", va="top")
    ax.text(0.0, 0.725, "binary, ternary,\nINT2, 3, 4, 5, 6, 8", fontsize=FS_SMALL, color=DARK, va="center", linespacing=1.0)
    cw, ch, yt, yf = 0.124, 0.09, 0.36, 0.14   # matrix cell; bottom of the per-tensor and per-feature icons
    ax.text(0.0, 0.058, "$s$ = scale of the levels", fontsize=FS_SMALL, color=DARK, va="center")
    ax.add_patch(Rectangle((0, yt), 5 * cw, 2 * ch, fc=BLUE, alpha=0.35, ec="none"))   # per tensor: 1 block, 1 scale
    ax.text(2.5 * cw, yt + ch, "$s$", ha="center", va="center", fontsize=FS_SMALL, color=INK)
    for j, a in enumerate((0.2, 0.5, 0.3, 0.6, 0.4)):   # per feature: 5 columns, 5 scales
        ax.add_patch(Rectangle((j * cw + 0.006, yf), cw - 0.012, 2 * ch, fc=BLUE, alpha=a, ec="none"))
        ax.text((j + 0.5) * cw, yf + ch, "$s$", ha="center", va="center", fontsize=FS_SMALL, color=INK)
    for y0 in (yt, yf):   # faint cell grid, so both read as the same 2 x 5 matrix
        ax.plot([0, 5 * cw], [y0 + ch] * 2, color="white", lw=0.5)
    for j in range(1, 5):
        ax.plot([j * cw] * 2, [yt, yt + 2 * ch], color="white", lw=0.5)
    for y0, rule, note in ((yt, "per tensor", "one $s$ for all"), (yf, "per feature", "one $s$ each")):
        ax.text(0.72, y0 + ch + 0.035, rule, fontsize=FS_SMALL, color=DARK, va="center")
        ax.text(0.72, y0 + ch - 0.06, note, fontsize=FS_SMALL, color=MUTE, va="center")
    # the three models: FP32 and QAT both start from the toy model (QAT is NOT trained from the FP32 weights:
    # e1.py calls tms.train without init); PTQ quantizes the FP32 model
    box(ax, (1.04, 1.02), 0.86, 0.56, "train with\nfull precision\n32-bits (FP32)")
    box(ax, (2.04, 1.72), 0.86, 0.56, "train with\nquantized\nweights (QAT)")
    box(ax, (2.04, 1.02), 0.86, 0.56, "quantize\nafter training\n(PTQ)")
    arrow(ax, (0.92, 1.3), (1.04, 1.3)); arrow(ax, (1.9, 1.3), (2.04, 1.3))
    arrow(ax, (0.92, 2.0), (2.04, 2.0))
    # the lattice prediction: no training (blue = the key idea), with the 8 ternary directions drawn
    box(ax, (1.5, 0.1), 1.4, 0.7, "", BLUE)
    ax.text(1.58, 0.45, "predictions\nonly from\ngeometry\nwithout any\ntraining", va="center", fontsize=FS_SMALL,
            color=INK, linespacing=1.05)
    cx, cy = 2.53, 0.58
    for t in np.radians(45 * np.arange(8)):
        x, y = cx + 0.15 * np.cos(t), cy + 0.15 * np.sin(t)
        ax.plot([cx, x], [cy, y], color=BLUE, lw=0.7)
        ax.add_patch(Circle((x, y), 0.024, fc=BLUE, ec="none", zorder=3))
    ax.text(cx, 0.36, "ternary: only\n8 directions", ha="center", va="top", fontsize=FS_SMALL, color=BLUE,
            linespacing=1.05)
    # score: "written", not "fixed before the data": the pooled H1 rule and the H6 rule came after part of theirs
    box(ax, (3.04, 0.62), 0.5, 1.66, "", RED)
    ax.text(3.29, 1.45, "score\nwith\nwritten\nrules", ha="center", va="center",
            fontsize=FS_SMALL, color=RED, linespacing=1.1)
    arrow(ax, (2.9, 2.0), (3.04, 2.0)); arrow(ax, (2.9, 1.3), (3.04, 1.3))
    ax.annotate("", (3.29, 0.62), (2.9, 0.45), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.0,
                connectionstyle="angle,angleA=0,angleB=90", shrinkA=0, shrinkB=0))
    # (b) verdicts. figures4papers semantics: green = positive, red = contrast, gold = highlight, grey = neutral.
    x0 = 3.64
    ax.text(x0, top, "(b) What we found (H1–H7: our hypotheses)", fontsize=FS, weight="bold", va="top")
    tag = {"holds": "#8BCF8B", "fails": "#E9A6A1", "mixed": "#FFD700", "unresolved": FAINT}
    y = top - 0.36
    for h, claim, res, t in VERDICTS:  # tag 0.64 in wide: "unresolved" is 0.59 in at 8 pt bold
        ax.add_patch(FancyBboxPatch((x0, y - 0.085), 0.64, 0.17, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=tag[t], ec="none"))
        ax.text(x0 + 0.32, y, t, ha="center", va="center", fontsize=FS_SMALL, color=INK, weight="bold")
        ax.text(x0 + 0.71, y, h, va="center", fontsize=FS_SMALL, color=MUTE, weight="bold")
        ax.text(x0 + 0.93, y, claim, va="center", fontsize=FS_SMALL, color=INK)
        ax.text(x0 + 0.93, y - 0.135, res, va="center", fontsize=FS_SMALL, color=DARK)
        y -= 0.28
    save(fig, "fig0_pipeline", TEXT)


def model():
    """The TMS model as a network: n features squeezed into m dimensions by one tied W.
    Equal aspect, so the axes fill the figure width (fig is taller than the data needs)."""
    n = 5
    fig = plt.figure(figsize=(COL, 1.55))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set(xlim=(-0.6, 8.6), ylim=(-1.0, 3.6)); ax.set_aspect("equal", adjustable="datalim")
    yin = np.linspace(0.0, 2.6, n); yh = np.array([0.95, 1.65])
    for y in yin:
        for yy in yh:
            ax.plot([0.25, 3.75], [y, yy], color=BLUE, lw=0.7, alpha=0.5)
            ax.plot([4.25, 7.75], [yy, y], color=BLUE, lw=0.7, alpha=0.5)
    for x, ys, c in ((0.0, yin, MUTE), (4.0, yh, BLUE), (8.0, yin, MUTE)):
        for y in ys:
            ax.add_patch(Circle((x, y), 0.24, fc="white", ec=c, lw=1.1, zorder=3))
    ax.text(0.0, -0.45, "input $x$ ($n$)", ha="center", va="top", fontsize=FS_SMALL)
    ax.text(4.0, 0.55, "hidden $h$ ($m<n$)", ha="center", va="top", fontsize=FS_SMALL, color=BLUE)
    ax.text(8.0, -0.45, "output $\\hat{x}$ ($n$)", ha="center", va="top", fontsize=FS_SMALL)
    ax.text(2.0, 3.0, "$h = \\hat{W}x$", ha="center", fontsize=FS, color=BLUE)
    ax.text(6.0, 3.0, "$\\hat{x} = \\mathrm{ReLU}(\\hat{W}^{T}\\!h + b)$", ha="center", fontsize=FS, color=BLUE)
    save(fig, "fig_model", COL)


def quantizers():
    """What each quantizer does to one weight w, for one scale group with max|W| = 1 and
    mean|W| = 0.45 (illustrative values, stated in the caption)."""
    w = np.linspace(-1, 1, 2001); amax, amean = 1.0, 0.45
    s3 = amax / 3
    rules = [("INT3 (absmax)", s3 * np.clip(np.round(w / s3), -3, 3)),
             ("ternary (absmean)", amean * np.clip(np.round(w / amean), -1, 1)),
             ("binary", amean * np.where(w >= 0, 1, -1))]
    fig, axs = plt.subplots(1, 3, figsize=(COL, 1.45), sharey=True)
    for ax, (t, q) in zip(axs, rules):
        ax.plot(w, w, color=FAINT, lw=0.8, ls="--")
        ax.plot(w, q, color=BLUE, lw=1.4, drawstyle="steps-mid")
        ax.set(xlim=(-1, 1), ylim=(-1.05, 1.05), xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        ax.set_title(t, fontsize=FS_SMALL)
        ax.set_xlabel("$w$", labelpad=1)
    axs[0].set_ylabel("$\\hat{w} = q(w)$")
    save(fig, "fig_quantizers", COL)


def concept():
    """Prediction against outcome, m = 2. (a) The directions a quantized column can take and the closest
    five-feature fit (lattice.py, no training). (b) What QAT finds on C2 at 1-S = 0.05 (best-loss
    instance per arm, base seed): the gallery, merged here so the two rows can be compared."""
    unit = lambda V: np.asarray(V, float) / np.linalg.norm(V, axis=-1, keepdims=True)
    a = np.radians(90 + 72 * np.arange(5)); pent = np.stack([np.cos(a), np.sin(a)], -1)
    e1, _, tern = lattice.pentagon_search(1, per_feature=True)[0]
    e3, _, int3 = lattice.pentagon_search(3, per_feature=True)[0]
    panels = [("FP32", "regular pentagon", None, pent, BLUE),
              ("ternary: best 5 of 8", f"worst gap error {e1:.0f}°", lattice.boundary(1), tern, RED),
              ("ternary: cross", "5th feature dropped,\nno positive interference", lattice.boundary(1),
               [[1, 0], [0, 1], [-1, 0], [0, -1]], TEAL),
              ("INT3 per-feature: 24 directions", f"worst gap error {e3:.1f}°", lattice.boundary(3), int3, BLUE)]
    fig = plt.figure(figsize=(TEXT, 2.6))
    top, bot = fig.subfigures(2, 1, height_ratios=[1.42, 1.18])
    top.text(0, 0.99, "(a) What the lattice allows: directions a feature can take (circles), no training",
             fontsize=FS, weight="bold", va="top")
    bot.text(0, 0.99, "(b) What training finds: best QAT model per quantizer, 5 features in 2 dimensions",
             fontsize=FS, weight="bold", va="top")
    axs = top.subplots(1, 4, gridspec_kw=dict(top=0.74, bottom=0.25, left=0.02, right=0.98))
    _gallery(bot.subplots(1, 8, gridspec_kw=dict(top=0.62, bottom=0.08, left=0.0, right=1.0)), "C2")
    for ax, (t, sub, D, W, c) in zip(axs, panels):
        ax.add_patch(Circle((0, 0), 1, fill=False, ec=FAINT, lw=0.6))
        if D is not None:
            ax.plot(*unit(D).T, "o", color=MUTE, ms=3.2, mfc="white", mew=0.8)
        for x, y in unit(W):
            ax.plot([0, x], [0, y], color=c, lw=1.6)
            ax.plot(x, y, "o", color=c, ms=4.5, mec="white", mew=0.9)
        ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal"); ax.axis("off")
        ax.set_title(t, fontsize=FS)
        ax.text(0, -1.3, sub, ha="center", va="top", fontsize=FS_SMALL, color=c)
    save(fig, "fig1_concept", TEXT)


def lattice_grid(K=3):
    """Eq. (lattice), (dirs): the INT3 integer codes q_i. Per-feature absmax puts every column on
    the square's boundary (8K directions); per-tensor allows the whole grid."""
    P = lattice.points(K); B = lattice.boundary(K)
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.95))
    for ax, (t, on) in zip(axs, (("per-feature\n$\\max(|q_1|,|q_2|) = K$", B), ("per-tensor\nany $q \\in \\{-K..K\\}^2$", P))):
        ax.plot(*P.T, "o", color=FAINT, ms=3.2)
        ax.plot(*on.T, "o", color=BLUE, ms=3.6, mec="white", mew=0.6)
        ax.plot([-K, K, K, -K, -K], [-K, -K, K, K, -K], color=MUTE, lw=0.6, ls=":")
        for q in (on[::3] if len(on) == len(B) else []):    # rays only where directions are few
            ax.plot([0, q[0]], [0, q[1]], color=BLUE, lw=0.6, alpha=0.5)
        ax.plot(0, 0, "o", color=INK, ms=2.5)
        ax.set(xlim=(-K - 0.6, K + 0.6), ylim=(-K - 0.6, K + 0.6), aspect="equal", xticks=[-K, 0, K], yticks=[-K, 0, K])
        ax.set_title(t, fontsize=FS_SMALL)
        ax.set_xlabel("$q_1$", labelpad=1)
    axs[0].set_ylabel("$q_2$", labelpad=1)
    save(fig, "fig_lattice_grid", COL)


# --- results ---------------------------------------------------------------------------------
PHASE = {  # config -> (arms shown, labels, colours); TEAL-BLUE and RED-BLUE are validated neighbours
    "C1": ([("fp32", "FP32"), ("ternary_tensor", "ternary per-tensor"), ("int2_tensor", "INT2 per-tensor"),
            ("int3_tensor", "INT3 per-tensor")],
           ["extra feature not learned", "extra feature dedicated", "antipodal (superposed)", "same sign"],
           [FAINT, RED, BLUE, PURPLE], 2),
    "C4": ([("fp32", "FP32"), ("ternary_feature", "ternary per-feature"), ("ternary_tensor", "ternary per-tensor"),
            ("int3_tensor", "INT3 per-tensor")],
           ["extra not learned", "extra dedicated, drops one", "extra antipodal with one",
            "1, 2 antipodal, extra dedicated", "all three joint (triangle)"],
           [FAINT, RED, BLUE, TEAL, DARK], None),
}


def phase_fig(cfg, pick=None):
    """Fig 2 (H7, D13): phase diagrams, best-loss label per cell, lr by D12. C1 omits per-feature
    arms: at m = 1 per-feature quantization is the identity (M20). `pick` = arm indices for a
    column-width main-text version (file suffix _main)."""
    base = cfg.split("-s")[0]
    arms, labels, cols, count = PHASE[base]
    if pick:
        arms = [arms[i] for i in pick]
    runs = e4.load(cfg)
    fig, axs = plt.subplots(1, len(arms), figsize=(COL, 1.72) if pick else (TEXT, 2.1), sharey=True)
    for ax, (arm, title) in zip(axs, arms):
        r = runs[arm][e4.pick_lr(runs[arm])]
        _, best, _ = phase_cells(torch.from_numpy(r["W_eff"]).float(), torch.from_numpy(r["loss"]), base)
        imp = torch.from_numpy(r["imp"])[::10, -1].view(20, 20)[:, 0]
        dens = torch.from_numpy(r["dens"])[::10].view(20, 20)[0]
        ax.pcolormesh(dens, imp, best, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(cols) - 0.5,
                      shading="nearest", edgecolors="white", linewidth=0.3)
        ax.set(xscale="log", yscale="log", xlabel="feature density $1-S$")
        ax.invert_xaxis()
        sub = (f"{int((best == count).sum())} antipodal cells" if count is not None
               else f"agrees with FP32 on {(best == fp).float().mean():.2f}" if arm != "fp32" else "reference")
        if arm == "fp32":
            fp = best
        ax.set_title(f"{title}\n{sub}", fontsize=FS)
    axs[0].set_ylabel(f"importance of feature {len(labels) and (2 if base == 'C1' else 3)}")
    shown = [k for k in range(len(cols)) if not (base == "C1" and k == 3)]
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=cols[k], ec=DARK, lw=0.4) for k in shown],
               labels=[labels[k].replace("extra feature ", "") if pick else labels[k] for k in shown],
               loc="upper center", ncol=len(shown) if base == "C1" else 3, bbox_to_anchor=(0.5, -0.1 if pick else -0.06),
               columnspacing=1.0, handlelength=1.2)
    save(fig, f"fig2_{cfg.lower()}_phase" + ("_main" if pick else ""), COL if pick else TEXT)


def h5(cfgs=C3_SEEDS):
    """H5 (D14): C3 PTQ feature-loss rate vs importance rank, per-tensor vs per-feature, per seed."""
    import os
    arms = ["int3", "int2", "ternary", "binary"]
    use = [c for c in cfgs if all(os.path.exists(f"results/e2/{c}_{a}_{g}.npz") for a in arms for g in ("tensor", "feature"))]
    fig, axs = plt.subplots(2, 2, figsize=(COL, 2.6), sharex=True, sharey=True)
    for ax, a in zip(axs.flat, arms):
        for g, c, ls in (("tensor", BLUE, "-"), ("feature", TEAL, "--")):
            for j, cfg in enumerate(use):
                e = np.load(f"results/e2/{cfg}_{a}_{g}.npz")
                r0, r1 = e["rep_before"], e["rep_after"]
                n0 = r0.sum(0); keep = n0 >= 10
                rate = np.where(keep, (r0 & ~r1).sum(0) / np.maximum(n0, 1), np.nan)
                ax.plot(np.arange(len(rate)), rate, color=c, ls=ls, lw=1.0, alpha=0.9,
                        label=f"per-{g}" if j == 0 else None)
        ax.set_title(a if a in ("ternary", "binary") else a.upper(), fontsize=FS_SMALL)
        ax.set(ylim=(-0.03, 1.03))
    fig.subplots_adjust(hspace=0.45)
    fig.supxlabel("feature rank $i$ (0 = most important)", fontsize=FS, y=-0.02)
    for ax in axs[:, 0]:
        ax.set_ylabel("lost after PTQ")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.98))
    save(fig, "fig_h5_feature_loss", COL)


def h6(cfgs=("C2", "C3")):
    """H6 (D14): relative gap (PTQ+re-fit - QAT) / QAT per density, Eq. (gap); > 0 = QAT better."""
    arms = [("int3_tensor", BLUE, "-"), ("int3_feature", BLUE, "--"), ("ternary_tensor", RED, "-"), ("ternary_feature", RED, "--")]
    fig, axs = plt.subplots(1, len(cfgs), figsize=(COL, 1.5), sharey=True)
    for ax, cfg in zip(axs, cfgs):
        runs, e2 = e4.load(cfg), e4.load_e2(cfg)
        u = np.unique(runs["fp32"][e4.pick_lr(runs["fp32"])]["dens"])[::-1]
        med = lambda v, d, x: np.median(v[np.isclose(d, x, rtol=1e-3)])
        for arm, c, ls in arms:
            q, e = runs[arm][e4.pick_lr(runs[arm])], e2[arm]
            Q = np.array([med(q["loss"], q["dens"], x) for x in u]); R = np.array([med(e["loss_refit"], e["dens"], x) for x in u])
            ax.plot(u, (R - Q) / Q, color=c, ls=ls, lw=1.1, label=arm.replace("int3", "INT3").replace("_", " per-"))
        ax.axhline(0, color=MUTE, lw=0.6)
        ax.set(xscale="log", xlabel="feature density $1-S$"); ax.invert_xaxis()
        ax.set_title({"C2": "C2: 5 features in 2 dims", "C3": "C3: 20 features in 5"}[cfg], fontsize=FS_SMALL)
    axs[0].text(1.0, 2.0, "above 0: QAT better\nbelow 0: PTQ better", fontsize=FS_SMALL, color=DARK, va="center")
    axs[0].set_ylabel("$\\Delta$, relative loss gap")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.98))
    save(fig, "fig_h6_qat_ptq_gap", COL)


AX_ARMS = ["binary", "ternary", "int2", "int3", "int4", "int5", "int6", "int8"]
AX_LABEL = ["bin", "tern", "INT2", "INT3", "INT4", "INT5", "INT6", "INT8"]


def _pent_frac(W, dens, u=0.05):
    k = np.isclose(dens, u)
    return M.is_pentagon(torch.from_numpy(W[k]).float()).float().mean().item()


def h3():
    """H3 (D12): pentagon fraction at 1-S = 0.05 vs precision, QAT and PTQ, every seed;
    the E3-predicted b* (D11) shaded."""
    import os
    pred = {"feature": "int3", "tensor": "int4"}
    fig, axs = plt.subplots(2, 1, figsize=(COL, 2.25), sharex=True, gridspec_kw={"hspace": 0.5})
    for ax, g in zip(axs, ("feature", "tensor")):
        x = np.arange(len(AX_ARMS))
        ax.axvspan(AX_ARMS.index(pred[g]) - 0.4, len(AX_ARMS) - 0.6, color=TINT[TEAL], lw=0)
        ax.axhline(0.5, color=MUTE, lw=0.6, ls=":")
        for src, c, mk, dx in (("QAT", BLUE, "o", -0.12), ("PTQ", RED, "s", 0.12)):
            allf = []
            for cfg in seeds(C2_SEEDS):
                if src == "QAT":
                    runs = e4.load(cfg)
                    f = [_pent_frac(runs[f"{a}_{g}"][e4.pick_lr(runs[f"{a}_{g}"])]["W_eff"],
                                    runs[f"{a}_{g}"][e4.pick_lr(runs[f"{a}_{g}"])]["dens"]) for a in AX_ARMS]
                else:
                    paths = [f"results/e2/{cfg}_{a}_{g}.npz" for a in AX_ARMS]
                    if not all(os.path.exists(p) for p in paths):
                        continue
                    f = [_pent_frac(np.load(p)["W_q"], np.load(p)["dens"]) for p in paths]
                allf.append(f)
                ax.plot(x + dx, f, mk, color=c, ms=3, mfc="white", mew=0.8, alpha=0.9)
            if allf:
                ax.plot(x + dx, np.median(allf, 0), color=c, lw=1.2, label=f"{src} ({len(allf)} seeds)")
        ax.set(ylim=(-0.04, 1.04), yticks=[0, 0.5, 1], ylabel="pentagon fraction")
        ax.set_title(f"per-{g} scale: lattice allows a pentagon from {pred[g].upper()}", fontsize=FS_SMALL)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.95))
    axs[1].set_xticks(np.arange(len(AX_ARMS)), AX_LABEL)
    axs[1].set_xlabel("precision (fewest levels left)")
    save(fig, "fig3_h3_pentagon", COL)


def h2():
    """H2 (D12): ternary geometry at 1-S = 0.05, per seed: cross / X / other."""
    rows = []
    for cfg in seeds(C2_SEEDS):
        runs = e4.load(cfg)
        for g in ("tensor", "feature"):
            r = runs[f"ternary_{g}"][e4.pick_lr(runs[f"ternary_{g}"])]
            s = e4.ternary_shape(r["W_eff"][np.isclose(r["dens"], 0.05)])
            rows.append((f"{cfg.replace('C2-s', 's').replace('C2', 's2')} per-{g}", [(s == k).mean() for k in ("cross", "X", "other")]))
    rows.sort(key=lambda r: ("feature" in r[0], int(r[0].split()[0][1:])))
    fig, ax = plt.subplots(figsize=(COL, 0.25 * len(rows) + 0.6))
    cols, hatch = [BLUE, TEAL, FAINT], ["", "////", ""]
    for i, (lab, f) in enumerate(rows):
        left = 0
        for k, (v, c, h) in enumerate(zip(f, cols, hatch)):
            ax.barh(i, v, left=left, color=c, hatch=h, ec="white", lw=0.8, height=0.72,
                    label=["cross", "X", "other"][k] if i == 0 else None)
            left += v
    ax.axvline(0.5, color=INK, lw=0.6, ls=":")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="fraction of 20 instances at $1-S = 0.05$")
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_h2_ternary_shapes", COL)


def _gallery(axs, cfg):
    """Learned geometries at 1-S = 0.05 (best-loss QAT instance per arm), TMS-style; drawn into axs."""
    arms = [("fp32", "FP32\n(reference)"), ("int8_tensor", "INT8\nper-tensor"), ("int4_tensor", "INT4\nper-tensor"),
            ("int3_feature", "INT3\nper-feature"), ("int3_tensor", "INT3\nper-tensor"),
            ("ternary_tensor", "ternary\nper-tensor"), ("int2_tensor", "INT2\nper-tensor"),
            ("binary_tensor", "binary\nper-tensor")]
    runs = e4.load(cfg)
    for ax, (arm, t) in zip(axs, arms):
        r = runs[arm][e4.pick_lr(runs[arm])]
        k = np.where(np.isclose(r["dens"], 0.05))[0]
        k = k[np.argmin(r["loss"][k])]
        W = r["W_eff"][k]; R = np.abs(W).max() * 1.15
        rep = np.linalg.norm(W, axis=0) > M.TAU
        for i in range(W.shape[1]):
            c = BLUE if rep[i] else FAINT
            ax.plot([0, W[0, i]], [0, W[1, i]], color=c, lw=1.3)
            ax.plot(W[0, i], W[1, i], "o", color=c, ms=3.2, mec="white", mew=0.7)
        ax.set(xlim=(-R, R), ylim=(-R, R), aspect="equal"); ax.axis("off")
        pent = M.is_pentagon(torch.from_numpy(W[None]).float()).item()
        ax.set_title(t, fontsize=FS_SMALL, color=INK)
        u = W[:, rep] / np.linalg.norm(W[:, rep], axis=0)
        ndir = np.unique(np.round(u, 3), axis=1).shape[1]           # coincident columns count once
        lab = f"{rep.sum()} of 5 kept" + (f", {ndir} dirs" if ndir < rep.sum() else "")
        ax.text(0, -1.12 * R, "pentagon" if pent else lab, ha="center", va="top",
                fontsize=FS_SMALL, color=BLUE if pent else RED)


def h4():
    """H4 (D12 rule, R11 criterion): C3 binary-vs-ternary relative loss gap vs density, per seed.
    H4 predicted the gap shrinks as features get sparser; it grows."""
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.7), sharey=True)
    for ax, g in zip(axs, ("tensor", "feature")):
        for j, cfg in enumerate(seeds(C3_SEEDS)):
            r = e4.load(cfg)
            b = r[f"binary_{g}"][e4.pick_lr(r[f"binary_{g}"])]; t = r[f"ternary_{g}"][e4.pick_lr(r[f"ternary_{g}"])]
            us = np.unique(b["dens"])[::-1]
            gap = [np.median(b["loss"][b["dens"] == u]) / np.median(t["loss"][t["dens"] == u]) - 1 for u in us]
            ax.plot(us, gap, color=[BLUE, TEAL, PURPLE, RED][j], lw=1.1, label=cfg.replace("C3-s", "seed ").replace("C3", "seed 3"))
        ax.axhline(0, color=MUTE, lw=0.6)
        ax.set(xscale="log", xlabel="feature density $1-S$"); ax.invert_xaxis()
        ax.set_title(f"per-{g}", fontsize=FS)
    axs[0].set_ylabel("binary loss / ternary loss − 1")
    axs[1].legend(loc="upper left")
    save(fig, "fig_h4_c3_gap", COL)


def h1(cfgs=C3_SEEDS):
    """H1 (D13, D16): C3 pooled over seeds, median represented count and D* vs density.
    Precision is a magnitude, so INT-b uses one hue light -> dark; FP32 black, ternary red."""
    use = seeds(cfgs)
    runs, sel = e4.pooled(use)
    blues = ["#A9C4E6", "#6F9AD0", "#3F74B8", "#1F4E8C", "#0E2E5C"]
    fig, axs = plt.subplots(2, 2, figsize=(COL, 3.0), sharex=True, sharey="row")
    for j, g in enumerate(("tensor", "feature")):
        arms = [("fp32", INK, "--", "FP32")] + [(f"int{b}_{g}", c, "-", f"INT{b}") for b, c in zip((2, 3, 4, 6, 8), blues)] \
               + [(f"ternary_{g}", RED, "-", "ternary")]
        for arm, c, ls, lab in arms:
            r = runs[arm][0]; W = torch.from_numpy(r["W_eff"]).float(); d = r["dens"]
            u = np.unique(d)[::-1]
            nrep, ds = M.n_represented(W).numpy(), M.d_star(W).numpy()
            axs[0, j].plot(u, [np.median(nrep[np.isclose(d, x, rtol=1e-3)]) for x in u], color=c, ls=ls, lw=1.0, label=lab)
            axs[1, j].plot(u, [np.median(ds[np.isclose(d, x, rtol=1e-3)]) for x in u], color=c, ls=ls, lw=1.0)
        axs[0, j].axhline(5, color=MUTE, lw=0.6, ls=":"); axs[1, j].axhline(0.95, color=MUTE, lw=0.6, ls=":")
        axs[0, j].set_title(f"per-{g}", fontsize=FS)
        axs[1, j].set(xscale="log", xlabel="feature density $1-S$")
    axs[1, 0].invert_xaxis()
    axs[0, 0].set_ylabel("represented features"); axs[1, 0].set_ylabel("$D^*$")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.98))
    save(fig, "fig_h1_c3_onset", COL)


FIGS = dict(h1=h1, pipeline=pipeline, model=model, quantizers=quantizers, concept=concept, lattice=lattice_grid,
            c1=lambda: [phase_fig(c) for c in seeds(["C1", "C1-s7", "C1-s11"])], c1main=lambda: phase_fig("C1", [0, 1]),
            c4=lambda: [phase_fig(c) for c in seeds(["C4", "C4-s7", "C4-s11"])], h5=h5, h6=h6,
            h3=h3, h2=h2, h4=h4)

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
