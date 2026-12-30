"""D25: re-pick every E1 learning rate on separate samples (seed 54321) and rescore H1-H7.
Usage: python e4_heldout.py eval [jobs]   -> results/e4_heldout/seed<seed>/<config>/*.npy (resumable)
       python e4_heldout.py score         -> results/e4_heldout/summary.md
Never writes to results/e1 or results/e4. The scores use the stored loss (seed 12345); only the pick changes."""
import glob, os, sys
import numpy as np
import torch
import tms

OUT = "results/e4_heldout"
SELECT, REPORT = 54321, 12345
CONFIGS = ["C1", "C1-s7", "C1-s11", "C2", "C2-s7", "C2-s11", "C2-s13", "C2-s17", "C2-s19",
           "C3", "C3-s7", "C3-s11", "C3-s13", "C4", "C4-s7", "C4-s11", "C5", "C5-s7"]


def cache(path, seed):
    return f"{OUT}/seed{seed}/{path.split('/')[-2]}/{os.path.basename(path)[:-4]}.npy"


def evaluate(job):
    path, seed = job
    out = cache(path, seed)
    if os.path.exists(out):
        return
    torch.set_num_threads(1)
    z = np.load(path)
    loss = tms.eval_loss(*(torch.from_numpy(z[k]) for k in ("W_eff", "b", "imp", "dens")), seed=seed).numpy()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out[:-4] + ".tmp.npy", loss)
    os.replace(out[:-4] + ".tmp.npy", out)           # a killed run leaves no half-written cache file


def files(config):
    f = sorted(glob.glob(f"results/e1/{config}/{config}_*_lr*.npz"))
    assert len(f) == 51, f"{config}: {len(f)} files, expected 17 arms x 3 lrs"
    return f


def check_files():
    """Check 1 runs at the reporting seed on all of C2 and C3 and on 3 arms of the base seed of C1, C4, C5."""
    arms = ("fp32", "ternary_tensor", "int4_feature")
    return [f for c in CONFIGS for f in files(c) if c[:2] in ("C2", "C3") or
            ("-s" not in c and any(f"_{a}_lr" in f for a in arms))]


if __name__ == "__main__" and sys.argv[1] == "eval":
    from multiprocessing import Pool
    jobs = [(f, SELECT) for c in CONFIGS[::-1] for f in files(c)] + [(f, REPORT) for f in check_files()]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as p:
        for i, _ in enumerate(p.imap_unordered(evaluate, jobs, chunksize=1), 1):
            if i % 50 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print("done", len(jobs))


# ---- scoring

def held_pick(runs):
    """e4.pick_lr on the held-out losses. Cached files are found by the config and arm stored in each npz."""
    name = lambda lr: f"results/e1/{runs[lr]['config']}/{runs[lr]['config']}_{runs[lr]['arm']}_lr{lr:g}.npz"
    return ORIG_PICK({lr: {"loss": np.load(f"{ROOT}/{cache(name(lr), SELECT)}")} for lr in runs})


def rescore(pick, dest):
    """Run the unchanged scoring scripts with e4.pick_lr = pick inside a scratch tree whose results/e1..e3 link
    to the real ones, so nothing under the repo's results/e4 is written. Returns (picks, rows, {file: text})."""
    import contextlib, io, runpy, shutil
    import diag_r1_r7
    e4.pick_lr = pick
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(f"{dest}/results/e4")
    for e in ("e0", "e1", "e2", "e3"):
        os.symlink(f"{ROOT}/results/{e}", f"{dest}/results/{e}")
    os.chdir(dest)
    with contextlib.redirect_stdout(io.StringIO()):
        for c in CONFIGS:
            e4.main(c)
        for p in (C3, ["C5", "C5-s7"]):
            with open(f"results/e4/pool_{'_'.join(p)}.md", "w") as f:
                f.write("\n".join([f"# Pooled H1 (D16): {', '.join(p)}"] + e4.h1(*e4.pooled(p))) + "\n")
        diag_r1_r7.main()
    for c in C4:
        buf, argv = io.StringIO(), sys.argv
        sys.argv = ["diag_c4_triangle.py", c]
        with contextlib.redirect_stdout(buf):
            runpy.run_path(f"{ROOT}/diag_c4_triangle.py")
        sys.argv = argv
        with open(f"results/e4/{c}_triangle.txt", "w") as f:
            f.write(buf.getvalue())
    texts = {os.path.basename(p): open(p).read() for p in glob.glob("results/e4/*")}
    picks, rows = {}, {}
    for c in CONFIGS:
        runs = e4.load(c)
        sel = {a: e4.pick_lr(r) for a, r in runs.items()}
        picks.update({(c, a): lr for a, lr in sel.items()})
        for key, val in seed_scores(c, runs, sel).items():
            rows.setdefault(key, {})[c] = val
    os.chdir(ROOT)
    return picks, rows, texts


def seed_scores(c, runs, sel):
    """{(hypothesis, statement): (passes, deciding numbers)} for one config-seed; every rule is D12-D18 or the
    criterion quoted in the claims ledger. H1 is pooled and H5 uses E2 only, so neither is here."""
    import e0_plot
    base, out = c.split("-s")[0], {}
    q = {a: runs[a][sel[a]] for a in runs}
    dens = q["fp32"]["dens"]
    u = np.unique(dens)[::-1]
    near = lambda x: u[np.argmin(abs(np.log(u / x)))]
    med = lambda v, x: np.median(v[np.isclose(dens, x, rtol=1e-3)])
    L = lambda a, x: med(q[a]["loss"], x)
    for g in ("tensor", "feature"):
        if base == "C2":
            at = np.isclose(dens, 0.05, rtol=1e-3)
            sh = e4.ternary_shape(q[f"ternary_{g}"]["W_eff"])[at]
            out["H2", f"per-{g} ternary cross+X >= 0.5"] = ((sh != "other").mean() >= 0.5, f"{(sh != 'other').mean():.2f}")
            fr = {b: M.is_pentagon(torch.from_numpy(q[f"int{b}_{g}"]["W_eff"]).float()).numpy()[at].mean() for b in e4.INT}
            b = min([b for b in e4.INT if fr[b] >= 0.5], default=None)
            want = {"tensor": 4, "feature": 3}[g]
            out["H3", f"per-{g} QAT b* = INT{want}"] = (b == want, f"INT{b} (INT3 {fr[3]:.2f}, INT4 {fr[4]:.2f})")
        if base in ("C2", "C3"):
            gap = [L(f"binary_{g}", x) / L(f"ternary_{g}", x) - 1 for x in (1.0, near(0.05))]
            out["H4", f"{base} per-{g}: D12 rule met (binary > ternary dense, smaller gap at ~0.05)"] = (
                gap[0] > 0 and gap[1] < gap[0], f"{gap[0]:+.3g} -> {gap[1]:+.3g}")
        if base == "C2" and g == "tensor":
            out["H4", "C2 per-tensor binary: picked lr >= 1e-3"] = (sel["binary_tensor"] >= 1e-3, f"{sel['binary_tensor']:g}")
    e2 = e4.load_e2(c)
    if base in ("C2", "C3", "C5"):
        for a in sorted(set(e2) & set(runs)):
            rel = np.array([med(e2[a]["loss_refit"], x) / L(a, x) - 1 for x in u])
            rho, k = e4.spearman(u, rel), int(np.argmin(abs(np.log(u / 0.03))))
            num = f"rho {rho:+.2f}, gap {rel[0]:+.2f}/{rel[k]:+.2f}/{rel[-1]:+.2f}"
            out["H6", f"{base} {a}: rho < 0 (D14)"] = (rho < 0, num)
            for lab, i in (("dense", 0), (f"{u[k]:.3g}", k), ("0.001", -1)):
                out["H6", f"{base} {a}: QAT better at {lab}"] = (rel[i] > 0, f"{rel[i]:+.2f}")
    if base in ("C1", "C4"):
        cell = {a: e0_plot.phase_cells(torch.from_numpy(q[a]["W_eff"]).float(), torch.from_numpy(q[a]["loss"]), base)[1].numpy() for a in q}
        agree = {a: (v == cell["fp32"]).mean() for a, v in cell.items()}
        if base == "C1":
            n = [(cell[a] == 2).sum() for a in ("fp32", "ternary_tensor")]
            out["H7", "C1 per-tensor ternary: fewer antipodal cells than FP32"] = (n[1] < n[0], f"{n[0]} -> {n[1]}")
            lo = min(agree[f"int{b}_tensor"] for b in (3, 4, 5, 6, 8))
            out["H7", "C1 per-tensor INT3-INT8 agree with FP32 >= 0.99"] = (lo >= 0.99, f"min {lo:.4f}")
        else:
            f, t = agree["ternary_feature"], agree["ternary_tensor"]
            out["H7", "C4 ternary: per-feature agrees with FP32 more than per-tensor"] = (f > t, f"{f:.2f} vs {t:.2f}")
            T = (cell["int3_tensor"] == M.C4_LABELS.index("all three joint")).sum()
            out["H7", "C4 INT3 per-tensor triangle in >= 10 cells"] = (T >= 10, f"{T}")
    return out


def h1_verdict(text):
    """D16 on a pooled H1 table: resolved only if both primary CIs of one granularity exclude 0 the same way and
    no measure excludes 0 the other way (D13: the literal D* < 1 measure is not used)."""
    ci = {(g, m): (float(lo), float(hi)) for g, m, lo, hi in re.findall(
        r"- per-(\w+), (count > m|D\* < 0\.95): rho = \S+ CI \[(\S+), (\S+)\]", text)}
    assert len(ci) == 4, ci
    s = {k: 1 if lo > 0 else -1 if hi < 0 else 0 for k, (lo, hi) in ci.items()}
    for g in ("tensor", "feature"):
        v = {s[g, "count > m"], s[g, "D* < 0.95"]}
        if len(v) == 1 and 0 not in v and -min(v) not in s.values():
            return "resolved, " + ("lattice" if min(v) > 0 else "capacity") + " view"
    return "not resolved"


def score():
    out = [f"# D25: learning rate re-picked on held-out samples (seed {SELECT}, 10^5 draws)", "",
           f"Written by `e4_heldout.py score`, commit {git_commit()}, torch {torch.__version__}, CPU. "
           "Scores use the stored losses (seed 12345); only the lr pick changes.", ""]
    with tempfile.TemporaryDirectory() as tmp:
        p0, r0, t0 = rescore(ORIG_PICK, f"{tmp}/orig")
        p1, r1, t1 = rescore(held_pick, f"{tmp}/held")

    # ---- check 2: exact reproduction, required before anything else is trusted
    same = {f: os.path.exists(f"results/e4/{f}") and open(f"results/e4/{f}").read() == t for f, t in t0.items()}
    have = [f for f in same if os.path.exists(f"results/e4/{f}")]
    bad = [f for f in have if not same[f]]
    out += ["## Checks", "", f"- **Check 2** (original picks reproduce results/e4 byte for byte): "
            f"{len(have) - len(bad)} of {len(have)} files identical" + "".join(
                f"; {f} DIFFERS" + (" only by appended lines (the committed text is an exact prefix: it was written before "
                                    "this config's E2 file existed, so it has no H5/H6 section)"
                                    if t0[f].startswith(open(f"results/e4/{f}").read()) else "") for f in bad) +
            f". No committed copy to compare: {sorted(set(same) - set(have)) or 'none'}."]

    # ---- check 1: criterion fixed before the output was seen: per file, median loss within 2% of the stored one
    ratio, inst = {}, []
    for f in check_files():
        a, b = np.load(cache(f, REPORT)), np.load(f)["loss"]
        ratio[os.path.basename(f)] = np.median(a) / np.median(b) - 1
        inst.append(np.median(abs(a / b - 1)))
    r = np.array(list(ratio.values()))
    off = {k: f"{v:+.1%}" for k, v in ratio.items() if not abs(v) <= 0.02}
    out += [f"- **Check 1** (seed 12345 on CPU vs the stored CUDA loss; {len(r)} files; criterion: median loss within 2%): "
            f"{(abs(r) <= 0.02).sum()} of {len(r)} files pass; median |deviation| {np.median(abs(r)):.2%}, max {abs(r).max():.2%}; "
            f"typical per-instance |deviation| {np.median(inst):.2%}. Outside: {off or 'none'}.", ""]

    # ---- picks
    ch = [k for k in p0 if p0[k] != p1[k]]
    out += ["## Picks", "", f"Cells (config-seed, arm): {len(p0)}. **Changed picks: {len(ch)}.** "
            "Median losses are at the old / new lr.", "",
            "| config | arm | old lr | new lr | stored loss (seed 12345) | held-out loss (seed 54321) | held-out gain |", "|---|---|---|---|---|---|---|"]
    for c, a in ch:
        fs = [f"results/e1/{c}/{c}_{a}_lr{lr:g}.npz" for lr in (p0[c, a], p1[c, a])]
        s = [np.median(np.load(f)["loss"]) for f in fs]
        h = [np.median(np.load(cache(f, SELECT))) for f in fs]
        out.append(f"| {c} | {a} | {p0[c, a]:g} | {p1[c, a]:g} | {s[0]:.5g} / {s[1]:.5g} | {h[0]:.5g} / {h[1]:.5g} | {1 - h[1] / h[0]:.2%} |")

    # ---- verdicts and counts
    changed = []
    out += ["", "## Verdicts and counts, old vs new picks", "", "| H | statement | old | new | seeds whose numbers changed |", "|---|---|---|---|---|"]
    for name, f in (("C3 pooled, 4 seeds (D16)", f"pool_{'_'.join(C3)}.md"), ("C5 pooled, 2 seeds (secondary)", "pool_C5_C5-s7.md")):
        v = [h1_verdict(t[f]) for t in (t0, t1)]
        rho = [re.findall(r"- (per-\w+, .+?): rho = (\S+), CI (\[.*?\]|n/a)", t[f]) for t in (t0, t1)]
        diff = "; ".join(f"{a[0]}: {a[1]} {a[2]} -> {b[1]} {b[2]}" for a, b in zip(*rho) if a != b)
        out.append(f"| H1 | {name} | {v[0]} | {v[1]} | {diff or '-'} |")
        changed += [f"H1 {name}: {v[0]} -> {v[1]}"] if v[0] != v[1] else []
    for key in r0:
        k = [sum(bool(v[0]) for v in r[key].values()) for r in (r0, r1)]
        n = len(r0[key])
        diff = "; ".join(f"{c}: {r0[key][c][1]} -> {r1[key][c][1]}" for c in r0[key] if r0[key][c][1] != r1[key][c][1])
        out.append(f"| {key[0]} | {key[1]} | {k[0]} of {n} | {k[1]} of {n} | {diff or '-'} |")
        flips = [c for c in r0[key] if bool(r0[key][c][0]) != bool(r1[key][c][0])]
        changed += [f"{key[0]} {key[1]}: {k[0]} -> {k[1]} of {n} (flips: {', '.join(flips)})"] if flips else []
    out.append("| H5 | all (D14) | uses E2 only | same by construction | - |")

    # ---- exploratory R24/R25 (r1_r7) and R22 (triangle): the line diff is the result
    out += ["", "## Exploratory follow-ups (R22 triangle, R24 length rule, R25 null)", ""]
    for f in ["r1_r7.md"] + [f"{c}_triangle.txt" for c in C4]:
        d = [x for x in difflib.unified_diff(t0[f].splitlines(), t1[f].splitlines(), lineterm="", n=0) if x[0] in "+-" and x[:3] not in ("+++", "---")]
        out += [f"- {f}: " + ("no line changes." if not d else f"{len(d)} changed lines:")] + (["", "```", *d, "```", ""] if d else [])
        head = lambda t: re.findall(r"\*\*.*?b\*_len.*?\*\*|^verdict:.*", t, re.M)
        if head(t0[f]) != head(t1[f]):
            changed.append(f"{f}: {head(t0[f])} -> {head(t1[f])}")
    out += ["", f"**per-seed results that changed: {'; '.join(changed) or 'none'}**"]
    os.makedirs(f"{OUT}/summaries", exist_ok=True)
    for f, t in t1.items():                          # the full e4 tables under the new picks
        with open(f"{OUT}/summaries/{f}", "w") as h:
            h.write(t)
    with open(f"{OUT}/summary.md", "w") as h:
        h.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__" and sys.argv[1] == "score":
    import difflib, re, tempfile
    import e4
    import metrics as M
    from e1 import git_commit
    ROOT, ORIG_PICK = os.getcwd(), e4.pick_lr
    C3, C4 = ["C3", "C3-s7", "C3-s11", "C3-s13"], ["C4", "C4-s7", "C4-s11"]
    score()
