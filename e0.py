"""E0: reproduce FP32 TMS for C1-C5.  Usage: python e0.py run C2 [C3 ...] | python e0.py plot
Settings are from the TMS HTML (DECISIONS D10). Optimizer settings are ours (plan §4.2)."""
import csv, fcntl, os, platform, subprocess, sys, time
import torch
import metrics as M
import tms

OUT = "results/e0"
STEPS, LR, BATCH = 10_000, 1e-3, 1024
logspace = lambda a, b, k: torch.logspace(torch.log10(torch.tensor(a)), torch.log10(torch.tensor(b)), k)


def grid(config):
    """-> (n, m, imp (I,n), dens (I,), seed). Instances = every grid point x repeats.
    "C2-s7" = the C2 grid with seed 7 (replications); plain "C2" uses the default seed below."""
    if "-s" in config:
        config, s = config.split("-s")
        return grid(config)[:4] + (int(s),)
    if config in ("C1", "C4"):          # phase diagrams: extra feature's importance x density, 10 each
        n, m, reps = (2, 1, 10) if config == "C1" else (3, 2, 10)
        I_x, D = torch.meshgrid(logspace(0.1, 10, 20), logspace(1.0, 0.01, 20), indexing="ij")
        I_x, D = I_x.flatten().repeat_interleave(reps), D.flatten().repeat_interleave(reps)
        imp = torch.ones(len(D), n)
        imp[:, -1] = I_x
        return n, m, imp, D, 1
    if config == "C2":                  # pentagon: uniform I = 1; 0.05 added (TMS pentagon point)
        dens = torch.cat([logspace(1.0, 0.001, 19), torch.tensor([0.05])]).repeat_interleave(20)
        return 5, 2, torch.ones(len(dens), 5), dens, 2
    if config == "C3":                  # TMS basic results: I_i = 0.7^i
        dens = logspace(1.0, 0.001, 20).repeat_interleave(20)
        return 20, 5, (0.7 ** torch.arange(20.0)).expand(len(dens), 20).clone(), dens, 3
    if config == "C5":                  # TMS D* experiment: I = 1
        dens = logspace(1.0, 0.001, 30).repeat_interleave(4)
        return 400, 30, torch.ones(len(dens), 400), dens, 5
    raise ValueError(config)


def git_commit():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    except FileNotFoundError:                    # no git (e.g. Kaggle): caller supplies the SHA
        return "unknown"
    return r.stdout.strip() + ("-dirty" if subprocess.run(["git", "status", "--porcelain", "--", "*.py"],
                                                   capture_output=True, text=True).stdout else "")


COMMIT = git_commit()  # at launch: HEAD may move while a long run is in flight


def run(config, relu=True):
    n, m, imp, dens, seed = grid(config)
    t0 = time.time()
    W, b = tms.train(m, imp, dens, STEPS, BATCH, LR, seed, relu)
    wall = time.time() - t0
    loss = tms.eval_loss(W, b, imp, dens, relu)
    name = config + ("" if relu else "_linear")
    os.makedirs(OUT, exist_ok=True)
    torch.save(dict(W=W, b=b, imp=imp, dens=dens, loss=loss, seed=seed), f"{OUT}/{name}.pt")
    rows = dict(config=name, seed=seed, n=n, m=m, steps=STEPS, lr=LR, batch=BATCH,
                commit=COMMIT, torch=torch.__version__, python=platform.python_version(),
                threads=torch.get_num_threads(), cmd=" ".join(sys.argv), host=platform.node(),
                cpu=platform.processor() or platform.machine(), wall_s_total=round(wall, 1))
    with open(f"{OUT}/runs.csv", "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # several e0 processes may append at once
        new = f.tell() == 0
        w = csv.writer(f)
        if new:
            w.writerow(list(rows) + ["instance", "density", "imp_extra", "loss", "d_star", "n_rep"])
        ds, nr = M.d_star(W), M.n_represented(W)
        for k in range(len(dens)):
            w.writerow(list(rows.values()) + [k, f"{dens[k]:.6g}", f"{imp[k, -1]:.6g}",
                                              f"{loss[k]:.6g}", f"{ds[k]:.4f}", int(nr[k])])
    print(f"{name}: {len(dens)} instances, {wall:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        for c in sys.argv[2:]:
            run(c.removesuffix("_linear"), relu=not c.endswith("_linear"))
    else:
        import e0_plot
        e0_plot.main()
