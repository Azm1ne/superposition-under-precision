"""R12: PTQ pentagon fraction of W_q at 1-S = 0.05 (Wilson 95%) per INT arm, from E2.
Usage: python diag_ptq_pentagon.py C2 C2-s7 [...]  (replication criterion: b* INT3 feature / INT4 tensor, frac >= 0.5)"""
import sys
import numpy as np
import torch
import metrics as M
from e4 import wilson

for c in sys.argv[1:]:
    for g in ("feature", "tensor"):
        row, ok = [], []
        for b in (2, 3, 4, 5, 6, 8):
            e = np.load(f"results/e2/{c}_int{b}_{g}.npz")
            p = M.is_pentagon(torch.from_numpy(e["W_q"]).float()).numpy()[np.isclose(e["dens"], 0.05, rtol=1e-3)]
            lo, hi = wilson(p.sum(), len(p))
            row.append(f"INT{b} {p.mean():.2f} [{lo:.2f}, {hi:.2f}]")
            ok += [b] if p.mean() >= 0.5 else []
        print(f"{c} per-{g}: b* = {'INT%d' % min(ok) if ok else 'none'} | " + "; ".join(row) + f" | commit {e['commit']}")
