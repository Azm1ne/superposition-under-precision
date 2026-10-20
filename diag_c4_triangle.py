"""F2 (LAB_NOTEBOOK, session 3): is the C4 INT3 per-tensor triangle (R19) a better lattice solution than
the rounded FP32 phase? Per-cell medians (E1/E2 unpaired, M16). Usage: python diag_c4_triangle.py [C4-s7]"""
import sys
import numpy as np
import torch
import e0_plot
import metrics as M
from e4 import load, pick_lr

ARM, CFG = "int3_tensor", (sys.argv[1] if len(sys.argv) > 1 else "C4")
runs = load(CFG)[ARM]
q = runs[pick_lr(runs)]
e = np.load(f"results/e2/{CFG}_{ARM}.npz")
assert np.allclose(q["dens"], e["dens"]) and np.allclose(q["imp"], e["imp"])   # same grid order

_, best, _ = e0_plot.phase_cells(torch.from_numpy(q["W_eff"]).float(), torch.from_numpy(q["loss"]), "C4")
T = (best.numpy().ravel() == M.C4_LABELS.index("all three joint"))
Q = np.median(q["loss"].reshape(400, 10), 1)
R = np.median(e["loss_refit"].reshape(400, 10), 1)
rel = (Q - R) / R
mT, mN = np.median(rel[T]), np.median(rel[~T])
print(f"E1 lr {pick_lr(runs):g}, commit {q['commit']}; E2 commit {e['commit']}")
print(f"T cells {T.sum()}, N cells {(~T).sum()}")
print(f"median rel (QAT - PTQ+refit)/PTQ+refit: T {mT:+.3f}, N {mN:+.3f}; T cells with rel < 0: {(rel[T] < 0).sum()}/{T.sum()}")
print("verdict:", "lattice explanation supported" if mT < 0 and mT < mN else
      "not supported (STE artifact)" if mT >= 0 else "mixed")
lab, _ = M.phase_c4(torch.from_numpy(e["W_q"]).float())
lab = lab.numpy().reshape(400, 10)[T].ravel()
print("E2 PTQ labels in T cells (instances):", {M.C4_LABELS[i]: int((lab == i).sum()) for i in range(5)})
