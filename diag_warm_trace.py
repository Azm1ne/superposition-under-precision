"""Diagnostic for R20: eval loss and integer-code flips during warm-started per-tensor INT3 QAT on C2.
Runs in chunks; each chunk restarts Adam and the data stream (tms.train re-seeds), so it is not identical to
the continuous e1_warm.py run. Usage: python diag_warm_trace.py"""
import numpy as np, torch, tms
from e1 import ARMS
r = torch.load("results/e0/C2.pt"); q = ARMS["int3_tensor"]
W, b = r["W"], r["b"]
d = r["dens"].numpy(); m = np.isclose(d, 0.05) | np.isclose(d, 0.001, rtol=2e-2)
done = 0
for k in (0, 10, 100, 1000, 3000):
    if k > done:
        W, b = tms.train(2, r["imp"], r["dens"], k - done, 1024, 3e-4, r["seed"], quant=q, init=(W, b))
        done = k
    L = tms.eval_loss(q(W), b, r["imp"], r["dens"]).numpy()
    code = lambda X: torch.round(X / (X.abs().amax((-2, -1), keepdim=True) / 3))
    flips = (code(W) != code(r["W"])).any(1).sum(1).float().mean().item()
    print(f"step {k:5d}: median loss @0.05 {np.median(L[np.isclose(d,0.05)]):.4g} @0.001 {np.median(L[np.isclose(d,0.001,rtol=2e-2)]):.4g}  mean #columns with an integer code changed vs PTQ {flips:.2f}", flush=True)
