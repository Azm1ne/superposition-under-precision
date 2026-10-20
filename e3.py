"""E3: lattice predictions for m = 2 (H2, H3). Writes results/e3/predictions.md + frontier.json.
Pre-registration (plan §14 P2): must be committed before any E1 result exists."""
import datetime, json, os
import numpy as np
import lattice as Lt

BITS = [2, 3, 4, 5, 6, 8]                       # D8: INT5/INT6 included
THETA = [5, 10]                                  # gap tolerance, deg (is_pentagon uses 10)
RHO = [0.05, 0.10]                               # norm-spread tolerance (per-tensor only)


def b_star(front, theta, rho):
    ok = [b for b in BITS if any(e <= theta and s <= rho for e, s, _ in front[b])]
    return min(ok) if ok else "> 8"


def main():
    os.makedirs("results/e3", exist_ok=True)
    front = {g: {} for g in ("per-tensor", "per-feature")}
    for b in BITS:
        L = 2 ** (b - 1) - 1
        front["per-tensor"][b] = Lt.pentagon_search(L, per_feature=False)
        front["per-feature"][b] = Lt.pentagon_search(L, per_feature=True)
        print(f"INT{b} (L={L}) done")
    json.dump(front, open("results/e3/frontier.json", "w"))

    T = Lt.points(1)
    B = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    coh = {(name, k): Lt.min_coherence(P, k) for name, P in (("ternary", T), ("binary", B)) for k in (4, 5)}

    lines = [f"# E3 predictions (m = 2), written {datetime.datetime.now():%Y-%m-%d %H:%M}, before any E1 run",
             "", "Lattices: INT-b per-tensor = integer vectors in [-L,L]^2 with some entry = +-L; "
             "per-feature = boundary directions max(|x|,|y|) = L (8L of them). Ternary-absmean = the L = 1 lattice. "
             "Binary = the 4 diagonals, no zero. Gap error = max_k |gap_k - 72 deg|, same rule as `metrics.is_pentagon`.",
             "", "## H3: best near-regular pentagon per bit-width", "",
             "| arm | L | per-feature: min gap error (deg) | per-tensor: min gap error (deg) | per-tensor: its norm spread | per-tensor: min spread with gap <= 10 deg |",
             "|---|---|---|---|---|---|"]
    for b in BITS:
        pt, pf = front["per-tensor"][b], front["per-feature"][b]
        s10 = min((s for e, s, _ in pt if e <= 10), default=None)
        lines.append(f"| INT{b} | {2 ** (b - 1) - 1} | {pf[0][0]:.2f} | {pt[0][0]:.2f} | {pt[0][1]:.3f} | "
                     + ("none" if s10 is None else f"{s10:.3f}") + " |")
    lines += ["| ternary-absmean | (1) | 27.00 | 27.00 | (as INT2) | none |",
              "| binary | - | 72.00 | 72.00 | 0 | none |", "",
              "**Predicted b\\* (smallest INT-b with a representable near-regular pentagon):**", "",
              "| tolerance | per-feature | " + " | ".join(f"per-tensor, spread <= {r:.0%}" for r in RHO) + " |",
              "|---|---|" + "---|" * len(RHO)]
    for th in THETA:
        pf = b_star({b: front["per-feature"][b] for b in BITS}, th, 1.0)
        lines.append(f"| gap <= {th} deg | INT{pf} | " + " | ".join(
            f"INT{b_star(front['per-tensor'], th, r)}" for r in RHO) + " |")
    lines += ["", "## H2: minimum max positive coherence (geometry only)", "",
              "| arm | features represented | min max positive coherence | optimal configs (integer vectors) |",
              "|---|---|---|---|"]
    for (name, k), (v, cfgs) in coh.items():
        shown = "; ".join(str(c) for c in cfgs[:4]) + (f" ... ({len(cfgs)} total)" if len(cfgs) > 4 else "")
        lines.append(f"| {name} | {k} | {v:.3f} | {shown} |")
    lines += ["", "Caveats: geometry only, not loss. Which configuration QAT actually reaches also depends on the TMS loss "
              "(importance, sparsity) and on optimization; E4 compares. Per-tensor search is a heuristic checked against "
              "exhaustive search at L = 3 up to 20 deg gap error (test_lattice.py)."]
    open("results/e3/predictions.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
