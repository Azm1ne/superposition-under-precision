"""b* per C2 seed: D12/D18 angle rule and the R24 length rule, from saved E1/E2 weights. No training.
Writes results/e4/bstar_per_seed.md. Usage: python diag_bstar_table.py"""
import torch
from diag_r1_r7 import BITS, SEEDS, bstar, pent, trained

torch.set_num_threads(3)
# (scale group, length rule, predicted b, label, recorded counts R5/D18, R12, R24)
RULES = [("feature", False, 3, "Per-feature", {"QAT": 5, "PTQ": 6}),
         ("tensor", False, 4, "Per-tensor", {"QAT": 6, "PTQ": 5}),
         ("tensor", True, 4, "Per-tensor + length", {"QAT": 2, "PTQ": 6})]


def main():
    seeds = [c.split("-s")[1] if "-s" in c else "2" for c in SEEDS]
    md = ["# b* per seed, C2, 1-S = 0.05 (20 instances per cell)", "",
          "b* = smallest INT-b with pentagon fraction >= 0.5 (D12/D18); length rule = column-norm spread <= 10% (R24). "
          "In brackets: the fraction at the predicted precision. Written by `diag_bstar_table.py`.", "",
          "| scale, test | weights | predicted | " + " | ".join(f"seed {s}" for s in seeds) + " | b* = predicted | recorded | check |",
          "|---|---|---|" + "---|" * len(seeds) + "---|---|---|"]
    bad = []
    for g, length, pred, label, expect in RULES:
        for src in ("QAT", "PTQ"):
            cells = []
            for c in SEEDS:
                W = trained(c, src, g)
                assert all(len(W[b]) == 20 for b in BITS)
                f = {b: pent(W[b], 10, length).mean() for b in BITS}
                cells.append((bstar(f), f[pred]))
            k = sum(b == f"INT{pred}" for b, _ in cells)
            ok = k == expect[src]
            bad += [] if ok else [(label, src, k, expect[src])]
            md.append(f"| {label + ('' if length else ', angle')} | {src} | INT{pred} | "
                      + " | ".join(f"{b} ({f:.2f})" for b, f in cells) + f" | {k}/6 | {expect[src]}/6 | {'match' if ok else 'MISMATCH'} |")
    open("results/e4/bstar_per_seed.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    assert not bad, f"counts differ from the record: {bad}"


if __name__ == "__main__":
    main()
