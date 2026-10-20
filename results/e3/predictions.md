# E3 predictions (m = 2), written 2026-10-13 14:15, before any E1 run

Lattices: INT-b per-tensor = integer vectors in [-L,L]^2 with some entry = +-L; per-feature = boundary directions max(|x|,|y|) = L (8L of them). Ternary-absmean = the L = 1 lattice. Binary = the 4 diagonals, no zero. Gap error = max_k |gap_k - 72 deg|, same rule as `metrics.is_pentagon`.

## H3: best near-regular pentagon per bit-width

| arm | L | per-feature: min gap error (deg) | per-tensor: min gap error (deg) | per-tensor: its norm spread | per-tensor: min spread with gap <= 10 deg |
|---|---|---|---|---|---|
| INT2 | 1 | 27.00 | 27.00 | 0.311 | none |
| INT3 | 3 | 4.62 | 4.62 | 0.183 | 0.183 |
| INT4 | 7 | 2.05 | 0.90 | 0.147 | 0.020 |
| INT5 | 15 | 0.51 | 0.43 | 0.150 | 0.009 |
| INT6 | 31 | 0.31 | 0.25 | 0.049 | 0.004 |
| INT8 | 127 | 0.09 | 0.04 | 0.013 | 0.001 |
| ternary-absmean | (1) | 27.00 | 27.00 | (as INT2) | none |
| binary | - | 72.00 | 72.00 | 0 | none |

**Predicted b\* (smallest INT-b with a representable near-regular pentagon):**

| tolerance | per-feature | per-tensor, spread <= 5% | per-tensor, spread <= 10% |
|---|---|---|---|
| gap <= 5 deg | INT3 | INT4 | INT4 |
| gap <= 10 deg | INT3 | INT4 | INT4 |

## H2: minimum max positive coherence (geometry only)

| arm | features represented | min max positive coherence | optimal configs (integer vectors) |
|---|---|---|---|
| ternary | 4 | 0.000 | [[-1, -1], [1, -1], [-1, 1], [1, 1]]; [[0, -1], [-1, 0], [1, 0], [0, 1]] |
| ternary | 5 | 0.707 | [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 0]]; [[-1, -1], [0, -1], [1, -1], [-1, 0], [-1, 1]]; [[-1, -1], [0, -1], [1, -1], [-1, 0], [0, 1]]; [[-1, -1], [0, -1], [1, -1], [-1, 0], [1, 1]] ... (56 total) |
| binary | 4 | 0.000 | [[1, 1], [1, -1], [-1, 1], [-1, -1]] |
| binary | 5 | 1.000 | [[1, 1], [1, 1], [1, 1], [1, 1], [1, 1]]; [[1, 1], [1, 1], [1, 1], [1, 1], [1, -1]]; [[1, 1], [1, 1], [1, 1], [1, 1], [-1, 1]]; [[1, 1], [1, 1], [1, 1], [1, 1], [-1, -1]] ... (56 total) |

Caveats: geometry only, not loss. Which configuration QAT actually reaches also depends on the TMS loss (importance, sparsity) and on optimization; E4 compares. Per-tensor search is a heuristic checked against exhaustive search at L = 3 up to 20 deg gap error (test_lattice.py).
