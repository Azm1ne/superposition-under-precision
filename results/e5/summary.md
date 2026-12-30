# E5: do learning-rate decay and weight freezing remove the per-tensor QAT deficit?

C2 sanity: bitwise W_eff equal to E1 = True, max per-density median-loss difference 0.00% (must be < 5%)

## C2, Delta at 1-S = 0.001 (negative: PTQ + re-fit better)

| arm | QAT | C2 | C2-s7 | C2-s11 | C2-s13 | C2-s17 | C2-s19 | verdict | mean frozen | picked lr |
|---|---|---|---|---|---|---|---|---|---|---|
| int3_tensor | constant lr | -0.59 | -0.56 | -0.59 | -0.62 | -0.62 | -0.60 | deficit remains (scored cell) | 0.00 | 0.003, 0.003, 0.0003, 0.001, 0.0003, 0.003 |
<!-- int3_tensor constant lr median-over-seeds Delta, dense to sparse: -0.01 -0.03 +0.01 +0.01 +0.01 -0.14 -0.24 -0.30 -0.39 -0.42 -0.43 -0.49 -0.51 -0.54 -0.54 -0.54 -0.58 -0.60 -0.59 -0.59 -->
| int3_tensor | cosine | -0.41 | -0.38 | -0.56 | -0.48 | -0.52 | -0.54 | deficit remains | 0.00 | 0.003, 0.003, 0.0003, 0.003, 0.001, 0.003 |
<!-- int3_tensor cosine median-over-seeds Delta, dense to sparse: -0.00 -0.01 +0.01 +0.01 +0.02 -0.05 -0.18 -0.24 -0.28 -0.26 -0.31 -0.34 -0.34 -0.39 -0.40 -0.41 -0.47 -0.45 -0.45 -0.50 -->
| int3_tensor | cosfreeze | -0.64 | -0.61 | -0.60 | -0.65 | -0.63 | -0.62 | deficit remains | 0.88 | 0.003, 0.003, 0.003, 0.003, 0.003, 0.003 |
<!-- int3_tensor cosfreeze median-over-seeds Delta, dense to sparse: -0.04 -0.03 -0.15 -0.21 -0.16 -0.19 -0.29 -0.38 -0.44 -0.42 -0.48 -0.54 -0.56 -0.58 -0.60 -0.60 -0.63 -0.61 -0.64 -0.62 -->
| int4_tensor | constant lr | -0.38 | -0.33 | -0.29 | -0.26 | -0.33 | -0.37 | deficit remains (scored cell) | 0.00 | 0.0003, 0.001, 0.001, 0.003, 0.003, 0.001 |
<!-- int4_tensor constant lr median-over-seeds Delta, dense to sparse: -0.01 -0.00 +0.00 +0.00 -0.00 -0.06 -0.08 -0.08 -0.16 -0.15 -0.18 -0.20 -0.23 -0.22 -0.25 -0.30 -0.31 -0.26 -0.30 -0.33 -->
| int4_tensor | cosine | -0.16 | -0.14 | -0.15 | -0.06 | -0.15 | -0.15 | deficit remains | 0.00 | 0.001, 0.003, 0.001, 0.003, 0.001, 0.003 |
<!-- int4_tensor cosine median-over-seeds Delta, dense to sparse: -0.00 -0.00 +0.00 +0.00 -0.00 -0.02 -0.02 -0.01 -0.04 -0.05 -0.06 -0.07 -0.07 -0.09 -0.10 -0.09 -0.09 -0.10 -0.11 -0.15 -->
| int4_tensor | cosfreeze | -0.71 | -0.61 | -0.55 | -0.59 | -0.70 | -0.67 | deficit remains | 0.92 | 0.003, 0.003, 0.003, 0.003, 0.003, 0.003 |
<!-- int4_tensor cosfreeze median-over-seeds Delta, dense to sparse: -0.01 -0.02 -0.12 -0.11 -0.08 -0.14 -0.26 -0.31 -0.36 -0.41 -0.42 -0.51 -0.52 -0.58 -0.62 -0.57 -0.64 -0.67 -0.64 -0.64 -->

C3 sanity: bitwise W_eff equal to E1 = True, max per-density median-loss difference 0.00% (must be < 5%)

## C3, Delta at 1-S = 1 (negative: PTQ + re-fit better)

| arm | QAT | C3 | C3-s7 | C3-s11 | C3-s13 | verdict | mean frozen | picked lr |
|---|---|---|---|---|---|---|---|---|
| int3_tensor | constant lr | -0.60 | -0.59 | -0.63 | -0.73 | deficit remains (scored cell) | 0.00 | 0.0003, 0.001, 0.001, 0.003 |
<!-- int3_tensor constant lr median-over-seeds Delta, dense to sparse: -0.62 -0.50 -0.30 -0.17 -0.19 -0.17 -0.21 -0.25 -0.24 -0.22 -0.19 -0.17 -0.21 -0.19 -0.11 -0.24 -0.34 -0.23 -0.22 -0.25 -->
| int3_tensor | cosine | -0.45 | -0.26 | -0.42 | -0.41 | deficit remains | 0.00 | 0.003, 0.001, 0.003, 0.003 |
<!-- int3_tensor cosine median-over-seeds Delta, dense to sparse: -0.42 -0.18 -0.04 +0.08 +0.06 +0.02 +0.02 +0.05 -0.02 +0.03 +0.10 +0.10 +0.13 +0.22 +0.20 +0.18 +0.09 +0.15 +0.16 +0.11 -->
| int3_tensor | cosfreeze | -0.61 | -0.61 | -0.56 | -0.59 | deficit remains | 0.89 | 0.003, 0.003, 0.003, 0.003 |
<!-- int3_tensor cosfreeze median-over-seeds Delta, dense to sparse: -0.60 -0.51 -0.42 -0.35 -0.30 -0.29 -0.28 -0.29 -0.31 -0.31 -0.30 -0.23 -0.24 -0.15 -0.18 -0.12 -0.14 -0.12 -0.14 -0.14 -->
| int4_tensor | constant lr | -0.36 | -0.41 | -0.47 | -0.41 | deficit remains (scored cell) | 0.00 | 0.0003, 0.0003, 0.001, 0.0003 |
<!-- int4_tensor constant lr median-over-seeds Delta, dense to sparse: -0.41 -0.18 -0.09 -0.06 -0.06 -0.04 -0.07 -0.08 -0.09 -0.09 -0.06 -0.08 -0.11 -0.07 -0.11 -0.19 -0.12 -0.14 -0.15 -0.11 -->
| int4_tensor | cosine | -0.10 | -0.23 | -0.18 | -0.21 | deficit remains | 0.00 | 0.001, 0.003, 0.001, 0.003 |
<!-- int4_tensor cosine median-over-seeds Delta, dense to sparse: -0.20 -0.05 +0.01 +0.03 +0.03 +0.04 +0.01 +0.02 +0.03 +0.04 +0.05 +0.04 +0.02 +0.08 +0.06 +0.01 -0.00 +0.08 +0.02 +0.03 -->
| int4_tensor | cosfreeze | -0.52 | -0.52 | -0.52 | -0.51 | deficit remains | 0.97 | 0.003, 0.003, 0.003, 0.003 |
<!-- int4_tensor cosfreeze median-over-seeds Delta, dense to sparse: -0.52 -0.36 -0.26 -0.23 -0.23 -0.23 -0.25 -0.24 -0.28 -0.30 -0.30 -0.31 -0.28 -0.29 -0.29 -0.31 -0.30 -0.29 -0.33 -0.31 -->
