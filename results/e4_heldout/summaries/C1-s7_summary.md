# E4 summary: C1-s7 (D12 rules)

Provenance: commit ae54b5b70702c0d503361e15a88c64ef82c20802, account mdbinmonjurazmine, Tesla T4, torch 2.11.0+cu128, seed 7.

| arm | lr (picked) | median loss | pentagon frac @0.05 [95% CI] | median #rep @0.05 |
|---|---|---|---|---|
| fp32 | 0.003 | 0.006944 | n/a | nan |
| binary_feature | 0.003 | 0.006944 | n/a | nan |
| binary_tensor | 0.0003 | 0.004827 | n/a | nan |
| int2_feature | 0.003 | 0.006944 | n/a | nan |
| int2_tensor | 0.0003 | 0.02264 | n/a | nan |
| int3_feature | 0.003 | 0.006944 | n/a | nan |
| int3_tensor | 0.003 | 0.01093 | n/a | nan |
| int4_feature | 0.003 | 0.006944 | n/a | nan |
| int4_tensor | 0.003 | 0.0079 | n/a | nan |
| int5_feature | 0.003 | 0.006944 | n/a | nan |
| int5_tensor | 0.003 | 0.007131 | n/a | nan |
| int6_feature | 0.003 | 0.006944 | n/a | nan |
| int6_tensor | 0.003 | 0.006951 | n/a | nan |
| int8_feature | 0.003 | 0.006944 | n/a | nan |
| int8_tensor | 0.003 | 0.006946 | n/a | nan |
| ternary_feature | 0.003 | 0.006944 | n/a | nan |
| ternary_tensor | 0.0003 | 0.01867 | n/a | nan |

## H4: binary vs ternary median loss

- per-tensor @1-S=1: binary 0.1079, ternary 0.08348, rel. gap +0.29
- per-feature @1-S=1: binary 0.07831, ternary 0.07831, rel. gap +0.00

## H7: phase cells per label (best-loss / modal of 9) and agreement with FP32

| arm | extra not learned | extra dedicated | antipodal | same sign | agree w/ fp32 (best / modal) |
|---|---|---|---|---|---|
| fp32 | 46 / 72 | 47 / 71 | 307 / 257 | 0 / 0 | 1.00 / 1.00 |
| binary_feature | 46 / 72 | 47 / 71 | 307 / 257 | 0 / 0 | 1.00 / 1.00 |
| binary_tensor | 0 / 0 | 0 / 0 | 400 / 400 | 0 / 0 | 0.77 / 0.64 |
| int2_feature | 46 / 72 | 47 / 71 | 307 / 257 | 0 / 0 | 1.00 / 1.00 |
| int2_tensor | 132 / 208 | 134 / 190 | 134 / 2 | 0 / 0 | 0.57 / 0.36 |
| int3_feature | 46 / 72 | 47 / 71 | 307 / 257 | 0 / 0 | 1.00 / 1.00 |
| int3_tensor | 47 / 95 | 48 / 89 | 305 / 216 | 0 / 0 | 0.99 / 0.79 |
| int4_feature | 46 / 72 | 47 / 71 | 307 / 257 | 0 / 0 | 1.00 / 1.00 |
| int4_tensor | 46 / 68 | 47 / 66 | 307 / 266 | 0 / 0 | 1.00 / 0.95 |
| int5_feature | 46 / 72 | 47 / 71 | 307 / 257 | 0 / 0 | 1.00 / 1.00 |
| int5_tensor | 46 / 72 | 47 / 70 | 307 / 258 | 0 / 0 | 1.00 / 0.98 |
| int6_feature | 46 / 72 | 47 / 71 | 307 / 257 | 0 / 0 | 1.00 / 1.00 |
| int6_tensor | 46 / 71 | 47 / 72 | 307 / 257 | 0 / 0 | 1.00 / 0.99 |
| int8_feature | 46 / 72 | 47 / 71 | 307 / 257 | 0 / 0 | 1.00 / 1.00 |
| int8_tensor | 46 / 71 | 47 / 71 | 307 / 258 | 0 / 0 | 1.00 / 1.00 |
| ternary_feature | 46 / 72 | 47 / 71 | 307 / 257 | 0 / 0 | 1.00 / 1.00 |
| ternary_tensor | 115 / 189 | 114 / 188 | 171 / 23 | 0 / 0 | 0.66 / 0.41 |
