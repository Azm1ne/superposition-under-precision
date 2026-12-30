# D25: learning rate re-picked on held-out samples (seed 54321, 10^5 draws)

Written by `e4_heldout.py score`, commit a49a145, torch 2.14.1+cpu, CPU. Scores use the stored losses (seed 12345); only the lr pick changes.

## Checks

- **Check 2** (original picks reproduce results/e4 byte for byte): 21 of 22 files identical; C4-s11_summary.md DIFFERS only by appended lines (the committed text is an exact prefix: it was written before this config's E2 file existed, so it has no H5/H6 section). No committed copy to compare: ['C4-s11_triangle.txt', 'C4_triangle.txt'].
- **Check 1** (seed 12345 on CPU vs the stored CUDA loss; 537 files; criterion: median loss within 2%): 455 of 537 files pass; median |deviation| 0.92%, max 4.85%; typical per-instance |deviation| 1.61%. Outside: {'C2_binary_tensor_lr0.0003.npz': '-2.9%', 'C2_fp32_lr0.0003.npz': '-2.3%', 'C2_int3_feature_lr0.0003.npz': '-2.6%', 'C2_int3_feature_lr0.001.npz': '-2.7%', 'C2_int3_feature_lr0.003.npz': '-2.1%', 'C2_int4_feature_lr0.0003.npz': '-3.0%', 'C2_int4_feature_lr0.003.npz': '-2.2%', 'C2_int4_tensor_lr0.003.npz': '-3.3%', 'C2_int5_feature_lr0.003.npz': '-2.3%', 'C2_int6_feature_lr0.0003.npz': '-2.3%', 'C2_int6_tensor_lr0.0003.npz': '-2.3%', 'C2_int6_tensor_lr0.003.npz': '-2.2%', 'C2_int8_feature_lr0.0003.npz': '-2.3%', 'C2_int8_tensor_lr0.0003.npz': '-2.3%', 'C2_ternary_tensor_lr0.001.npz': '-2.0%', 'C2-s7_binary_tensor_lr0.003.npz': '-2.2%', 'C2-s7_int3_feature_lr0.001.npz': '+2.5%', 'C2-s7_int4_feature_lr0.003.npz': '+2.0%', 'C2-s7_int4_tensor_lr0.0003.npz': '+4.9%', 'C2-s7_int4_tensor_lr0.001.npz': '+3.8%', 'C2-s7_int5_feature_lr0.0003.npz': '-2.1%', 'C2-s7_int6_tensor_lr0.001.npz': '-2.4%', 'C2-s11_int3_feature_lr0.001.npz': '-2.4%', 'C2-s11_int3_feature_lr0.003.npz': '-2.0%', 'C2-s11_int4_feature_lr0.0003.npz': '-3.5%', 'C2-s11_int5_tensor_lr0.0003.npz': '-2.7%', 'C2-s11_int6_tensor_lr0.0003.npz': '-2.3%', 'C2-s11_int8_feature_lr0.0003.npz': '+4.2%', 'C2-s13_int2_feature_lr0.001.npz': '-2.5%', 'C2-s13_int3_feature_lr0.0003.npz': '+2.4%', 'C2-s13_int4_feature_lr0.003.npz': '-2.7%', 'C2-s13_int4_tensor_lr0.001.npz': '+2.4%', 'C2-s13_int4_tensor_lr0.003.npz': '-3.3%', 'C2-s13_int5_feature_lr0.003.npz': '-2.1%', 'C2-s13_int5_tensor_lr0.001.npz': '-2.6%', 'C2-s17_fp32_lr0.0003.npz': '-2.2%', 'C2-s17_int3_feature_lr0.0003.npz': '-3.1%', 'C2-s17_int4_feature_lr0.0003.npz': '-4.1%', 'C2-s17_int5_feature_lr0.0003.npz': '-2.3%', 'C2-s17_int5_feature_lr0.003.npz': '-2.2%', 'C2-s17_int5_tensor_lr0.0003.npz': '-2.5%', 'C2-s17_int6_feature_lr0.0003.npz': '-2.2%', 'C2-s17_int6_feature_lr0.003.npz': '-2.0%', 'C2-s17_int6_tensor_lr0.003.npz': '-2.4%', 'C2-s17_int8_feature_lr0.0003.npz': '-2.1%', 'C2-s17_int8_tensor_lr0.0003.npz': '-2.2%', 'C2-s19_binary_tensor_lr0.003.npz': '+2.2%', 'C2-s19_int4_tensor_lr0.001.npz': '+2.2%', 'C3_int3_tensor_lr0.001.npz': '-4.1%', 'C3_int4_feature_lr0.003.npz': '-2.8%', 'C3_int4_tensor_lr0.003.npz': '-2.0%', 'C3_int5_feature_lr0.001.npz': '-2.1%', 'C3_int5_tensor_lr0.0003.npz': '+2.2%', 'C3_int5_tensor_lr0.003.npz': '-2.3%', 'C3_ternary_feature_lr0.003.npz': '+2.1%', 'C3-s7_fp32_lr0.003.npz': '+3.2%', 'C3-s7_int2_tensor_lr0.001.npz': '-2.0%', 'C3-s7_int2_tensor_lr0.003.npz': '-2.3%', 'C3-s7_int3_feature_lr0.003.npz': '+4.1%', 'C3-s7_int5_feature_lr0.0003.npz': '+3.5%', 'C3-s7_int5_tensor_lr0.0003.npz': '+4.3%', 'C3-s7_int5_tensor_lr0.001.npz': '+2.3%', 'C3-s7_int5_tensor_lr0.003.npz': '+2.1%', 'C3-s7_int6_feature_lr0.003.npz': '+3.6%', 'C3-s7_int8_feature_lr0.003.npz': '+3.1%', 'C3-s7_int8_tensor_lr0.003.npz': '+3.3%', 'C3-s11_int2_feature_lr0.003.npz': '-2.1%', 'C3-s11_int3_feature_lr0.001.npz': '-3.3%', 'C3-s11_int3_feature_lr0.003.npz': '+2.9%', 'C3-s11_int4_tensor_lr0.0003.npz': '+3.0%', 'C3-s11_int4_tensor_lr0.003.npz': '+2.5%', 'C3-s11_int5_feature_lr0.0003.npz': '+2.2%', 'C3-s11_int6_tensor_lr0.0003.npz': '+3.0%', 'C3-s11_ternary_feature_lr0.001.npz': '-2.0%', 'C3-s11_ternary_feature_lr0.003.npz': '+4.7%', 'C3-s13_fp32_lr0.003.npz': '-2.3%', 'C3-s13_int3_feature_lr0.0003.npz': '-2.8%', 'C3-s13_int4_feature_lr0.0003.npz': '-2.0%', 'C3-s13_int4_tensor_lr0.0003.npz': '-4.3%', 'C3-s13_int5_feature_lr0.0003.npz': '-2.2%', 'C3-s13_int5_feature_lr0.001.npz': '-2.5%', 'C4_fp32_lr0.001.npz': '-2.3%'}.

## Picks

Cells (config-seed, arm): 306. **Changed picks: 51.** Median losses are at the old / new lr.

| config | arm | old lr | new lr | stored loss (seed 12345) | held-out loss (seed 54321) | held-out gain |
|---|---|---|---|---|---|---|
| C2 | int5_tensor | 0.001 | 0.003 | 0.0066043 / 0.0067287 | 0.006609 / 0.0065626 | 0.70% |
| C2 | int6_tensor | 0.001 | 0.003 | 0.0063725 / 0.0064297 | 0.0063917 / 0.0063463 | 0.71% |
| C2 | int3_feature | 0.003 | 0.001 | 0.0084936 / 0.0085224 | 0.0083132 / 0.0083131 | 0.00% |
| C2 | fp32 | 0.003 | 0.001 | 0.0062415 / 0.0062744 | 0.0063106 / 0.0063009 | 0.15% |
| C2 | int8_feature | 0.003 | 0.001 | 0.0062427 / 0.0062763 | 0.0063146 / 0.0063035 | 0.18% |
| C2 | int8_tensor | 0.001 | 0.003 | 0.0062405 / 0.0062422 | 0.0063022 / 0.0062347 | 1.07% |
| C2 | int6_feature | 0.003 | 0.001 | 0.0062674 / 0.0062837 | 0.006341 / 0.0063225 | 0.29% |
| C2 | int5_feature | 0.001 | 0.003 | 0.0063423 / 0.0065066 | 0.0064518 / 0.0063951 | 0.88% |
| C2-s7 | int8_tensor | 0.001 | 0.003 | 0.00622 / 0.0062339 | 0.0061794 / 0.0061776 | 0.03% |
| C2-s7 | int5_tensor | 0.003 | 0.001 | 0.0067175 / 0.0067259 | 0.0066877 / 0.0066268 | 0.91% |
| C2-s7 | int6_tensor | 0.003 | 0.001 | 0.0063216 / 0.0063484 | 0.0063078 / 0.0062469 | 0.97% |
| C2-s7 | binary_tensor | 0.0003 | 0.003 | 0.021262 / 0.021672 | 0.021269 / 0.021204 | 0.31% |
| C2-s7 | int4_feature | 0.001 | 0.003 | 0.0067696 / 0.0067733 | 0.0067115 / 0.0066702 | 0.62% |
| C2-s7 | int5_feature | 0.003 | 0.001 | 0.0063642 / 0.006412 | 0.0063957 / 0.006344 | 0.81% |
| C2-s7 | int3_feature | 0.001 | 0.0003 | 0.0081948 / 0.0083982 | 0.0083458 / 0.008261 | 1.02% |
| C2-s11 | int4_feature | 0.003 | 0.001 | 0.0068353 / 0.0069143 | 0.0068252 / 0.006776 | 0.72% |
| C2-s11 | binary_tensor | 0.001 | 0.0003 | 0.021352 / 0.021654 | 0.021437 / 0.02138 | 0.27% |
| C2-s11 | int5_tensor | 0.001 | 0.003 | 0.0067246 / 0.0067449 | 0.006888 / 0.0066381 | 3.63% |
| C2-s11 | int2_feature | 0.003 | 0.0003 | 0.015876 / 0.015941 | 0.015778 / 0.015765 | 0.08% |
| C2-s13 | int6_tensor | 0.0003 | 0.001 | 0.0063201 / 0.0063497 | 0.0064086 / 0.0062045 | 3.19% |
| C2-s13 | int2_feature | 0.003 | 0.001 | 0.015973 / 0.016229 | 0.015865 / 0.015829 | 0.23% |
| C2-s13 | ternary_feature | 0.0003 | 0.003 | 0.016009 / 0.016188 | 0.015977 / 0.015913 | 0.41% |
| C2-s13 | ternary_tensor | 0.001 | 0.0003 | 0.016716 / 0.016806 | 0.01643 / 0.016429 | 0.01% |
| C2-s17 | int8_feature | 0.001 | 0.003 | 0.0062778 / 0.006278 | 0.0062457 / 0.0062427 | 0.05% |
| C2-s17 | int6_feature | 0.003 | 0.001 | 0.0062945 / 0.006328 | 0.0063009 / 0.0062978 | 0.05% |
| C2-s17 | fp32 | 0.001 | 0.003 | 0.006276 / 0.0062811 | 0.0062459 / 0.0062431 | 0.04% |
| C2-s17 | int6_tensor | 0.001 | 0.003 | 0.0063703 / 0.0063842 | 0.006346 / 0.0063042 | 0.66% |
| C2-s17 | int2_feature | 0.0003 | 0.003 | 0.015924 / 0.016081 | 0.015974 / 0.015724 | 1.57% |
| C2-s17 | int8_tensor | 0.001 | 0.003 | 0.0062841 / 0.0062893 | 0.006247 / 0.0062444 | 0.04% |
| C2-s17 | ternary_feature | 0.001 | 0.0003 | 0.016027 / 0.016083 | 0.016092 / 0.015978 | 0.71% |
| C2-s19 | int8_feature | 0.003 | 0.001 | 0.0062096 / 0.0062691 | 0.0062438 / 0.006231 | 0.21% |
| C2-s19 | int4_tensor | 0.001 | 0.0003 | 0.0082182 / 0.0086386 | 0.0084839 / 0.0083432 | 1.66% |
| C2-s19 | fp32 | 0.003 | 0.001 | 0.0062077 / 0.006266 | 0.0062422 / 0.0062307 | 0.18% |
| C2-s19 | int6_feature | 0.003 | 0.001 | 0.0062223 / 0.0062656 | 0.0062793 / 0.0062773 | 0.03% |
| C3-s7 | int5_tensor | 0.0003 | 0.001 | 0.0016116 / 0.0016606 | 0.0017151 / 0.0016994 | 0.92% |
| C3-s7 | fp32 | 0.001 | 0.0003 | 0.0015223 / 0.00153 | 0.0015408 / 0.0015386 | 0.14% |
| C3-s7 | int6_feature | 0.0003 | 0.001 | 0.0015389 / 0.0015423 | 0.0015481 / 0.0015466 | 0.10% |
| C3-s7 | int6_tensor | 0.001 | 0.0003 | 0.0015493 / 0.001551 | 0.0015655 / 0.0015621 | 0.22% |
| C3-s7 | int8_feature | 0.001 | 0.0003 | 0.0015308 / 0.001531 | 0.0015418 / 0.0015394 | 0.16% |
| C3-s7 | int8_tensor | 0.001 | 0.0003 | 0.0015309 / 0.0015318 | 0.0015421 / 0.00154 | 0.14% |
| C3-s11 | int6_feature | 0.001 | 0.0003 | 0.0015454 / 0.0015463 | 0.0015846 / 0.001567 | 1.11% |
| C3-s11 | int6_tensor | 0.0003 | 0.001 | 0.0015528 / 0.0015708 | 0.0015946 / 0.0015942 | 0.03% |
| C3-s11 | int2_feature | 0.003 | 0.001 | 0.0016281 / 0.0016763 | 0.0016465 / 0.0016312 | 0.93% |
| C3-s11 | int5_feature | 0.001 | 0.003 | 0.0015658 / 0.0015696 | 0.0016113 / 0.001593 | 1.14% |
| C3-s13 | binary_feature | 0.0003 | 0.001 | 0.0041237 / 0.0041247 | 0.0041481 / 0.0041091 | 0.94% |
| C3-s13 | int4_feature | 0.003 | 0.001 | 0.0016805 / 0.0017086 | 0.0017053 / 0.0016704 | 2.05% |
| C3-s13 | int6_tensor | 0.0003 | 0.003 | 0.0015353 / 0.0015535 | 0.0015725 / 0.0015568 | 1.00% |
| C4 | binary_tensor | 0.001 | 0.0003 | 0.0039362 / 0.0039484 | 0.0039181 / 0.0038852 | 0.84% |
| C4-s11 | int8_feature | 0.001 | 0.003 | 0.0037428 / 0.003755 | 0.0037071 / 0.0036982 | 0.24% |
| C4-s11 | int8_tensor | 0.001 | 0.003 | 0.0037442 / 0.0037519 | 0.0037134 / 0.0036838 | 0.80% |
| C5 | ternary_tensor | 0.0003 | 0.001 | 3.136 / 3.1432 | 3.1368 / 3.1367 | 0.01% |

## Verdicts and counts, old vs new picks

| H | statement | old | new | seeds whose numbers changed |
|---|---|---|---|---|
| H1 | C3 pooled, 4 seeds (D16) | not resolved | not resolved | per-tensor, count > m: 0.85 [0.34, 0.93] -> 0.85 [0.17, 0.93]; per-tensor, D* < 1 (literal D6): 0.85 [0.65, 0.85] -> 0.85 [0.85, 0.85]; per-feature, count > m: nan [-0.65, -0.23] -> nan [-0.65, -0.39]; per-feature, D* < 0.95: nan [-0.65, -0.23] -> nan [-0.65, -0.39]; per-feature, D* < 1 (literal D6): nan [0.39, 0.83] -> 0.83 [0.39, 0.83] |
| H1 | C5 pooled, 2 seeds (secondary) | resolved, lattice view | resolved, lattice view | - |
| H7 | C1 per-tensor ternary: fewer antipodal cells than FP32 | 3 of 3 | 3 of 3 | - |
| H7 | C1 per-tensor INT3-INT8 agree with FP32 >= 0.99 | 3 of 3 | 3 of 3 | - |
| H2 | per-tensor ternary cross+X >= 0.5 | 6 of 6 | 6 of 6 | C2-s13: 0.90 -> 0.85 |
| H3 | per-tensor QAT b* = INT4 | 6 of 6 | 6 of 6 | C2-s19: INT4 (INT3 0.30, INT4 0.90) -> INT4 (INT3 0.30, INT4 0.85) |
| H4 | C2 per-tensor: D12 rule met (binary > ternary dense, smaller gap at ~0.05) | 4 of 6 | 4 of 6 | C2-s7: +0.142 -> +0.305 -> +2.57e+08 -> +0.341; C2-s11: +7.53e+05 -> +0.322 -> +0.237 -> +0.307; C2-s13: +3.08e+08 -> +0.335 -> +2.82e+08 -> +0.332 |
| H4 | C2 per-tensor binary: picked lr >= 1e-3 | 4 of 6 | 4 of 6 | C2-s7: 0.0003 -> 0.003; C2-s11: 0.001 -> 0.0003 |
| H2 | per-feature ternary cross+X >= 0.5 | 4 of 6 | 5 of 6 | C2-s13: 0.40 -> 0.60; C2-s17: 0.70 -> 0.55 |
| H3 | per-feature QAT b* = INT3 | 5 of 6 | 5 of 6 | C2: INT3 (INT3 0.80, INT4 1.00) -> INT3 (INT3 0.75, INT4 1.00); C2-s7: INT3 (INT3 0.75, INT4 0.95) -> INT3 (INT3 0.60, INT4 1.00); C2-s11: INT4 (INT3 0.40, INT4 0.95) -> INT4 (INT3 0.40, INT4 0.85) |
| H4 | C2 per-feature: D12 rule met (binary > ternary dense, smaller gap at ~0.05) | 1 of 6 | 1 of 6 | C2-s13: -0.00472 -> +0.763 -> +0.00131 -> +0.807; C2-s17: +0.000238 -> +0.817 -> -0.00294 -> +0.802 |
| H6 | C2 binary_feature: rho < 0 (D14) | 0 of 6 | 0 of 6 | - |
| H6 | C2 binary_feature: QAT better at dense | 6 of 6 | 6 of 6 | - |
| H6 | C2 binary_feature: QAT better at 0.0316 | 1 of 6 | 1 of 6 | - |
| H6 | C2 binary_feature: QAT better at 0.001 | 0 of 6 | 0 of 6 | - |
| H6 | C2 binary_tensor: rho < 0 (D14) | 1 of 6 | 1 of 6 | C2-s7: rho +0.62, gap -0.12/-0.16/-0.11 -> rho +0.09, gap -1.00/-0.16/-0.14; C2-s11: rho +0.55, gap -1.00/-0.14/-0.14 -> rho +0.52, gap -0.05/-0.15/-0.07 |
| H6 | C2 binary_tensor: QAT better at dense | 0 of 6 | 0 of 6 | C2-s7: -0.12 -> -1.00; C2-s11: -1.00 -> -0.05 |
| H6 | C2 binary_tensor: QAT better at 0.0316 | 0 of 6 | 0 of 6 | C2-s11: -0.14 -> -0.15 |
| H6 | C2 binary_tensor: QAT better at 0.001 | 0 of 6 | 0 of 6 | C2-s7: -0.11 -> -0.14; C2-s11: -0.14 -> -0.07 |
| H6 | C2 int2_feature: rho < 0 (D14) | 5 of 6 | 5 of 6 | C2-s11: rho -0.06, gap +0.02/+0.33/+0.18 -> rho +0.08, gap +0.01/+0.34/+0.14; C2-s13: rho +0.01, gap +0.09/+0.33/+0.21 -> rho -0.04, gap +0.09/+0.32/+0.19; C2-s17: rho -0.18, gap +0.06/+0.27/+0.15 -> rho -0.26, gap +0.07/+0.31/+0.23 |
| H6 | C2 int2_feature: QAT better at dense | 6 of 6 | 6 of 6 | C2-s11: +0.02 -> +0.01; C2-s17: +0.06 -> +0.07 |
| H6 | C2 int2_feature: QAT better at 0.0316 | 6 of 6 | 6 of 6 | C2-s11: +0.33 -> +0.34; C2-s13: +0.33 -> +0.32; C2-s17: +0.27 -> +0.31 |
| H6 | C2 int2_feature: QAT better at 0.001 | 6 of 6 | 6 of 6 | C2-s11: +0.18 -> +0.14; C2-s13: +0.21 -> +0.19; C2-s17: +0.15 -> +0.23 |
| H6 | C2 int2_tensor: rho < 0 (D14) | 6 of 6 | 6 of 6 | - |
| H6 | C2 int2_tensor: QAT better at dense | 0 of 6 | 0 of 6 | - |
| H6 | C2 int2_tensor: QAT better at 0.0316 | 0 of 6 | 0 of 6 | - |
| H6 | C2 int2_tensor: QAT better at 0.001 | 0 of 6 | 0 of 6 | - |
| H6 | C2 int3_feature: rho < 0 (D14) | 5 of 6 | 4 of 6 | C2: rho -0.23, gap +0.00/+0.03/+0.02 -> rho -0.37, gap +0.00/+0.08/+0.04; C2-s7: rho -0.06, gap +0.01/+0.07/-0.00 -> rho +0.46, gap +0.00/+0.06/-0.48 |
| H6 | C2 int3_feature: QAT better at dense | 5 of 6 | 5 of 6 | C2-s7: +0.01 -> +0.00 |
| H6 | C2 int3_feature: QAT better at 0.0316 | 4 of 6 | 4 of 6 | C2: +0.03 -> +0.08; C2-s7: +0.07 -> +0.06 |
| H6 | C2 int3_feature: QAT better at 0.001 | 3 of 6 | 3 of 6 | C2: +0.02 -> +0.04; C2-s7: -0.00 -> -0.48 |
| H6 | C2 int3_tensor: rho < 0 (D14) | 0 of 6 | 0 of 6 | - |
| H6 | C2 int3_tensor: QAT better at dense | 0 of 6 | 0 of 6 | - |
| H6 | C2 int3_tensor: QAT better at 0.0316 | 0 of 6 | 0 of 6 | - |
| H6 | C2 int3_tensor: QAT better at 0.001 | 0 of 6 | 0 of 6 | - |
| H6 | C2 int4_feature: rho < 0 (D14) | 0 of 6 | 0 of 6 | C2-s7: rho +0.71, gap -0.00/-0.02/-0.07 -> rho +0.75, gap +0.00/+0.00/-0.13; C2-s11: rho +0.41, gap +0.00/-0.04/-0.16 -> rho +0.55, gap -0.00/-0.05/-0.11 |
| H6 | C2 int4_feature: QAT better at dense | 2 of 6 | 2 of 6 | C2-s7: -0.00 -> +0.00; C2-s11: +0.00 -> -0.00 |
| H6 | C2 int4_feature: QAT better at 0.0316 | 1 of 6 | 2 of 6 | C2-s7: -0.02 -> +0.00; C2-s11: -0.04 -> -0.05 |
| H6 | C2 int4_feature: QAT better at 0.001 | 0 of 6 | 0 of 6 | C2-s7: -0.07 -> -0.13; C2-s11: -0.16 -> -0.11 |
| H6 | C2 int4_tensor: rho < 0 (D14) | 0 of 6 | 0 of 6 | C2-s19: rho +0.92, gap -0.00/-0.28/-0.37 -> rho +0.93, gap -0.01/-0.25/-0.37 |
| H6 | C2 int4_tensor: QAT better at dense | 0 of 6 | 0 of 6 | C2-s19: -0.00 -> -0.01 |
| H6 | C2 int4_tensor: QAT better at 0.0316 | 0 of 6 | 0 of 6 | C2-s19: -0.28 -> -0.25 |
| H6 | C2 int4_tensor: QAT better at 0.001 | 0 of 6 | 0 of 6 | - |
| H6 | C2 int5_feature: rho < 0 (D14) | 0 of 6 | 0 of 6 | C2: rho +0.60, gap -0.00/-0.00/-0.07 -> rho +0.92, gap -0.00/-0.01/-0.06; C2-s7: rho +0.75, gap -0.00/-0.02/-0.11 -> rho +0.59, gap -0.00/-0.01/-0.06 |
| H6 | C2 int5_feature: QAT better at dense | 1 of 6 | 1 of 6 | - |
| H6 | C2 int5_feature: QAT better at 0.0316 | 1 of 6 | 1 of 6 | C2: -0.00 -> -0.01; C2-s7: -0.02 -> -0.01 |
| H6 | C2 int5_feature: QAT better at 0.001 | 0 of 6 | 0 of 6 | C2: -0.07 -> -0.06; C2-s7: -0.11 -> -0.06 |
| H6 | C2 int5_tensor: rho < 0 (D14) | 0 of 6 | 0 of 6 | C2: rho +0.88, gap -0.00/-0.06/-0.12 -> rho +0.94, gap -0.00/-0.03/-0.15; C2-s7: rho +0.85, gap -0.00/-0.06/-0.15 -> rho +0.91, gap -0.01/-0.06/-0.12; C2-s11: rho +0.62, gap -0.00/-0.06/-0.04 -> rho +0.92, gap +0.00/-0.04/-0.07 |
| H6 | C2 int5_tensor: QAT better at dense | 0 of 6 | 1 of 6 | C2-s7: -0.00 -> -0.01; C2-s11: -0.00 -> +0.00 |
| H6 | C2 int5_tensor: QAT better at 0.0316 | 0 of 6 | 0 of 6 | C2: -0.06 -> -0.03; C2-s11: -0.06 -> -0.04 |
| H6 | C2 int5_tensor: QAT better at 0.001 | 0 of 6 | 0 of 6 | C2: -0.12 -> -0.15; C2-s7: -0.15 -> -0.12; C2-s11: -0.04 -> -0.07 |
| H6 | C2 int6_feature: rho < 0 (D14) | 0 of 6 | 0 of 6 | C2: rho +0.61, gap -0.00/+0.01/-0.06 -> rho +0.33, gap -0.00/+0.01/-0.04; C2-s17: rho +0.62, gap +0.00/+0.02/-0.07 -> rho +0.27, gap +0.00/+0.03/-0.05; C2-s19: rho +0.57, gap -0.00/-0.00/-0.08 -> rho +0.32, gap -0.00/+0.00/-0.05 |
| H6 | C2 int6_feature: QAT better at dense | 2 of 6 | 2 of 6 | - |
| H6 | C2 int6_feature: QAT better at 0.0316 | 4 of 6 | 5 of 6 | C2-s17: +0.02 -> +0.03; C2-s19: -0.00 -> +0.00 |
| H6 | C2 int6_feature: QAT better at 0.001 | 0 of 6 | 0 of 6 | C2: -0.06 -> -0.04; C2-s17: -0.07 -> -0.05; C2-s19: -0.08 -> -0.05 |
| H6 | C2 int6_tensor: rho < 0 (D14) | 0 of 6 | 0 of 6 | C2: rho +0.56, gap -0.00/-0.01/-0.04 -> rho +0.87, gap -0.00/-0.00/-0.08; C2-s7: rho +0.72, gap -0.00/-0.01/-0.07 -> rho +0.60, gap -0.00/+0.00/-0.07; C2-s13: rho +0.72, gap -0.00/-0.01/-0.09 -> rho +0.74, gap -0.00/-0.01/-0.05; C2-s17: rho +0.60, gap -0.00/+0.01/-0.07 -> rho +0.66, gap -0.00/+0.02/-0.06 |
| H6 | C2 int6_tensor: QAT better at dense | 0 of 6 | 0 of 6 | - |
| H6 | C2 int6_tensor: QAT better at 0.0316 | 1 of 6 | 2 of 6 | C2: -0.01 -> -0.00; C2-s7: -0.01 -> +0.00; C2-s17: +0.01 -> +0.02 |
| H6 | C2 int6_tensor: QAT better at 0.001 | 0 of 6 | 0 of 6 | C2: -0.04 -> -0.08; C2-s13: -0.09 -> -0.05; C2-s17: -0.07 -> -0.06 |
| H6 | C2 int8_feature: rho < 0 (D14) | 1 of 6 | 1 of 6 | C2: rho +0.51, gap -0.00/+0.01/-0.06 -> rho +0.26, gap -0.00/+0.01/-0.04; C2-s17: rho +0.20, gap +0.00/+0.03/-0.05 -> rho +0.52, gap +0.00/+0.03/-0.06; C2-s19: rho +0.40, gap -0.00/-0.00/-0.06 -> rho +0.32, gap -0.00/+0.00/-0.05 |
| H6 | C2 int8_feature: QAT better at dense | 3 of 6 | 3 of 6 | - |
| H6 | C2 int8_feature: QAT better at 0.0316 | 5 of 6 | 6 of 6 | C2-s19: -0.00 -> +0.00 |
| H6 | C2 int8_feature: QAT better at 0.001 | 0 of 6 | 0 of 6 | C2: -0.06 -> -0.04; C2-s17: -0.05 -> -0.06; C2-s19: -0.06 -> -0.05 |
| H6 | C2 int8_tensor: rho < 0 (D14) | 0 of 6 | 0 of 6 | C2: rho +0.21, gap -0.00/+0.01/-0.04 -> rho +0.54, gap -0.00/+0.01/-0.06; C2-s7: rho +0.32, gap -0.00/+0.01/-0.04 -> rho +0.47, gap -0.00/+0.01/-0.06; C2-s17: rho +0.19, gap +0.00/+0.03/-0.04 -> rho +0.42, gap +0.00/+0.02/-0.07 |
| H6 | C2 int8_tensor: QAT better at dense | 2 of 6 | 2 of 6 | - |
| H6 | C2 int8_tensor: QAT better at 0.0316 | 6 of 6 | 6 of 6 | C2-s17: +0.03 -> +0.02 |
| H6 | C2 int8_tensor: QAT better at 0.001 | 0 of 6 | 0 of 6 | C2: -0.04 -> -0.06; C2-s7: -0.04 -> -0.06; C2-s17: -0.04 -> -0.07 |
| H6 | C2 ternary_feature: rho < 0 (D14) | 5 of 6 | 5 of 6 | C2-s13: rho +0.04, gap +0.08/+0.35/-0.04 -> rho -0.35, gap +0.08/+0.37/+0.31; C2-s17: rho -0.25, gap +0.05/+0.42/+0.34 -> rho +0.08, gap +0.05/+0.38/+0.17 |
| H6 | C2 ternary_feature: QAT better at dense | 6 of 6 | 6 of 6 | - |
| H6 | C2 ternary_feature: QAT better at 0.0316 | 6 of 6 | 6 of 6 | C2-s13: +0.35 -> +0.37; C2-s17: +0.42 -> +0.38 |
| H6 | C2 ternary_feature: QAT better at 0.001 | 5 of 6 | 6 of 6 | C2-s13: -0.04 -> +0.31; C2-s17: +0.34 -> +0.17 |
| H6 | C2 ternary_tensor: rho < 0 (D14) | 5 of 6 | 4 of 6 | C2-s13: rho -0.18, gap +0.17/+0.27/+0.22 -> rho +0.20, gap +0.07/+0.27/+0.01 |
| H6 | C2 ternary_tensor: QAT better at dense | 6 of 6 | 6 of 6 | C2-s13: +0.17 -> +0.07 |
| H6 | C2 ternary_tensor: QAT better at 0.0316 | 6 of 6 | 6 of 6 | - |
| H6 | C2 ternary_tensor: QAT better at 0.001 | 6 of 6 | 6 of 6 | C2-s13: +0.22 -> +0.01 |
| H4 | C3 per-tensor: D12 rule met (binary > ternary dense, smaller gap at ~0.05) | 0 of 4 | 0 of 4 | - |
| H4 | C3 per-feature: D12 rule met (binary > ternary dense, smaller gap at ~0.05) | 0 of 4 | 0 of 4 | C3-s13: +0.662 -> +1.06 -> +1.05 -> +1.12 |
| H6 | C3 binary_feature: rho < 0 (D14) | 4 of 4 | 4 of 4 | C3-s13: rho -0.93, gap -0.43/+1.21/+1.28 -> rho -0.95, gap -0.54/+1.21/+1.67 |
| H6 | C3 binary_feature: QAT better at dense | 0 of 4 | 0 of 4 | C3-s13: -0.43 -> -0.54 |
| H6 | C3 binary_feature: QAT better at 0.0264 | 4 of 4 | 4 of 4 | - |
| H6 | C3 binary_feature: QAT better at 0.001 | 4 of 4 | 4 of 4 | C3-s13: +1.28 -> +1.67 |
| H6 | C3 binary_tensor: rho < 0 (D14) | 4 of 4 | 4 of 4 | - |
| H6 | C3 binary_tensor: QAT better at dense | 4 of 4 | 4 of 4 | - |
| H6 | C3 binary_tensor: QAT better at 0.0264 | 4 of 4 | 4 of 4 | - |
| H6 | C3 binary_tensor: QAT better at 0.001 | 4 of 4 | 4 of 4 | - |
| H6 | C3 int2_feature: rho < 0 (D14) | 4 of 4 | 4 of 4 | C3-s11: rho -0.91, gap +1.61/+2.25/+2.98 -> rho -0.74, gap +1.30/+2.17/+1.21 |
| H6 | C3 int2_feature: QAT better at dense | 4 of 4 | 4 of 4 | C3-s11: +1.61 -> +1.30 |
| H6 | C3 int2_feature: QAT better at 0.0264 | 4 of 4 | 4 of 4 | C3-s11: +2.25 -> +2.17 |
| H6 | C3 int2_feature: QAT better at 0.001 | 4 of 4 | 4 of 4 | C3-s11: +2.98 -> +1.21 |
| H6 | C3 int2_tensor: rho < 0 (D14) | 0 of 4 | 0 of 4 | - |
| H6 | C3 int2_tensor: QAT better at dense | 0 of 4 | 0 of 4 | - |
| H6 | C3 int2_tensor: QAT better at 0.0264 | 0 of 4 | 0 of 4 | - |
| H6 | C3 int2_tensor: QAT better at 0.001 | 0 of 4 | 0 of 4 | - |
| H6 | C3 int3_feature: rho < 0 (D14) | 4 of 4 | 4 of 4 | - |
| H6 | C3 int3_feature: QAT better at dense | 0 of 4 | 0 of 4 | - |
| H6 | C3 int3_feature: QAT better at 0.0264 | 4 of 4 | 4 of 4 | - |
| H6 | C3 int3_feature: QAT better at 0.001 | 1 of 4 | 1 of 4 | - |
| H6 | C3 int3_tensor: rho < 0 (D14) | 4 of 4 | 4 of 4 | - |
| H6 | C3 int3_tensor: QAT better at dense | 0 of 4 | 0 of 4 | - |
| H6 | C3 int3_tensor: QAT better at 0.0264 | 0 of 4 | 0 of 4 | - |
| H6 | C3 int3_tensor: QAT better at 0.001 | 0 of 4 | 0 of 4 | - |
| H6 | C3 int4_feature: rho < 0 (D14) | 0 of 4 | 1 of 4 | C3-s13: rho +0.10, gap -0.10/+0.01/-0.02 -> rho -0.20, gap -0.09/+0.04/+0.02 |
| H6 | C3 int4_feature: QAT better at dense | 0 of 4 | 0 of 4 | C3-s13: -0.10 -> -0.09 |
| H6 | C3 int4_feature: QAT better at 0.0264 | 2 of 4 | 2 of 4 | C3-s13: +0.01 -> +0.04 |
| H6 | C3 int4_feature: QAT better at 0.001 | 0 of 4 | 1 of 4 | C3-s13: -0.02 -> +0.02 |
| H6 | C3 int4_tensor: rho < 0 (D14) | 0 of 4 | 0 of 4 | - |
| H6 | C3 int4_tensor: QAT better at dense | 0 of 4 | 0 of 4 | - |
| H6 | C3 int4_tensor: QAT better at 0.0264 | 0 of 4 | 0 of 4 | - |
| H6 | C3 int4_tensor: QAT better at 0.001 | 0 of 4 | 0 of 4 | - |
| H6 | C3 int5_feature: rho < 0 (D14) | 1 of 4 | 1 of 4 | C3-s11: rho +0.16, gap -0.02/-0.03/-0.05 -> rho +0.32, gap -0.04/-0.02/-0.07 |
| H6 | C3 int5_feature: QAT better at dense | 0 of 4 | 0 of 4 | C3-s11: -0.02 -> -0.04 |
| H6 | C3 int5_feature: QAT better at 0.0264 | 3 of 4 | 3 of 4 | C3-s11: -0.03 -> -0.02 |
| H6 | C3 int5_feature: QAT better at 0.001 | 2 of 4 | 2 of 4 | C3-s11: -0.05 -> -0.07 |
| H6 | C3 int5_tensor: rho < 0 (D14) | 0 of 4 | 0 of 4 | C3-s7: rho +0.44, gap -0.20/-0.01/-0.17 -> rho +0.17, gap -0.21/-0.01/-0.13 |
| H6 | C3 int5_tensor: QAT better at dense | 0 of 4 | 0 of 4 | C3-s7: -0.20 -> -0.21 |
| H6 | C3 int5_tensor: QAT better at 0.0264 | 0 of 4 | 0 of 4 | - |
| H6 | C3 int5_tensor: QAT better at 0.001 | 0 of 4 | 0 of 4 | C3-s7: -0.17 -> -0.13 |
| H6 | C3 int6_feature: rho < 0 (D14) | 0 of 4 | 1 of 4 | C3-s7: rho +0.60, gap -0.02/+0.02/-0.12 -> rho -0.09, gap -0.01/+0.03/-0.01; C3-s11: rho +0.23, gap -0.01/-0.02/-0.03 -> rho +0.74, gap -0.01/-0.02/-0.13 |
| H6 | C3 int6_feature: QAT better at dense | 0 of 4 | 0 of 4 | C3-s7: -0.02 -> -0.01 |
| H6 | C3 int6_feature: QAT better at 0.0264 | 3 of 4 | 3 of 4 | C3-s7: +0.02 -> +0.03 |
| H6 | C3 int6_feature: QAT better at 0.001 | 1 of 4 | 1 of 4 | C3-s7: -0.12 -> -0.01; C3-s11: -0.03 -> -0.13 |
| H6 | C3 int6_tensor: rho < 0 (D14) | 1 of 4 | 0 of 4 | C3-s7: rho -0.07, gap -0.05/+0.00/-0.03 -> rho +0.41, gap -0.13/+0.02/-0.12; C3-s11: rho +0.55, gap -0.12/-0.03/-0.11 -> rho +0.22, gap -0.07/-0.02/-0.02; C3-s13: rho +0.53, gap -0.12/-0.01/-0.09 -> rho +0.22, gap -0.09/-0.01/-0.02 |
| H6 | C3 int6_tensor: QAT better at dense | 0 of 4 | 0 of 4 | C3-s7: -0.05 -> -0.13; C3-s11: -0.12 -> -0.07; C3-s13: -0.12 -> -0.09 |
| H6 | C3 int6_tensor: QAT better at 0.0264 | 2 of 4 | 2 of 4 | C3-s7: +0.00 -> +0.02; C3-s11: -0.03 -> -0.02 |
| H6 | C3 int6_tensor: QAT better at 0.001 | 0 of 4 | 0 of 4 | C3-s7: -0.03 -> -0.12; C3-s11: -0.11 -> -0.02; C3-s13: -0.09 -> -0.02 |
| H6 | C3 int8_feature: rho < 0 (D14) | 1 of 4 | 0 of 4 | C3-s7: rho -0.22, gap -0.00/+0.03/+0.02 -> rho +0.58, gap -0.00/+0.03/-0.11 |
| H6 | C3 int8_feature: QAT better at dense | 0 of 4 | 0 of 4 | - |
| H6 | C3 int8_feature: QAT better at 0.0264 | 3 of 4 | 3 of 4 | - |
| H6 | C3 int8_feature: QAT better at 0.001 | 2 of 4 | 1 of 4 | C3-s7: +0.02 -> -0.11 |
| H6 | C3 int8_tensor: rho < 0 (D14) | 1 of 4 | 0 of 4 | C3-s7: rho -0.19, gap -0.00/+0.02/+0.02 -> rho +0.58, gap -0.01/+0.03/-0.11 |
| H6 | C3 int8_tensor: QAT better at dense | 0 of 4 | 0 of 4 | C3-s7: -0.00 -> -0.01 |
| H6 | C3 int8_tensor: QAT better at 0.0264 | 3 of 4 | 3 of 4 | C3-s7: +0.02 -> +0.03 |
| H6 | C3 int8_tensor: QAT better at 0.001 | 2 of 4 | 1 of 4 | C3-s7: +0.02 -> -0.11 |
| H6 | C3 ternary_feature: rho < 0 (D14) | 4 of 4 | 4 of 4 | - |
| H6 | C3 ternary_feature: QAT better at dense | 2 of 4 | 2 of 4 | - |
| H6 | C3 ternary_feature: QAT better at 0.0264 | 4 of 4 | 4 of 4 | - |
| H6 | C3 ternary_feature: QAT better at 0.001 | 4 of 4 | 4 of 4 | - |
| H6 | C3 ternary_tensor: rho < 0 (D14) | 4 of 4 | 4 of 4 | - |
| H6 | C3 ternary_tensor: QAT better at dense | 4 of 4 | 4 of 4 | - |
| H6 | C3 ternary_tensor: QAT better at 0.0264 | 4 of 4 | 4 of 4 | - |
| H6 | C3 ternary_tensor: QAT better at 0.001 | 4 of 4 | 4 of 4 | - |
| H7 | C4 ternary: per-feature agrees with FP32 more than per-tensor | 3 of 3 | 3 of 3 | - |
| H7 | C4 INT3 per-tensor triangle in >= 10 cells | 2 of 3 | 2 of 3 | - |
| H6 | C5 binary_feature: rho < 0 (D14) | 1 of 1 | 1 of 1 | - |
| H6 | C5 binary_feature: QAT better at dense | 0 of 1 | 0 of 1 | - |
| H6 | C5 binary_feature: QAT better at 0.0281 | 1 of 1 | 1 of 1 | - |
| H6 | C5 binary_feature: QAT better at 0.001 | 1 of 1 | 1 of 1 | - |
| H6 | C5 binary_tensor: rho < 0 (D14) | 1 of 1 | 1 of 1 | - |
| H6 | C5 binary_tensor: QAT better at dense | 0 of 1 | 0 of 1 | - |
| H6 | C5 binary_tensor: QAT better at 0.0281 | 1 of 1 | 1 of 1 | - |
| H6 | C5 binary_tensor: QAT better at 0.001 | 1 of 1 | 1 of 1 | - |
| H6 | C5 int2_feature: rho < 0 (D14) | 1 of 1 | 1 of 1 | - |
| H6 | C5 int2_feature: QAT better at dense | 1 of 1 | 1 of 1 | - |
| H6 | C5 int2_feature: QAT better at 0.0281 | 1 of 1 | 1 of 1 | - |
| H6 | C5 int2_feature: QAT better at 0.001 | 1 of 1 | 1 of 1 | - |
| H6 | C5 int2_tensor: rho < 0 (D14) | 0 of 1 | 0 of 1 | - |
| H6 | C5 int2_tensor: QAT better at dense | 1 of 1 | 1 of 1 | - |
| H6 | C5 int2_tensor: QAT better at 0.0281 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int2_tensor: QAT better at 0.001 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int3_feature: rho < 0 (D14) | 0 of 1 | 0 of 1 | - |
| H6 | C5 int3_feature: QAT better at dense | 1 of 1 | 1 of 1 | - |
| H6 | C5 int3_feature: QAT better at 0.0281 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int3_feature: QAT better at 0.001 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int3_tensor: rho < 0 (D14) | 0 of 1 | 0 of 1 | - |
| H6 | C5 int3_tensor: QAT better at dense | 0 of 1 | 0 of 1 | - |
| H6 | C5 int3_tensor: QAT better at 0.0281 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int3_tensor: QAT better at 0.001 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int4_feature: rho < 0 (D14) | 0 of 1 | 0 of 1 | - |
| H6 | C5 int4_feature: QAT better at dense | 0 of 1 | 0 of 1 | - |
| H6 | C5 int4_feature: QAT better at 0.0281 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int4_feature: QAT better at 0.001 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int4_tensor: rho < 0 (D14) | 0 of 1 | 0 of 1 | - |
| H6 | C5 int4_tensor: QAT better at dense | 0 of 1 | 0 of 1 | - |
| H6 | C5 int4_tensor: QAT better at 0.0281 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int4_tensor: QAT better at 0.001 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int5_feature: rho < 0 (D14) | 1 of 1 | 1 of 1 | - |
| H6 | C5 int5_feature: QAT better at dense | 0 of 1 | 0 of 1 | - |
| H6 | C5 int5_feature: QAT better at 0.0281 | 1 of 1 | 1 of 1 | - |
| H6 | C5 int5_feature: QAT better at 0.001 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int5_tensor: rho < 0 (D14) | 0 of 1 | 0 of 1 | - |
| H6 | C5 int5_tensor: QAT better at dense | 0 of 1 | 0 of 1 | - |
| H6 | C5 int5_tensor: QAT better at 0.0281 | 1 of 1 | 1 of 1 | - |
| H6 | C5 int5_tensor: QAT better at 0.001 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int6_feature: rho < 0 (D14) | 1 of 1 | 1 of 1 | - |
| H6 | C5 int6_feature: QAT better at dense | 1 of 1 | 1 of 1 | - |
| H6 | C5 int6_feature: QAT better at 0.0281 | 1 of 1 | 1 of 1 | - |
| H6 | C5 int6_feature: QAT better at 0.001 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int6_tensor: rho < 0 (D14) | 0 of 1 | 0 of 1 | - |
| H6 | C5 int6_tensor: QAT better at dense | 1 of 1 | 1 of 1 | - |
| H6 | C5 int6_tensor: QAT better at 0.0281 | 1 of 1 | 1 of 1 | - |
| H6 | C5 int6_tensor: QAT better at 0.001 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int8_feature: rho < 0 (D14) | 0 of 1 | 0 of 1 | - |
| H6 | C5 int8_feature: QAT better at dense | 1 of 1 | 1 of 1 | - |
| H6 | C5 int8_feature: QAT better at 0.0281 | 1 of 1 | 1 of 1 | - |
| H6 | C5 int8_feature: QAT better at 0.001 | 0 of 1 | 0 of 1 | - |
| H6 | C5 int8_tensor: rho < 0 (D14) | 0 of 1 | 0 of 1 | - |
| H6 | C5 int8_tensor: QAT better at dense | 1 of 1 | 1 of 1 | - |
| H6 | C5 int8_tensor: QAT better at 0.0281 | 1 of 1 | 1 of 1 | - |
| H6 | C5 int8_tensor: QAT better at 0.001 | 0 of 1 | 0 of 1 | - |
| H6 | C5 ternary_feature: rho < 0 (D14) | 1 of 1 | 1 of 1 | - |
| H6 | C5 ternary_feature: QAT better at dense | 0 of 1 | 0 of 1 | - |
| H6 | C5 ternary_feature: QAT better at 0.0281 | 1 of 1 | 1 of 1 | - |
| H6 | C5 ternary_feature: QAT better at 0.001 | 1 of 1 | 1 of 1 | - |
| H6 | C5 ternary_tensor: rho < 0 (D14) | 1 of 1 | 1 of 1 | C5: rho -0.85, gap -0.22/+0.09/+0.90 -> rho -0.76, gap -0.22/+0.09/+0.80 |
| H6 | C5 ternary_tensor: QAT better at dense | 0 of 1 | 0 of 1 | - |
| H6 | C5 ternary_tensor: QAT better at 0.0281 | 1 of 1 | 1 of 1 | - |
| H6 | C5 ternary_tensor: QAT better at 0.001 | 1 of 1 | 1 of 1 | C5: +0.90 -> +0.80 |
| H5 | all (D14) | uses E2 only | same by construction | - |

## Exploratory follow-ups (R22 triangle, R24 length rule, R25 null)

- r1_r7.md: 24 changed lines:

```
-| C2 | QAT | 0.00 / 0.00 | 0.20 / 0.00 | 0.80 / 0.35 | 1.00 / 0.95 | 0.95 / 0.95 | 0.90 / 0.90 | INT4 | INT5 | 0.333 / 0.103 |
-| C2-s7 | QAT | 0.00 / 0.00 | 0.05 / 0.00 | 0.90 / 0.35 | 1.00 / 1.00 | 1.00 / 1.00 | 0.85 / 0.85 | INT4 | INT5 | 0.247 / 0.106 |
+| C2 | QAT | 0.00 / 0.00 | 0.20 / 0.00 | 0.80 / 0.35 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | INT4 | INT5 | 0.333 / 0.103 |
+| C2-s7 | QAT | 0.00 / 0.00 | 0.05 / 0.00 | 0.90 / 0.35 | 1.00 / 1.00 | 0.85 / 0.85 | 1.00 / 1.00 | INT4 | INT5 | 0.247 / 0.106 |
-| C2-s13 | QAT | 0.00 / 0.00 | 0.20 / 0.00 | 0.90 / 0.60 | 1.00 / 0.95 | 0.95 / 0.95 | 1.00 / 1.00 | INT4 | INT4 | 0.333 / 0.083 |
-| C2-s17 | QAT | 0.00 / 0.00 | 0.15 / 0.00 | 0.90 / 0.40 | 1.00 / 1.00 | 0.95 / 0.95 | 0.95 / 0.95 | INT4 | INT5 | 0.247 / 0.103 |
-| C2-s19 | QAT | 0.00 / 0.00 | 0.30 / 0.00 | 0.90 / 0.40 | 1.00 / 0.95 | 1.00 / 1.00 | 0.95 / 0.95 | INT4 | INT5 | 0.333 / 0.104 |
+| C2-s13 | QAT | 0.00 / 0.00 | 0.20 / 0.00 | 0.90 / 0.60 | 1.00 / 0.95 | 1.00 / 1.00 | 1.00 / 1.00 | INT4 | INT4 | 0.333 / 0.083 |
+| C2-s17 | QAT | 0.00 / 0.00 | 0.15 / 0.00 | 0.90 / 0.40 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | INT4 | INT5 | 0.247 / 0.103 |
+| C2-s19 | QAT | 0.00 / 0.00 | 0.30 / 0.00 | 0.85 / 0.30 | 1.00 / 0.95 | 1.00 / 1.00 | 0.95 / 0.95 | INT4 | INT5 | 0.333 / 0.110 |
-| C2 | QAT | 0.00 / 0.00 | 0.80 / 0.60 | 1.00 / 1.00 | 0.90 / 0.90 | 1.00 / 1.00 | 1.00 / 1.00 | INT3 | INT3 | 0.061 / 0.025 |
-| C2-s7 | QAT | 0.00 / 0.00 | 0.75 / 0.50 | 0.95 / 0.95 | 1.00 / 1.00 | 0.85 / 0.85 | 0.85 / 0.85 | INT3 | INT3 | 0.051 / 0.044 |
-| C2-s11 | QAT | 0.00 / 0.00 | 0.40 / 0.35 | 0.95 / 0.95 | 0.95 / 0.95 | 1.00 / 1.00 | 0.80 / 0.80 | INT4 | INT4 | 0.050 / 0.053 |
+| C2 | QAT | 0.00 / 0.00 | 0.75 / 0.55 | 1.00 / 1.00 | 1.00 / 1.00 | 0.90 / 0.90 | 0.90 / 0.90 | INT3 | INT3 | 0.053 / 0.025 |
+| C2-s7 | QAT | 0.00 / 0.00 | 0.60 / 0.45 | 1.00 / 1.00 | 0.90 / 0.90 | 0.85 / 0.85 | 0.85 / 0.85 | INT3 | INT4 | 0.045 / 0.043 |
+| C2-s11 | QAT | 0.00 / 0.00 | 0.40 / 0.35 | 0.85 / 0.85 | 0.95 / 0.95 | 1.00 / 1.00 | 0.80 / 0.80 | INT4 | INT4 | 0.050 / 0.043 |
-| C2-s17 | QAT | 0.00 / 0.00 | 0.85 / 0.55 | 0.95 / 0.95 | 1.00 / 1.00 | 1.00 / 1.00 | 0.95 / 0.95 | INT3 | INT3 | 0.065 / 0.021 |
-| C2-s19 | QAT | 0.00 / 0.00 | 0.80 / 0.70 | 1.00 / 1.00 | 0.95 / 0.95 | 1.00 / 1.00 | 1.00 / 1.00 | INT3 | INT3 | 0.050 / 0.025 |
+| C2-s17 | QAT | 0.00 / 0.00 | 0.85 / 0.55 | 0.95 / 0.95 | 1.00 / 1.00 | 0.95 / 0.95 | 1.00 / 1.00 | INT3 | INT3 | 0.065 / 0.021 |
+| C2-s19 | QAT | 0.00 / 0.00 | 0.80 / 0.70 | 1.00 / 1.00 | 0.95 / 0.95 | 0.90 / 0.90 | 0.95 / 0.95 | INT3 | INT3 | 0.050 / 0.025 |
-| per-feature | angle | 5 | INT3 | INT4 | INT4 | INT3, INT3, INT4, INT3, INT3, INT3 | INT4, INT3, INT4, INT3, INT5, INT5 |
-| per-feature | angle | 7.5 | INT3 | INT4 | INT3 | INT3, INT3, INT4, INT3, INT3, INT3 | INT4, INT3, INT4, INT3, INT4, INT4 |
+| per-feature | angle | 5 | INT3 | INT4 | INT4 | INT3, INT4, INT5, INT3, INT3, INT3 | INT4, INT3, INT4, INT3, INT5, INT5 |
+| per-feature | angle | 7.5 | INT3 | INT4 | INT3 | INT3, INT4, INT4, INT3, INT3, INT3 | INT4, INT3, INT4, INT3, INT4, INT4 |
```

- C4_triangle.txt: no line changes.
- C4-s7_triangle.txt: no line changes.
- C4-s11_triangle.txt: no line changes.

**per-seed results that changed: H4 C2 per-tensor: D12 rule met (binary > ternary dense, smaller gap at ~0.05): 4 -> 4 of 6 (flips: C2-s7, C2-s11); H4 C2 per-tensor binary: picked lr >= 1e-3: 4 -> 4 of 6 (flips: C2-s7, C2-s11); H2 per-feature ternary cross+X >= 0.5: 4 -> 5 of 6 (flips: C2-s13); H6 C2 int2_feature: rho < 0 (D14): 5 -> 5 of 6 (flips: C2-s11, C2-s13); H6 C2 int3_feature: rho < 0 (D14): 5 -> 4 of 6 (flips: C2-s7); H6 C2 int4_feature: QAT better at dense: 2 -> 2 of 6 (flips: C2-s7, C2-s11); H6 C2 int4_feature: QAT better at 0.0316: 1 -> 2 of 6 (flips: C2-s7); H6 C2 int5_tensor: QAT better at dense: 0 -> 1 of 6 (flips: C2-s11); H6 C2 int6_feature: QAT better at 0.0316: 4 -> 5 of 6 (flips: C2-s19); H6 C2 int6_tensor: QAT better at 0.0316: 1 -> 2 of 6 (flips: C2-s7); H6 C2 int8_feature: QAT better at 0.0316: 5 -> 6 of 6 (flips: C2-s19); H6 C2 ternary_feature: rho < 0 (D14): 5 -> 5 of 6 (flips: C2-s13, C2-s17); H6 C2 ternary_feature: QAT better at 0.001: 5 -> 6 of 6 (flips: C2-s13); H6 C2 ternary_tensor: rho < 0 (D14): 5 -> 4 of 6 (flips: C2-s13); H6 C3 int4_feature: rho < 0 (D14): 0 -> 1 of 4 (flips: C3-s13); H6 C3 int4_feature: QAT better at 0.001: 0 -> 1 of 4 (flips: C3-s13); H6 C3 int6_feature: rho < 0 (D14): 0 -> 1 of 4 (flips: C3-s7); H6 C3 int6_tensor: rho < 0 (D14): 1 -> 0 of 4 (flips: C3-s7); H6 C3 int8_feature: rho < 0 (D14): 1 -> 0 of 4 (flips: C3-s7); H6 C3 int8_feature: QAT better at 0.001: 2 -> 1 of 4 (flips: C3-s7); H6 C3 int8_tensor: rho < 0 (D14): 1 -> 0 of 4 (flips: C3-s7); H6 C3 int8_tensor: QAT better at 0.001: 2 -> 1 of 4 (flips: C3-s7)**
