<h1 align="center">Superposition Under Precision</h1>

<h3 align="center">
How weight quantization constrains feature geometry in toy models<br>
Lattice predictions, trained models, scoring rules and figures
</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.14">
  <img src="https://img.shields.io/badge/tests-43-1A7F37" alt="43 tests">
  <img src="https://img.shields.io/badge/hypotheses-7%20scored-0F4D92" alt="7 hypotheses scored">
  <img src="https://img.shields.io/badge/training%20runs-1%2C040-42949E" alt="1,040 training runs">
  <img src="https://img.shields.io/badge/license-MIT-0969DA" alt="License: MIT">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#main-results">Results</a> ·
  <a href="#study-design">Study design</a> ·
  <a href="#model-and-quantizers">Model</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproducing-the-results">Reproduce</a> ·
  <a href="#provenance">Provenance</a> ·
  <a href="#scope-and-limitations">Limitations</a>
</p>

---

> [!NOTE]
> This repository accompanies the paper *Superposition Under Precision: How Weight Quantization Constrains Feature
> Geometry in Toy Models*. The reference is added on publication. The scored summaries are included; the raw model
> weights (about 1.2 GB) are not, and the commands below regenerate them.

<p align="center">
  <img src="figures/fig0_pipeline.png" width="920"
       alt="Left: a toy model is trained with quantized weights, or trained in full precision and then quantized; both are scored with written rules against predictions made from geometry alone. Right: the verdict for each hypothesis H1 to H7">
</p>
<p align="center"><sub><b>Study overview.</b> (a) Two ways to a quantized model, scored against predictions that need no
training. (b) The verdicts in short form; the table under <a href="#main-results">Main results</a> gives their exact scope.</sub></p>

## Overview

A neural network can store more features than it has dimensions by placing them in **superposition**: features share
directions and tolerate some interference. The toy models of [Elhage et al. (2022)](https://transformer-circuits.pub/2022/toy_model/index.html)
show this in a small ReLU autoencoder, where five features stored in two dimensions settle into a regular pentagon.

Quantized weights can take only a few values, so the columns of the matrix must lie on a **lattice**, and a coarse
lattice contains nothing close to a regular pentagon. This repository first computes which geometries each quantizer *can* represent, then
trains models and checks which ones they *do* reach, both with **quantization-aware training (QAT)** and with
**post-training quantization (PTQ)**.

### At a glance

| Dimension | Scope |
|:---|:---|
| Model | Tied-weight ReLU autoencoder, $n$ features in $m \lt n$ dimensions |
| Sizes | $n \to m$: 2 → 1, 3 → 2, 5 → 2, 20 → 5, 400 → 30 |
| Quantizers | INT8, 6, 5, 4, 3, 2 (scale from the largest weight, **absmax**); ternary and binary (scale from the mean absolute weight, **absmean**) |
| Scale groups | One scale per weight matrix (**per-tensor**) or one per feature (**per-feature**) |
| Methods | QAT with a straight-through estimator (STE); PTQ followed by a bias-only refit |
| Feature density | Probability $1-S$ that a feature is non-zero: from 1 (dense) to 0.001 (sparse); down to 0.01 for the phase diagrams |
| Seeds | 6 for 5 → 2, 4 for 20 → 5, 3 for each phase diagram, 2 for 400 → 30 |
| Training runs | 918 in the main grid (864 QAT, 54 FP32), each with 120 to 4,000 model instances in parallel; 122 more for learning-rate decay and weight freezing |

## Main results

> [!IMPORTANT]
> **How the scale is set matters as well as the bit width.**
> With one scale per feature, the pentagon returns at INT3, as the lattice predicted before any quantized training: QAT
> on 5 of 6 seeds, PTQ on 6 of 6. With one scale per matrix the prediction is INT4. An exploratory test that also asks
> for near-equal lengths finds it on 6 of 6 seeds for PTQ, but on only 2 of 6 for QAT.

| | Hypothesis | Result | Verdict |
|:---:|:---|:---|:---:|
| **H1** | Fewer levels shift the onset of superposition | Two onset measures disagree in the pooled test over 4 seeds (20 → 5) | ⚪&nbsp;unresolved |
| **H2** | Per-tensor ternary keeps 4 of 5 features, as a cross or an X | 6 of 6 seeds, 90 to 95 % of instances at density 0.05 | 🟢&nbsp;holds |
| **H3** | Per-feature: as bits are added, the pentagon returns at INT3 | QAT 5 of 6 seeds, PTQ 6 of 6 | 🟢&nbsp;holds |
| **H3** | Per-tensor: it returns at INT4, with near-equal lengths | QAT 2 of 6 seeds, PTQ 6 of 6 (angles only: 6 and 5) | 🟡&nbsp;mixed |
| **H4** | Binary catches up with ternary when inputs are sparse | The gap is larger at density 0.055 than at 1, on 4 of 4 seeds (20 → 5) | 🔴&nbsp;fails |
| **H5** | PTQ removes the least important features first | Per-tensor INT2 and INT3: yes. Per-tensor ternary and binary: reversed (20 → 5, 4 seeds) | 🔴&nbsp;fails |
| **H6** | QAT beats PTQ when inputs are sparse | Ternary: yes on 4 of 4 seeds of 20 → 5 and 5 of 6 of 5 → 2. Per-tensor INT3 and INT4: reversed. Binary: yes on 20 → 5, not on 5 → 2 | 🟡&nbsp;mixed |
| **H7** | Per-tensor ternary shrinks the region where 2 features share 1 dimension | 3 of 3 seeds, 306–307 of 400 cells → 169–171 | 🟢&nbsp;holds |

<sub>Rules were written down before the data they score, with three exceptions: the pooled H1 rule and the H6 rule came
after part of their data, and the length test behind the per-tensor H3 row was added after the runs (exploratory). "Ternary" means the absmean-scaled quantizer; INT2 also has three levels, but an
absmax scale, and behaves differently.</sub>

<details>
<summary><b>The scoring rules</b></summary>
<br>

A seed counts as passing when it meets the rule. Unless noted, each arm uses the learning rate with the lowest median loss.

| | Rule | Config |
|:---:|:---|:---:|
| **H1** | Onset = largest density from which the median model stays superposed at every sparser density. Rank correlation of onset with the number of levels, INT2 to INT8. Resolved only if both measures (represented features > $m$; D* < 0.95) have 95 % intervals on the same side of zero, and none on the other side | 20 → 5 |
| **H2** | At least half of the instances at density 0.05 represent exactly 4 features, along the axes (cross) or the diagonals (X) | 5 → 2 |
| **H3** | The smallest INT-$b$ at which at least half of the instances at density 0.05 form a pentagon equals the lattice prediction | 5 → 2 |
| **H4** | Binary loss exceeds ternary loss on dense inputs, and the relative gap is smaller at density ≈ 0.05 | 20 → 5 |
| **H5** | The rate at which PTQ loses a feature correlates positively with its importance rank (0 = most important), per-tensor, at INT3, INT2 and ternary | 20 → 5 |
| **H6** | Rank correlation of density with the relative loss gap Δ is negative; arms where QAT loses at every density do not count as support | 5 → 2<br>20 → 5<br>400 → 30 |
| **H7** | Each cell is labelled by its lowest-loss instance. Per-tensor ternary has fewer antipodal cells than FP32 (2 → 1), and per-feature ternary agrees with FP32 on more cells than per-tensor (3 → 2) | 2 → 1<br>3 → 2 |

</details>

### What the lattice allows, and what training finds

<p align="center">
  <img src="figures/fig1_concept.png" width="920"
       alt="Top: feature directions each lattice allows; ternary weights allow 8 directions and miss the pentagon by 27 degrees, INT3 per-feature allows 24 and misses by 4.6 degrees. Bottom: the best QAT model for each quantizer">
</p>
<p align="center"><sub><b>Allowed directions and trained models.</b> (a) Ternary weights allow 8 directions, so the best
pentagon is 27° off. INT3 per-feature allows 24 and comes within 4.6°. (b) The best QAT model for each quantizer.</sub></p>

The precision $b^*$ is the smallest INT-$b$ at which at least half of the 20 instances form a pentagon (feature density
0.05). In brackets: the pentagon fraction at the predicted precision. Bold marks a match with the prediction.

| Scale and test | Predicted | Method | Seed 2 | Seed 7 | Seed 11 | Seed 13 | Seed 17 | Seed 19 | Match |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Per-feature, angles | INT3 | QAT | **3** (0.80) | **3** (0.75) | 4 (0.40) | **3** (0.85) | **3** (0.85) | **3** (0.80) | 5/6 |
| | | PTQ | **3** (0.85) | **3** (0.75) | **3** (1.00) | **3** (0.95) | **3** (0.90) | **3** (1.00) | 6/6 |
| Per-tensor, angles | INT4 | QAT | **4** (0.80) | **4** (0.90) | **4** (0.90) | **4** (0.90) | **4** (0.90) | **4** (0.90) | 6/6 |
| | | PTQ | **4** (0.90) | **4** (0.85) | **4** (1.00) | **4** (0.95) | 3 (1.00) | **4** (1.00) | 5/6 |
| Per-tensor, angles and lengths | INT4 | QAT | 5 (0.35) | 5 (0.35) | **4** (0.60) | **4** (0.60) | 5 (0.40) | 5 (0.40) | 2/6 |
| | | PTQ | **4** (0.80) | **4** (0.60) | **4** (0.70) | **4** (0.85) | **4** (0.80) | **4** (0.85) | 6/6 |

<sub>Angles: all five features represented and every gap within 72° ± 10°. Lengths: column norms also within a 10 %
spread (exploratory). The INT4 prediction assumes near-equal lengths; on angles alone, the per-tensor lattice already
allows INT3. Source: <a href="results/e4/bstar_per_seed.md"><code>results/e4/bstar_per_seed.md</code></a>.</sub>

### What else the runs show

- **Ternary nearly halves the antipodal region.** In the two-feature phase diagram, per-tensor ternary cuts the cells
  where both features share one dimension from 307 to 169 (seed 1, lowest-loss instance per cell). With three features in two dimensions, per-feature
  ternary keeps 94 to 96 % of the full-precision diagram and per-tensor keeps 81 to 84 %.
- **QAT is not always better than PTQ.** For per-tensor INT3 and INT4, QAT at a constant learning rate ends at a higher
  loss than PTQ with a refitted bias, on every seed at the scored densities (0.001 for 5 → 2, 1 for 20 → 5).
- **Learning-rate decay shrinks that deficit; adding weight freezing does not** (exploratory). For INT4 on 5 → 2 at
  density 0.001, the relative gap $\Delta$ (negative: PTQ is better) goes from between −0.38 and −0.26 to between −0.16 and −0.06 with cosine
  decay. With freezing added it is −0.71 to −0.55. On 20 → 5, decay leaves a deficit mainly at the dense end.
- **The learning-rate choice changes no verdict in the table.** Choosing it on separate samples changes 51 of 306
  choices and 17 of the seed counts behind the scores, but no verdict. H2 then holds on 85 to 95 % of instances.

<p align="center">
  <img src="figures/fig2_c1_phase_main.png" width="620"
       alt="Phase diagrams for two features in one dimension: full precision has 307 antipodal cells, per-tensor ternary has 169">
</p>
<p align="center"><sub><b>Two features, one dimension.</b> Per-tensor ternary (right) stores both features only where
their importances are similar or inputs are very sparse.</sub></p>

<details>
<summary><b>More figures: the pentagon by precision, ternary shapes, QAT against PTQ, feature loss, onset, three-feature phases</b></summary>
<br>

<table>
  <tr>
    <td width="50%" align="center">
      <a href="figures/fig3_h3_pentagon.png"><img src="figures/fig3_h3_pentagon.png" alt="Pentagon fraction against precision for QAT and PTQ, per-feature and per-tensor"></a><br>
      <sub><b>H3.</b> Pentagon fraction (angles) against precision, 6 seeds. Shaded: at or above
      the predicted precision.</sub>
    </td>
    <td width="50%" align="center">
      <a href="figures/fig_h2_ternary_shapes.png"><img src="figures/fig_h2_ternary_shapes.png" alt="Share of ternary models that form a cross or an X, per seed"></a><br>
      <sub><b>H2.</b> Ternary models that form a cross or an X. Per-tensor is consistent; per-feature is borderline and
      not claimed.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="figures/fig_h6_qat_ptq_gap.png"><img src="figures/fig_h6_qat_ptq_gap.png" alt="Relative loss gap between PTQ and QAT against feature density"></a><br>
      <sub><b>H6.</b> Relative loss gap Δ. Above zero QAT is better, below zero PTQ with a refitted bias is.
      One seed per panel.</sub>
    </td>
    <td width="50%" align="center">
      <a href="figures/fig_h5_feature_loss.png"><img src="figures/fig_h5_feature_loss.png" alt="Fraction of instances that lose each feature after PTQ, by importance rank"></a><br>
      <sub><b>H5.</b> Features lost after PTQ, by importance rank. Per-tensor ternary and binary lose the most
      important ones first.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="figures/fig_h4_c3_gap.png"><img src="figures/fig_h4_c3_gap.png" alt="Loss gap between binary and ternary against feature density, 4 seeds"></a><br>
      <sub><b>H4.</b> Binary loss relative to ternary, 20 → 5. The rule compares density 1 with density 0.055; at the
      sparsest inputs the per-feature gap closes on 3 of 4 seeds.</sub>
    </td>
    <td width="50%" align="center">
      <a href="figures/fig_h1_c3_onset.png"><img src="figures/fig_h1_c3_onset.png" alt="Represented features and dimensions per feature against feature density"></a><br>
      <sub><b>H1.</b> Represented features and D* (dimensions per feature, m / ‖W‖²) against density, 20 → 5. The two measures give different onsets.</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <a href="figures/fig2_c4_phase.png"><img src="figures/fig2_c4_phase.png" alt="Phase diagrams for three features in two dimensions under four weight types"></a><br>
      <sub><b>H7, three features in two dimensions (seed 1).</b> Per-feature ternary keeps the full-precision diagram;
      per-tensor scales distort it.</sub>
    </td>
  </tr>
</table>

</details>

## Study design

```mermaid
flowchart TB
    subgraph PRE["1 · Predict, no training"]
        direction LR
        L["Lattice of each quantizer<br/>which directions exist?"] --> G["Best pentagon<br/>and best 4 or 5 features"] --> B["Predicted b*<br/>INT3 per-feature<br/>INT4 per-tensor"]
    end
    subgraph RUN["2 · Train, from random init"]
        direction LR
        F["FP32 training<br/>10,000 Adam steps"] --> P["PTQ<br/>round the weights,<br/>refit the bias"]
        Q["QAT<br/>quantizer in the loop, STE<br/>3 learning rates"]
    end
    subgraph SCORE["3 · Score with written rules"]
        direction LR
        M["Geometry and loss<br/>of every instance"] --> V["Verdict per hypothesis<br/>H1 to H7"] --> S["Repeat<br/>over seeds"]
    end
    PRE ~~~ RUN
    PRE --> SCORE
    RUN --> SCORE

    classDef lat fill:#42949E,stroke:#8BCF8B,color:#FFFFFF,stroke-width:2px;
    classDef fp fill:#272727,stroke:#767676,color:#FFFFFF,stroke-width:2px;
    classDef ptq fill:#B64342,stroke:#E9A6A1,color:#FFFFFF,stroke-width:2px;
    classDef qat fill:#0F4D92,stroke:#3775BA,color:#FFFFFF,stroke-width:2px;
    classDef out fill:#1A7F37,stroke:#56D364,color:#FFFFFF,stroke-width:2px;
    class L,G,B lat;
    class F fp;
    class P ptq;
    class Q qat;
    class M,V,S out;
    style PRE fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    style RUN fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    style SCORE fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    linkStyle 0,1,2,3,4,6,7 stroke:#8C959F,stroke-width:2px;
```

QAT blue and PTQ red follow the figures. In the main grid QAT starts from a random initialisation, never from the
full-precision weights. Within a configuration, all QAT arms share the initialisation and the data stream, so they are
paired; QAT and PTQ are not, and are compared through medians per density.

## Model and quantizers

Sparse features $x_i \sim U[0,1]$, each zero with probability $S$, are compressed and reconstructed with the same
quantized matrix $\hat W$:

```math
h = \hat W x, \qquad \hat x = \mathrm{ReLU}(\hat W^\top h + b), \qquad
\mathcal{L} = \mathbb{E} \sum_i I_i \, (x_i - \hat x_i)^2
```

Column $\hat W_i$ is the direction of feature $i$, $I_i$ is its importance, and a feature counts as represented when
$\lVert \hat W_i \rVert \gt 0.5$.

| Quantizer | $\hat w$ | Scale | Levels |
|:---|:---|:---|:---:|
| INT-$b$ | $s \cdot \mathrm{clip}(\mathrm{round}(w/s), -L, L)$, with $L = 2^{b-1}-1$ | $s = \max \lvert w \rvert / L$ | $2L+1$ |
| Ternary | $\gamma \cdot \mathrm{clip}(\mathrm{round}(w/\gamma), -1, 1)$ | $\gamma = \mathrm{mean} \lvert w \rvert$ | 3 |
| Binary | $\beta \cdot \mathrm{sign}(w - \bar w)$; per-feature without centring | $\beta = \mathrm{mean} \lvert w \rvert$ | 2 |

The scale is taken over the whole matrix (per-tensor) or over one column (per-feature). Bias and activations stay in
FP32.

**What each lattice can represent** (two dimensions, no training):

| Weights | Best pentagon, per-feature | Best pentagon, per-tensor | Per-tensor with gaps within 10°: smallest length spread |
|:---|---:|---:|---:|
| INT2, ternary | 27.00° | 27.00° | none |
| INT3 | 4.62° | 4.62° | 18.3 % |
| INT4 | 2.05° | 0.90° | 2.0 % |
| INT5 | 0.51° | 0.43° | 0.9 % |
| INT8 | 0.09° | 0.04° | 0.1 % |

<sub>Degrees: the largest deviation of any gap from 72° in the best arrangement. Source:
<a href="results/e3/predictions.md"><code>results/e3/predictions.md</code></a>, written before any QAT run.</sub>

Per-tensor INT3 reaches 4.62° only with unequal lengths (a spread of 18.3 %), so the per-tensor prediction is INT4.

**QAT against PTQ.** The relative gap of the median losses is positive when QAT ends lower:

```math
\Delta = \frac{\mathcal{L}_\mathrm{PTQ + refit} - \mathcal{L}_\mathrm{QAT}}{\mathcal{L}_\mathrm{QAT}}
```

## Experiments

```mermaid
flowchart LR
    E3["E3 · lattice<br/>predictions"]
    E0["E0 · FP32<br/>baselines"]
    E1["E1 · QAT<br/>17 arms × 3 rates"]
    E2["E2 · PTQ<br/>and bias refit"]
    E4["E4 · scoring<br/>H1 to H7"]
    E5["E5 · remedies<br/>decay, freezing"]
    D["Follow-ups<br/>and figures"]

    E0 --> E2 --> E4
    E3 --> E4
    E1 --> E4
    E1 --> E5
    E2 --> E5
    E1 & E2 & E4 --> D

    classDef lat fill:#42949E,stroke:#8BCF8B,color:#FFFFFF,stroke-width:2px;
    classDef fp fill:#272727,stroke:#767676,color:#FFFFFF,stroke-width:2px;
    classDef ptq fill:#B64342,stroke:#E9A6A1,color:#FFFFFF,stroke-width:2px;
    classDef qat fill:#0F4D92,stroke:#3775BA,color:#FFFFFF,stroke-width:2px;
    classDef out fill:#1A7F37,stroke:#56D364,color:#FFFFFF,stroke-width:2px;
    classDef extra fill:#475569,stroke:#94A3B8,color:#FFFFFF,stroke-width:2px,stroke-dasharray:5 4;
    class E3 lat;
    class E0 fp;
    class E1 qat;
    class E2 ptq;
    class E4 out;
    class E5,D extra;
    linkStyle default stroke:#8C959F,stroke-width:2px;
```

<sub>E5 and the follow-ups are exploratory and were run after the main results. E5 needs E1 and E2 only for scoring.</sub>

| Config | Features → dims | Importance | Grid | Seeds |
|:---:|:---:|:---|:---|:---|
| C1 | 2 → 1 | extra feature 0.1 to 10 | 20 importances × 20 densities × 10 repeats | 1, 7, 11 |
| C2 | 5 → 2 | uniform | 20 densities × 20 repeats | 2, 7, 11, 13, 17, 19 |
| C3 | 20 → 5 | $0.7^i$ | 20 densities × 20 repeats | 3, 7, 11, 13 |
| C4 | 3 → 2 | extra feature 0.1 to 10 | 20 importances × 20 densities × 10 repeats | 1, 7, 11 |
| C5 | 400 → 30 | uniform | 30 densities × 4 repeats | 5, 7 |

A config name uses its first seed; append `-s<seed>` for another, so `C2-s7` is C2 with seed 7. The 17 arms of E1 are
FP32 plus eight quantizers, each per-tensor and per-feature, at learning rates 3e-4, 1e-3 and 3e-3.

**Follow-up analyses** (exploratory)

| Question | Command | Answer |
|:---|:---|:---|
| Does PTQ reach the pentagon at the predicted precision? | `python diag_ptq_pentagon.py C2 C2-s7 C2-s11 C2-s13 C2-s17 C2-s19` | Per-feature on 6 of 6 seeds, per-tensor on 5 of 6 (angles) |
| Do per-tensor pentagons have equal lengths? Is it the lattice or just rounding? | `python diag_r1_r7.py` | Not always; not separable at 10°: [`r1_r7.md`](results/e4/r1_r7.md) |
| What is $b^*$ on every seed? | `python diag_bstar_table.py` | [`bstar_per_seed.md`](results/e4/bstar_per_seed.md) |
| Does a scale-invariant onset measure change H1? | `python diag_h1_invariant.py` | No, H1 stays unresolved: [`h1_invariant.md`](results/e4/h1_invariant.md) |
| Do learning rates chosen on separate samples change a verdict? | `python e4_heldout.py eval`, then `python e4_heldout.py score` | No: [`summary.md`](results/e4_heldout/summary.md) |
| Do decay and freezing remove the per-tensor QAT deficit? | see [E5](#level-3-re-run-everything) | No, decay only shrinks it: [`summary.md`](results/e5/summary.md) |
| Is the deficit a matter of training length (30,000 steps)? | `python e1.py C2 --device cuda --steps 30000 --out results/e1_long/C2 --arms int3_tensor,int4_tensor` | No, the deficit remains (1 seed) |
| Does QAT stay at the PTQ solution when started from the FP32 weights? | `python e1_warm.py C2 int3_tensor,int4_tensor`, then `python diag_warm_score.py C2 int3_tensor 3` and `python diag_warm_trace.py` | No, it drifts to a higher loss (1 seed) |
| Is the INT3 triangle phase of C4 a better lattice solution? | `python diag_c4_triangle.py C4-s11` | No, PTQ has the lower loss in every such cell (2 seeds) |

## Repository layout

```text
.
├── tms.py                 toy model, data sampler, batched training, evaluation loss
├── quantlib.py            quantizers and the straight-through estimator
├── metrics.py             represented features, D*, pentagon test, phase labels
├── lattice.py · e3.py     E3: which geometries each quantizer can represent
├── e0.py · e0_plot.py     E0: full-precision baselines
├── e1.py                  E1: quantization-aware training
├── e2.py                  E2: post-training quantization and bias refit
├── e4.py                  E4: scores every hypothesis
├── e4_heldout.py          E4 again, with learning rates chosen on separate samples
├── e5.py · e5_score.py    E5: learning-rate decay and weight freezing
├── e1_warm.py · diag_*.py follow-up analyses
├── paper_figs.py          every figure of the paper
├── test_*.py              43 tests
├── kernels/               push, poll and pull E1 and E5 on a Kaggle T4
├── results/               predictions (e3) and scored summaries (e4, e4_heldout, e5)
└── figures/               rendered figures, PDF and PNG
```

## Quick start

```bash
git clone https://github.com/Azm1ne/superposition-under-precision.git
cd superposition-under-precision
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
OMP_NUM_THREADS=2 python -m pytest -q        # 42 passed, 1 skipped (needs E1 results), about 1 min
```

`requirements.txt` installs the CPU build of PyTorch. For a local GPU, install a CUDA build of the same version.

## Reproducing the results

```mermaid
flowchart TB
    subgraph L1["Level 1 · minutes · no data"]
        direction LR
        a1["Tests"] --> a2["e3.py"] --> a3["Same lattice<br/>predictions"]
    end
    subgraph L2["Level 2 · a few hours · one GPU"]
        direction LR
        b1["E0, E1, E2<br/>for C2, seed 2"] --> b2["e4.py C2"] --> b3["Verdicts<br/>for one seed"]
    end
    subgraph L3["Level 3 · days · Kaggle T4"]
        direction LR
        c1["All configs<br/>and seeds"] --> c2["E4, E5 and<br/>follow-ups"] --> c3["Every figure"]
    end
    L1 ~~~ L2 ~~~ L3

    classDef s1 fill:#1A7F37,stroke:#56D364,color:#FFFFFF,stroke-width:2px;
    classDef s2 fill:#0F4D92,stroke:#3775BA,color:#FFFFFF,stroke-width:2px;
    classDef s3 fill:#9A4D8E,stroke:#D2A8FF,color:#FFFFFF,stroke-width:2px;
    class a1,a2,a3 s1;
    class b1,b2,b3 s2;
    class c1,c2,c3 s3;
    style L1 fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    style L2 fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    style L3 fill:#F6F8FA,stroke:#D0D7DE,color:#24292F
    linkStyle 0,1,2,3,4,5 stroke:#8C959F,stroke-width:2px;
```

### Level 1: lattice predictions

```bash
python e3.py                 # about 2 min, writes results/e3/
git diff results/e3          # only the "written <date>" line changes
```

### Level 2: one configuration, end to end

```bash
python e0.py run C2                                       # FP32 baselines, CPU
python e1.py C2 --device cuda --out results/e1/C2         # QAT, about 0.5 h on a T4
python e2.py C2                                           # PTQ, CPU, about 1 h
python e3.py
python e4.py C2                                           # results/e4/C2_summary.md
```

`--device cpu` also works but is slow. CPU and CUDA draw different random numbers, so a CPU run reproduces the
statistics, not the exact values per instance.

### Level 3: re-run everything

<details>
<summary><b>All commands</b></summary>
<br>

**E0, full-precision baselines (CPU).** `C3_linear` is the control without a ReLU.

```bash
python e0.py run C1 C2 C3 C3_linear C4 C5
python e0.py run C2-s7 C2-s11 C2-s13 C2-s17 C2-s19 C3-s7 C3-s11 C3-s13 C4-s7 C4-s11
python e0.py plot
```

**E1, QAT (GPU).** Once per config and seed, locally as in Level 2 or on Kaggle (`pip install kaggle` and an API token):

```bash
KAGGLE_OWNER=<your_kaggle_user> KERNEL_CONFIG=C2 python kernels/run_kernel.py kernels/e1 results/e1/C2
```

The runner embeds the source files and the commit SHA in the kernel. If a download is cut off, `--attach` pulls the
outputs without starting a new run.

**E2, PTQ (CPU).**

```bash
python e2.py C1 C2 C3 C4 C5 C2-s7 C2-s11 C2-s13 C2-s17 C2-s19 C3-s7 C3-s11 C3-s13
python e2.py C4-s7 C4-s11 --arms=int3_tensor
```

**E3 and E4, predictions and scoring.**

```bash
python e3.py
python e4.py C2                                  # once per config and seed
python e4.py pool C3 C3-s7 C3-s11 C3-s13         # pooled H1 test
python e4.py pool C5 C5-s7
```

**E5, decay and freezing (GPU).** One run covers every seed of the config; it needs E1 and E2 for scoring.

```bash
python e5.py C2 --device cuda --out results/e5/C2
python e5.py C3 --device cuda --out results/e5/C3
# or: KAGGLE_OWNER=<your_kaggle_user> KERNEL_CONFIG=C2 python kernels/run_kernel.py kernels/e5 results/e5/C2
python e5_score.py > results/e5/summary.md
```

`diag_bstar_table.py` and `diag_h1_invariant.py` end with a check against the recorded results, so they can stop with an
assertion error after a re-run on different hardware.

**Figures.**

```bash
python paper_figs.py                 # all
python paper_figs.py h3 pipeline     # or by name:
# h1 h2 h3 h4 h5 h6 c1 c1main c4 pipeline model quantizers concept lattice
```

</details>

Measured run times, per config and seed (CPU with 2 to 4 threads):

| Config | E0, CPU min | E1, T4 GPU-hours | E2, CPU min |
|:---:|---:|---:|---:|
| C1 | 58 | 1.2 | 150 |
| C2 | 10–26 | 0.5 | 53–81 |
| C3 | 41–85 | 1.1–1.2 | 140–226 |
| C4 | 95–138 | 4.3 | 353 (all arms) |
| C5 | 313 | 5.2–5.3 | 1251 |

## Provenance

- **Every run is seeded and records its origin:** the seed, commit SHA (with `-dirty` if a source file was
  modified) and PyTorch version are stored with the results.
- **The QAT runs repeat bit for bit.** They ran on a Kaggle Tesla T4 (PyTorch 2.11.0+cu128) with deterministic
  algorithms; a full re-run of C2 gave identical weights and losses in 51 of 51 files.
- **SHAs in `results/`** refer to the private development history. Co-author account names are replaced by
  `<co-author>`.
- **Short codes in comments and summaries** (`D…`, `R…`, `M…`, `§…`) and names such as DECISIONS, FINDINGS and
  LAB_NOTEBOOK refer to the project's private lab records.
- **Medians use NumPy**, which averages the two middle values; `torch.median` does not.

## Scope and limitations

- **Toy models only.** $m \le 30$, tied weights, synthetic uniform features, Adam. Nothing here shows that the same
  constraints matter in wide, untied or real networks.
- **Lattice or rounding?** At the 10° tolerance, rounding randomly rotated ideal pentagons gives the same $b^*$. The H3
  test therefore does not separate the lattice from rounding resolution.
- **H1 is unresolved.** In the pooled per-tensor test (20 → 5), the feature count gives a rank correlation of
  +0.85 [0.34, 0.93] and D* gives +0.17 [−0.03, 0.65] (95 % bootstrap over instances). Per-feature, the onset equals
  FP32 at every INT width. An exploratory scale-invariant measure agrees with the feature count, but only INT2 and INT3
  carry the trend, and the verdict stands.
- **H4 is judged on 20 → 5 only.** On 5 → 2 the result depends on the seed and the learning rate, because per-tensor
  binary training diverges on dense inputs, so no claim is made there.
- **H6 uses only the sign of a correlation,** not the size of the gap, and it does not hold for ternary in every
  configuration: per-tensor ternary does not follow it on 2 → 1 and 3 → 2.
- **Learning rates** were first chosen on the reported samples. The separate-sample check gives the same verdicts; the
  tables and figures here keep the original choices. In that check, the CPU re-evaluation matched the stored GPU loss
  within 2 % on 455 of 537 files.
- **C5** has 4 instances per density, and its dense end ($1-S=1$) is poorly optimised, so no claim rests on it there.

## Citation

The paper reference will be added here on publication. Until then, please cite this repository by its URL.

## License

[MIT](LICENSE).

---

<p align="center">
  <b>Ask the lattice → train with the quantizer, or round afterwards → score with written rules → repeat over seeds</b>
</p>
