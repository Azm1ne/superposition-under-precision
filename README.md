# Superposition Under Precision

Code for the paper **"Superposition Under Precision: How Weight Quantization Constrains Feature Geometry in Toy Models"**.

Neural networks can store more features than they have dimensions by placing them in *superposition*: features share directions and tolerate some interference. The Toy Models of Superposition (TMS) of Elhage et al. (2022) show this in a small ReLU autoencoder, where, for example, 5 features stored in 2 dimensions form a regular pentagon. This repository asks what happens to those geometries when the weights are quantized. The weights can be integers at 8 to 2 bits, ternary or binary, with one scale per matrix (per-tensor) or one per feature (per-feature). We quantize either during training (QAT, with a straight-through estimator) or after it (PTQ).

Most of the questions are geometric. A quantized weight matrix can only take values on a lattice, so we first compute which feature geometries each quantizer can represent (no training). That gives predictions, fixed before any quantized model was trained. We then train and score models against them.

## Main results

Each hypothesis was scored by a rule written down before the data it scores. The table repeats the verdicts of Fig. 1(b) in the paper.

| Hypothesis | Statement | Result | Verdict |
|---|---|---|---|
| H3 | Per feature: the pentagon returns at INT3 | QAT 5 of 6 seeds, PTQ 6 of 6 | holds |
| H3 | Per tensor: it returns at INT4, equal lengths | QAT 2 of 6, PTQ 6 of 6 (angles only: 6, 5) | mixed |
| H2 | Per-tensor ternary keeps 4 features as a cross or X | 6 of 6 seeds | holds |
| H7 | Ternary shrinks the region where 2 features share 1 dimension | 3 of 3 seeds | holds |
| H4 | Binary catches up with ternary when inputs are sparse | the gap grows instead, 4 of 4 seeds | fails |
| H1 | Fewer levels shift the onset of superposition | pooled test over 4 seeds is not resolved | unresolved |
| H6 | Quantized training beats PTQ when inputs are sparse | ternary: yes; per-tensor INT3, INT4: reversed | mixed |
| H5 | PTQ removes the least important features first | absmax: yes; ternary, binary: reversed | fails |

## Repository layout

| Path | Contents |
|---|---|
| `tms.py` | TMS model (`h = Wx`, `x' = ReLU(Wᵀh + b)`), data sampler, batched training of many instances in parallel, evaluation loss |
| `quantlib.py` | Weight quantizers: symmetric absmax integer (`int_sym`), absmean ternary, binary; per-tensor or per-feature scales; straight-through estimator |
| `metrics.py` | Geometry metrics: dimensions per feature (D\*), represented features, pentagon test, phase labels |
| `lattice.py`, `e3.py` | **E3**: which 2-D geometries each quantizer can represent; writes the predictions to `results/e3/` |
| `e0.py`, `e0_plot.py` | **E0**: FP32 baselines for the five configurations, plus their figures |
| `e1.py` | **E1**: quantization-aware training, every quantizer × 3 learning rates |
| `e2.py` | **E2**: post-training quantization of the E0 models, then a bias-only refit |
| `e4.py` | **E4**: scores E1/E2 against the E3 predictions and the fixed rules; writes `results/e4/` |
| `diag_*.py`, `e1_warm.py` | Follow-up analyses (see [Follow-up analyses](#follow-up-analyses)) |
| `paper_figs.py` | Every figure in the paper, regenerated from saved results into `figures/` |
| `kernels/` | Runner that executes E1 on a Kaggle T4 GPU (push, poll, pull) |
| `test_*.py` | Unit tests (41) for the model, quantizers, lattice search and scoring |
| `results/e3/`, `results/e4/` | Lattice predictions and the scored summaries behind every number in the paper |
| `figures/` | The rendered figures (PDF and PNG) |

## Configurations

All runs use the TMS settings: Adam, 10,000 steps, batch 1024, many model instances trained in parallel (one per grid point and repeat).

| Config | Features → dims | Importance | Grid | Seeds used in the paper |
|---|---|---|---|---|
| C1 | 2 → 1 | extra feature 0.1–10 | 20 importances × 20 densities × 10 repeats | 1, 7, 11 |
| C2 | 5 → 2 | uniform | 20 densities (1 → 0.001, plus 0.05) × 20 | 2, 7, 11, 13, 17, 19 |
| C3 | 20 → 5 | 0.7^i | 20 densities × 20 | 3, 7, 11, 13 |
| C4 | 3 → 2 | extra feature 0.1–10 | 20 importances × 20 densities × 10 repeats | 1, 7, 11 |
| C5 | 400 → 30 | uniform | 30 densities × 4 | 5, 7 |

A config name selects the grid and its default seed (`C2` = seed 2). Append `-s<seed>` for a replication: `C2-s7` is the C2 grid with seed 7. Every script accepts both forms.

E1 trains 17 arms per config: FP32; INT8, 6, 5, 4, 3, 2 (absmax), ternary (absmean) and binary, each per-tensor and per-feature. Each arm runs at learning rates 3e-4, 1e-3 and 3e-3, and E4 picks the learning rate by loss.

## Installation

Python 3.12. The pinned versions are the ones that produced the CPU results (E0, E2, E3, E4, figures).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs the CPU build of PyTorch 2.14.1. For a local GPU, install a CUDA build of the same version instead.

## Quick check (no data needed)

```bash
OMP_NUM_THREADS=2 python -m pytest -q     # 41 tests, about 1 min (one is skipped until E1 C3 results exist)
python e3.py                              # lattice predictions -> results/e3/, about 2 min
git diff results/e3                       # only the "written <date>" header line changes
```

## Reproducing the paper

The stages depend on each other: E2 needs the E0 models, E4 needs E1 and E2, and the figures need E4's inputs. Raw run outputs (E0 checkpoints, E1/E2 `.npz`, about 1.2 GB) are not stored in this repository. The commands below regenerate them under `results/`.

### 1. E0: FP32 baselines (CPU)

```bash
python e0.py run C1 C2 C3 C3_linear C4 C5
python e0.py run C2-s7 C2-s11 C2-s13 C2-s17 C2-s19 C3-s7 C3-s11 C3-s13 C4-s7 C4-s11
python e0.py plot
```

`C3_linear` is the linear control model (no ReLU).

### 2. E1: quantization-aware training (GPU)

The paper's E1 results were trained on a Kaggle Tesla T4 (PyTorch 2.11.0+cu128) with deterministic algorithms enabled. A full re-run of C2 there reproduced all 51 output files bit for bit.

On Kaggle (needs the Kaggle CLI in `.venv`: `pip install kaggle`, plus an API token):

```bash
KAGGLE_OWNER=<your-kaggle-username> KERNEL_CONFIG=C2 python kernels/run_kernel.py kernels/e1 results/e1/C2
```

The runner embeds the exact source files and the current commit SHA in the kernel and waits for a free GPU slot. If the download is cut off, re-attach with `--attach`, which pulls the outputs without starting a new run.

Locally:

```bash
python e1.py C2 --device cuda --out results/e1/C2      # or --device cpu (slow)
```

CPU and CUDA use different random number streams, so a CPU run reproduces the statistics but not the exact per-instance numbers of the paper.

### 3. E2: post-training quantization (CPU)

```bash
python e2.py C1 C2 C3 C4 C5 C2-s7 C2-s11 C2-s13 C2-s17 C2-s19 C3-s7 C3-s11 C3-s13
python e2.py C4-s7 C4-s11 --arms=int3_tensor
```

### 4. E3 and E4: predictions and scoring

```bash
python e3.py
python e4.py C2                                   # one per config, e.g. C1 ... C5, C2-s7, C3-s13
python e4.py pool C3 C3-s7 C3-s11 C3-s13          # pooled H1 test over seeds
python e4.py pool C5 C5-s7
```

Each `e4.py <config>` writes `results/e4/<config>_summary.md` with every hypothesis verdict for that config.

### 5. Figures

```bash
python paper_figs.py                 # all figures
python paper_figs.py h3 pipeline     # selected: h1 h2 h3 h4 h5 h6 c1 c1main c4 pipeline model quantizers concept lattice
```

### Measured run times

From the provenance logs of the paper's runs (CPU = 2 to 4 threads).

| Config | E0 (CPU, min) | E1 (T4, GPU-hours) | E2 (CPU, min) |
|---|---|---|---|
| C1 | 58 | 1.2 | 150 |
| C2 | 10–26 | 0.5 | 53–81 |
| C3 | 41–85 | 1.1–1.2 | 140–226 |
| C4 | 95–138 | 4.3 | 353 (all arms) |
| C5 | 313 | 5.2–5.3 | 1251 |

## Follow-up analyses

Exploratory analyses reported in the paper, each run after its pass/fail criterion was written down.

| Question | Command |
|---|---|
| Does PTQ reach the pentagon at the predicted precision? | `python diag_ptq_pentagon.py C2 C2-s7 C2-s11 C2-s13 C2-s17 C2-s19` |
| Equal-length rule for per-tensor H3, and the rounding-resolution null | `python diag_r1_r7.py` → `results/e4/r1_r7.md` |
| Is the per-tensor QAT deficit a matter of training length? (30k steps) | `python e1.py C2 --steps 30000 --out results/e1_long/C2 --arms int3_tensor,int4_tensor` |
| Does QAT leave the PTQ lattice point when warm-started from it? | `python e1_warm.py C2 int3_tensor,int4_tensor`, then `python diag_warm_score.py C2 int3_tensor 3` and `python diag_warm_trace.py` |
| Is the C4 INT3 triangle phase a better lattice solution? | `python diag_c4_triangle.py C4-s11` |

## Reproducibility notes

- Every run is seeded. Instances of one config share the initialisation and the data stream across arms, so arm comparisons within a config are paired.
- Every output file records its provenance: commit SHA (with `-dirty` if any `.py` file was modified), PyTorch and Python versions, thread count, device and the exact command. The SHAs in `results/e4/` refer to the development repository in which the paper's runs were made.
- The training code here is the version that reproduced the paper's E1 outputs bit for bit. The only later change adds the `-s<seed>` config names and leaves the code path of the original configs unchanged.
- Medians are computed with NumPy (`numpy.median` averages the two middle values; `torch.median` does not).
- Code comments cite internal identifiers (rules `D…`, results `R…`, method notes `M…`, hypotheses `H1–H7`, plan sections `§…`) from the project's lab records. The paper describes each rule that the code implements.

## Citation

The paper is under review. A citation will be added here on publication.

## License

MIT; see [LICENSE](LICENSE).
