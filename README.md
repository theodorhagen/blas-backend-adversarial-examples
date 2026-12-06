# Adversarial Examples Across BLAS Backends

This project builds attacks that exploit floating-point differences between numerical libraries. The goal is to perturb 1000 fixed CIFAR-10 images so that the **same** VGG model predicts different classes depending on the BLAS backend that runs it (OpenBLAS vs. BLIS, both single-threaded). The two libraries add up floating-point sums in a different order, so their logits differ by about 1e-7. A *chimera* is an image where the top-1/top-2 logit gap is smaller than this rounding noise. Each image is scored with `1/(1+L2²)` against the original, so smaller perturbations score higher.

## Approach
Both solutions use a three-phase pipeline based on the Chimera construction of Möller et al. (ICML 2025):

1. **Reach the decision boundary.**
   - *Solution A* (`pgd.py`): PGD with Adam on the squared logit difference of the top-2 classes. It adds a leak term so no third class overtakes them, and straight-through quantization to the uint8 PNG grid.
   - *Solution B* (`deepfool.py`): a DeepFool seed (minimal-L2 projection onto the boundary) instead of PGD. When a third class rises into the top 2, the attack re-targets the two classes that are actually on top.
2. **Greedy refinement:** single-pixel ±1 steps that shrink |logit difference| on the discrete grid.
3. **Backend-aware search:** candidate moves are checked under OpenBLAS *and* BLIS until the sign of the logit difference flips between the two backends.

`backend_server.py` keeps one inference server per backend running and loads the model only once. This cuts each backend evaluation from about 0.5–2 s to about 10 ms. `deepfool_ceiling_analysis.py` computes a gradient-only lower bound on the chimera distance, which gives a theoretical score ceiling.

## Results (full write-up in [`REPORT.md`](REPORT.md))
| Solution | Chimeras found | Total score |
|---|---|---|
| A – PGD seed | 1000 / 1000 | ~792 |
| **B – DeepFool seed** | ~960 / 1000 | **~924** |
| Theoretical ceiling (estimator) | – | ~937 |

## Tech stack
Python, PyTorch, NumPy, Pillow; two Python environments that differ only in their BLAS backend (OpenBLAS, BLIS).

## Running
The scripts expect the challenge environment: `model.pt`, `images/000.png … 999.png`, and the backend interpreters `/app/openblas/venv/bin/python3` and `/app/blis/venv/bin/python3`. None of these are included in this repository. All settings live in the `CONFIG` block at the top of each script (there are no CLI arguments):
```bash
python deepfool.py                    # Solution B (writes to attacks/ and attacks_json/)
python pgd.py                         # Solution A
python deepfool_ceiling_analysis.py   # score ceiling estimate
```
The generated chimera images and per-image logs are not part of the repository.

## Context
University course project: challenge "Chimera" of the RAID course. Author: Theodor Hagen.
