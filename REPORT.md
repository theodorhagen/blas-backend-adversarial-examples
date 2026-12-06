# Chimera

The Chimera challenge asks us to perturb 1000 fixed CIFAR-10 images so that the *same* VGG model returns two different argmax predictions depending on which BLAS backend — OpenBLAS or BLIS, both single-threaded — executes the underlying matrix multiplications. The two backends accumulate sums in a different order, so their logits differ only in the last digits (~1e-7); a Chimera therefore exists wherever the gap between the top-1 and top-2 logit is smaller than this rounding noise. Each image is scored `1/(1+L2²)` against the original, which turns the task into a constrained problem: induce a backend disagreement while staying as close to the original image as possible.

## Solution A

### Author

Theodor Hagen

### Concept

Both of my solutions share a three-phase pipeline and differ only in Phase 1. The pipeline is built directly on the Chimera construction of [Möller et al.](https://proceedings.mlr.press/v267/moller25a.html), who define a Chimera as an input whose two leading logits coincide within backend noise and search for one through iterated gradient steps. My objective follows from that definition: for the original's top two classes `(i0, i1)` I minimize the signed pair difference `d = logit[i0] − logit[i1]`, and I count an image as a verified Chimera only when the two backends produce *opposite signs* of `d` together with a different argmax, guarded against exact float ties ([pgd.py, `backend_metrics`](pgd.py#L216); [strict condition](pgd.py#L225)).

**Phase 1 — reaching the boundary (PGD).** Following [Madry et al.](https://arxiv.org/abs/1706.06083), Phase 1 drives the image onto the decision boundary by projected gradient descent on `d²` with an Adam optimizer over 3000 steps — the same iteration budget the original Chimera paper uses. Two additions make the result usable: a leak term keeps every other class below the attacked pair, and straight-through quantization (`ste_round`) lets the float solution survive the uint8 PNG grid the scorer actually sees ([pgd.py, `phase1_ste_pgd`](pgd.py#L271)). PGD reliably finds the boundary, but tends to land on a far stretch of it, which inflates L2.

**Phase 2 — greedy tightening.** Phase 1 reaches the boundary in continuous space; Phase 2 tightens `|d|` on the discrete uint8 grid. It ranks pixels by the gradient of `d`, tests ±1 changes for the top candidates, and accepts a move only if it shrinks `|d|` and keeps both classes in the top-2 ([pgd.py, `phase2_greedy_refine`](pgd.py#L319)). This phase still runs on a single engine, so it cannot yet verify a Chimera — it only positions the image as close to the boundary as the grid allows.

**Phase 3 — backend-aware search.** Only here are both backends consulted. Candidates are again single-pixel ±1 moves, prioritized by gradient so that `d` is nudged just across zero ([pgd.py, `make_phase3_moves`](pgd.py#L379)). They are pre-filtered locally and sorted by `|d|` with L2 as the tiebreaker; only the best 90 are then evaluated under OpenBLAS *and* BLIS ([pgd.py, `phase3_backend_nudge`](pgd.py#L455), [verification](pgd.py#L492)). If a candidate flips the sign of `d` between the two backends, the image is a verified Chimera and the search stops; otherwise the best state seeds the next iteration. Each backend is queried as a separate subprocess, one per BLAS virtual environment ([pgd.py, `run_backend`](pgd.py#L138)).

### Evaluation

Phase-1-PGD produces a Chimera for all 1000 images and reaches a total score of ~792. The strength of PGD is coverage: because it grinds the margin directly, it almost always finds *some* boundary point, so no image is left without a Chimera. Its weakness is distance — that boundary point is rarely the nearest one, so per-image L2 is larger than necessary and the total sits well below the badge line (~900). This gap between "always finds a boundary" and "finds the *closest* boundary" is exactly what motivated Solution B.

## Solution B

### Author

Theodor Hagen

### Concept

Solution B keeps Phases 2 and 3 unchanged and replaces only the Phase-1 seed. The diagnosis from Solution A is geometric: PGD reaches *a* boundary, not the *nearest* one, and the final L2 is dominated by that first seed. [Moosavi-Dezfooli et al.](https://arxiv.org/abs/1511.04599)'s DeepFool addresses precisely this — it estimates the minimal perturbation onto a decision boundary by iterated orthogonal projection onto the locally linearized surface. I use it to seed Phase 1 ([deepfool.py, `_deepfool_project`](deepfool.py#L314)): each step takes a Newton step along the gradient of `d` that zeros its linearization, with a small overshoot to cross the boundary, landing on the L2-nearest point where `logit[i0] = logit[i1]`.

DeepFool has no leak term, so projecting toward `(i0, i1)` can let a third class rise above both and leave the attacked pair out of the top-2. I handle this with a self-correcting re-aim loop: when the seed's actual top-2 differs from the pair I aimed at, I re-aim at the two classes that *are* on top — the genuinely nearest boundary — re-project, and commit the corrected pair to the rest of the pipeline ([deepfool.py, `phase1_deepfool_seed`](deepfool.py#L337)).

Because DeepFool seeds sit much closer to the original, Phase 3 has to search a finer neighborhood, which raises the number of backend evaluations per image. To keep this affordable I replaced the per-evaluation subprocess with a persistent inference server: the model is loaded once per backend and then answers fixed-size 3072-byte requests over a pipe ([backend_server.py](backend_server.py); client in [deepfool.py, `PersistentBackend`](deepfool.py#L117)). This cuts the per-evaluation cost from ~0.5–2 s to ~10 ms while staying numerically identical to the subprocess path (same float32 input, float64 logits, stable argsort).

### Evaluation

DeepFool in Phase 1 raises the total score from ~792 to ~924, crossing the ~900 badge line. The trade-off is the mirror image of Solution A: DeepFool gives far smaller L2 per image but a Chimera for only ~960 of the 1000 images, because its minimal-norm seeds occasionally land on a degenerate exact-tie boundary that both backends round identically — exactly where PGD's coarser seed would still have split. A natural next step is therefore a per-image merge that falls back to the PGD result for the ~40 images DeepFool misses.

To judge how much headroom remains, I added a ceiling estimator outside the attack framework ([deepfool_ceiling_analysis.py](deepfool_ceiling_analysis.py)). For each image it runs DeepFool to the nearest boundary over the candidate top-k class pairs and reports the L2 of that boundary — a lower bound on any Chimera's distance, computed from gradients alone without ever running the backends. Summed over the set, this yields a theoretical ceiling of ~937, against which the ~924 I achieved is close to optimal; most of the remaining headroom is concentrated in a single hard class pair (automobile / truck). The estimator's projection is validated on a linear model, where the closest-boundary distance has a closed form (`self_test`), so the reported ceiling reflects the model's geometry rather than any particular submission.