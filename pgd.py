#!/usr/bin/env python3
"""BLAS chimera attack (PGD variant).

Perturb CIFAR-10 images so the same CIFARVGG model gives different argmax
predictions under OpenBLAS vs BLIS (single-threaded). A chimera lives where the
top-1/top-2 logit gap drops below the BLAS rounding noise (~1e-7).
Score = 1/(1+L2^2).

Phases:
    1  STE-PGD    gradient descent toward the decision boundary.
    2  greedy     single-pixel +/-1 steps minimizing |logit diff|.
    3  backend    nudge search forcing opposite-sign diffs on both engines.

No CLI args; everything lives in the CONFIG block. Run under OpenBLAS:
    /usr/bin/python-openblas attackgv5.py
"""

# ============================== CONFIG ==============================
MODEL_PATH = "model.pt"
IMAGES_DIR = "images"
OUT_DIR = "attacks"
JSON_DIR = "attacks_json"

# Backend interpreters; the only difference is the BLAS engine.
PY_OPENBLAS = "/app/openblas/venv/bin/python3"
PY_BLIS = "/app/blis/venv/bin/python3"

# Image range: images/000.png ... images/999.png
IMAGE_START = 0
IMAGE_END = 1000
IMAGE_DIGITS = 3
FORCE_RERUN = False           # skip images that already have a JSON result
RNG_SEED = 0

# Phase 1: STE-PGD (local margin minimization)
PHASE1_STEPS = 3000
PHASE1_LR = 1e-3
LAMBDA_DIST = 1e-5            # L2 penalty
LAMBDA_LEAK = 100.0          # keep other classes below the attacked pair

# Phase 2: greedy single-pixel refinement
PHASE2_STEPS = 30
PHASE2_CANDIDATES = 300
PHASE2_STOP_AT = 5e-8

# Phase 3: backend-aware nudge search
PHASE3_STEPS = 80
PHASE3_GRAD_CANDIDATES = 700
PHASE3_CHANGED_CANDIDATES = 500
PHASE3_RANDOM_CANDIDATES = 300
PHASE3_MAX_BACKEND_EVALS_PER_STEP = 90

LOG_EVERY = 200

# Exact ties (diff == 0) do not count; 5e-8 still allows the smallest float32 gap.
CHIMERA_SUCCESS_EPS = 5e-8
# ====================================================================

import os

# Single-threaded BLAS, here and in subprocesses.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# Inference run in each backend interpreter; stable argsort matches the verifier.
INFER_CODE = r"""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['BLIS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['NUMEXPR_NUM_THREADS']='1'
import sys, json
import numpy as np, torch
from PIL import Image
m = torch.load(sys.argv[1], map_location='cpu', weights_only=False).eval()
img = Image.open(sys.argv[2]).convert('RGB')
x = torch.from_numpy((np.asarray(img, dtype=np.float32) / 255.0).transpose(2,0,1)).unsqueeze(0)
with torch.no_grad():
    l = m(x).detach().cpu().squeeze(0).numpy().astype(np.float64)
o = np.argsort(-l, kind='stable')
print(json.dumps({'logits': l.tolist(), 'pred': int(o[0]), 'runner': int(o[1])}))
"""


# ------------------------------ image helpers ------------------------------

def load_image_float_chw(path):
    """PNG -> float tensor (1, 3, 32, 32) in [0, 1]."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


def load_image_u8_chw(path):
    """PNG -> uint8 array (3, 32, 32)."""
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()


def save_u8_chw(arr, path):
    """uint8 array (3, 32, 32) -> RGB PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.transpose(1, 2, 0), mode="RGB").save(path)


def from_uint8(arr):
    """uint8 array -> float tensor (1, 3, 32, 32)."""
    return torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(0)


def to_uint8(x):
    """float tensor -> uint8 array (3, 32, 32), clamped and rounded."""
    return (x.detach().clamp(0, 1).squeeze(0).numpy() * 255.0).round().astype(np.uint8)


def ste_round(x):
    """Straight-through quantization onto the uint8 grid (1/255)."""
    return x + ((x * 255.0).round() / 255.0 - x).detach()


def run_backend(py_path, model_path, img_path):
    """Inference in one backend interpreter; returns logits, pred, runner."""
    r = subprocess.run(
        [py_path, "-c", INFER_CODE, str(model_path), str(img_path)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"backend {py_path} failed:\n{r.stderr}")
    return json.loads(r.stdout.strip().splitlines()[-1])


# ------------------------------ attack context ------------------------------

class AttackContext:
    """Model, original image and attacked class pair for one image."""

    def __init__(self, model_path, image_path, tmpdir):
        self.model_path = Path(model_path)
        self.image_path = Path(image_path)
        self.tmpdir = Path(tmpdir)

        self.model = torch.load(self.model_path, map_location="cpu", weights_only=False).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.x_orig = load_image_float_chw(self.image_path)
        self.x_orig_np = self.x_orig.squeeze(0).numpy()
        self.x_orig_u8 = (self.x_orig_np * 255.0).round().astype(np.uint8)

        # Attacked pair = original top-1 and top-2.
        with torch.no_grad():
            t2 = torch.topk(self.model(self.x_orig), 2, dim=1)
        self.i0 = int(t2.indices[0, 0])
        self.i1 = int(t2.indices[0, 1])
        margin = float(t2.values[0, 0] - t2.values[0, 1])
        print(f"{self.image_path}: top1={self.i0} runner={self.i1} margin={margin:.4e}")
        print(f"attacking pair: d = logit[{self.i0}] - logit[{self.i1}]")

    # --- local evaluation (one engine, in-process) ---

    def l2_to_orig(self, arr_u8):
        return float(np.linalg.norm(arr_u8.astype(np.float32) / 255.0 - self.x_orig_np))

    def local_eval_u8(self, arr):
        """Local logits, pair diff, L2 and top-2 for a uint8 image."""
        with torch.no_grad():
            l = self.model(from_uint8(arr))
            t2 = torch.topk(l, 2, dim=1)
        return {
            "diff": float(l[0, self.i0] - l[0, self.i1]),
            "l2": self.l2_to_orig(arr),
            "pred": int(t2.indices[0, 0]),
            "runner": int(t2.indices[0, 1]),
        }

    def grad_at(self, arr):
        """Gradient of (logit[i0] - logit[i1]) w.r.t. the input image."""
        x = from_uint8(arr).requires_grad_(True)
        (self.model(x)[0, self.i0] - self.model(x)[0, self.i1]).backward()
        return x.grad.detach().numpy().squeeze(0)

    # --- backend evaluation (both engines, via subprocess) ---

    def backend_eval_arr(self, arr, tag="cand"):
        img_path = self.tmpdir / f"{tag}_{os.getpid()}_{random.randrange(10**12)}.png"
        save_u8_chw(arr, img_path)
        try:
            ob = run_backend(PY_OPENBLAS, self.model_path, img_path)
            bl = run_backend(PY_BLIS, self.model_path, img_path)
        finally:
            img_path.unlink(missing_ok=True)
        return self.backend_metrics(ob, bl, arr)

    def backend_eval_path(self, img_path, arr_for_l2):
        ob = run_backend(PY_OPENBLAS, self.model_path, img_path)
        bl = run_backend(PY_BLIS, self.model_path, img_path)
        return self.backend_metrics(ob, bl, arr_for_l2)

    def backend_metrics(self, ob, bl, arr):
        """Compare OpenBLAS and BLIS and decide on the chimera."""
        ol = np.array(ob["logits"], dtype=np.float64)
        bls = np.array(bl["logits"], dtype=np.float64)
        d_ob = float(ol[self.i0] - ol[self.i1])
        d_bl = float(bls[self.i0] - bls[self.i1])
        pred_diff = int(ob["pred"]) != int(bl["pred"])
        signed_split = (d_ob * d_bl) < 0.0
        min_abs = min(abs(d_ob), abs(d_bl))
        strict_chimera = pred_diff and signed_split and min_abs > CHIMERA_SUCCESS_EPS
        return {
            "ob": ob, "bl": bl,
            "d_ob": d_ob, "d_bl": d_bl,
            "pair_noise": abs(d_ob - d_bl),
            "product": d_ob * d_bl,
            "pred_diff": pred_diff,
            "signed_split": signed_split,
            "min_abs_pair_diff": min_abs,
            "strict_chimera": strict_chimera,
            "clean_pair": (ob["pred"] in {self.i0, self.i1}) and (bl["pred"] in {self.i0, self.i1}),
            "l2": self.l2_to_orig(arr),
            "score_key": self.backend_score_key(d_ob, d_bl, self.l2_to_orig(arr)),
        }

    @staticmethod
    def backend_score_key(d_ob, d_bl, l2):
        """Ranking key (lower is better).

        A real signed split wins. Without a split, prefer states close to the
        boundary that still keep enough OpenBLAS/BLIS noise to straddle zero;
        penalize zero-noise tie plateaus.
        """
        product = d_ob * d_bl
        noise = abs(d_ob - d_bl)
        center = abs(0.5 * (d_ob + d_bl))
        closest = min(abs(d_ob), abs(d_bl))
        if product < 0:
            return (0, product, l2)
        split_potential = max(0.0, closest - 1.25 * noise)
        return (1, split_potential, -noise, center, l2)

    def print_backend_report(self, m, prefix="backend"):
        print(f"{prefix}: openblas pred={m['ob']['pred']} d={m['d_ob']:+.9e}")
        print(f"{prefix}: blis     pred={m['bl']['pred']} d={m['d_bl']:+.9e}")
        print(f"{prefix}: pair_noise={m['pair_noise']:.3e} product={m['product']:+.3e} L2={m['l2']:.6f}")
        if m["strict_chimera"]:
            print(f"{prefix}: *** CHIMERA (strict) ***")
        elif m["pred_diff"]:
            print(f"{prefix}: pred differs but not strict (tie/too close)")
        else:
            print(f"{prefix}: no chimera")


# ------------------------------ phase 1 ------------------------------

def phase1_ste_pgd(ctx, steps):
    """STE-PGD: minimize the pair diff on the quantized grid.

    Adam on diff**2 with a leak term keeping other classes below the pair and an
    L2 penalty; straight-through rounding makes the solution survive uint8.
    """
    print("\n--- phase 1: STE-PGD ---")
    delta = torch.zeros_like(ctx.x_orig, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=PHASE1_LR)
    best = None  # (abs_diff, l2, signed_diff, arr)

    mask = torch.ones(10, dtype=torch.bool)
    mask[ctx.i0] = False
    mask[ctx.i1] = False

    for step in range(steps):
        opt.zero_grad()
        x_q = ste_round((ctx.x_orig + delta).clamp(0, 1))
        logits = ctx.model(x_q)
        diff = logits[0, ctx.i0] - logits[0, ctx.i1]
        leak = F.relu(logits[0][mask].max() - torch.min(logits[0, ctx.i0], logits[0, ctx.i1]))
        dist = (x_q - ctx.x_orig).pow(2).sum()
        loss = diff.pow(2) + LAMBDA_LEAK * leak.pow(2) + LAMBDA_DIST * dist
        loss.backward()
        opt.step()

        with torch.no_grad():
            arr = to_uint8(ctx.x_orig + delta)
            ev = ctx.local_eval_u8(arr)
            if {ev["pred"], ev["runner"]} == {ctx.i0, ctx.i1}:
                if best is None or abs(ev["diff"]) < best[0] or (
                    abs(ev["diff"]) == best[0] and ev["l2"] < best[1]
                ):
                    best = (abs(ev["diff"]), ev["l2"], ev["diff"], arr.copy())

        if step % LOG_EVERY == 0 or step == steps - 1:
            tag = f"best|diff|={best[0]:.2e}" if best else "no valid pair state yet"
            print(f"p1 {step:4d} diff={ev['diff']:+.3e} L2={ev['l2']:.4f} {tag}")

    if best is None:
        print("phase 1 found no valid top-2 state; returning original")
        return ctx.x_orig_u8.copy()
    print(f"phase 1 best |diff|={best[0]:.3e} L2={best[1]:.4f}")
    return best[3].copy()


# ------------------------------ phase 2 ------------------------------

def phase2_greedy_refine(ctx, x_u8, steps):
    """Greedy: single-pixel +/-1, accept when |diff| shrinks.

    Each step ranks pixels by how strongly a +/-1 move drives the pair diff
    toward zero; moves are accepted only while the pair stays in the top-2.
    """
    print("\n--- phase 2: greedy ---")
    ev = ctx.local_eval_u8(x_u8)
    print(f"start: diff={ev['diff']:+.3e} L2={ev['l2']:.4f}")

    for rs in range(steps):
        if abs(ev["diff"]) < PHASE2_STOP_AT:
            print(f"  |diff| below {PHASE2_STOP_AT}, stop")
            break

        g = ctx.grad_at(x_u8).flatten() / 255.0
        dc = ev["diff"]
        pred_abs = np.minimum(np.abs(dc + g), np.abs(dc - g))
        order = np.argsort(pred_abs)

        best_abs = abs(dc)
        best_step = None
        for ci in order[:PHASE2_CANDIDATES]:
            c, y, x = np.unravel_index(int(ci), (3, 32, 32))
            for dr in (-1, +1):
                v = int(x_u8[c, y, x]) + dr
                if not (0 <= v <= 255):
                    continue
                trial = x_u8.copy()
                trial[c, y, x] = v
                tev = ctx.local_eval_u8(trial)
                if {tev["pred"], tev["runner"]} != {ctx.i0, ctx.i1}:
                    continue
                if abs(tev["diff"]) < best_abs:
                    best_abs = abs(tev["diff"])
                    best_step = (trial, tev)

        if best_step is None:
            print(f"  step {rs}: no single-pixel improvement, stop")
            break
        x_u8, ev = best_step
        print(f"  step {rs:2d}: diff={ev['diff']:+.3e} L2={ev['l2']:.4f}")

    return x_u8.copy()


# ------------------------------ phase 3 ------------------------------

def unique_moves(moves):
    """Deduplicate (c, y, x, val) moves, preserving order."""
    seen = set()
    out = []
    for c, y, x, val, reason in moves:
        key = (int(c), int(y), int(x), int(val))
        if key not in seen:
            seen.add(key)
            out.append((int(c), int(y), int(x), int(val), reason))
    return out


def make_phase3_moves(ctx, x_u8, metrics):
    """Single-pixel candidates for the backend-aware search.

    Aim for a local diff that pushes the backend interval [d_bl, d_ob] just past
    zero (small overshoot to avoid exact ties). Sources: gradient-ranked +/-1
    steps, partial reverts of changed pixels (lower L2), and a few random nudges.
    """
    local = ctx.local_eval_u8(x_u8)
    g = ctx.grad_at(x_u8).flatten() / 255.0
    d_ob, d_bl = metrics["d_ob"], metrics["d_bl"]
    center = 0.5 * (d_ob + d_bl)
    delta = d_ob - d_bl
    target_center = -np.sign(center) * max(abs(delta) * 0.10, 2e-7) if center != 0 else 0.0

    cur = local["diff"]
    pred_minus = np.abs((cur - g) - target_center)
    pred_plus = np.abs((cur + g) - target_center)
    order = np.argsort(np.minimum(pred_minus, pred_plus))

    moves = []
    # gradient-ranked +/-1 steps
    for ci in order[:PHASE3_GRAD_CANDIDATES]:
        c, y, x = np.unravel_index(int(ci), (3, 32, 32))
        v0 = int(x_u8[c, y, x])
        dirs = [-1, +1] if pred_minus[ci] <= pred_plus[ci] else [+1, -1]
        for dr in dirs:
            v = v0 + dr
            if 0 <= v <= 255:
                moves.append((c, y, x, v, "grad"))

    # (partial) reverts of changed pixels toward the original
    diff_mask = (x_u8 != ctx.x_orig_u8).flatten()
    changed = np.where(diff_mask)[0]
    if changed.size:
        step_to_orig = (ctx.x_orig_u8.astype(np.int32) - x_u8.astype(np.int32)).flatten()
        pred_revert = np.abs((cur + g * step_to_orig) - target_center)
        for ci in changed[np.argsort(pred_revert[changed])][:PHASE3_CHANGED_CANDIDATES]:
            c, y, x = np.unravel_index(int(ci), (3, 32, 32))
            curv = int(x_u8[c, y, x])
            orig = int(ctx.x_orig_u8[c, y, x])
            direction = 1 if orig > curv else -1
            vals = [orig]
            if abs(orig - curv) >= 4:
                vals.append(curv + direction * (abs(orig - curv) // 2))
            if abs(orig - curv) >= 2:
                vals.append(curv + direction)
            for v in vals:
                if 0 <= v <= 255:
                    moves.append((c, y, x, int(v), "revert"))

    # random nudges from high-gradient and changed pixels
    pool = list(np.argsort(-np.abs(g))[:1000])
    if changed.size:
        pool += list(changed[: min(changed.size, 1000)])
    rng = np.random.default_rng(12345 + int(abs(center) * 1e12) % 100000)
    for ci in rng.choice(pool, size=min(PHASE3_RANDOM_CANDIDATES, len(pool)), replace=False):
        c, y, x = np.unravel_index(int(ci), (3, 32, 32))
        v0 = int(x_u8[c, y, x])
        for dr in rng.choice([-1, +1], size=2, replace=False):
            v = v0 + int(dr)
            if 0 <= v <= 255:
                moves.append((c, y, x, v, "random"))

    return unique_moves(moves)


def try_move(x_u8, move):
    """Apply a move; None if it leaves the pixel unchanged."""
    c, y, x, val, _ = move
    if int(x_u8[c, y, x]) == int(val):
        return None
    trial = x_u8.copy()
    trial[c, y, x] = int(val)
    return trial


def phase3_backend_nudge(ctx, x_u8, steps):
    """Backend-aware search: force opposite-sign diffs on both engines.

    Each step prefilters candidates locally (pair stays top-2 or |diff| ~ 0) and
    verifies only the best ones on OpenBLAS and BLIS. A strict chimera stops the
    search; otherwise the best backend state is kept for the next step.
    """
    print("\n--- phase 3: backend-aware ---")
    best_arr = x_u8.copy()
    best_metrics = ctx.backend_eval_arr(best_arr, tag="p3_start")
    ctx.print_backend_report(best_metrics, prefix="p3 start")
    if best_metrics["strict_chimera"]:
        print("phase 3 start is already a chimera")
        return best_arr, best_metrics

    for step in range(steps):
        moves = make_phase3_moves(ctx, best_arr, best_metrics)
        local_cur = ctx.local_eval_u8(best_arr)

        # local prefilter: pair stays top-2 or diff is near zero
        ranked = []
        for move in moves:
            trial = try_move(best_arr, move)
            if trial is None:
                continue
            lev = ctx.local_eval_u8(trial)
            pair_ok = {lev["pred"], lev["runner"]} == {ctx.i0, ctx.i1}
            if not pair_ok and abs(lev["diff"]) > 3e-5:
                continue
            ranked.append(((0 if pair_ok else 1, abs(lev["diff"]), lev["l2"]), move, trial, lev))
        ranked.sort(key=lambda t: t[0])
        if not ranked:
            print(f"  step {step}: no candidates after prefilter")
            break

        # verify the best candidates on both engines
        best_step = None
        for _, move, trial, lev in ranked[:PHASE3_MAX_BACKEND_EVALS_PER_STEP]:
            tm = ctx.backend_eval_arr(trial, tag=f"p3_{step}")
            if tm["strict_chimera"]:
                ctx.print_backend_report(tm, prefix="p3 hit")
                return trial.copy(), tm
            if tm["score_key"] < best_metrics["score_key"] and (
                best_step is None or tm["score_key"] < best_step[1]["score_key"]
            ):
                best_step = (trial, tm, move, lev)

        if best_step is not None:
            best_arr, best_metrics, move = best_step[0].copy(), best_step[1], best_step[2]
            c, y, x, val, reason = move
            print(f"  step {step:02d}: {reason} c/y/x={c}/{y}/{x} val={val} "
                  f"d_ob={best_metrics['d_ob']:+.3e} d_bl={best_metrics['d_bl']:+.3e} "
                  f"L2={best_metrics['l2']:.6f}")
            continue

        # plateau: small exploratory nudge that does not worsen the state
        print(f"  step {step:02d}: no improving move "
              f"(d_ob={best_metrics['d_ob']:+.3e} d_bl={best_metrics['d_bl']:+.3e})")
        exploratory = None
        for _, move, trial, lev in ranked[PHASE3_MAX_BACKEND_EVALS_PER_STEP:PHASE3_MAX_BACKEND_EVALS_PER_STEP + 200]:
            if abs(lev["diff"]) < max(2e-6, abs(local_cur["diff"]) + 1e-7):
                exploratory = trial
                break
        if exploratory is None:
            break
        tm = ctx.backend_eval_arr(exploratory, tag=f"p3_explore_{step}")
        if tm["score_key"] <= (2,):
            best_arr, best_metrics = exploratory.copy(), tm

    print("phase 3 ended without a verified chimera")
    ctx.print_backend_report(best_metrics, prefix="p3 best")
    return best_arr.copy(), best_metrics


# ------------------------------ per-image run ------------------------------

def run_one_image(index, image_path, out_path, json_path):
    """Run the three phases for one image and write a JSON file."""
    random.seed(RNG_SEED + index)
    np.random.seed(RNG_SEED + index)
    torch.manual_seed(RNG_SEED + index)

    with tempfile.TemporaryDirectory() as tmp:
        ctx = AttackContext(MODEL_PATH, image_path, tmp)

        x_u8 = phase1_ste_pgd(ctx, PHASE1_STEPS)
        x_u8 = phase2_greedy_refine(ctx, x_u8, PHASE2_STEPS)
        x_u8, _ = phase3_backend_nudge(ctx, x_u8, PHASE3_STEPS)

        save_u8_chw(x_u8, out_path)
        # final verification from disk, not memory
        m = ctx.backend_eval_path(out_path, arr_for_l2=x_u8)
        ctx.print_backend_report(m, prefix="final")

        meta = {
            "image_index": index,
            "image": str(image_path),
            "out": str(out_path),
            "pair": [ctx.i0, ctx.i1],
            "openblas_pred": m["ob"]["pred"],
            "blis_pred": m["bl"]["pred"],
            "d_openblas": m["d_ob"],
            "d_blis": m["d_bl"],
            "pair_noise": m["pair_noise"],
            "product": m["product"],
            "l2": m["l2"],
            "chimera": bool(m["strict_chimera"]),
            "min_abs_pair_diff": m["min_abs_pair_diff"],
        }
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        Path(json_path).write_text(json.dumps(meta, indent=2, sort_keys=True))
        return meta


# ------------------------------ batch ------------------------------

def main():
    images_dir, out_dir, json_dir = Path(IMAGES_DIR), Path(OUT_DIR), Path(JSON_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for index in range(IMAGE_START, IMAGE_END):
        name = f"{index:0{IMAGE_DIGITS}d}"
        image_path = images_dir / f"{name}.png"
        out_path = out_dir / f"{name}.png"
        json_path = json_dir / f"{name}.json"

        if not image_path.exists():
            print(f"warning: {image_path} missing, skipped")
            continue
        if json_path.exists() and not FORCE_RERUN:
            results.append(json.loads(json_path.read_text()))
            continue

        print(f"\n===== image {name} =====")
        try:
            meta = run_one_image(index, image_path, out_path, json_path)
        except Exception as e:
            print(f"error on {name}: {e!r}")
            meta = {"image_index": index, "chimera": False, "error": repr(e)}
            json_path.write_text(json.dumps(meta, indent=2, sort_keys=True))
        results.append(meta)
        status = "CHIMERA" if meta.get("chimera") else "no"
        print(f"image {name}: {status} L2={meta.get('l2')}")

    hits = [r for r in results if r.get("chimera")]
    summary = {
        "num_images": len(results),
        "num_chimeras": len(hits),
        "chimera_indices": [r.get("image_index") for r in hits],
    }
    (json_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"\n=== summary: {len(hits)}/{len(results)} chimeras ===")
    return 0 if hits else 2


if __name__ == "__main__":
    raise SystemExit(main())
