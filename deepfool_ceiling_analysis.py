#!/usr/bin/env python3

# ============================== CONFIG ==============================
MODEL_PATH = "model.pt"
IMAGES_DIR = "images"
OUT_JSON = "ceiling_report.json"

# Image range: images/000.png ... images/999.png
IMAGE_START = 0
IMAGE_END = 1000
IMAGE_DIGITS = 3

TOPK = 4                       # boundaries between top1 and each of the top-k classes
SEED_ITERS = 60
SEED_OVERSHOOT = 0.02          # small overshoot to land on/just across the boundary

SELF_TEST = False              # validate the projection on a linear model instead of running
# ====================================================================

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

torch.set_num_threads(1)


def score_of_l2(l2):
    """Per-image challenge score 1 / (1 + L2^2)."""
    return 1.0 / (1.0 + float(l2) ** 2)


def load_image(path):
    """PNG -> float tensor (1, 3, 32, 32) in [0, 1]."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


def deepfool_to_boundary(model, x0, a, b, max_iters, overshoot):
    """Walk from x0 to the nearest point where f_a(x) == f_b(x).

    Newton/DeepFool projection onto the linearized boundary, repeated until the
    pair diff vanishes. Returns the L2 on the uint8 grid the scorer sees and
    whether (a, b) are the top-2 there (else the estimate is unreliable).
    """
    x = x0.clone()
    for _ in range(max_iters):
        x = x.detach().requires_grad_(True)
        g = model(x)[0, a] - model(x)[0, b]
        grad = torch.autograd.grad(g, x)[0]
        gv = float(g.detach())
        gn2 = float((grad * grad).sum())
        if gn2 < 1e-30 or abs(gv) <= 1e-6:
            break
        x = (x.detach() - (1.0 + overshoot) * (gv / gn2) * grad).clamp(0, 1)

    with torch.no_grad():
        xq = (x.detach().clamp(0, 1) * 255.0).round() / 255.0
        order = torch.argsort(model(xq).squeeze(0), descending=True)
        valid = {a, b} == {int(order[0]), int(order[1])}
        l2 = float(torch.linalg.vector_norm(xq - x0))
    return l2, valid


def floor_for_image(model, x0, topk, max_iters, overshoot):
    """Minimal-distance boundary over candidate top-k pairs for one image."""
    with torch.no_grad():
        top = [int(i) for i in torch.topk(model(x0).squeeze(0), topk).indices]
    cand = []
    for c in top[1:]:
        l2, valid = deepfool_to_boundary(model, x0, top[0], c, max_iters, overshoot)
        cand.append((l2, [top[0], c], valid))
    # prefer pairs that stay top-2; fall back to all if none are valid
    valid_only = [t for t in cand if t[2]]
    l2, pair, valid = min(valid_only or cand, key=lambda t: t[0])
    return {"floor_l2": l2, "floor_pair": pair, "floor_valid": valid,
            "score_at_floor": score_of_l2(l2)}


def main():
    model = torch.load(MODEL_PATH, map_location="cpu", weights_only=False).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    rows = []
    for i in range(IMAGE_START, IMAGE_END):
        stem = f"{i:0{IMAGE_DIGITS}d}"
        path = Path(IMAGES_DIR) / f"{stem}.png"
        if not path.exists():
            continue
        fr = floor_for_image(model, load_image(path), TOPK, SEED_ITERS, SEED_OVERSHOOT)
        fr["stem"] = stem
        rows.append(fr)
        if i % 50 == 0:
            print(f"[{stem}] floor_l2={fr['floor_l2']:.4f} "
                  f"pair={fr['floor_pair']} valid={fr['floor_valid']}")

    ceiling = sum(r["score_at_floor"] for r in rows)
    Path(OUT_JSON).write_text(json.dumps(
        {"num_images": len(rows), "ceiling": ceiling, "rows": rows}, indent=2))
    print(f"\ntheoretical ceiling over {len(rows)} images: {ceiling:.2f}")
    print(f"wrote per-image floors: {OUT_JSON}")


def self_test():
    """Validate the projection on a linear model with a closed-form distance.

    For a linear model g = f_a - f_b is affine, so the nearest boundary point
    lies at |g(x0)| / ||grad g|| and one projection step must reproduce it.
    """
    import torch.nn as nn
    torch.manual_seed(0)

    class Flat(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(3 * 32 * 32, 10)

        def forward(self, x):
            return self.fc(x.reshape(x.shape[0], -1))

    m = Flat().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    x0 = torch.rand(1, 3, 32, 32)

    with torch.no_grad():
        logits = m(x0).squeeze(0)
    a, b = [int(i) for i in torch.topk(logits, 2).indices]
    w = m.fc.weight[a] - m.fc.weight[b]
    closed = abs(float(logits[a] - logits[b])) / float(torch.linalg.vector_norm(w))

    x = x0.clone().requires_grad_(True)
    g = m(x)[0, a] - m(x)[0, b]
    grad = torch.autograd.grad(g, x)[0]
    x_adv = x0 - (float(g.detach()) / float((grad * grad).sum())) * grad
    dist = float(torch.linalg.vector_norm(x_adv - x0))

    print(f"closed-form distance: {closed:.6f}  projection: {dist:.6f}")
    assert abs(dist - closed) < 1e-4, "projection does not match closed form"
    print("SELF-TEST PASSED")


if __name__ == "__main__":
    self_test() if SELF_TEST else main()