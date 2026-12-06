#!/usr/bin/env python3
"""Persistent BLAS-backend inference server for deepfool.py.

Launched once per worker per backend, e.g.:
    /app/openblas/venv/bin/python3 backend_server.py model.pt
    /app/blis/venv/bin/python3    backend_server.py model.pt

The BLAS used is determined by which venv's python launches this script,
exactly as in the original INFER_CODE subprocess path. The model is loaded
ONCE; subsequent requests just do a forward pass.

Protocol (binary, no framing tricks because CIFAR-10 is fixed-size):
    request:  exactly 3072 raw uint8 bytes (3*32*32, CHW)
    response: one JSON line, e.g.
        {"logits":[...10 float64 values...],"pred":int,"runner":int}

On startup the server writes "READY\\n" to stdout so the client can wait
for handshake before sending requests.

Numerics MUST match the original INFER_CODE exactly:
    * uint8 -> float32 / 255.0  (same as PIL+np.asarray(float32)/255)
    * model forward in float32
    * logits cast to float64 BEFORE argsort
    * np.argsort(-logits, kind='stable') -- deterministic tie-breaking
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('BLIS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import sys
import json
import numpy as np
import torch

torch.set_num_threads(1)


def main():
    if len(sys.argv) < 2:
        sys.stderr.write("usage: backend_server.py model.pt\n")
        sys.exit(2)

    model_path = sys.argv[1]
    model = torch.load(model_path, map_location='cpu', weights_only=False).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    N = 3 * 32 * 32  # fixed CIFAR-10 size, CHW

    in_buf = sys.stdin.buffer
    out = sys.stdout

    # Handshake so the client can wait until the model is loaded.
    out.write("READY\n")
    out.flush()

    while True:
        data = in_buf.read(N)
        if not data:
            break  # client closed stdin -> shut down cleanly
        # Defensive: pipes can deliver short reads; read remainder.
        while len(data) < N:
            more = in_buf.read(N - len(data))
            if not more:
                return
            data = data + more

        arr = np.frombuffer(data, dtype=np.uint8).reshape(3, 32, 32)
        # Match INFER_CODE: float32 / 255, then forward, then cast to float64 for ranking.
        x = torch.from_numpy((arr.astype(np.float32) / 255.0)).unsqueeze(0)
        with torch.no_grad():
            l = model(x).detach().cpu().squeeze(0).numpy().astype(np.float64)
        order = np.argsort(-l, kind='stable')
        out.write(json.dumps({
            'logits': l.tolist(),
            'pred': int(order[0]),
            'runner': int(order[1]),
        }))
        out.write('\n')
        out.flush()


if __name__ == "__main__":
    main()