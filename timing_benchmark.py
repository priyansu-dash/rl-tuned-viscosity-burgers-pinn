"""
timing_benchmark.py
===================

Isolated wall-clock cost of each method (run on an otherwise idle GPU; the
multi-seed runs in results/metrics.json may have shared the GPU with other
jobs). Writes results/timing.json with seconds per 1000 PINN epochs and peak
GPU memory.

    python timing_benchmark.py --epochs 2000 --repeats 2
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

import burgers_pinn as bp
import trainers as tr
from ppo_viscosity import PPOConfig
from run_experiments import CONST_EPS, RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    data = bp.make_training_data(0)
    cfg = tr.PINNConfig(epochs=args.epochs, log_every=10 ** 9)  # no logging overhead
    fns = {
        "vanilla": lambda: tr.train_fixed_eps(data, cfg, 0.0, verbose=False),
        "const": lambda: tr.train_fixed_eps(data, cfg, CONST_EPS, verbose=False),
        "learned_nu": lambda: tr.train_learned_nu(data, cfg, verbose=False),
        "ppo": lambda: tr.train_ppo(data, cfg, PPOConfig(), verbose=False),
    }
    fns["vanilla"]()  # warm-up (CUDA context, kernels)
    out = {}
    for name, fn in fns.items():
        ts, mem = [], []
        for _ in range(args.repeats):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            ts.append(fn()["train_time"])
            mem.append(torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else float("nan"))
        out[name] = dict(sec_per_1000_epochs=float(np.median(ts)) * 1000 / args.epochs,
                         sec_per_10k_epochs=float(np.median(ts)) * 10000 / args.epochs,
                         peak_mem_MiB=float(np.max(mem)))
        print(name, out[name], flush=True)
    out["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    json.dump(out, open(os.path.join(RESULTS, "timing.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
