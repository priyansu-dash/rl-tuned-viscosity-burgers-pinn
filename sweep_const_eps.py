"""
sweep_const_eps.py
==================

Sensitivity of the constant-viscosity PINN to the value of eps (the parameter
that the PPO agent is meant to remove), for the paper's Fig. 8.

    python sweep_const_eps.py --seeds 0 1 2 --eps 0 3e-4 1e-3 3e-3 1e-2 3e-2

Writes results/sweep.json  {"seeds": [...], "const": {eps: {seed: metrics}}, "ppo": {seed: metrics}}
(PPO metrics are copied from results/metrics.json if present.)
"""
from __future__ import annotations

import argparse
import json
import os

import torch

import burgers_pinn as bp
import trainers as tr
from run_experiments import RESULTS, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
    ap.add_argument("--epochs", type=int, default=10000)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "sweep.json")
    S = json.load(open(path)) if os.path.exists(path) else {"const": {}}
    S["seeds"] = args.seeds
    for e in args.eps:
        for s in args.seeds:
            key = f"{e:g}"
            if str(s) in S["const"].get(key, {}):
                continue
            r = tr.train_fixed_eps(bp.make_training_data(s), tr.PINNConfig(epochs=args.epochs, seed=s), e, verbose=False)
            _, m = evaluate(r)
            m.pop("slices", None)
            S["const"].setdefault(key, {})[str(s)] = m
            json.dump(S, open(path, "w"), indent=1)
            print(f"eps={e:g} seed={s}: relL2 {m['rel_l2']:.4f} width {m['width_mean']:.4f} "
                  f"overshoot {m['overshoot_max']:.3f}", flush=True)
            torch.cuda.empty_cache()
    mp = os.path.join(RESULTS, "metrics.json")
    if os.path.exists(mp):
        M = json.load(open(mp))
        S["ppo"] = {str(s): M[f"ppo_seed{s}"] for s in args.seeds if f"ppo_seed{s}" in M}
        for v in S["ppo"].values():
            v.pop("slices", None)
            v.pop("meta", None)
    json.dump(S, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
