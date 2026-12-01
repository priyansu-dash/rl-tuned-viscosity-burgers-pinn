"""
ablation_ppo.py
===============

PPO hyper-parameter ablation (sparsity weight beta, PPO update interval M,
initial exploration noise) on one seed. Each argument is a comma-separated
list of overrides of ``PPOConfig`` / ``StaggerConfig`` fields:

    python ablation_ppo.py beta=20 beta=50 beta=100 beta=200 \
        beta=50,M=4 beta=100,M=4 beta=200,M=4 beta=50,init_log_std=-1.5

Appends to results/ppo_ablation.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import burgers_pinn as bp
import trainers as tr
from ppo_viscosity import PPOConfig
from run_experiments import RESULTS, evaluate


def run(spec: str, seed: int = 0, epochs: int = 10000):
    kv = dict(p.split("=") for p in spec.split(",")) if spec else {}
    st_kw = {k: int(kv.pop(k)) for k in list(kv) if k in ("K", "M")}
    pc = PPOConfig(**{k: type(getattr(PPOConfig, k))(v) for k, v in kv.items()})
    r = tr.train_ppo(bp.make_training_data(seed), tr.PINNConfig(epochs=epochs, seed=seed), pc,
                     tr.StaggerConfig(**st_kw), verbose=False)
    _, m = evaluate(r)
    m.pop("slices", None)
    Xf, e = r["X_f"], r["eps_field_final"]
    d = np.abs(Xf[:, 0] - bp.SHOCK_SPEED * Xf[:, 1])
    m.update(eps_shock=float(e[d < 0.02].mean()), eps_far=float(e[d > 0.1].mean()),
             entropy_final=float(r["rl"]["entropy"][-1]), spec=spec, seed=seed)
    return m


def main():
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "ppo_ablation.json")
    for spec in sys.argv[1:]:
        m = run(spec)
        A = json.load(open(path)) if os.path.exists(path) else {}
        A[spec] = m
        json.dump(A, open(path, "w"), indent=1, default=float)
        print(f"{spec:32s} relL2 {m['rel_l2']:.4f} width {m['width_mean']:.4f} eps_shock {m['eps_shock']:.2e} "
              f"eps_far {m['eps_far']:.2e}", flush=True)


if __name__ == "__main__":
    main()
