"""
run_experiments.py
==================

Runs every method for one or more seeds and stores everything needed by
``make_figures.py`` in ``results/``:

    results/<method>_seed<k>.npz   fields on the 256x100 grid, fine-x shock
                                   profiles, histories, PPO diagnostics
    results/<method>_seed<k>.pt    PINN (+ actor-critic) state dicts
    results/notebook_replication.npz
    results/metrics.json           per-run scalar metrics

Usage
-----
    python run_experiments.py                     # 3 seeds, all methods
    python run_experiments.py --seeds 0 --methods ppo const
    python run_experiments.py --epochs 2000 --seeds 0   # quick smoke test
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

import burgers_pinn as bp
import trainers as tr
from ppo_viscosity import PPOConfig

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

# Time slices t / T_f = 0.25, 0.50, 0.75 (and the final time)
SLICE_T = (0.25 * bp.T_F, 0.50 * bp.T_F, 0.75 * bp.T_F, bp.T_F)
X_FINE = np.linspace(bp.X_MIN, bp.X_MAX, 4001)

CONST_EPS = 0.01        # global artificial viscosity of the "constant AV" PINN
METHODS = ("vanilla", "const", "learned_nu", "ppo")
LABELS = {
    "vanilla": r"Standard PINN ($\epsilon=0$)",
    "const": rf"Constant-AV PINN ($\epsilon={CONST_EPS:g}$)",
    "learned_nu": r"Learned-$\nu$ PINN (baseline)",
    "ppo": r"PPO-AV PINN (proposed)",
}


def eps_on(r, XT: np.ndarray, batch: int = 32768) -> np.ndarray:
    """Viscosity used by method r on arbitrary points (detached numpy)."""
    fn = r["eps_fn"]
    out = []
    for i in range(0, len(XT), batch):
        xt = torch.tensor(XT[i:i + batch], dtype=torch.float32, device=bp.DEVICE)
        e = fn(xt)
        if not torch.is_tensor(e):
            e = torch.full((len(xt), 1), float(e), device=bp.DEVICE)
        out.append(e.detach().reshape(-1, 1))
    return torch.cat(out).cpu().numpy().ravel()


def evaluate(r) -> dict:
    """Fields on the evaluation grid + fine profiles + scalar metrics."""
    x, t, XT = bp.eval_grid()
    nt, nx = len(t), len(x)
    U = bp.predict(r["model"], XT).reshape(nt, nx)
    E = eps_on(r, XT)
    res = bp.residual_on(r["model"], XT, torch.tensor(E[:, None], dtype=torch.float32, device=bp.DEVICE))
    res0 = bp.residual_on(r["model"], XT, 0.0)
    prof, eprof = [], []
    for ts in SLICE_T:
        P = np.stack([X_FINE, np.full_like(X_FINE, ts)], 1)
        prof.append(bp.predict(r["model"], P))
        eprof.append(eps_on(r, P))
    prof, eprof = np.array(prof), np.array(eprof)

    m = bp.field_metrics(x, t, U)
    sm = [bp.shock_metrics(X_FINE, p, ts) for p, ts in zip(prof, SLICE_T)]
    m.update(
        width_mean=float(np.nanmean([s["width"] for s in sm])),
        width_final=sm[-1]["width"],
        pos_err_mean=float(np.nanmean([abs(s["position"] - bp.SHOCK_SPEED * ts) for s, ts in zip(sm, SLICE_T)])),
        overshoot_max=float(max(s["overshoot"] for s in sm)),
        undershoot_max=float(max(s["undershoot"] for s in sm)),
        tv_excess=float(np.mean([np.abs(np.diff(p)).sum() - (bp.U_L - bp.U_R) for p in prof])),
        eps_mean=float(E.mean()),
        resid_rms=float(np.sqrt((res["R"] ** 2).mean())),
        resid_inviscid_rms=float(np.sqrt((res0["R"] ** 2).mean())),
        train_time=float(r["train_time"]),
        slices=[dict(t=float(ts), **s) for s, ts in zip(sm, SLICE_T)],
    )
    fields = dict(x=x, t=t, U=U, EPS=E.reshape(nt, nx), RES=np.abs(res["R"]).reshape(nt, nx),
                  RES0=np.abs(res0["R"]).reshape(nt, nx), x_fine=X_FINE, slice_t=np.array(SLICE_T),
                  profiles=prof, eps_profiles=eprof)
    return fields, m


def run_method(method: str, seed: int, epochs: int, verbose: bool):
    data = bp.make_training_data(seed)
    cfg = tr.PINNConfig(epochs=epochs, seed=seed)
    if method == "vanilla":
        r = tr.train_fixed_eps(data, cfg, 0.0, verbose)
    elif method == "const":
        r = tr.train_fixed_eps(data, cfg, CONST_EPS, verbose)
    elif method == "learned_nu":
        r = tr.train_learned_nu(data, cfg, verbose=verbose)
    elif method == "ppo":
        r = tr.train_ppo(data, cfg, PPOConfig(), verbose=verbose)
    else:
        raise ValueError(method)
    fields, metrics = evaluate(r)
    payload = dict(fields)
    payload.update({f"hist_{k}": v for k, v in r["history"].items()})
    if method == "ppo":
        payload.update({f"rl_{k}": v for k, v in r["rl"].items()})
        payload.update({f"upd_{k}": v for k, v in r["ppo_updates"].items()})
        payload.update({f"snap_{k}": v for k, v in r["snapshots"].items()})
        payload["X_f"] = r["X_f"]
        payload["eps_field_final"] = r["eps_field_final"]
    tag = f"{method}_seed{seed}"
    np.savez_compressed(os.path.join(RESULTS, tag + ".npz"), **payload)
    state = {"pinn": r["model"].state_dict()}
    if "actor_critic" in r:
        state["actor_critic"] = r["actor_critic"].state_dict()
    torch.save(state, os.path.join(RESULTS, tag + ".pt"))
    metrics["meta"] = r["meta"]
    return metrics


def merge_metrics():
    """Collect every per-run metrics file into results/metrics.json (safe when
    several driver processes run different seeds in parallel)."""
    import glob
    allm = {}
    for p in sorted(glob.glob(os.path.join(RESULTS, "*_seed*_metrics.json"))):
        allm[os.path.basename(p)[: -len("_metrics.json")]] = json.load(open(p))
    tmp = os.path.join(RESULTS, f".metrics.{os.getpid()}.tmp")
    json.dump(allm, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, os.path.join(RESULTS, "metrics.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--epochs", type=int, default=10000)
    ap.add_argument("--skip-replication", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    if not args.skip_replication:
        print("== Replicating baseline notebook", flush=True)
        rep = tr.replicate_notebook(steps=args.epochs)
        np.savez_compressed(os.path.join(RESULTS, "notebook_replication.npz"), **rep)
        print(f"   done in {rep['train_time']:.1f}s, final loss {rep['losses'][-1, 1]:.3e}", flush=True)

    for seed in args.seeds:
        for method in args.methods:
            print(f"== {method}  seed {seed}", flush=True)
            t0 = time.time()
            m = run_method(method, seed, args.epochs, not args.quiet)
            json.dump(m, open(os.path.join(RESULTS, f"{method}_seed{seed}_metrics.json"), "w"), indent=1, default=float)
            merge_metrics()
            print(f"   relL2 {m['rel_l2']:.4f}  Linf(shock) {m['linf_shock']:.3f}  width {m['width_mean']:.4f}  "
                  f"overshoot {m['overshoot_max']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
