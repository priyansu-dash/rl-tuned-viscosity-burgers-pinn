# PPO-regulated artificial viscosity for shock-capturing PINNs

Term-paper code for *High-Speed Aerodynamics*: a Proximal Policy Optimisation (PPO)
agent chooses a local artificial-viscosity field ε(x,t) for a physics-informed neural
network (PINN) solving the inviscid Burgers' Riemann problem.

```
u_t + (u²/2)_x = 0,   x ∈ [-1, 1],  t ∈ [0, 0.2],   u(x,0) = 1 (x<0), 0 (x>0)
exact entropy solution: a shock at x_s = t/2
```

## Layout

| path | purpose |
|---|---|
| `S8_burg_conserve_PINN_V.ipynb`, `burg_con_pinn.dat` | **original baseline** (unchanged): learned-viscosity PINN and its saved output |
| `Burgers_PINN_PPO.ipynb` | experimental notebook driving the modules below |
| `burgers_pinn.py` | problem, exact entropy + Cole–Hopf solutions, Godunov/LLF finite volumes, PINN, residual with an ε **field** `(N_f,1)`, metrics |
| `ppo_viscosity.py` | `ActorCritic`, `RunningMeanStd`, `RolloutBuffer` + GAE, clipped PPO update, reward |
| `trainers.py` | standard (ε=0), constant-AV, learned-ν (baseline), staggered PINN–PPO, notebook replication |
| `run_experiments.py` | all methods × seeds → `results/*.npz`, `results/metrics.json` |
| `sweep_const_eps.py` | constant-ε sensitivity sweep → `results/sweep.json` |
| `ablation_ppo.py` | PPO ablation (β, M, σ₀) → `results/ppo_ablation.json` |
| `make_figures.py` | figures in `figures/` (PDF + 300-dpi PNG), LaTeX tables |
| `paper/` | LaTeX manuscript (`main.tex`, `references.bib`, generated `*_table.tex`) |

## Reproduce

Environment: Python 3.12, PyTorch ≥ 2.1 (CUDA optional), NumPy, SciPy, Matplotlib.

### Option 1: Command-line scripts

```bash
python run_experiments.py --seeds 0 1 2          # ~5 min per seed on an RTX 4060 laptop GPU
python sweep_const_eps.py --seeds 0 1 2          # 18 constant-ε runs
python ablation_ppo.py beta=20 beta=50 beta=100 beta=200 beta=50,M=4 beta=100,M=4 beta=200,M=4 beta=50,init_log_std=-1.5
python timing_benchmark.py                       # wall-clock and GPU memory benchmark → results/timing.json
python make_figures.py                           # figures/ + paper/metrics_table.tex, paper/ablation_table.tex
cd paper && latexmk -pdf main.tex                # or: tectonic main.tex
```

Seed-parallel runs are safe (`run_experiments.py --seeds k` in separate processes):
every run writes its own `results/<method>_seed<k>_metrics.json`, merged into `metrics.json`.

### Option 2: Interactive notebook (`Burgers_PINN_PPO.ipynb`)

Running the cells of `Burgers_PINN_PPO.ipynb` in top-to-bottom order supports both quick inspection from cached results and full re-training from scratch:

1. **Reproduce plots, tables, and validation logs from cached `results/` (default, fast):**
   Leave `RUN_SINGLE = False` (Section 2) and `RUN_ALL = False` (Section 3) and execute all cells in order:
   * **Section 1** validates the benchmark by computing and logging $L^1$ errors and shock widths for the Cole–Hopf and Godunov finite-volume reference solvers.
   * **Section 4** runs `make_figures.py` to regenerate all publication figures (`figures/fig1_validation.png` through `fig8_const_sweep.png`) and LaTeX tables, displays the plots inline, and prints the summary metrics table from `results/metrics.json` alongside `figures/metrics_table.tex`.
2. **Train a single interactive PPO-PINN run (Section 2):**
   Set `RUN_SINGLE = True` to train one staggered PINN–PPO model (`seed=0`, $10^4$ epochs, ~2 min on an RTX 4060), print epoch logs and evaluation metrics, and plot the solution profiles $u(x,t)$ and learned artificial-viscosity profiles $\epsilon(x,t)$ inline.
3. **Recompute the full multi-seed training suite from scratch (Section 3):**
   Set `RUN_ALL = True` to execute `run_experiments.py --seeds 0 1 2 --quiet` and `sweep_const_eps.py` (~25 min total) before Section 4 regenerates all figures and tables. Remove `"--quiet"` in the cell if you want full per-epoch training logs printed during the multi-seed run. (Note: `ablation_ppo.py` and `timing_benchmark.py` are standalone CLI scripts; see Option 1 above if you also wish to recompute `results/ppo_ablation.json` or `results/timing.json`.)

## Implementation notes

* **ε field is detached.** `pde_terms(model, X_f, eps_field)` uses `eps_field.detach()`, so the
  PINN loss never back-propagates into the actor; all RL states, rewards and residuals are
  evaluated with `create_graph=False`. The rollout buffer is preallocated, `M × N_f` (≈2.6 MB).
  Peak GPU memory of a PPO-PINN run is ≈ 60 MiB (`results/timing.json`).
* **Viscous term.** `R = u_t + u u_x − ε u_xx` is the locally linearised form of
  `−(ε u_x)_x` (the `ε_x u_x` term is dropped because ε is a point field).
* **Initial-condition points** sit at cell midpoints of a uniform partition, which is symmetric
  about the jump. With random IC points the PINN puts the initial jump in the middle of the
  gap between the two samples that straddle `x = 0`, which shows up as a constant
  shock-position error of up to ~0.01.
* **State features** are log-compressed (`log10|R|`, `symlog(u_x)`, `log10|u_xx|`, `log10 ε_prev`)
  and then standardised with a running mean and variance, clipped to ±5.
