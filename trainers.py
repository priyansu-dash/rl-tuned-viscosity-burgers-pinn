"""
trainers.py
===========

Training loops for every method compared in the paper. All methods share the
same PINN architecture, training data, optimiser and epoch budget.

* ``train_fixed_eps``   eps = 0 (standard PINN) or eps = const (global AV)
* ``train_learned_nu``  baseline notebook method: viscosity network nu_phi with
                        penalty 100 <nu^4> (PDE viscosity nu^2)
* ``train_ppo``         proposed staggered PINN / PPO scheme
* ``replicate_notebook`` bit-for-bit re-run of the original notebook cell
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

import burgers_pinn as bp
from ppo_viscosity import ActorCritic, PPOConfig, RolloutBuffer, compute_reward, ppo_update, raw_state


@dataclass
class PINNConfig:
    layers: tuple = (2, 20, 20, 20, 20, 1)
    epochs: int = 10000
    lr: float = 1e-3
    w_ic: float = 1.0
    w_bc: float = 1.0
    w_pde: float = 1.0
    log_every: int = 100
    seed: int = 0


def _losses(model, data: bp.TrainingData, eps):
    mse = torch.nn.functional.mse_loss
    l_ic = mse(model(data.X_ic), data.U_ic)
    l_bc = mse(model(data.X_bc), data.U_bc)
    _, _, _, _, R = bp.pde_terms(model, data.X_f, eps, create_graph=True)
    l_pde = (R ** 2).mean()
    return l_ic, l_bc, l_pde


def _setup(cfg: PINNConfig, model_cls=bp.PINN, **kw):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = model_cls(cfg.layers, **kw).to(bp.DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    x, t, XT = bp.eval_grid()
    u_exact = bp.exact_entropy(XT[:, 0], XT[:, 1])
    return model, opt, XT, u_exact


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# --------------------------------------------------------------------------- #
def train_fixed_eps(data: bp.TrainingData, cfg: PINNConfig, eps: float = 0.0, verbose=True):
    model, opt, XT, u_exact = _setup(cfg)
    hist = bp.History()
    _sync()
    t0 = time.perf_counter()
    for ep in range(cfg.epochs + 1):
        l_ic, l_bc, l_pde = _losses(model, data, eps)
        if ep % cfg.log_every == 0:
            bp.log_progress(hist, model, data, ep, l_pde.item(), l_ic.item(), l_bc.item(), t0, XT, u_exact)
            if verbose and ep % (cfg.log_every * 20) == 0:
                print(f"  [eps={eps:g}] ep {ep:6d}  L_pde {l_pde.item():.3e}  L_ic {l_ic.item():.3e}  "
                      f"L_bc {l_bc.item():.3e}  relL2 {hist.rel_l2[-1]:.4f}", flush=True)
        if ep == cfg.epochs:
            break
        opt.zero_grad(set_to_none=True)
        (cfg.w_ic * l_ic + cfg.w_bc * l_bc + cfg.w_pde * l_pde).backward()
        opt.step()
    _sync()
    return dict(model=model, history=hist.as_dict(), train_time=time.perf_counter() - t0,
                eps_fn=(lambda xt, e=eps: e), meta=dict(method="const", eps=eps, cfg=asdict(cfg)))


# --------------------------------------------------------------------------- #
def train_learned_nu(data: bp.TrainingData, cfg: PINNConfig, w_nu: float = 100.0, verbose=True):
    model, opt, XT, u_exact = _setup(cfg, bp.LearnedViscosityPINN)
    hist = bp.History()
    _sync()
    t0 = time.perf_counter()
    for ep in range(cfg.epochs + 1):
        mse = torch.nn.functional.mse_loss
        l_ic = mse(model(data.X_ic), data.U_ic)
        l_bc = mse(model(data.X_bc), data.U_bc)
        _, _, _, _, R = bp.pde_terms(model, data.X_f, model.viscosity, create_graph=True)
        l_pde = (R ** 2).mean()
        l_nu = (model.viscosity(data.X_f) ** 2).mean()  # = MSE(nu^2, 0) as in the notebook
        if ep % cfg.log_every == 0:
            bp.log_progress(hist, model, data, ep, l_pde.item(), l_ic.item(), l_bc.item(), t0, XT, u_exact)
            if verbose and ep % (cfg.log_every * 20) == 0:
                print(f"  [learned-nu] ep {ep:6d}  L_pde {l_pde.item():.3e}  L_ic {l_ic.item():.3e}  "
                      f"L_nu {l_nu.item():.3e}  relL2 {hist.rel_l2[-1]:.4f}", flush=True)
        if ep == cfg.epochs:
            break
        opt.zero_grad(set_to_none=True)
        (cfg.w_ic * l_ic + cfg.w_bc * l_bc + cfg.w_pde * l_pde + w_nu * l_nu).backward()
        opt.step()
    _sync()
    return dict(model=model, history=hist.as_dict(), train_time=time.perf_counter() - t0,
                eps_fn=model.viscosity, meta=dict(method="learned_nu", w_nu=w_nu, cfg=asdict(cfg)))


# --------------------------------------------------------------------------- #
@dataclass
class StaggerConfig:
    K: int = 25            # PINN epochs per outer step
    M: int = 8             # outer steps per PPO update (rollout horizon)
    snapshot_every: int = 40


def train_ppo(data: bp.TrainingData, cfg: PINNConfig, ppo_cfg: PPOConfig | None = None,
              st: StaggerConfig | None = None, verbose=True):
    """
    Staggered PINN / PPO training (Algorithm 1 of the paper).

    outer step k:
      1. PINN phase: K Adam epochs on L_ic + L_bc + L_pde(eps_field) with the
         actor frozen and eps_field detached.
      2. Evaluate R_k, u_x, u_xx at X_f (no graph) -> state S_k; if k > 1 the
         reward of the previous action is computed and the transition
         (S_{k-1}, a_{k-1}, logp_{k-1}, r_{k-1}, V_{k-1}) is stored.
      3. Sample a_k ~ pi(.|S_k)  ->  eps_field = clamp(softplus(a_k) eps_scale).
      4. Every M stored transitions: GAE + clipped-PPO update, clear buffer.
    """
    ppo_cfg = ppo_cfg or PPOConfig()
    st = st or StaggerConfig()
    model, opt, XT, u_exact = _setup(cfg)
    ac = ActorCritic(ppo_cfg).to(bp.DEVICE)
    ac_opt = torch.optim.Adam(ac.parameters(), lr=ppo_cfg.lr, eps=1e-5)
    n_f = data.X_f.shape[0]
    buf = RolloutBuffer(st.M, n_f, 4, bp.DEVICE)

    eps_field = torch.full((n_f, 1), ppo_cfg.eps_init, device=bp.DEVICE)
    hist = bp.History()
    rl = {k: [] for k in ["outer", "epoch", "reward", "reward_resid", "reward_sparse", "reward_comp",
                          "entropy", "eps_mean", "eps_median", "eps_p95", "eps_max", "log_std"]}
    upd = {k: [] for k in ["outer", "pi_loss", "v_loss", "entropy", "approx_kl", "clip_frac", "mean_return"]}
    snaps = {"outer": [], "eps": [], "R": []}
    prev = None  # (s, a, logp, v, eps, R)
    n_outer = cfg.epochs // st.K
    ep = 0
    _sync()
    t0 = time.perf_counter()
    for k in range(1, n_outer + 1):
        # ---- 1. PINN phase (actor frozen, eps detached) ---------------------
        for _ in range(st.K):
            l_ic, l_bc, l_pde = _losses(model, data, eps_field)
            if ep % cfg.log_every == 0:
                bp.log_progress(hist, model, data, ep, l_pde.item(), l_ic.item(), l_bc.item(), t0, XT, u_exact)
            opt.zero_grad(set_to_none=True)
            (cfg.w_ic * l_ic + cfg.w_bc * l_bc + cfg.w_pde * l_pde).backward()
            opt.step()
            ep += 1

        # ---- 2. state & reward ---------------------------------------------
        _, u_x, _, u_xx, R = bp.pde_terms(model, data.X_f, eps_field, create_graph=False)
        s_raw = raw_state(R, u_x, u_xx, eps_field)
        if prev is not None:
            s_p, a_p, lp_p, v_p, eps_p, R_p = prev
            r = compute_reward(ppo_cfg, R_p, R, eps_p, u_x)
            buf.add(s_p, a_p, lp_p, v_p, r)
            with torch.no_grad():
                r_res = ppo_cfg.alpha * (torch.log(R_p.abs() + 1e-8) - torch.log(R.abs() + 1e-8))
                rl["outer"].append(k)
                rl["epoch"].append(ep)
                rl["reward"].append(r.mean().item())
                rl["reward_resid"].append(r_res.mean().item())
                rl["reward_sparse"].append((-ppo_cfg.beta * eps_p).mean().item())
                rl["reward_comp"].append((-ppo_cfg.gamma_c * torch.relu(u_x) * eps_p).mean().item())

        # ---- 3. action sampling -> new eps field ----------------------------
        s, a, logp, v, eps_new, ent = ac.act(s_raw)
        with torch.no_grad():
            rl.setdefault("_ent_all", []).append(ent.item())
            if prev is not None:
                rl["entropy"].append(ent.item())
                rl["eps_mean"].append(eps_new.mean().item())
                rl["eps_median"].append(eps_new.median().item())
                rl["eps_p95"].append(torch.quantile(eps_new.ravel(), 0.95).item())
                rl["eps_max"].append(eps_new.max().item())
                rl["log_std"].append(ac.dist(s).scale.log().mean().item())
        if k % st.snapshot_every == 0 or k == 1:
            snaps["outer"].append(k)
            snaps["eps"].append(eps_new.cpu().numpy().ravel())
            snaps["R"].append(R.abs().cpu().numpy().ravel())

        # ---- 4. PPO update every M transitions ------------------------------
        if buf.full:
            stats = ppo_update(ac, ac_opt, buf, last_value=v)
            buf.clear()
            upd["outer"].append(k)
            for key in upd:
                if key != "outer":
                    upd[key].append(stats[key])
            if verbose and len(upd["outer"]) % 10 == 0:
                print(f"  [ppo] outer {k:4d} ep {ep:6d}  L_pde {l_pde.item():.3e}  relL2 {hist.rel_l2[-1]:.4f}  "
                      f"r {np.mean(rl['reward'][-st.M:]):+.4f}  eps mean {rl['eps_mean'][-1]:.2e} "
                      f"p95 {rl['eps_p95'][-1]:.2e}  H {stats['entropy']:.3f}  kl {stats['approx_kl']:.4f}", flush=True)

        prev = (s, a, logp, v, eps_new, R)
        eps_field = eps_new

    # final log point with the last field
    l_ic, l_bc, l_pde = _losses(model, data, eps_field)
    bp.log_progress(hist, model, data, ep, l_pde.item(), l_ic.item(), l_bc.item(), t0, XT, u_exact)
    _sync()
    train_time = time.perf_counter() - t0
    rl.pop("_ent_all", None)

    def eps_fn_policy(xt_batch, _ac=ac, _model=model, _eps_ref=eps_field):
        """Deterministic policy viscosity at arbitrary points. eps_prev is not
        known off the collocation set, so it is set by a 3-step fixed-point
        iteration eps <- pi(S(eps)) starting from the median training field."""
        with torch.no_grad():
            e = torch.full((xt_batch.shape[0], 1), _eps_ref.median().item(), device=xt_batch.device)
        for _ in range(3):
            _, ux, _, uxx, Rr = bp.pde_terms(_model, xt_batch, e, create_graph=False)
            e = _ac.eps_from_raw_state(raw_state(Rr, ux, uxx, e))
        return e

    return dict(model=model, actor_critic=ac, history=hist.as_dict(), train_time=train_time,
                eps_field_final=eps_field.cpu().numpy().ravel(), X_f=data.X_f.cpu().numpy(),
                rl={k: np.asarray(v) for k, v in rl.items()}, ppo_updates={k: np.asarray(v) for k, v in upd.items()},
                snapshots={k: np.asarray(v) for k, v in snaps.items()}, eps_fn=eps_fn_policy,
                meta=dict(method="ppo", cfg=asdict(cfg), ppo_cfg=asdict(ppo_cfg), stagger=asdict(st)))


# --------------------------------------------------------------------------- #
def replicate_notebook(steps: int = 10000):
    """Re-run the original notebook cell verbatim-equivalently (seed 1234, IC
    data only, N_u = 100 from the 256-point grid, AdaptivePINN, Adam 1e-3) and
    return its prediction on the 256 x 100 grid, for comparison against the
    stored ``burg_con_pinn.dat``."""
    torch.manual_seed(1234)
    np.random.seed(1234)
    x = np.linspace(-1, 1, 256)[:, None]
    t = np.linspace(0, bp.T_F, 100)[:, None]
    X, T = np.meshgrid(x, t)
    X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
    u_ic = np.where(X_star[:, 1] == 0.0, np.where(X_star[:, 0] < 0, 1.0, 0.0), np.nan)
    u_star = np.nan_to_num(u_ic, nan=0.0)[:, None]
    t0_idx = np.where(X_star[:, 1] == 0.0)[0]
    idx_u = np.random.choice(t0_idx, 100, replace=False)
    # LHS exactly as in the notebook (global np.random state)
    n, d = 10000, 2
    smp = np.zeros((n, d))
    for j in range(d):
        smp[:, j] = (np.random.permutation(n) + np.random.uniform(size=n)) / n
    X_f_np = bp.LB + (bp.UB - bp.LB) * smp

    dev = bp.DEVICE
    X_u = torch.tensor(X_star[idx_u], dtype=torch.float32, device=dev)
    U_u = torch.tensor(u_star[idx_u], dtype=torch.float32, device=dev)
    X_f = torch.tensor(X_f_np, dtype=torch.float32, device=dev)
    # same construction order as the notebook: vis_net is built inside AdaptivePINN
    # *after* u_net, and xavier init of u_net happens after vis_net creation.
    model = _NotebookAdaptivePINN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    _sync()
    t0 = time.perf_counter()
    for i in range(steps):
        opt.zero_grad()
        xf = X_f.clone().requires_grad_(True)
        u_f = model(xf)
        g = torch.autograd.grad(u_f, xf, torch.ones_like(u_f), create_graph=True)[0]
        u_x, u_t = g[:, 0:1], g[:, 1:2]
        f_x = torch.autograd.grad(0.5 * u_f ** 2, xf, torch.ones_like(u_f), create_graph=True)[0][:, 0:1]
        u_xx = torch.autograd.grad(u_x, xf, torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
        nu = model.vis(xf)
        f = u_t + f_x - nu ** 2 * u_xx
        loss = ((model(X_u) - U_u) ** 2).mean() + (f ** 2).mean() + 100 * (nu ** 4).mean()
        loss.backward()
        opt.step()
        if i % 100 == 0:
            losses.append((i, loss.item()))
    _sync()
    wall = time.perf_counter() - t0
    with torch.no_grad():
        Xt = torch.tensor(X_star, dtype=torch.float32, device=dev)
        u = model(Xt).cpu().numpy().reshape(len(t), len(x))
        nu2 = (model.vis(Xt) ** 2).cpu().numpy().reshape(len(t), len(x))
    return dict(x=x.ravel(), t=t.ravel(), u=u, eps=nu2, losses=np.array(losses), train_time=wall)


class _NotebookAdaptivePINN(torch.nn.Module):
    """Module/initialisation order identical to the notebook's AdaptivePINN."""

    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.lb = torch.tensor(bp.LB, dtype=torch.float32, device=bp.DEVICE)
        self.ub = torch.tensor(bp.UB, dtype=torch.float32, device=bp.DEVICE)
        ul, vl = [2, 20, 20, 20, 20, 1], [2, 20, 20, 20, 1]
        self.u_net = nn.Sequential(*[m for i in range(len(ul) - 2) for m in (nn.Linear(ul[i], ul[i + 1]), nn.Tanh())]
                                   + [nn.Linear(ul[-2], ul[-1])])
        self.v_model = nn.Sequential(*[m for i in range(len(vl) - 2) for m in (nn.Linear(vl[i], vl[i + 1]), nn.Tanh())]
                                     + [nn.Linear(vl[-2], vl[-1]), nn.Softplus()])
        for m in self.v_model:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        for m in self.u_net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.u_net((x - self.lb) / (self.ub - self.lb))

    def vis(self, x):
        return self.v_model((x - self.lb) / (self.ub - self.lb))
