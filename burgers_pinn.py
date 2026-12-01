"""
burgers_pinn.py
===============

Problem definition, reference solutions and PINN machinery for the 1D inviscid
Burgers' Riemann problem used in ``S8_burg_conserve_PINN_V.ipynb``:

    u_t + (u^2 / 2)_x = 0,      x in [-1, 1],  t in [0, T_f],  T_f = 0.2
    u(x, 0) = 1  (x < 0),   0  (x > 0)

The entropy solution is a single right-moving shock with Rankine-Hugoniot speed
s = (u_L + u_R) / 2 = 1/2.

Contents
--------
* Reference solutions: exact entropy solution, exact Cole-Hopf solution of the
  *viscous* Riemann problem, and first-order finite-volume solvers (Godunov and
  local Lax-Friedrichs / Rusanov).
* ``PINN``: tanh MLP u_theta(x, t) with input normalisation.
* ``pde_terms``: autograd derivatives and the artificial-viscosity residual
      R = u_t + u u_x - eps(x, t) * u_xx
  where ``eps`` may be a scalar, or a *detached* tensor field of shape (N_f, 1).
* Sampling of initial-condition, boundary and collocation points.
* Metrics (relative L2, L_inf near the shock, overshoot, 10-90 shock width).

The original notebook is left untouched; everything here is imported by
``run_experiments.py`` and ``Burgers_PINN_PPO.ipynb``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from scipy.special import expit, log_ndtr

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------------------------------- #
# Problem constants (identical to the baseline notebook)
# --------------------------------------------------------------------------- #
X_MIN, X_MAX = -1.0, 1.0
T_MIN, T_F = 0.0, 0.2
U_L, U_R = 1.0, 0.0
SHOCK_SPEED = 0.5 * (U_L + U_R)  # Rankine-Hugoniot
LB = np.array([X_MIN, T_MIN])
UB = np.array([X_MAX, T_F])

# Evaluation grid of the baseline notebook: 256 x 100
NX_EVAL, NT_EVAL = 256, 100


def eval_grid(nx: int = NX_EVAL, nt: int = NT_EVAL):
    """Return x (nx,), t (nt,), and flattened (nt*nx, 2) array, t-major."""
    x = np.linspace(X_MIN, X_MAX, nx)
    t = np.linspace(T_MIN, T_F, nt)
    X, T = np.meshgrid(x, t)
    XT = np.stack([X.ravel(), T.ravel()], axis=1)
    return x, t, XT


# --------------------------------------------------------------------------- #
# Reference solutions
# --------------------------------------------------------------------------- #
def exact_entropy(x, t):
    """Exact entropy (weak) solution: a shock located at x_s = s t."""
    x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
    return np.where(x < SHOCK_SPEED * t, U_L, U_R).astype(float)


def _log_erfc(z):
    # erfc(z) = 2 Phi(-sqrt(2) z); log_ndtr is accurate in both tails.
    return np.log(2.0) + log_ndtr(-np.sqrt(2.0) * z)


def cole_hopf(x, t, nu):
    """
    Exact solution of u_t + u u_x = nu u_xx with u(x,0) = 1 (x<0), 0 (x>0).

    Cole-Hopf: u = -2 nu phi_x / phi with phi solving the heat equation. For this
    data one obtains u = A / (A + B) with
        A = exp(-(2x - t) / (4 nu)) erfc((x - t) / sqrt(4 nu t)),
        B = erfc(-x / sqrt(4 nu t)),
    evaluated here in log-space for numerical robustness at small nu.
    """
    x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
    out = np.empty_like(x)
    t0 = t <= 0.0
    out[t0] = np.where(x[t0] < 0.0, U_L, U_R)
    xs, ts = x[~t0], t[~t0]
    s = np.sqrt(4.0 * nu * ts)
    log_b_over_a = _log_erfc(-xs / s) - _log_erfc((xs - ts) / s) + (2.0 * xs - ts) / (4.0 * nu)
    out[~t0] = expit(-log_b_over_a)
    return out


def fv_solve(nx: int, t_out, scheme: str = "godunov", cfl: float = 0.5):
    """
    First-order conservative finite-volume solver on [-1, 1] with transmissive
    boundaries. Returns cell centres xc (nx,) and U (len(t_out), nx).

    scheme = "godunov": exact Riemann flux for the convex flux f(u) = u^2/2,
                        F = max(f(max(uL, 0)), f(min(uR, 0))).
    scheme = "llf":     local Lax-Friedrichs (Rusanov) flux.
    """
    t_out = np.atleast_1d(np.asarray(t_out, float))
    dx = (X_MAX - X_MIN) / nx
    xc = X_MIN + (np.arange(nx) + 0.5) * dx
    u = exact_entropy(xc, 0.0)
    f = lambda v: 0.5 * v * v

    def flux(ul, ur):
        if scheme == "godunov":
            return np.maximum(f(np.maximum(ul, 0.0)), f(np.minimum(ur, 0.0)))
        if scheme == "llf":
            a = np.maximum(np.abs(ul), np.abs(ur))
            return 0.5 * (f(ul) + f(ur)) - 0.5 * a * (ur - ul)
        raise ValueError(scheme)

    out = np.empty((len(t_out), nx))
    t, k = 0.0, 0
    while k < len(t_out) and t_out[k] <= 0.0:
        out[k] = u
        k += 1
    while k < len(t_out):
        amax = max(np.abs(u).max(), 1e-12)
        dt = min(cfl * dx / amax, t_out[k] - t)
        ue = np.concatenate([[u[0]], u, [u[-1]]])  # transmissive ghost cells
        F = flux(ue[:-1], ue[1:])
        u = u - dt / dx * (F[1:] - F[:-1])
        t += dt
        while k < len(t_out) and t >= t_out[k] - 1e-14:
            out[k] = u
            k += 1
    return xc, out


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
def lhs_sample(n, lb, ub, rng):
    """Latin hypercube sample (same construction as the baseline notebook)."""
    d = len(lb)
    s = np.zeros((n, d))
    for j in range(d):
        s[:, j] = (rng.permutation(n) + rng.uniform(size=n)) / n
    return lb + (ub - lb) * s


@dataclass
class TrainingData:
    X_ic: torch.Tensor
    U_ic: torch.Tensor
    X_bc: torch.Tensor
    U_bc: torch.Tensor
    X_f: torch.Tensor


def make_training_data(seed: int, n_ic: int = 200, n_bc: int = 100, n_f: int = 10000) -> TrainingData:
    """IC points at t=0, Dirichlet BC points at x=+-1 (waves never reach the
    boundaries for t <= T_f, so u(-1,t)=1, u(1,t)=0 are exact), and LHS
    collocation points in the interior."""
    rng = np.random.default_rng(seed)
    # IC points at cell midpoints of a uniform partition: symmetric about the
    # jump, so the initial discontinuity is located exactly at x = 0. (With
    # random IC points the PINN places the jump at the midpoint of the gap
    # between the two IC points that straddle x = 0, i.e. an O(2/n_ic) shift.)
    h_ic = (X_MAX - X_MIN) / n_ic
    x_ic = X_MIN + (np.arange(n_ic) + 0.5) * h_ic
    X_ic = np.stack([x_ic, np.zeros(n_ic)], 1)
    U_ic = exact_entropy(x_ic, 0.0)[:, None]
    t_bc = rng.uniform(T_MIN, T_F, size=n_bc)
    x_bc = np.where(np.arange(n_bc) % 2 == 0, X_MIN, X_MAX)
    X_bc = np.stack([x_bc, t_bc], 1)
    U_bc = np.where(x_bc < 0, U_L, U_R)[:, None]
    X_f = lhs_sample(n_f, LB, UB, rng)
    tt = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
    return TrainingData(tt(X_ic), tt(U_ic), tt(X_bc), tt(U_bc), tt(X_f))


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
def mlp(layers, act=nn.Tanh, out_act=None):
    mods = []
    for i in range(len(layers) - 2):
        mods += [nn.Linear(layers[i], layers[i + 1]), act()]
    mods.append(nn.Linear(layers[-2], layers[-1]))
    if out_act is not None:
        mods.append(out_act())
    net = nn.Sequential(*mods)
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return net


class PINN(nn.Module):
    """u_theta(x, t): tanh MLP with inputs mapped to [0, 1] (as in the notebook)."""

    def __init__(self, layers=(2, 20, 20, 20, 20, 1)):
        super().__init__()
        self.register_buffer("lb", torch.tensor(LB, dtype=torch.float32))
        self.register_buffer("ub", torch.tensor(UB, dtype=torch.float32))
        self.net = mlp(list(layers))

    def forward(self, xt):
        return self.net((xt - self.lb) / (self.ub - self.lb))


class LearnedViscosityPINN(PINN):
    """Faithful re-implementation of the notebook's ``AdaptivePINN``: a second
    softplus network nu_phi(x, t) with PDE viscosity nu^2 and penalty 100 <nu^4>."""

    def __init__(self, layers=(2, 20, 20, 20, 20, 1), vis_layers=(2, 20, 20, 20, 1)):
        super().__init__(layers)
        self.vis_net = mlp(list(vis_layers), out_act=nn.Softplus)

    def nu(self, xt):
        return self.vis_net((xt - self.lb) / (self.ub - self.lb))

    def viscosity(self, xt):
        """Effective PDE viscosity eps = nu^2."""
        return self.nu(xt) ** 2


# --------------------------------------------------------------------------- #
# PDE residual with a spatially varying artificial viscosity field
# --------------------------------------------------------------------------- #
def pde_terms(model: nn.Module, xt: torch.Tensor, eps, create_graph: bool = True):
    """
    Compute u, u_x, u_t, u_xx and the residual

        R = u_t + (u^2/2)_x - eps * u_xx

    ``eps`` is a python float, a tensor of shape (N, 1) (a viscosity *field*,
    one value per collocation point), or a callable eps(xt).  A tensor field
    is detached here so that gradients never flow from the PINN loss into
    whatever produced it (e.g. the PPO actor).  This is the locally linearised
    form of -(eps u_x)_x, i.e. the eps_x u_x term is dropped.

    With ``create_graph=False`` all returned tensors are detached (use for
    state construction / evaluation; frees the autograd graph immediately).
    """
    xt = xt.detach().requires_grad_(True)
    u = model(xt)
    ones = torch.ones_like(u)
    g = torch.autograd.grad(u, xt, ones, create_graph=True)[0]
    u_x, u_t = g[:, 0:1], g[:, 1:2]
    u_xx = torch.autograd.grad(u_x, xt, ones, create_graph=create_graph)[0][:, 0:1]
    if callable(eps):
        eps_v = eps(xt)
    elif torch.is_tensor(eps):
        eps_v = eps.detach()
        assert eps_v.shape == u.shape, f"eps field shape {tuple(eps_v.shape)} != {tuple(u.shape)}"
    else:
        eps_v = float(eps)
    R = u_t + u * u_x - eps_v * u_xx  # u u_x == (u^2/2)_x (conservative flux derivative)
    if not create_graph:
        u, u_x, u_t, u_xx, R = (v.detach() for v in (u, u_x, u_t, u_xx, R))
    return u, u_x, u_t, u_xx, R


@torch.no_grad()
def predict(model, XT: np.ndarray, batch: int = 65536) -> np.ndarray:
    xt = torch.tensor(XT, dtype=torch.float32, device=DEVICE)
    return torch.cat([model(xt[i:i + batch]) for i in range(0, len(xt), batch)]).cpu().numpy().ravel()


def residual_on(model, XT: np.ndarray, eps, batch: int = 32768):
    """Detached |R| (and u_x, u_xx) on an arbitrary point set (chunked)."""
    out = {"R": [], "u_x": [], "u_xx": []}
    xt_all = torch.tensor(XT, dtype=torch.float32, device=DEVICE)
    for i in range(0, len(xt_all), batch):
        xt = xt_all[i:i + batch]
        e = eps[i:i + batch] if torch.is_tensor(eps) else eps
        _, u_x, _, u_xx, R = pde_terms(model, xt, e, create_graph=False)
        out["R"].append(R)
        out["u_x"].append(u_x)
        out["u_xx"].append(u_xx)
    return {k: torch.cat(v).cpu().numpy().ravel() for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Training history container
# --------------------------------------------------------------------------- #
@dataclass
class History:
    epoch: list = field(default_factory=list)
    loss_pde: list = field(default_factory=list)
    loss_ic: list = field(default_factory=list)
    loss_bc: list = field(default_factory=list)
    loss_pde_inviscid: list = field(default_factory=list)  # <(u_t + u u_x)^2> on X_f
    rel_l2: list = field(default_factory=list)
    wall: list = field(default_factory=list)

    def as_dict(self):
        return {k: np.asarray(v) for k, v in self.__dict__.items()}


def log_progress(hist: History, model, data: TrainingData, epoch, lp, li, lb, t0, XT_eval, u_exact):
    _, _, _, _, R0 = pde_terms(model, data.X_f, 0.0, create_graph=False)
    hist.epoch.append(epoch)
    hist.loss_pde.append(lp)
    hist.loss_ic.append(li)
    hist.loss_bc.append(lb)
    hist.loss_pde_inviscid.append(float((R0 ** 2).mean()))
    u = predict(model, XT_eval)
    hist.rel_l2.append(float(np.linalg.norm(u - u_exact) / np.linalg.norm(u_exact)))
    hist.wall.append(time.perf_counter() - t0)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def shock_metrics(x: np.ndarray, u: np.ndarray, t: float, window: float = 0.3):
    """
    10-90 % shock width, shock position (u = 0.5 crossing) and overshoots for
    one time slice. Robust to oscillations: the width spans from the first
    point (from the left) where u < 0.9 to the last point (from the right)
    where u > 0.1, inside a window around the exact shock.
    """
    xs = SHOCK_SPEED * t
    m = np.abs(x - xs) <= window
    xw, uw = x[m], u[m]
    below = np.where(uw < U_R + 0.9 * (U_L - U_R))[0]
    above = np.where(uw > U_R + 0.1 * (U_L - U_R))[0]
    if len(below) == 0 or len(above) == 0:
        return dict(width=np.nan, position=np.nan, overshoot=np.nan, undershoot=np.nan)
    x_hi, x_lo = xw[below[0]], xw[above[-1]]
    width = max(x_lo - x_hi, 0.0) + (x[1] - x[0])  # >= one grid cell
    i = np.where(uw < 0.5)[0]
    if len(i) and i[0] > 0:
        j = i[0]
        position = xw[j - 1] + (0.5 - uw[j - 1]) * (xw[j] - xw[j - 1]) / (uw[j] - uw[j - 1])
    else:
        position = np.nan
    return dict(width=float(width), position=float(position),
                overshoot=float(max(u.max() - U_L, 0.0)), undershoot=float(max(U_R - u.min(), 0.0)))


def field_metrics(x, t, U, window: float = 0.1):
    """Error metrics of a (nt, nx) field against the exact entropy solution."""
    X, T = np.meshgrid(x, t)
    Ue = exact_entropy(X, T)
    err = U - Ue
    near = (np.abs(X - SHOCK_SPEED * T) <= window) & (T > 0)
    far = (np.abs(X - SHOCK_SPEED * T) > window) & (T > 0)
    return dict(
        rel_l2=float(np.linalg.norm(err) / np.linalg.norm(Ue)),
        linf_shock=float(np.abs(err[near]).max()),
        l1_shock=float(np.abs(err[near]).mean()),
        linf_smooth=float(np.abs(err[far]).max()),
    )
