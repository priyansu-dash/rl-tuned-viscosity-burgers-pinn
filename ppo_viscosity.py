"""
ppo_viscosity.py
================

Continuous-action PPO (actor-critic) that regulates a local artificial
viscosity field eps(x_i, t_i) at the PINN collocation points.

MDP (one independent environment per collocation point, N_f in parallel):

* State  S_i = [ |R_i|, u_x,i, |u_xx,i|, eps_prev,i ]
  Heavy-tailed features are first compressed with a (signed) log transform
  and then standardised with running mean / variance (``RunningMeanStd``),
  then clipped to [-5, 5] so exploding PDE derivatives cannot destabilise the
  actor-critic weights.
* Action a_i ~ N(mu(S_i), sigma(S_i)^2) (state-dependent log-std), mapped to
      eps_i = clamp(softplus(a_i) * eps_scale, 0, eps_max).
* Reward
      r_i = alpha (log|R_prev,i| - log|R_curr,i|) - beta eps_i
            - gamma max(0, u_x,i) eps_i

All tensors that cross from the PINN autograd graph into the RL buffer are
detached, and the buffer only stores fixed-size (T, N_f, .) tensors that are
reused across rollouts, so VRAM use is O(M * N_f) and constant in time.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class PPOConfig:
    # action -> viscosity map
    eps_scale: float = 0.01
    eps_max: float = 0.1
    eps_init: float = 1e-4          # field used before the first action
    init_action_mean: float = 0.0   # bias of the actor mean head (softplus(0)*scale ~ 6.9e-3)
    init_log_std: float = -0.5
    log_std_min: float = -4.0
    log_std_max: float = 1.0
    # reward weights
    alpha: float = 1.0
    beta: float = 50.0             # chosen from {20, 50, 100, 200} on seed 0 (see ablation_ppo.py)
    gamma_c: float = 10.0           # compression-switch weight ("gamma" in the paper)
    # PPO
    hidden: int = 64
    lr: float = 3e-4
    gamma: float = 0.95             # discount
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    ppo_epochs: int = 4
    minibatch: int = 4096
    value_coef: float = 0.5
    entropy_coef: float = 1e-3
    max_grad_norm: float = 0.5
    target_kl: float = 0.03


# --------------------------------------------------------------------------- #
# Running standardisation
# --------------------------------------------------------------------------- #
class RunningMeanStd(nn.Module):
    """Parallel (Chan et al.) running mean / variance over the batch axis."""

    def __init__(self, dim: int, clip: float = 5.0, eps: float = 1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean += delta * b_n / tot
        m2 = self.var * self.count + b_var * b_n + delta.pow(2) * self.count * b_n / tot
        self.var = m2 / tot
        self.count = tot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def raw_state(R: torch.Tensor, u_x: torch.Tensor, u_xx: torch.Tensor, eps_prev: torch.Tensor) -> torch.Tensor:
    """S = [|R|, u_x, |u_xx|, eps_prev] -> log-compressed features (N, 4), detached."""
    with torch.no_grad():
        return torch.cat([
            torch.log10(R.abs() + 1e-8),
            symlog(u_x),
            torch.log10(u_xx.abs() + 1e-8),
            torch.log10(eps_prev + 1e-8),
        ], dim=1)


# --------------------------------------------------------------------------- #
# Actor-critic
# --------------------------------------------------------------------------- #
class ActorCritic(nn.Module):
    def __init__(self, cfg: PPOConfig, state_dim: int = 4):
        super().__init__()
        h = cfg.hidden
        self.cfg = cfg
        self.actor = nn.Sequential(nn.Linear(state_dim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 2))
        self.critic = nn.Sequential(nn.Linear(state_dim, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
        for m in list(self.actor) + list(self.critic):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=2 ** 0.5)
                nn.init.zeros_(m.bias)
        # small policy head -> near state-independent initial policy
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        with torch.no_grad():
            self.actor[-1].bias.copy_(torch.tensor([cfg.init_action_mean, cfg.init_log_std]))
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        self.obs_rms = RunningMeanStd(state_dim)

    def dist(self, s_norm: torch.Tensor) -> Normal:
        mu, log_std = self.actor(s_norm).chunk(2, dim=-1)
        log_std = log_std.clamp(self.cfg.log_std_min, self.cfg.log_std_max)
        return Normal(mu, log_std.exp())

    def value(self, s_norm: torch.Tensor) -> torch.Tensor:
        return self.critic(s_norm)

    def action_to_eps(self, a: torch.Tensor) -> torch.Tensor:
        return (F.softplus(a) * self.cfg.eps_scale).clamp(0.0, self.cfg.eps_max)

    @torch.no_grad()
    def act(self, s_raw: torch.Tensor, update_rms: bool = True, deterministic: bool = False):
        """Returns normalised state, action, log-prob, value, eps (all detached)."""
        if update_rms:
            self.obs_rms.update(s_raw)
        s = self.obs_rms(s_raw)
        d = self.dist(s)
        a = d.mean if deterministic else d.sample()
        return s, a, d.log_prob(a), self.value(s), self.action_to_eps(a), d.entropy().mean()

    @torch.no_grad()
    def eps_from_raw_state(self, s_raw: torch.Tensor) -> torch.Tensor:
        """Deterministic (mean-action) viscosity for arbitrary points; no RMS update."""
        return self.action_to_eps(self.dist(self.obs_rms(s_raw)).mean)


def compute_reward(cfg: PPOConfig, R_prev, R_curr, eps, u_x):
    with torch.no_grad():
        return (cfg.alpha * (torch.log(R_prev.abs() + 1e-8) - torch.log(R_curr.abs() + 1e-8))
                - cfg.beta * eps.abs()
                - cfg.gamma_c * torch.relu(u_x) * eps)


# --------------------------------------------------------------------------- #
# Rollout buffer (preallocated, detached, on device)
# --------------------------------------------------------------------------- #
class RolloutBuffer:
    def __init__(self, horizon: int, n_env: int, state_dim: int, device):
        z = lambda *s: torch.zeros(*s, device=device)
        self.s = z(horizon, n_env, state_dim)
        self.a = z(horizon, n_env, 1)
        self.logp = z(horizon, n_env, 1)
        self.v = z(horizon, n_env, 1)
        self.r = z(horizon, n_env, 1)
        self.horizon, self.ptr = horizon, 0

    def add(self, s, a, logp, v, r):
        i = self.ptr
        self.s[i], self.a[i], self.logp[i], self.v[i], self.r[i] = s.detach(), a.detach(), logp.detach(), v.detach(), r.detach()
        self.ptr += 1

    @property
    def full(self):
        return self.ptr >= self.horizon

    def clear(self):
        self.ptr = 0

    def gae(self, last_value: torch.Tensor, gamma: float, lam: float):
        """Generalised advantage estimation. The task is continuing (no
        terminal states); the rollout is truncated and bootstrapped with V(S_T)."""
        T = self.ptr
        adv = torch.zeros_like(self.r[:T])
        last = torch.zeros_like(last_value)
        for k in reversed(range(T)):
            v_next = last_value if k == T - 1 else self.v[k + 1]
            delta = self.r[k] + gamma * v_next - self.v[k]
            last = delta + gamma * lam * last
            adv[k] = last
        ret = adv + self.v[:T]
        return adv, ret


# --------------------------------------------------------------------------- #
# PPO update
# --------------------------------------------------------------------------- #
def ppo_update(ac: ActorCritic, opt: torch.optim.Optimizer, buf: RolloutBuffer, last_value: torch.Tensor):
    cfg = ac.cfg
    adv, ret = buf.gae(last_value, cfg.gamma, cfg.gae_lambda)
    T = buf.ptr
    s = buf.s[:T].reshape(-1, buf.s.shape[-1])
    a = buf.a[:T].reshape(-1, 1)
    logp_old = buf.logp[:T].reshape(-1, 1)
    adv = adv.reshape(-1, 1)
    ret = ret.reshape(-1, 1)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    n = s.shape[0]
    stats = dict(pi_loss=0.0, v_loss=0.0, entropy=0.0, approx_kl=0.0, clip_frac=0.0, n=0)
    stop = False
    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(n, device=s.device)
        for i in range(0, n, cfg.minibatch):
            idx = perm[i:i + cfg.minibatch]
            d = ac.dist(s[idx])
            logp = d.log_prob(a[idx])
            ratio = torch.exp(logp - logp_old[idx])
            s1 = ratio * adv[idx]
            s2 = ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * adv[idx]
            pi_loss = -torch.min(s1, s2).mean()
            v_loss = F.mse_loss(ac.value(s[idx]), ret[idx])
            ent = d.entropy().mean()
            loss = pi_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), cfg.max_grad_norm)
            opt.step()
            with torch.no_grad():
                kl = ((ratio - 1) - torch.log(ratio)).mean().item()
                stats["pi_loss"] += pi_loss.item()
                stats["v_loss"] += v_loss.item()
                stats["entropy"] += ent.item()
                stats["approx_kl"] += kl
                stats["clip_frac"] += ((ratio - 1).abs() > cfg.clip_ratio).float().mean().item()
                stats["n"] += 1
        if cfg.target_kl is not None and kl > 1.5 * cfg.target_kl:
            stop = True
            break
    k = max(stats.pop("n"), 1)
    out = {key: val / k for key, val in stats.items()}
    out["early_stop"] = stop
    out["mean_return"] = ret.mean().item()
    return out
