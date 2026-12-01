"""
make_figures.py
===============

Publication figures (PDF + 300-dpi PNG) and the LaTeX metrics table, generated
from the artefacts written by ``run_experiments.py``.

    python make_figures.py            # all figures -> figures/, table -> figures/ and paper/
    python make_figures.py --seed 0   # seed used for single-run figures

Figures
-------
fig1_validation        reference solvers and baseline-notebook replication
fig2_shock_profiles    4 methods vs exact at t/T_f = 0.25, 0.50, 0.75 (+ zoomed insets)
fig3_ppo_heatmaps      PPO-PINN: u, |u - u_exact|, |R|, eps(x,t)
fig4_error_heatmaps    pointwise error and viscosity for every method
fig5_training          PDE / IC+BC loss histories and relative L2 error
fig6_rl_diagnostics    PPO reward (by term), policy entropy, viscosity statistics
fig7_eps_evolution     evolution of the PPO viscosity field at the collocation points
fig8_const_sweep       (optional) constant-eps sweep, if results/sweep_*.npz exist
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

import burgers_pinn as bp

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
PAPER = os.path.join(HERE, "paper")

METHODS = ("vanilla", "const", "learned_nu", "ppo")
STYLE = {
    "exact": dict(color="black", lw=1.4, ls="-", label="Exact entropy solution"),
    "vanilla": dict(color="#d62728", lw=1.3, ls="--"),
    "const": dict(color="#1f77b4", lw=1.3, ls="-."),
    "learned_nu": dict(color="#9467bd", lw=1.1, ls=":"),
    "ppo": dict(color="#2ca02c", lw=1.6, ls="-"),
}


def setup_style():
    """LaTeX-like typography without requiring a TeX installation."""
    use_tex = False
    plt.rcParams.update({
        "text.usetex": use_tex,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"] if not use_tex else ["Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.2,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })
    try:  # STIX/CM serif look-alike if available
        import matplotlib.font_manager as fm
        names = {f.name for f in fm.fontManager.ttflist}
        for cand in ("CMU Serif", "Latin Modern Roman", "STIXGeneral", "DejaVu Serif"):
            if cand in names:
                plt.rcParams["font.serif"] = [cand]
                break
    except Exception:
        pass


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)
    print("  wrote figures/" + name + ".{pdf,png}")


def load(method, seed):
    p = os.path.join(RES, f"{method}_seed{seed}.npz")
    return dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else None


def labels():
    from run_experiments import LABELS
    return LABELS


# --------------------------------------------------------------------------- #
# Fig 1: validation
# --------------------------------------------------------------------------- #
def fig_validation():
    tf = bp.T_F
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw=dict(wspace=0.38))

    # (a) profiles at t = T_f: exact, Godunov, LLF, Cole-Hopf
    ax = axs[0]
    xf = np.linspace(-1, 1, 4001)
    ax.plot(xf, bp.exact_entropy(xf, tf), **STYLE["exact"])
    xc, Ug = bp.fv_solve(200, [tf], "godunov")
    xc2, Ul = bp.fv_solve(200, [tf], "llf")
    ax.plot(xc, Ug[0], "o", ms=2.2, mfc="none", mew=0.6, color="#ff7f0e", label="Godunov ($N_x=200$)")
    ax.plot(xc2, Ul[0], "s", ms=1.8, mfc="none", mew=0.5, color="#17becf", label="LLF ($N_x=200$)")
    for nu, c in [(1e-2, "#1f77b4"), (1e-3, "#9467bd")]:
        ax.plot(xf, bp.cole_hopf(xf, tf, nu), color=c, lw=0.9, label=rf"Cole--Hopf $\nu={nu:g}$")
    ax.set_xlim(-0.45, 0.35)
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"$u(x, T_f)$")
    ax.set_title("(a) Reference solutions, $t=T_f$")
    ax.legend(loc="lower left", fontsize=5.6, handlelength=1.4, bbox_to_anchor=(0.0, 0.08))

    # (b) grid convergence of FV schemes, Cole-Hopf convergence nu -> 0
    ax = axs[1]
    nxs = np.array([50, 100, 200, 400, 800, 1600, 3200])
    for sch, mk, c, lab in [("godunov", "o", "#ff7f0e", "Godunov"), ("llf", "s", "#17becf", "LLF")]:
        err = []
        for n in nxs:
            xc, U = bp.fv_solve(n, [tf], sch)
            err.append(np.abs(U[0] - bp.exact_entropy(xc, tf)).mean() * (bp.X_MAX - bp.X_MIN))
        ax.loglog(2.0 / nxs, err, mk + "-", ms=3, color=c, mfc="none", label=f"{lab}")
    h = 2.0 / nxs
    ax.loglog(h, 0.5 * h, "k:", lw=0.8, label=r"$\mathcal{O}(\Delta x)$")
    nus = np.logspace(-4, -1, 7)
    xg = np.linspace(-1, 1, 20001)
    ech = [np.abs(bp.cole_hopf(xg, tf, n) - bp.exact_entropy(xg, tf)).mean() * 2 for n in nus]
    ax.loglog(nus, ech, "^-", ms=3, color="#1f77b4", mfc="none", label=r"Cole--Hopf (abscissa $\nu$)")
    ax.set_xlabel(r"$\Delta x$ or $\nu$")
    ax.set_ylabel(r"$\|u - u_{\mathrm{exact}}\|_{L^1}$ at $t=T_f$")
    ax.set_title("(b) Convergence to the entropy solution")
    ax.legend(fontsize=5.6, loc="upper left")

    # (c) baseline notebook replication vs stored output + exact
    ax = axs[2]
    rep_p = os.path.join(RES, "notebook_replication.npz")
    dat_p = os.path.join(HERE, "burg_con_pinn.dat")
    xx = np.linspace(-1, 1, 256)
    for frac, a in [(0.5, 0.55), (1.0, 1.0)]:
        ts = frac * tf
        ax.plot(xf, bp.exact_entropy(xf, ts), color="black", lw=1.0, alpha=a)
    if os.path.exists(dat_p):
        D = np.loadtxt(dat_p)
        Ud = D[:, 2].reshape(100, 256)
        for frac, a in [(0.5, 0.55), (1.0, 1.0)]:
            k = int(round(frac * 99))
            ax.plot(xx, Ud[k], "o", ms=1.8, mfc="none", mew=0.5, color="#9467bd", alpha=a,
                    label="Original notebook output" if frac == 1.0 else None)
    if os.path.exists(rep_p):
        R = np.load(rep_p)
        for frac, a in [(0.5, 0.55), (1.0, 1.0)]:
            k = int(round(frac * 99))
            ax.plot(R["x"], R["u"][k], "-", lw=1.0, color="#e377c2", alpha=a,
                    label="Re-run (this work)" if frac == 1.0 else None)
    ax.plot([], [], color="black", lw=1.0, label="Exact")
    ax.text(0.035, 0.45, r"$t=0.1$", fontsize=6.5, ha="right")
    ax.text(0.115, 0.70, r"$t=0.2$", fontsize=6.5, ha="left")
    ax.set_xlim(-0.25, 0.35)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u$")
    ax.set_title("(c) Baseline notebook replication")
    ax.legend(fontsize=6.0, loc="center left", bbox_to_anchor=(0.0, 0.42))
    save(fig, "fig1_validation")


# --------------------------------------------------------------------------- #
# Fig 2: shock profiles at t/T_f = 0.25, 0.5, 0.75 with zoomed insets
# --------------------------------------------------------------------------- #
def fig_shock_profiles(seed, methods=METHODS):
    L = labels()
    runs = {m: load(m, seed) for m in methods}
    runs = {m: r for m, r in runs.items() if r is not None}
    if not runs:
        return
    any_r = next(iter(runs.values()))
    xf, ts_all = any_r["x_fine"], any_r["slice_t"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for j, ax in enumerate(axs):
        ts = ts_all[j]
        xs = bp.SHOCK_SPEED * ts
        ax.plot(xf, bp.exact_entropy(xf, ts), **STYLE["exact"])
        for m, r in runs.items():
            ax.plot(xf, r["profiles"][j], label=L[m], **STYLE[m])
        ax.set_xlim(-0.6, 0.8)
        ax.set_ylim(-0.2, 1.25)
        ax.set_xlabel("$x$")
        ax.set_title(rf"$t/T_f = {ts / bp.T_F:.2f}$  ($x_s = {xs:.3f}$)")
        ins = inset_axes(ax, width="40%", height="46%", loc="upper right", borderpad=0.5)
        ins.plot(xf - xs, bp.exact_entropy(xf, ts), color="black", lw=1.0)
        for m, r in runs.items():
            st = dict(STYLE[m])
            st["lw"] = st["lw"] * 0.85
            ins.plot(xf - xs, r["profiles"][j], **st)
        ins.set_xlim(-0.06, 0.06)
        ins.set_ylim(-0.08, 1.08)
        ins.tick_params(labelsize=5.5, length=2, pad=1.5)
        ins.set_xticks([-0.05, 0, 0.05])
        ins.set_xlabel(r"$x - x_s$", fontsize=6, labelpad=0.5)
        ax.add_patch(plt.Rectangle((xs - 0.06, -0.08), 0.12, 1.16, fill=False, ec="0.55", lw=0.5))
    axs[0].set_ylabel("$u(x,t)$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.06), fontsize=7, handlelength=2.2)
    save(fig, "fig2_shock_profiles")


# --------------------------------------------------------------------------- #
# Fig 3: PPO spatio-temporal maps
# --------------------------------------------------------------------------- #
def _xt_panel(fig, ax, x, t, Z, title, cmap, norm=None, cbar_label=None, shock=True):
    pc = ax.pcolormesh(x, t, Z, cmap=cmap, norm=norm, shading="auto", rasterized=True)
    if shock:
        ax.plot(bp.SHOCK_SPEED * t, t, color="white", lw=0.7, ls="--", alpha=0.9)
    ax.set_title(title)
    cb = fig.colorbar(pc, ax=ax, pad=0.02, fraction=0.05)
    cb.ax.tick_params(labelsize=6.5)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=7)
    return pc


def fig_ppo_heatmaps(seed):
    r = load("ppo", seed)
    if r is None:
        return
    x, t = r["x"], r["t"]
    X, T = np.meshgrid(x, t)
    err = np.abs(r["U"] - bp.exact_entropy(X, T))
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.0), sharey=True, gridspec_kw=dict(wspace=0.32))
    _xt_panel(fig, axs[0], x, t, r["U"], r"(a) $u_\theta(x,t)$", "viridis", shock=False)
    _xt_panel(fig, axs[1], x, t, np.maximum(err, 1e-5), r"(b) $|u_\theta-u_{\mathrm{exact}}|$", "magma",
              LogNorm(1e-4, 1))
    _xt_panel(fig, axs[2], x, t, np.maximum(r["RES"], 1e-5), r"(c) $|\mathcal{R}(x,t)|$", "magma",
              LogNorm(1e-4, max(r["RES"].max(), 1e-2)))
    E = r["EPS"]
    _xt_panel(fig, axs[3], x, t, np.maximum(E, 1e-6), r"(d) PPO $\epsilon(x,t)$", "inferno",
              LogNorm(max(E.min(), 1e-5), max(E.max(), 1e-3)))
    for ax in axs:
        ax.set_xlabel("$x$")
        ax.set_xlim(-1, 1)
    axs[0].set_ylabel("$t$")
    save(fig, "fig3_ppo_heatmaps")


def fig_error_heatmaps(seed, methods=METHODS):
    L = labels()
    runs = [(m, load(m, seed)) for m in methods]
    runs = [(m, r) for m, r in runs if r is not None]
    if not runs:
        return
    n = len(runs)
    fig, axs = plt.subplots(n, 3, figsize=(7.2, 1.45 * n + 0.3), sharex=True, sharey=True,
                            gridspec_kw=dict(wspace=0.38, hspace=0.32))
    axs = np.atleast_2d(axs)
    for i, (m, r) in enumerate(runs):
        x, t = r["x"], r["t"]
        X, T = np.meshgrid(x, t)
        err = np.abs(r["U"] - bp.exact_entropy(X, T))
        _xt_panel(fig, axs[i, 0], x, t, np.maximum(err, 1e-5), "", "magma", LogNorm(1e-4, 1))
        _xt_panel(fig, axs[i, 1], x, t, np.maximum(r["RES0"], 1e-5), "", "magma", LogNorm(1e-4, 1e1))
        E = r["EPS"]
        if np.allclose(E, E.flat[0]):
            axs[i, 2].set_facecolor("0.93")
            axs[i, 2].text(0, 0.1, rf"$\epsilon \equiv {E.flat[0]:g}$" + "\n(constant)", ha="center", va="center", fontsize=7.5)
            axs[i, 2].set_xlim(-1, 1)
            axs[i, 2].set_ylim(t[0], t[-1])
        else:
            _xt_panel(fig, axs[i, 2], x, t, np.maximum(E, 1e-6), "", "inferno", LogNorm(1e-5, 1e-1))
        axs[i, 0].set_ylabel(L[m].split("(")[0].strip().replace(" PINN", "") + "\n$t$", fontsize=7.5)
    axs[0, 0].set_title(r"$|u_\theta - u_{\mathrm{exact}}|$")
    axs[0, 1].set_title(r"inviscid residual $|u_t + u u_x|$")
    axs[0, 2].set_title(r"artificial viscosity $\epsilon(x,t)$")
    for ax in axs[-1]:
        ax.set_xlabel("$x$")
    save(fig, "fig4_error_heatmaps")


# --------------------------------------------------------------------------- #
# Fig 5: training histories
# --------------------------------------------------------------------------- #
def _hist_band(ax, method, key, seeds, transform=lambda a: a, **kw):
    arrs = []
    ep = None
    for s in seeds:
        r = load(method, s)
        if r is None:
            continue
        ep = r["hist_epoch"]
        arrs.append(transform(r))
    if not arrs:
        return
    n = min(len(a) for a in arrs)
    A = np.array([a[:n] for a in arrs])
    ep = ep[:n]
    med = np.exp(np.log(A).mean(0))
    ax.plot(ep, med, **kw)
    if len(arrs) > 1:
        ax.fill_between(ep, A.min(0), A.max(0), color=kw.get("color"), alpha=0.15, lw=0)


def fig_training(seeds, methods=METHODS):
    L = labels()
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.05), gridspec_kw=dict(wspace=0.42))
    for m in methods:
        st = dict(STYLE[m])
        st.pop("label", None)
        _hist_band(axs[0], m, "pde", seeds, lambda r: r["hist_loss_pde"], label=L[m], **st)
        _hist_band(axs[1], m, "icbc", seeds, lambda r: r["hist_loss_ic"] + r["hist_loss_bc"], **st)
        _hist_band(axs[2], m, "inv", seeds, lambda r: r["hist_loss_pde_inviscid"], **st)
        _hist_band(axs[3], m, "l2", seeds, lambda r: r["hist_rel_l2"], **st)
    titles = [r"(a) $\mathcal{L}_{\mathrm{PDE}}(\epsilon)$ (training)", r"(b) $\mathcal{L}_{\mathrm{IC}}+\mathcal{L}_{\mathrm{BC}}$",
              r"(c) inviscid $\langle (u_t+uu_x)^2\rangle$", r"(d) relative $L^2$ error"]
    for ax, ti in zip(axs, titles):
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_title(ti)
    axs[3].set_yscale("linear")
    axs[3].set_ylim(0, 0.6)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1), fontsize=7)
    save(fig, "fig5_training")


# --------------------------------------------------------------------------- #
# Fig 6: RL diagnostics
# --------------------------------------------------------------------------- #
def fig_rl(seeds):
    runs = [load("ppo", s) for s in seeds]
    runs = [r for r in runs if r is not None]
    if not runs:
        return
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.05), gridspec_kw=dict(wspace=0.45))
    smooth = lambda a, w=8: np.convolve(a, np.ones(w) / w, mode="valid")
    for i, r in enumerate(runs):
        a = 1.0 if i == 0 else 0.35
        o = r["rl_outer"]
        lab = (lambda s: s) if i == 0 else (lambda s: None)
        so = o[len(o) - len(smooth(r["rl_reward"])):]
        axs[0].plot(so, smooth(r["rl_reward"]), color="k", lw=1.1, alpha=a, label=lab("total $\\bar r$"))
        axs[0].plot(so, smooth(r["rl_reward_resid"]), color="#2ca02c", lw=0.9, alpha=a, label=lab("residual term"))
        axs[0].plot(so, smooth(r["rl_reward_sparse"]), color="#d62728", lw=0.9, alpha=a, label=lab("sparsity term"))
        axs[0].plot(so, smooth(r["rl_reward_comp"]), color="#1f77b4", lw=0.9, alpha=a, label=lab("compression term"))
        axs[1].plot(o, r["rl_entropy"], color="#9467bd", alpha=a, lw=1.0)
        axs[2].semilogy(o, r["rl_eps_mean"], color="#2ca02c", alpha=a, label=lab("mean"))
        axs[2].semilogy(o, r["rl_eps_median"], color="#1f77b4", alpha=a, label=lab("median"))
        axs[2].semilogy(o, r["rl_eps_p95"], color="#ff7f0e", alpha=a, label=lab("95th pct."))
        axs[2].semilogy(o, r["rl_eps_max"], color="#d62728", alpha=a, lw=0.7, label=lab("max"))
        uo = r["upd_outer"]
        axs[3].semilogy(uo, r["upd_approx_kl"], color="#8c564b", alpha=a, label=lab("approx. KL"))
        axs[3].semilogy(uo, np.maximum(r["upd_clip_frac"], 1e-4), color="#e377c2", alpha=a, label=lab("clip fraction"))
    axs[0].axhline(0, color="0.6", lw=0.5)
    axs[0].set_title("(a) mean reward per outer step")
    axs[0].legend(fontsize=6, loc="lower right")
    axs[1].set_title("(b) policy entropy $\\mathcal{H}[\\pi]$")
    axs[2].set_title(r"(c) $\epsilon$ statistics over $X_f$")
    axs[2].legend(fontsize=6, loc="upper right")
    axs[3].set_title("(d) PPO update statistics")
    axs[3].legend(fontsize=6, loc="upper right")
    axs[3].set_ylim(top=1.0)
    for ax in axs:
        ax.set_xlabel("outer step $k$")
    save(fig, "fig6_rl_diagnostics")


# --------------------------------------------------------------------------- #
# Fig 7: evolution / localisation of the PPO viscosity field
# --------------------------------------------------------------------------- #
def fig_eps_evolution(seed):
    r = load("ppo", seed)
    if r is None:
        return
    Xf = r["X_f"]
    outer, snaps = r["snap_outer"], r["snap_eps"]
    d = Xf[:, 0] - bp.SHOCK_SPEED * Xf[:, 1]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.2), gridspec_kw=dict(wspace=0.62, width_ratios=[1, 1.15, 1.0]))

    # (a) final sampled field at the collocation points
    ax = axs[0]
    order = np.argsort(r["eps_field_final"])
    sc = ax.scatter(Xf[order, 0], Xf[order, 1], c=np.maximum(r["eps_field_final"][order], 1e-6), s=0.8,
                    cmap="inferno", norm=LogNorm(5e-4, 1e-2), rasterized=True, lw=0)
    tt = np.linspace(0, bp.T_F, 10)
    ax.plot(bp.SHOCK_SPEED * tt, tt, color="cyan", lw=0.6, ls="--")
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, bp.T_F)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$t$")
    ax.set_title(r"(a) final $\epsilon_i$ at $X_f$ (sampled)")
    cb = fig.colorbar(sc, ax=ax, pad=0.03, fraction=0.06)
    cb.ax.tick_params(labelsize=6)

    # (b) binned median eps vs signed distance to the exact shock, per snapshot
    ax = axs[1]
    edges = np.linspace(-0.5, 0.5, 101)
    mid = 0.5 * (edges[1:] + edges[:-1])
    idx = np.digitize(d, edges) - 1
    cmap = plt.get_cmap("viridis")
    for j, (k, e) in enumerate(zip(outer, snaps)):
        med = np.array([np.median(e[idx == b]) if np.any(idx == b) else np.nan for b in range(len(mid))])
        ax.plot(mid, med, color=cmap(j / max(len(outer) - 1, 1)), lw=1.0, label=f"$k={k}$" if j in (0, len(outer) - 1) else None)
    ax.set_yscale("log")
    ax.set_xlabel(r"$x - x_s(t)$")
    ax.set_ylabel(r"median $\epsilon$ in bin")
    ax.set_title(r"(b) localisation during training")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(outer[0], outer[-1]))
    cb = fig.colorbar(sm, ax=ax, pad=0.03, fraction=0.06)
    cb.set_label("outer step $k$", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    # (c) deterministic policy along the fine slices vs Cole-Hopf-equivalent level
    ax = axs[2]
    for j, ts in enumerate(r["slice_t"]):
        ax.plot(r["x_fine"] - bp.SHOCK_SPEED * ts, np.maximum(r["eps_profiles"][j], 1e-6), lw=0.9,
                label=rf"$t/T_f={ts / bp.T_F:.2f}$")
    ax.set_yscale("log")
    ax.set_xlim(-0.3, 0.3)
    ax.set_xlabel(r"$x - x_s(t)$")
    ax.set_title(r"(c) policy mean $\epsilon$ on time slices")
    ax.legend(fontsize=6, loc="upper right")
    save(fig, "fig7_eps_evolution")


# --------------------------------------------------------------------------- #
# Fig 8 (optional): constant-eps sweep
# --------------------------------------------------------------------------- #
def fig_sweep():
    p = os.path.join(RES, "sweep.json")
    if not os.path.exists(p):
        return
    S = json.load(open(p))
    mp = os.path.join(RES, "metrics.json")
    M = json.load(open(mp)) if os.path.exists(mp) else {}
    seeds = S["seeds"]
    keys = sorted(S["const"], key=float)
    eps_pos = [k for k in keys if float(k) > 0]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.15), gridspec_kw=dict(wspace=0.42))
    spec = [("rel_l2", "(a) relative $L^2$ error", "linear"), ("width_mean", r"(b) mean $\delta_{10\text{--}90}$", "log"),
            ("l1_shock", r"(c) mean error in shock band", "log")]
    for ax, (key, ti, ysc) in zip(axs, spec):
        vals = np.array([[S["const"][k][str(s)][key] for s in seeds if str(s) in S["const"][k]] for k in eps_pos], dtype=object)
        e = np.array([float(k) for k in eps_pos])
        mu = np.array([np.mean(v) for v in vals])
        sd = np.array([np.std(v) for v in vals])
        ax.errorbar(e, mu, yerr=sd, fmt="o-", ms=3, color=STYLE["const"]["color"], capsize=2, lw=1.0,
                    label=r"constant $\epsilon$")
        if "0" in S["const"]:
            v0 = [S["const"]["0"][str(s)][key] for s in seeds if str(s) in S["const"]["0"]]
            ax.axhline(np.mean(v0), color=STYLE["vanilla"]["color"], ls="--", lw=1.0, label=r"$\epsilon=0$")
        pp = [M[f"ppo_seed{s}"] for s in seeds if f"ppo_seed{s}" in M]
        if pp:
            pv = np.array([m[key] for m in pp])
            pe = np.array([m["eps_mean"] for m in pp])
            ax.errorbar(pe.mean(), pv.mean(), xerr=pe.std(), yerr=pv.std(), fmt="*", ms=9,
                        color=STYLE["ppo"]["color"], capsize=2, label=r"PPO-AV (at its mean $\epsilon$)")
        ln = [M[f"learned_nu_seed{s}"] for s in seeds if f"learned_nu_seed{s}" in M]
        if ln:
            lv = np.array([m[key] for m in ln])
            le = np.array([m["eps_mean"] for m in ln])
            ax.errorbar(le.mean(), lv.mean(), xerr=le.std(), yerr=lv.std(), fmt="D", ms=4,
                        color=STYLE["learned_nu"]["color"], capsize=2, label=r"learned-$\nu$ (at its mean $\epsilon$)")
        if key == "width_mean":
            ee = np.logspace(np.log10(e.min()), np.log10(e.max()), 50)
            ax.plot(ee, 4 * np.log(9) * ee, "k:", lw=0.8, label=r"viscous wave $4\ln 9\,\epsilon$")
        ax.set_xscale("log")
        ax.set_yscale(ysc)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(r"$\epsilon$ (mean over grid)")
        ax.set_title(ti)
    hs, ls = [], []
    for ax in axs[:2]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in ls:
                hs.append(h)
                ls.append(l)
    fig.legend(hs, ls, loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.04), fontsize=6.5)
    save(fig, "fig8_const_sweep")


def ablation_table():
    p = os.path.join(RES, "ppo_ablation.json")
    if not os.path.exists(p):
        return
    A = json.load(open(p))
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{PPO ablation on seed~0: sparsity weight $\beta$, PPO update interval $M$ (outer steps per "
             r"update) and initial exploration noise. $\bar\epsilon_{\mathrm{sh}}$ and $\bar\epsilon_{\mathrm{far}}$ are "
             r"the mean final viscosity at collocation points with $|x-x_s|<0.02$ and $>0.1$.}",
             r"\label{tab:ablation}", r"\small",
             r"\begin{tabular}{lcccccc}", r"\toprule",
             r"variant & $\|e\|_2^{\mathrm{rel}}$ & $\|e\|_1^{\mathrm{sh}}$ & $\delta_{10\text{--}90}$ & "
             r"$\bar\epsilon_{\mathrm{sh}}$ & $\bar\epsilon_{\mathrm{far}}$ & "
             r"$\bar\epsilon_{\mathrm{sh}}/\bar\epsilon_{\mathrm{far}}$ \\", r"\midrule"]
    def name(spec):
        kv = dict(x.split("=") for x in spec.split(","))
        out = [rf"$\beta={kv.get('beta', '50')}$", rf"$M={kv.get('M', '8')}$"]
        if "init_log_std" in kv:
            out.append(rf"$\log\sigma_0={kv['init_log_std']}$")
        return ", ".join(out)
    order = sorted(A, key=lambda k: (dict(x.split("=") for x in k.split(",")).get("M", "8") != "8",
                                     "init_log_std" in k, float(dict(x.split("=") for x in k.split(",")).get("beta", 50))))
    for k in order:
        m = A[k]
        lines.append(f"{name(k)} & ${m['rel_l2']:.4f}$ & ${m['l1_shock']:.4f}$ & ${m['width_mean']:.4f}$ & "
                     f"{_fmt([m['eps_shock']], 1, True)} & {_fmt([m['eps_far']], 1, True)} & "
                     f"${m['eps_shock'] / m['eps_far']:.1f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex = "\n".join(lines) + "\n"
    for d in (FIG, PAPER):
        open(os.path.join(d, "ablation_table.tex"), "w").write(tex)
    print("  wrote figures/ablation_table.tex and paper/ablation_table.tex")


# --------------------------------------------------------------------------- #
# Metrics table (LaTeX)
# --------------------------------------------------------------------------- #
def reference_metrics():
    """Godunov FV on the PINN evaluation resolution and the Cole-Hopf solution
    with the constant-AV viscosity, evaluated with the same metric code."""
    from run_experiments import CONST_EPS, SLICE_T, X_FINE
    x, t, XT = bp.eval_grid()
    out = {}
    xc, U = bp.fv_solve(256, t, "godunov")
    m = bp.field_metrics(xc, t, U)
    sm = [bp.shock_metrics(xc, bp.fv_solve(256, [ts], "godunov")[1][0], ts) for ts in SLICE_T]
    m.update(width_mean=np.nanmean([s["width"] for s in sm]), overshoot_max=max(s["overshoot"] for s in sm),
             eps_mean=np.nan, train_time=np.nan)
    out["godunov"] = m
    X, T = np.meshgrid(x, t)
    Uc = bp.cole_hopf(X, T, CONST_EPS)
    m = bp.field_metrics(x, t, Uc)
    sm = [bp.shock_metrics(X_FINE, bp.cole_hopf(X_FINE, ts, CONST_EPS), ts) for ts in SLICE_T]
    m.update(width_mean=np.nanmean([s["width"] for s in sm]), overshoot_max=max(s["overshoot"] for s in sm),
             eps_mean=CONST_EPS, train_time=np.nan)
    out["cole_hopf"] = m
    return out


def _fmt(vals, prec, sci=False):
    vals = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
    if len(vals) == 0:
        return "--"
    mu = vals.mean()

    def f(v):
        if not sci:
            return f"{v:.{prec}f}"
        m, e = f"{v:.{prec}e}".split("e")
        return rf"{m}\times10^{{{int(e)}}}"

    sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
    if len(vals) == 1 or sd <= 1e-12 * max(abs(mu), 1e-300):
        return f"${f(mu)}$"
    if sci:  # same exponent for mean and std
        m, e = f"{mu:.{prec}e}".split("e")
        return rf"$({m} \pm {sd / 10 ** int(e):.{prec}f})\times10^{{{int(e)}}}$"
    return f"${f(mu)} \\pm {f(sd)}$"


def metrics_table(seeds, methods=METHODS):
    from run_experiments import CONST_EPS
    L = labels()
    mpath = os.path.join(RES, "metrics.json")
    if not os.path.exists(mpath):
        return
    M = json.load(open(mpath))
    tp = os.path.join(RES, "timing.json")
    timing = json.load(open(tp)) if os.path.exists(tp) else None
    if timing:  # isolated-GPU timings replace the (possibly shared-GPU) run times
        for meth in methods:
            for s in seeds:
                if f"{meth}_seed{s}" in M and meth in timing:
                    M[f"{meth}_seed{s}"]["train_time"] = timing[meth]["sec_per_10k_epochs"]
    ref = reference_metrics()
    cols = [("rel_l2", 4, False), ("linf_shock", 3, False), ("l1_shock", 4, False), ("width_mean", 4, False),
            ("overshoot_max", 3, False), ("eps_mean", 1, True), ("train_time", 0, False)]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Accuracy and cost of all methods on the Burgers' Riemann problem "
        rf"(mean $\pm$ sample std over {len(seeds)} seed{'s' if len(seeds) > 1 else ''}; identical network, data and "
        r"$10^4$ Adam epochs). $\|e\|_{2}^{\mathrm{rel}}$: relative $L^2$ error on the $256\times100$ grid; "
        r"$\|e\|_{\infty}^{\mathrm{sh}}$, $\|e\|_{1}^{\mathrm{sh}}$: max.\ and mean pointwise error in the band "
        r"$|x-x_s(t)|\le0.1$; $\delta_{10\text{--}90}$: 10--90\,\% shock thickness averaged over "
        r"$t/T_f\in\{0.25,0.5,0.75,1\}$; overshoot: $\max(u)-u_L$; $\bar\epsilon$: mean artificial viscosity on the grid; time: wall-clock for $10^4$ epochs on an otherwise idle RTX~4060 Laptop GPU.}",
        r"\label{tab:metrics}",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & $\|e\|_{2}^{\mathrm{rel}}$ & $\|e\|_{\infty}^{\mathrm{sh}}$ & $\|e\|_{1}^{\mathrm{sh}}$ & "
        r"$\delta_{10\text{--}90}$ & overshoot & $\bar\epsilon$ & time [s] \\",
        r"\midrule",
    ]
    for key, name in [("godunov", r"Godunov FV ($N_x=256$)"), ("cole_hopf", rf"Cole--Hopf, $\nu={CONST_EPS:g}$ (exact)")]:
        m = ref[key]
        row = [name] + [_fmt([m.get(c)], p, s) for c, p, s in cols]
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\midrule")
    for meth in methods:
        rows = [M.get(f"{meth}_seed{s}") for s in seeds]
        rows = [r for r in rows if r is not None]
        if not rows:
            continue
        name = L[meth]
        cells = []
        for c, p, s in cols:
            if meth == "vanilla" and c == "eps_mean":
                cells.append("$0$")
            else:
                cells.append(_fmt([r.get(c) for r in rows], p, s))
        lines.append(" & ".join([name] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    tex = "\n".join(lines) + "\n"
    os.makedirs(FIG, exist_ok=True)
    for d in (FIG, PAPER):
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "metrics_table.tex"), "w").write(tex)
    print("  wrote figures/metrics_table.tex and paper/metrics_table.tex")
    return tex


def timing_paragraph():
    tp = os.path.join(RES, "timing.json")
    if not os.path.exists(tp):
        return
    T = json.load(open(tp))
    v, c, l, p = (T[k]["sec_per_10k_epochs"] for k in ("vanilla", "const", "learned_nu", "ppo"))
    tex = (r"\paragraph{Computational cost.} Measured in isolation on the " + T.get("device", "GPU").replace("_", r"\_")
           + rf", $10^4$ epochs take ${v:.0f}$\,s for the standard PINN, ${c:.0f}$\,s with constant viscosity, "
           rf"${l:.0f}$\,s for the learned-$\nu$ PINN (one extra network and its derivatives) and ${p:.0f}$\,s for "
           + (rf"the PPO-PINN, i.e.\ the reinforcement-learning loop (400 graph-free state evaluations, 50 PPO "
              rf"updates on $8\times10^4$ transitions) adds ${100 * (p / v - 1):.0f}\,\%$. " if p / v - 1 > 0.05 else
              r"the PPO-PINN. The reinforcement-learning loop (400 graph-free state evaluations and 50 PPO updates "
              r"on $8\times10^4$ transitions of a $4$--$64$--$64$ network) therefore costs less than the run-to-run "
              r"variation of the PINN training itself, which is dominated by $10^4$ second-order automatic-"
              r"differentiation passes over $10^4$ points. ")
           + rf"Peak GPU memory of the PPO-PINN run is "
           rf"${T['ppo']['peak_mem_MiB']:.0f}$\,MiB (standard PINN: ${T['vanilla']['peak_mem_MiB']:.0f}$\,MiB), far below "
           r"the 8\,GB of the target laptop GPU." + "\n")
    open(os.path.join(PAPER, "timing.tex"), "w").write(tex)
    print("  wrote paper/timing.tex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    setup_style()
    seeds = sorted({int(os.path.basename(p).split("seed")[1].split(".")[0])
                    for p in glob.glob(os.path.join(RES, "ppo_seed*.npz"))}) or [args.seed]
    print(f"seeds found: {seeds}")
    fig_validation()
    fig_shock_profiles(args.seed)
    fig_ppo_heatmaps(args.seed)
    fig_error_heatmaps(args.seed)
    fig_training(seeds)
    fig_rl(seeds)
    fig_eps_evolution(args.seed)
    fig_sweep()
    metrics_table(seeds)
    ablation_table()
    timing_paragraph()


if __name__ == "__main__":
    main()
