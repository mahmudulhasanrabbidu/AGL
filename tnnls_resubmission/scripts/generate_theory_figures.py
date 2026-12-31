"""Verify all mathematical properties of C^1 domain-safe AGL Loss and
generate Figure 1 (fig1_agl_theory_asymmetry.pdf) for IEEE TNNLS Section III.

Runs purely on CPU with NumPy + Matplotlib.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_OUT = (
    Path(__file__).resolve().parents[1]
    / "manuscript"
    / "Figures"
    / "fig1_agl_theory_asymmetry.pdf"
)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def agl_loss_prob(y: int, p: np.ndarray, eps: float = 0.05, delta: float | None = None) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if delta is None:
        delta = max(0.1 * eps, 1e-6)
    p0 = eps + delta
    if y == 1:
        safe_arg = np.maximum(p - eps, delta)
        return np.where(p >= p0, -np.log(safe_arg), -math.log(delta) - (p - p0) / delta)
    return -np.log(1.0 - p + eps)


def agl_grad_prob(y: int, p: np.ndarray, eps: float = 0.05, delta: float | None = None) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if delta is None:
        delta = max(0.1 * eps, 1e-6)
    p0 = eps + delta
    if y == 1:
        safe_arg = np.maximum(p - eps, delta)
        return np.where(p >= p0, -1.0 / safe_arg, -1.0 / delta)
    return 1.0 / (1.0 - p + eps)


def agl_hess_prob(y: int, p: np.ndarray, eps: float = 0.05, delta: float | None = None) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if delta is None:
        delta = max(0.1 * eps, 1e-6)
    p0 = eps + delta
    if y == 1:
        safe_arg = np.maximum(p - eps, delta)
        return np.where(p >= p0, 1.0 / (safe_arg ** 2), 0.0)
    return 1.0 / ((1.0 - p + eps) ** 2)


def agl_grad_logit(y: int, z: np.ndarray, eps: float = 0.05, delta: float | None = None) -> np.ndarray:
    p = sigmoid(z)
    return agl_grad_prob(y, p, eps=eps, delta=delta) * p * (1.0 - p)


def agl_bayes_optimal(eta: np.ndarray, eps: float, delta: float | None = None) -> np.ndarray:
    """Exact piecewise Bayes-optimal predictor y*_AGL(eta) from Theorem 2 Eq. (8)."""
    eta = np.asarray(eta, dtype=np.float64)
    if delta is None:
        delta = max(0.1 * eps, 1e-6)
    eta_crit = delta / (1.0 + eps + delta)
    safe_eta = np.maximum(eta, 1e-12)
    mid = 1.0 + eps - ((1.0 - safe_eta) / safe_eta) * delta
    return np.where(
        eta <= eta_crit,
        0.0,
        np.where(eta < delta, mid, np.minimum(eta + eps, 1.0)),
    )


def focal_bayes_optimal(eta: np.ndarray, gamma: float = 2.0) -> np.ndarray:
    """Numerical minimizer p*(eta) for binary Focal Loss expected risk."""
    grid = np.linspace(1e-5, 1.0 - 1e-5, 20001)
    log_p = np.log(grid)
    log_1mp = np.log(1.0 - grid)
    out = np.empty_like(eta, dtype=np.float64)
    for i, e in enumerate(eta):
        risk = -e * ((1.0 - grid) ** gamma) * log_p - (1.0 - e) * (grid ** gamma) * log_1mp
        out[i] = grid[int(np.argmin(risk))]
    return out


def verify_mathematical_assertions() -> None:
    """Assert all 5 theoretical claims reported in IEEE TNNLS Section III."""
    eps = 0.05
    delta = 0.005
    p0 = eps + delta
    h = 1e-10

    # Assertion 1: C^0 continuity and C^1 smoothness at p0 = eps + delta
    val_left = float(agl_loss_prob(1, p0 - h, eps=eps, delta=delta))
    val_right = float(agl_loss_prob(1, p0 + h, eps=eps, delta=delta))
    assert abs(val_left - val_right) < 1e-6, f"C^0 discontinuity: {val_left} vs {val_right}"

    fd_left = (float(agl_loss_prob(1, p0, eps=eps, delta=delta)) - float(agl_loss_prob(1, p0 - h, eps=eps, delta=delta))) / h
    fd_right = (float(agl_loss_prob(1, p0 + h, eps=eps, delta=delta)) - float(agl_loss_prob(1, p0, eps=eps, delta=delta))) / h
    assert abs(fd_left - fd_right) < 1e-4, f"C^1 jump at p0: {fd_left} vs {fd_right}"

    grad_left = float(agl_grad_prob(1, p0 - 1e-12, eps=eps, delta=delta))
    grad_right = float(agl_grad_prob(1, p0 + 1e-12, eps=eps, delta=delta))
    assert abs(grad_left - grad_right) < 1e-7, f"Analytic C^1 mismatch: {grad_left} vs {grad_right}"

    # Assertion 2: Convexity (non-negative second derivative everywhere on [0, 1])
    p_grid = np.linspace(0.0, 1.0, 10000)
    assert np.all(agl_hess_prob(1, p_grid, eps=eps, delta=delta) >= 0.0)
    assert np.all(agl_hess_prob(0, p_grid, eps=eps, delta=delta) > 0.0)

    # Assertion 3: Negative-class logit gradient redescends (~1.23e-4 at z=+12, <1e-5 at z=+15), while BCE -> 1
    g_agl_pos12 = float(agl_grad_logit(0, np.array([12.0]), eps=eps, delta=delta)[0])
    g_agl_pos15 = float(agl_grad_logit(0, np.array([15.0]), eps=eps, delta=delta)[0])
    g_bce_pos12 = float(sigmoid(np.array([12.0]))[0])
    assert g_agl_pos12 < 2e-4, f"Expected redescending grad < 2e-4 at z=12, got {g_agl_pos12}"
    assert g_agl_pos15 < 1e-5, f"Expected redescending grad < 1e-5 at z=15, got {g_agl_pos15}"
    assert g_bce_pos12 > 0.9999

    # Assertion 4: Exact piecewise Bayes-optimal minimizer across ALL 3 regimes of Theorem 2 Eq. (8)
    etas_all = np.concatenate([
        np.array([0.0, 0.002, 0.004, 0.0045, 0.0048, delta]),
        np.linspace(0.01, 0.99, 25),
        np.array([1.0]),
    ])
    fine_p = np.linspace(0.0, 1.0, 200001)
    max_bayes_err = 0.0
    for eta in etas_all:
        exp_risk = eta * agl_loss_prob(1, fine_p, eps=eps, delta=delta) + (1.0 - eta) * agl_loss_prob(0, fine_p, eps=eps, delta=delta)
        p_star = fine_p[int(np.argmin(exp_risk))]
        target = float(agl_bayes_optimal(np.array([eta]), eps=eps, delta=delta)[0])
        err = abs(p_star - target)
        max_bayes_err = max(max_bayes_err, err)
        assert err < 2e-5, f"eta={eta}: p_star={p_star} != {target}"

    # Assertion 5: Closed-form calibration recovery clip(p* - eps, 0, 1) == eta on [delta, 1 - eps]
    etas_rec = np.linspace(delta, 1.0 - eps, 50)
    p_stars = agl_bayes_optimal(etas_rec, eps=eps, delta=delta)
    eta_cal = np.clip(p_stars - eps, 0.0, 1.0)
    assert np.max(np.abs(eta_cal - etas_rec)) < 1e-12
    # Also verify global raw calibration bias bound <= max(eta_crit, eps) == eps (since delta <= eps)
    eta_dense = np.linspace(0.0, 1.0, 10001)
    assert np.max(np.abs(agl_bayes_optimal(eta_dense, eps=eps, delta=delta) - eta_dense)) <= eps + 1e-12

    # Assertion 6: Logit-space concavity on both tails & vanishing y=1 gradient on p < delta
    z_far_neg = np.array([-10.0])
    g_y1_neg10 = float(np.abs(agl_grad_logit(1, z_far_neg, eps=eps, delta=delta)[0]))
    g_bce_y1_neg10 = float(1.0 - sigmoid(z_far_neg)[0])
    assert g_y1_neg10 < 0.01 and g_y1_neg10 < g_bce_y1_neg10
    # Verify d^2 L / dz^2 < 0 on y=0 for p > y_max and on y=1 for p < min(p0, 0.5)
    hz = 1e-5
    y_max = 1.0 + eps - math.sqrt(eps * (1.0 + eps))
    z_y0_conc = math.log(y_max / (1.0 - y_max)) + 1.0
    d2_y0 = float((agl_grad_logit(0, np.array([z_y0_conc + hz]), eps, delta)[0]
                   - agl_grad_logit(0, np.array([z_y0_conc - hz]), eps, delta)[0]) / (2 * hz))
    assert d2_y0 < 0.0, f"Expected concave y=0 in z, got d2={d2_y0}"
    z_y1_conc = math.log(p0 / (1.0 - p0)) - 1.0
    d2_y1 = float((agl_grad_logit(1, np.array([z_y1_conc + hz]), eps, delta)[0]
                   - agl_grad_logit(1, np.array([z_y1_conc - hz]), eps, delta)[0]) / (2 * hz))
    assert d2_y1 < 0.0, f"Expected concave y=1 in z for p < p0, got d2={d2_y1}"

    print("[OK] All 6 mathematical assertions passed:")
    print(f"     1. C^0 & C^1 smoothness at p0={p0}: |dL_L - dL_R| = {abs(fd_left - fd_right):.2e}")
    print(f"     2. Convexity in p on [0, 1]: min Hessian = {agl_hess_prob(1, p_grid, eps, delta).min():.4f} >= 0")
    print(f"     3. Redescending y=0 logit grad at z=+12: AGL={g_agl_pos12:.2e} vs BCE={g_bce_pos12:.6f}")
    print(f"     4. Exact piecewise Bayes minimizer (all 3 Theorem 2 regions) matches to max err = {max_bayes_err:.2e}")
    print("     5. Closed-form de-biasing clip(y* - eps, 0, 1) recovers exact eta on [delta, 1 - eps]")
    print(f"     6. Logit-space concavity (d2_y0={d2_y0:.2e}<0, d2_y1={d2_y1:.2e}<0) & y=1 attenuation at z=-10: AGL={g_y1_neg10:.4f} vs BCE={g_bce_y1_neg10:.4f}")


def plot_figure_1() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.5,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(7.16, 5.45), dpi=300)
    outer = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)
    ax_a = fig.add_subplot(outer[0, 0])
    inner_b = outer[0, 1].subgridspec(2, 1, hspace=0.24)
    ax_b1 = fig.add_subplot(inner_b[0, 0])
    ax_b0 = fig.add_subplot(inner_b[1, 0], sharex=ax_b1)
    ax_c = fig.add_subplot(outer[1, 0])
    ax_d = fig.add_subplot(outer[1, 1])

    eps = 0.08
    delta = 0.015
    p0 = eps + delta

    # --- Panel (a): Probability-space Loss Shapes ---
    ax = ax_a
    p = np.linspace(0.002, 0.998, 1200)
    bce_y1 = -np.log(p)
    bce_y0 = -np.log(1.0 - p)
    agl_y1 = agl_loss_prob(1, p, eps=eps, delta=delta)
    agl_y0 = agl_loss_prob(0, p, eps=eps, delta=delta)

    ax.plot(p, bce_y1, "--", color="#555555", lw=1.3, label=r"BCE ($y=1$)")
    ax.plot(p, bce_y0, ":", color="#777777", lw=1.3, label=r"BCE ($y=0$)")
    ax.plot(p, agl_y1, "-", color="#0072B2", lw=1.8, label=rf"AGL ($y=1, \epsilon={eps}$)")
    ax.plot(p, agl_y0, "-", color="#D55E00", lw=1.8, label=rf"AGL ($y=0, \epsilon={eps}$)")
    ax.axvline(p0, color="#0072B2", ls="-.", lw=0.8, alpha=0.65)
    ax.axhline(-math.log(eps), color="#D55E00", ls="-.", lw=0.8, alpha=0.65)
    ax.text(p0 + 0.02, 3.65, r"$p_0=\epsilon+\delta$", color="#0072B2", fontsize=7.3)
    ax.text(0.56, -math.log(eps) + 0.18, r"$-\log\epsilon$ cap", color="#D55E00", fontsize=7.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 6.4)
    ax.set_xlabel(r"Predicted probability $\hat{y}$")
    ax.set_ylabel(r"Per-sample loss $\mathcal{L}(y,\hat{y})$")
    ax.set_title(r"(a) Asymmetric Loss Shapes ($\hat{y}$-Space)")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=1)

    # --- Panel (b): Unclipped Two-Subpanel Logit-Space Gradients (eps=0.05, delta=0.005) ---
    eps_b, delta_b = 0.05, 0.005
    p0_b = eps_b + delta_b
    z_p0 = math.log(p0_b / (1.0 - p0_b))        # -2.8438
    z_delta = math.log(delta_b / (1.0 - delta_b))  # -5.2933
    ymax_b = 1.0 + eps_b - math.sqrt(eps_b * (1.0 + eps_b))
    z_ymax = math.log(ymax_b / (1.0 - ymax_b))  # +1.5223

    z = np.linspace(-10.0, 10.0, 2000)
    pz = sigmoid(z)
    gbce_y1 = 1.0 - pz
    gbce_y0 = pz
    gagl_y1 = np.abs(agl_grad_logit(1, z, eps=eps_b, delta=delta_b))
    gagl_y0 = np.abs(agl_grad_logit(0, z, eps=eps_b, delta=delta_b))

    # Top subpanel: y = 1 (unclipped peak 10.40 + attenuation zone z < -5.29)
    ax_b1.axvspan(-10.0, z_p0, color="#0072B2", alpha=0.09, label=r"Concave in $z$")
    ax_b1.plot(z, gbce_y1, "--", color="#666666", lw=1.1, label=r"BCE ($y=1$)")
    ax_b1.plot(z, gagl_y1, "-", color="#0072B2", lw=1.7, label=r"AGL ($y=1$)")
    ax_b1.axvline(z_delta, color="#0072B2", ls=":", lw=0.9, alpha=0.8)
    ax_b1.plot([z_p0], [11.0 * (1.0 - p0_b)], "o", color="#0072B2", ms=3.0)
    ax_b1.annotate(
        r"Peak $10.4$ ($z=-2.84$)",
        xy=(z_p0, 11.0 * (1.0 - p0_b)),
        xytext=(-0.8, 9.2),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.8),
        fontsize=6.4,
        color="#0072B2",
    )
    ax_b1.text(
        -9.75,
        4.6,
        r"$\hat{y}\!<\!\delta$:" + "\n" + r"$\mathcal{O}(e^z/\delta)\!\to\!0$" + "\n(below BCE)",
        fontsize=5.8,
        color="#004D7A",
        linespacing=1.15,
    )
    ax_b1.set_xlim(-10, 10)
    ax_b1.set_ylim(-0.4, 11.8)
    ax_b1.set_ylabel(r"$|\partial\mathcal{L}/\partial z|_{y=1}$", fontsize=7.4)
    ax_b1.set_title(r"(b) Unclipped Logit Gradients ($\epsilon=0.05, \delta=0.005$)", fontsize=8.8)
    ax_b1.grid(True, ls=":", alpha=0.35)
    ax_b1.tick_params(labelbottom=False)
    ax_b1.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), frameon=True, framealpha=0.92, fontsize=5.9, ncol=1)

    # Bottom subpanel: y = 0 (redescending tail + concave-in-z region)
    ax_b0.axvspan(z_ymax, 10.0, color="#D55E00", alpha=0.09, label=r"Concave in $z$")
    ax_b0.plot(z, gbce_y0, "--", color="#666666", lw=1.1, label=r"BCE ($y=0$)")
    ax_b0.plot(z, gagl_y0, "-", color="#D55E00", lw=1.7, label=r"AGL ($y=0$)")
    g_peak0 = 1.0 + 2.0 * eps_b - 2.0 * math.sqrt(eps_b * (1.0 + eps_b))
    ax_b0.plot([z_ymax], [g_peak0], "o", color="#D55E00", ms=3.0)
    ax_b0.annotate(
        r"$\mathcal{O}(e^{-z}/\epsilon)\!\to\!0$",
        xy=(6.0, float(np.abs(agl_grad_logit(0, np.array([6.0]), eps_b, delta_b))[0])),
        xytext=(3.2, 0.36),
        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.8),
        fontsize=6.5,
        color="#D55E00",
    )
    ax_b0.set_xlim(-10, 10)
    ax_b0.set_ylim(-0.04, 1.12)
    ax_b0.set_xlabel(r"Logit $z$ ($\hat{y} = \sigma(z)$)")
    ax_b0.set_ylabel(r"$|\partial\mathcal{L}/\partial z|_{y=0}$", fontsize=7.4)
    ax_b0.grid(True, ls=":", alpha=0.35)
    ax_b0.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.0, ncol=1)

    # --- Panel (c): Exact Piecewise Bayes-Optimal Risk Minimizers (Theorem 2 Eq. 8) ---
    ax = ax_c
    eta = np.linspace(0.0, 1.0, 2000)
    eps_c1, eps_c2 = 0.05, 0.12
    ax.plot(eta, eta, "--", color="#333333", lw=1.4, label=r"BCE ($\hat{y}^*=\eta$)")
    ax.plot(eta, np.clip(eta + eps_c2 * (2 * eta - 1), 0, 1), "-.", color="#009E73", lw=1.5,
            label=rf"BCE+$\epsilon$ ($\epsilon={eps_c2}$)")
    ax.plot(eta, agl_bayes_optimal(eta, eps=eps_c1), "-", color="#56B4E9", lw=1.8,
            label=rf"AGL ($\epsilon={eps_c1}$)")
    ax.plot(eta, agl_bayes_optimal(eta, eps=eps_c2), "-", color="#0072B2", lw=2.0,
            label=rf"AGL ($\epsilon={eps_c2}$)")
    ax.axhline(0.5, color="#888888", ls=":", lw=0.9)
    ax.axvline(0.5 - eps_c2, color="#0072B2", ls=":", lw=0.9)
    ax.text(0.5 - eps_c2 + 0.02, 0.05, r"$\eta = 0.5 - \epsilon$", fontsize=7.2, color="#0072B2")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel(r"True conditional probability $\eta = \Pr(y=1\mid x)$")
    ax.set_ylabel(r"Bayes-optimal predictor $\hat{y}^*(\eta)$")
    ax.set_title("(c) Uniform Recall-Bias Shift")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel (d): Calibration Distortion & Closed-Form De-Biasing ---
    ax = ax_d
    eta_f = np.linspace(0.0, 1.0, 1000)
    eta_f_int = np.linspace(0.005, 0.995, 250)
    p_focal = focal_bayes_optimal(eta_f_int, gamma=2.0)
    p_agl_raw = agl_bayes_optimal(eta_f, eps=0.10)
    p_agl_cal = np.clip(p_agl_raw - 0.10, 0.0, 1.0)

    ax.plot(eta_f, eta_f, "--", color="#333333", lw=1.4, label=r"Perfect Calibration ($\hat{y}=\eta$)")
    ax.plot(eta_f_int, p_focal, "-.", color="#CC79A7", lw=1.7, label=r"Focal Loss ($\gamma=2.0$)")
    ax.plot(eta_f, p_agl_raw, ":", color="#0072B2", lw=1.8, label=r"AGL Raw ($\epsilon=0.10$)")
    ax.plot(eta_f, p_agl_cal, "-", color="#009E73", lw=1.9, alpha=0.85,
            label=r"AGL-Cal ($\mathrm{clip}(\hat{y}-\epsilon,0,1)$)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel(r"True conditional probability $\eta$")
    ax.set_ylabel(r"Predicted / Recovered score")
    ax.set_title("(d) Closed-Form De-Biasing vs. Focal")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {FIG_OUT}")


if __name__ == "__main__":
    verify_mathematical_assertions()
    plot_figure_1()
