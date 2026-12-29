"""Independent high-precision mathematical verification for AGL Loss (IEEE TNNLS R2 audit).

Does NOT import anything from experiments/ or scripts/.
Uses Python's decimal.Decimal (50 digits), float64, float32, and NumPy only.
"""

from __future__ import annotations

import json
import math
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

getcontext().prec = 50

OUT_JSON = Path(__file__).resolve().parent / "math_verification_results.json"


def d_exp(x: Decimal) -> Decimal:
    return x.exp()


def d_sigmoid(z: Decimal) -> Decimal:
    if z >= 0:
        return Decimal(1) / (Decimal(1) + (-z).exp())
    ez = z.exp()
    return ez / (Decimal(1) + ez)


def agl_loss_dec(y: int, p: Decimal, eps: Decimal, delta: Decimal) -> Decimal:
    p0 = eps + delta
    if y == 1:
        if p >= p0:
            return -(p - eps).ln()
        return -delta.ln() - (p - p0) / delta
    return -(Decimal(1) - p + eps).ln()


def agl_dp_dec(y: int, p: Decimal, eps: Decimal, delta: Decimal) -> Decimal:
    p0 = eps + delta
    if y == 1:
        return -Decimal(1) / (p - eps) if p >= p0 else -Decimal(1) / delta
    return Decimal(1) / (Decimal(1) - p + eps)


def agl_dz_dec(y: int, z: Decimal, eps: Decimal, delta: Decimal) -> Decimal:
    p = d_sigmoid(z)
    return agl_dp_dec(y, p, eps, delta) * p * (Decimal(1) - p)


def agl_bayes_dec(eta: Decimal, eps: Decimal, delta: Decimal) -> Decimal:
    eta_crit = delta / (Decimal(1) + eps + delta)
    if eta <= eta_crit:
        return Decimal(0)
    if eta < delta:
        return Decimal(1) + eps - ((Decimal(1) - eta) / eta) * delta
    val = eta + eps
    return val if val <= Decimal(1) else Decimal(1)


def risk_f64(p: float, eta: float, eps: float, delta: float) -> float:
    p0 = eps + delta
    if p >= p0:
        l1 = -math.log(p - eps)
    else:
        l1 = -math.log(delta) - (p - p0) / delta
    l0 = -math.log(1.0 - p + eps)
    return eta * l1 + (1.0 - eta) * l0


def golden_section_min(f, lo: float, hi: float, tol: float = 1e-13, max_iter: int = 200) -> float:
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = f(c), f(d)
    for _ in range(max_iter):
        if hi - lo < tol:
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = f(d)
    cand = [(lo, f(lo)), (0.5 * (lo + hi), f(0.5 * (lo + hi))), (hi, f(hi))]
    return min(cand, key=lambda kv: kv[1])[0]


def verify_delta_parameterization() -> List[Dict[str, Any]]:
    eps_strs = ["1e-7", "1e-6", "1e-5", "1e-4", "1e-3", "0.01", "0.03", "0.05", "0.10", "0.49"]
    rows: List[Dict[str, Any]] = []
    for es in eps_strs:
        e = Decimal(es)
        d = max(Decimal("0.1") * e, Decimal("1e-6"))
        p0 = e + d
        assert Decimal(0) < p0 < Decimal(1), f"p0 out of bounds at eps={es}"

        # C^0 & C^1 exact equality at p0
        l_right = -(p0 - e).ln()
        l_left = -d.ln()
        dl_right = -Decimal(1) / (p0 - e)
        dl_left = -Decimal(1) / d
        c0_err = abs(l_right - l_left)
        c1_err = abs(dl_right - dl_left)
        assert c0_err < Decimal("1e-45") and c1_err < Decimal("1e-45")

        lip_exact = max(Decimal(1) / d, Decimal(1) / e)
        inv_delta = Decimal(1) / d
        eta_crit = d / (Decimal(1) + e + d)
        max_raw_bias = max(eta_crit, e)
        delta_le_eps = bool(d <= e)
        if not delta_le_eps:
            assert es == "1e-7"
            assert lip_exact > inv_delta
            assert max_raw_bias > e

        rows.append(
            {
                "eps": float(e),
                "delta": float(d),
                "p0": float(p0),
                "delta_le_eps": delta_le_eps,
                "c0_err_dec50": float(c0_err),
                "c1_err_dec50": float(c1_err),
                "L_yhat_exact": float(lip_exact),
                "inv_delta": float(inv_delta),
                "eta_crit": float(eta_crit),
                "max_raw_bias": float(max_raw_bias),
            }
        )
    return rows


def verify_float32_float64_safety() -> Dict[str, Any]:
    zs_64 = np.linspace(-80.0, 80.0, 4001, dtype=np.float64)
    zs_32 = zs_64.astype(np.float32)
    max_abs_diff = 0.0
    for eps in (1e-7, 1e-3, 0.01, 0.05, 0.10):
        delta = max(0.1 * eps, 1e-6)
        p0 = eps + delta
        for dtype, zs in ((np.float64, zs_64), (np.float32, zs_32)):
            # Numerically stable sigmoid
            z_clip = np.clip(zs, -80.0, 80.0)
            p = np.where(z_clip >= 0, 1.0 / (1.0 + np.exp(-z_clip)), np.exp(z_clip) / (1.0 + np.exp(z_clip))).astype(dtype)
            # Safe positive branch as implemented in losses.py
            safe_pos = np.maximum(p - dtype(eps), dtype(delta))
            log_pos = -np.log(safe_pos)
            lin_pos = dtype(-math.log(delta)) - (p - dtype(p0)) / dtype(delta)
            l_pos = np.where(p >= dtype(p0), log_pos, lin_pos)
            l_neg = -np.log(dtype(1.0) - p + dtype(eps))
            assert np.all(np.isfinite(l_pos)) and np.all(np.isfinite(l_neg)), f"Non-finite in {dtype} eps={eps}"
            if dtype == np.float64:
                l_pos_64, l_neg_64 = l_pos, l_neg
            else:
                max_abs_diff = max(max_abs_diff, float(np.max(np.abs(l_pos.astype(np.float64) - l_pos_64))))
                max_abs_diff = max(max_abs_diff, float(np.max(np.abs(l_neg.astype(np.float64) - l_neg_64))))
    return {"z_range": [-80.0, 80.0], "all_finite_fp32_fp64": True, "max_fp32_vs_fp64_loss_diff": max_abs_diff}


def verify_theorem1_regularity() -> Dict[str, Any]:
    eps = Decimal("0.05")
    delta = Decimal("0.005")
    p0 = eps + delta
    h = Decimal("1e-20")

    # Central finite difference vs analytic 1st derivative on dense probability grid (incl. around p0)
    pts_f = np.unique(
        np.concatenate(
            [
                np.linspace(1e-6, 1.0 - 1e-6, 2001),
                np.linspace(0.055 - 1e-4, 0.055 + 1e-4, 41),
            ]
        )
    )
    max_fd_err_pos = 0.0
    max_fd_err_neg = 0.0
    prev_dp_pos = None
    prev_dp_neg = None
    max_slope_pos = 0.0
    max_slope_neg = 0.0
    for pf in pts_f:
        p = Decimal(str(pf))
        # avoid straddling exact knot in central diff
        if abs(p - p0) > Decimal("1e-18"):
            fd_pos = (agl_loss_dec(1, p + h, eps, delta) - agl_loss_dec(1, p - h, eps, delta)) / (2 * h)
            err_pos = float(abs(fd_pos - agl_dp_dec(1, p, eps, delta)))
            max_fd_err_pos = max(max_fd_err_pos, err_pos)
        fd_neg = (agl_loss_dec(0, p + h, eps, delta) - agl_loss_dec(0, p - h, eps, delta)) / (2 * h)
        err_neg = float(abs(fd_neg - agl_dp_dec(0, p, eps, delta)))
        max_fd_err_neg = max(max_fd_err_neg, err_neg)

        dp_pos = agl_dp_dec(1, p, eps, delta)
        dp_neg = agl_dp_dec(0, p, eps, delta)
        if prev_dp_pos is not None:
            assert dp_pos >= prev_dp_pos, f"Non-convex y=1 at p={p}"
        if prev_dp_neg is not None:
            assert dp_neg > prev_dp_neg, f"Non-strictly-convex y=0 at p={p}"
        prev_dp_pos, prev_dp_neg = dp_pos, dp_neg
        max_slope_pos = max(max_slope_pos, float(abs(dp_pos)))
        max_slope_neg = max(max_slope_neg, float(abs(dp_neg)))

    # Empirical secant Lipschitz check on float64 grid
    p_g = np.linspace(0.0, 1.0, 5000)
    l1 = np.array([float(agl_loss_dec(1, Decimal(str(x)), eps, delta)) for x in p_g])
    l0 = np.array([float(agl_loss_dec(0, Decimal(str(x)), eps, delta)) for x in p_g])
    sec_pos = float(np.max(np.abs(np.diff(l1)) / np.diff(p_g)))
    sec_neg = float(np.max(np.abs(np.diff(l0)) / np.diff(p_g)))
    assert abs(sec_pos - 200.0) < 1e-6 and sec_neg <= 20.0 + 1e-9

    # Confirm negative y=0 loss region for p < eps and constant-shift remark check
    l0_at_0 = float(agl_loss_dec(0, Decimal(0), eps, delta))
    expected_l0_0 = -math.log(1.0 + 0.05)
    assert abs(l0_at_0 - expected_l0_0) < 1e-15

    return {
        "max_fd_err_pos_dec50": max_fd_err_pos,
        "max_fd_err_neg_dec50": max_fd_err_neg,
        "monotone_dp_pos": True,
        "strictly_monotone_dp_neg": True,
        "max_abs_slope_pos": max_slope_pos,
        "max_abs_slope_neg": max_slope_neg,
        "empirical_secant_lip_pos": sec_pos,
        "empirical_secant_lip_neg": sec_neg,
        "exact_lip_eps_0.05": 200.0,
        "l0_at_0_negative": l0_at_0,
    }


def verify_proposition1_logit_grads() -> Dict[str, Any]:
    eps = Decimal("0.05")
    delta = Decimal("0.005")
    p0 = eps + delta
    hz = Decimal("1e-18")

    # Dense logit grid z in [-40, 40]
    zs = [Decimal(str(x)) for x in np.linspace(-40.0, 40.0, 801)]
    z_p0 = float((p0 / (Decimal(1) - p0)).ln())
    z_delta = float((delta / (Decimal(1) - delta)).ln())
    y_max = Decimal(1) + eps - (eps * (Decimal(1) + eps)).sqrt()
    z_ymax = float((y_max / (Decimal(1) - y_max)).ln())
    g0_peak_formula = Decimal(1) + 2 * eps - 2 * (eps * (Decimal(1) + eps)).sqrt()

    max_dz_err_pos = 0.0
    max_dz_err_neg = 0.0
    max_g1_seen = 0.0
    max_g0_seen = 0.0
    for z in zs:
        p = d_sigmoid(z)
        if abs(p - p0) > Decimal("1e-15"):
            fd1 = (agl_loss_dec(1, d_sigmoid(z + hz), eps, delta) - agl_loss_dec(1, d_sigmoid(z - hz), eps, delta)) / (2 * hz)
            max_dz_err_pos = max(max_dz_err_pos, float(abs(fd1 - agl_dz_dec(1, z, eps, delta))))
        fd0 = (agl_loss_dec(0, d_sigmoid(z + hz), eps, delta) - agl_loss_dec(0, d_sigmoid(z - hz), eps, delta)) / (2 * hz)
        max_dz_err_neg = max(max_dz_err_neg, float(abs(fd0 - agl_dz_dec(0, z, eps, delta))))

        g1 = abs(agl_dz_dec(1, z, eps, delta))
        g0 = abs(agl_dz_dec(0, z, eps, delta))
        max_g1_seen = max(max_g1_seen, float(g1))
        max_g0_seen = max(max_g0_seen, float(g0))
        bce_1 = Decimal(1) - p
        bce_0 = p
        # Regime checks
        assert g0 < bce_0 or float(z) < -35.0  # float-safe
        if p >= p0:
            assert g1 > bce_1
        elif p > delta:
            assert g1 > bce_1
        elif p < delta:
            assert g1 < bce_1

    # Check exact peak values
    g1_at_p0 = float(abs(agl_dz_dec(1, Decimal(str(z_p0)), eps, delta)))
    g1_peak_formula = float(Decimal(11) * (Decimal(1) - p0))
    assert abs(g1_at_p0 - g1_peak_formula) < 1e-12
    g0_at_ymax = float(agl_dz_dec(0, Decimal(str(z_ymax)), eps, delta))
    assert abs(g0_at_ymax - float(g0_peak_formula)) < 1e-12

    # Check z = +12 numerical example in main.tex L220
    g0_z12 = float(agl_dz_dec(0, Decimal("12"), eps, delta))
    bce0_z12 = float(d_sigmoid(Decimal("12")))

    # Check asymptotic ratios
    ratio_y0_pos40 = float(agl_dz_dec(0, Decimal("40"), eps, delta) / ((-Decimal("40")).exp() / eps))
    ratio_y1_neg40 = float(abs(agl_dz_dec(1, Decimal("-40"), eps, delta)) / (Decimal("-40").exp() / delta))
    assert abs(ratio_y0_pos40 - 1.0) < 1e-10
    assert abs(ratio_y1_neg40 - 1.0) < 1e-10

    # Check logit-space second-derivative concavity on both tails
    def d2z(y: int, z_f: float) -> float:
        zf = Decimal(str(z_f))
        return float((agl_dz_dec(y, zf + Decimal("1e-10"), eps, delta) - agl_dz_dec(y, zf - Decimal("1e-10"), eps, delta)) / Decimal("2e-10"))

    d2_y0_tail = [d2z(0, zv) for zv in (z_ymax + 0.1, z_ymax + 1.0, 5.0, 10.0)]
    d2_y1_tail = [d2z(1, zv) for zv in (z_p0 - 0.1, z_delta, -10.0, -20.0)]
    d2_y0_conv = [d2z(0, zv) for zv in (-5.0, 0.0, z_ymax - 0.1)]
    d2_y1_conv = [d2z(1, zv) for zv in (z_p0 + 0.1, 0.0, 5.0)]
    assert all(v < 0 for v in d2_y0_tail) and all(v < 0 for v in d2_y1_tail)
    assert all(v > 0 for v in d2_y0_conv) and all(v > 0 for v in d2_y1_conv)

    # Check exact y=1 upper bound -log(delta) + p0/delta
    l1_at_0 = float(agl_loss_dec(1, Decimal(0), eps, delta))
    expected_l1_0 = -math.log(0.005) + 0.055 / 0.005
    assert abs(l1_at_0 - expected_l1_0) < 1e-12

    return {
        "max_dz_err_pos_dec50": max_dz_err_pos,
        "max_dz_err_neg_dec50": max_dz_err_neg,
        "z_p0_eps_0.05": z_p0,
        "z_delta_eps_0.05": z_delta,
        "y_max_eps_0.05": float(y_max),
        "z_ymax_eps_0.05": z_ymax,
        "g1_peak_at_p0": g1_at_p0,
        "g1_peak_formula": g1_peak_formula,
        "g0_peak_at_ymax": g0_at_ymax,
        "g0_z_plus12": g0_z12,
        "bce0_z_plus12": bce0_z12,
        "asymp_ratio_y0_z40": ratio_y0_pos40,
        "asymp_ratio_y1_zneg40": ratio_y1_neg40,
        "d2_y0_concave_samples": d2_y0_tail,
        "d2_y1_concave_samples": d2_y1_tail,
        "l1_at_0_upper_bound": l1_at_0,
    }


def verify_theorem2_bayes() -> Dict[str, Any]:
    results = {}
    for eps_f in (1e-7, 1e-6, 0.01, 0.05, 0.10):
        delta_f = max(0.1 * eps_f, 1e-6)
        eta_crit = delta_f / (1.0 + eps_f + delta_f)
        eta_0 = delta_f / (1.0 + delta_f)
        etas = np.unique(
            np.concatenate(
                [
                    np.array([0.0, 0.5 * eta_crit, eta_crit, 0.5 * (eta_crit + eta_0), eta_0, 0.5 * (eta_0 + delta_f), delta_f, 0.5 - eps_f, 1.0 - eps_f, 1.0 - 0.5 * eps_f, 1.0]),
                    np.linspace(0.0, 1.0, 201),
                    np.linspace(0.0, min(2.0 * delta_f, 0.5), 51),
                ]
            )
        )
        max_err = 0.0
        max_raw_bias = 0.0
        max_rec_err_interior = 0.0
        max_cal_err_lower = 0.0
        max_cal_err_upper = 0.0
        p0 = eps_f + delta_f
        for eta in etas:
            # Minimize separately on [0, p0] and [p0, 1] to avoid knot issues, then pick global min
            p_l = golden_section_min(lambda p: risk_f64(p, eta, eps_f, delta_f), 0.0, p0, tol=1e-13)
            p_r = golden_section_min(lambda p: risk_f64(p, eta, eps_f, delta_f), p0, 1.0, tol=1e-13)
            p_star = p_l if risk_f64(p_l, eta, eps_f, delta_f) <= risk_f64(p_r, eta, eps_f, delta_f) else p_r
            p_ana = float(agl_bayes_dec(Decimal(str(eta)), Decimal(str(eps_f)), Decimal(str(delta_f))))
            max_err = max(max_err, abs(p_star - p_ana))
            max_raw_bias = max(max_raw_bias, abs(p_ana - eta))
            eta_cal = min(1.0, max(0.0, p_ana - eps_f))
            if delta_f <= eta <= 1.0 - eps_f:
                max_rec_err_interior = max(max_rec_err_interior, abs(eta_cal - eta))
            elif eta < delta_f:
                max_cal_err_lower = max(max_cal_err_lower, abs(eta_cal - eta))
            else:
                max_cal_err_upper = max(max_cal_err_upper, abs(eta_cal - eta))

        # Threshold shift check when delta <= 0.5 - eps
        thresh_ok = True
        if delta_f <= 0.5 - eps_f:
            for off in (-1e-6, 0.0, 1e-6):
                e_t = 0.5 - eps_f + off
                p_t = float(agl_bayes_dec(Decimal(str(e_t)), Decimal(str(eps_f)), Decimal(str(delta_f))))
                if off < 0 and p_t >= 0.5:
                    thresh_ok = False
                if off >= 0 and p_t < 0.5 - 1e-15:
                    thresh_ok = False

        # Population 15-bin ECE simulation on Uniform(0,1) eta
        eta_pop = np.linspace(0.0, 1.0, 100001)
        p_pop = np.array([float(agl_bayes_dec(Decimal(str(x)), Decimal(str(eps_f)), Decimal(str(delta_f)))) for x in eta_pop])
        bins = np.linspace(0.0, 1.0, 16)
        pop_ece = 0.0
        for b in range(15):
            lo, hi = bins[b], bins[b + 1]
            mask = (p_pop >= lo) & (p_pop <= hi if b == 14 else p_pop < hi)
            if mask.any():
                pop_ece += (mask.sum() / len(p_pop)) * abs(float(eta_pop[mask].mean()) - float(p_pop[mask].mean()))

        bound_expected = max(eta_crit, eps_f)
        assert max_err < 1e-7, f"Bayes err {max_err} at eps={eps_f}"
        assert max_raw_bias <= bound_expected + 1e-12
        assert pop_ece <= bound_expected + 1e-12
        assert max_rec_err_interior < 1e-14
        assert max_cal_err_lower <= eta_0 + 1e-12 < delta_f + 1e-12
        assert max_cal_err_upper <= eps_f + 1e-12

        results[f"eps_{eps_f}"] = {
            "delta": delta_f,
            "eta_crit": eta_crit,
            "eta_0": eta_0,
            "max_golden_vs_analytic_err": max_err,
            "max_raw_bias": max_raw_bias,
            "theoretical_raw_bound": bound_expected,
            "bound_equals_eps": bool(delta_f <= eps_f),
            "pop_15bin_ece_uniform": pop_ece,
            "max_cal_err_interior": max_rec_err_interior,
            "max_cal_err_lower": max_cal_err_lower,
            "max_cal_err_upper": max_cal_err_upper,
            "threshold_shift_exact": thresh_ok,
        }
    return results


def verify_taxonomy_and_baselines() -> Dict[str, Any]:
    rng = np.random.default_rng(2026)
    z1 = rng.normal(0, 3.0, 200)
    z0 = rng.normal(0, 3.0, 200)
    p1 = 1.0 / (1.0 + np.exp(-(z1 - z0)))
    p0 = 1.0 - p1

    # 1. K=2 JAL softmax vs 1-logit equivalence
    a_jal = 2.0
    max_nce_err = 0.0
    max_amse_err = 0.0
    for y in (0, 1):
        py = p1 if y == 1 else p0
        nce_sm = -np.log(py) / (-np.log(p0) - np.log(p1))
        pt = y * p1 + (1 - y) * (1 - p1)
        nce_1l = -np.log(pt) / (-np.log(p1) - np.log(1 - p1))
        amse_sm = 0.5 * (((a_jal if y == 0 else 0.0) - p0) ** 2 + ((a_jal if y == 1 else 0.0) - p1) ** 2)
        amse_1l = 0.5 * ((a_jal - pt) ** 2 + (1.0 - pt) ** 2)
        max_nce_err = max(max_nce_err, float(np.max(np.abs(nce_sm - nce_1l))))
        max_amse_err = max(max_amse_err, float(np.max(np.abs(amse_sm - amse_1l))))

    # 2. Exact closed-form inverses on eta grid
    eta = np.linspace(0.02, 0.98, 97)
    eps = 0.05
    # BCE+eps
    y_beps = np.clip((1 + 2 * eps) * eta - eps, 0.0, 1.0)
    rec_beps = np.clip((y_beps + eps) / (1 + 2 * eps), 0.0, 1.0)
    err_beps = float(np.max(np.abs(rec_beps - eta[(y_beps > 0) & (y_beps < 1)]))) if False else float(
        np.max(np.abs(rec_beps[(y_beps > 0) & (y_beps < 1)] - eta[(y_beps > 0) & (y_beps < 1)]))
    )
    # Label smoothing (alpha=0.1)
    al = 0.1
    y_ls = (1 - al) * eta + 0.5 * al
    err_ls = float(np.max(np.abs(np.clip((y_ls - 0.5 * al) / (1 - al), 0, 1) - eta)))
    # WBCE (w+=5)
    w = 5.0
    y_wb = (w * eta) / (w * eta + 1 - eta)
    err_wb = float(np.max(np.abs(y_wb / (y_wb + w * (1 - y_wb)) - eta)))
    # Logit Adjustment (pi=0.1, tau=1.0)
    pi = 0.1
    off = math.log(pi / (1 - pi))
    z_la = np.log(eta / (1 - eta)) - off
    err_la = float(np.max(np.abs(1.0 / (1.0 + np.exp(-(z_la + off))) - eta)))
    # GCE (q=0.7)
    q = 0.7
    y_gce = (eta ** (1 / (1 - q))) / (eta ** (1 / (1 - q)) + (1 - eta) ** (1 / (1 - q)))
    err_gce = float(np.max(np.abs((y_gce ** (1 - q)) / (y_gce ** (1 - q) + (1 - y_gce) ** (1 - q)) - eta)))

    # 3. Canonical ASL (gamma+=0, gamma-=4, m=0.05) bound and tail
    m = 0.05
    asl_y0_cap = -((1.0 - m) ** 4) * math.log(m)
    z_tail = np.array([10.0, 15.0, 20.0])
    p_t = 1.0 / (1.0 + np.exp(-z_tail))
    pm = p_t - m
    # d/dz [ -pm^4 log(1-pm) ] = [ -4 pm^3 log(1-pm) + pm^4/(1-pm) ] * p_t(1-p_t)
    asl_grad_z = (-4.0 * pm**3 * np.log(1 - pm) + pm**4 / (1 - pm)) * p_t * (1 - p_t)
    asl_ratio = float(asl_grad_z[-1] / math.exp(-20.0))

    # 4. Un-focused margin-only ASL (gamma+=0, gamma-=0, m=0.05) prior-art comparison!
    dead_zone_asl0 = m / (1.0 + m)
    delta_agl = 0.1 * m
    dead_zone_agl = delta_agl / (1.0 + m + delta_agl)
    p_g = np.linspace(1e-7, 1.0 - 1e-7, 100001)
    pm_g = np.maximum(p_g - m, 0.0)
    max_asl0_err = 0.0
    for e_val in [0.01, 0.04, m / (1 + m), 0.10, 0.45, 0.90, 0.98]:
        r = -e_val * np.log(p_g) - (1 - e_val) * np.log(1.0 - pm_g)
        p_num = float(p_g[int(np.argmin(r))])
        p_ana = m if e_val <= dead_zone_asl0 else min(1.0, (1.0 + m) * e_val)
        max_asl0_err = max(max_asl0_err, abs(p_num - p_ana))

    return {
        "jal_k2_max_nce_diff": max_nce_err,
        "jal_k2_max_amse_diff": max_amse_err,
        "closed_form_inverse_max_errs": {
            "bce_eps": err_beps,
            "label_smoothing": err_ls,
            "wbce": err_wb,
            "logit_adj": err_la,
            "gce_q0.7": err_gce,
        },
        "canonical_asl_y0_cap": asl_y0_cap,
        "canonical_asl_grad_at_z20": float(asl_grad_z[-1]),
        "canonical_asl_grad_over_exp_negz_at_z20": asl_ratio,
        "margin_only_asl_m0.05": {
            "dead_zone_upper_eta": dead_zone_asl0,
            "agl_dead_zone_eta_crit": dead_zone_agl,
            "dead_zone_width_ratio": dead_zone_asl0 / dead_zone_agl,
            "max_bayes_min_err": max_asl0_err,
        },
    }


def main() -> None:
    report = {
        "delta_parameterization": verify_delta_parameterization(),
        "fp32_fp64_safety": verify_float32_float64_safety(),
        "theorem1_regularity": verify_theorem1_regularity(),
        "proposition1_logit_grads": verify_proposition1_logit_grads(),
        "theorem2_bayes": verify_theorem2_bayes(),
        "taxonomy_and_baselines": verify_taxonomy_and_baselines(),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[OK] Independent mathematical verification passed all assertions.")
    print(f"     Saved: {OUT_JSON}")
    print(f"     eps=1e-7 edge: delta={report['delta_parameterization'][0]['delta']} > eps, L_yhat={report['delta_parameterization'][0]['L_yhat_exact']:.1e}, eta_crit={report['delta_parameterization'][0]['eta_crit']:.3e}")
    print(f"     FP32 vs FP64 max loss diff over [-80,80]: {report['fp32_fp64_safety']['max_fp32_vs_fp64_loss_diff']:.2e}")
    print(f"     Prop.1 z=+12: AGL={report['proposition1_logit_grads']['g0_z_plus12']:.6e} vs BCE={report['proposition1_logit_grads']['bce0_z_plus12']:.6f}")
    print(f"     Margin-only ASL dead-zone / AGL dead-zone at m=eps=0.05: {report['taxonomy_and_baselines']['margin_only_asl_m0.05']['dead_zone_width_ratio']:.2f}x")


if __name__ == "__main__":
    main()
