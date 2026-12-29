"""Evaluation and calibration metrics for binary classification experiments."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece_and_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability summaries."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers: List[float] = []
    bin_conf: List[Optional[float]] = []
    bin_acc: List[Optional[float]] = []
    bin_counts: List[int] = []

    ece = 0.0
    n = len(y_true)
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        bin_centers.append(float(0.5 * (lo + hi)))
        bin_counts.append(count)
        if count == 0:
            bin_conf.append(None)
            bin_acc.append(None)
            continue
        conf_b = float(y_prob[mask].mean())
        acc_b = float(y_true[mask].mean())
        bin_conf.append(conf_b)
        bin_acc.append(acc_b)
        if n > 0:
            ece += (count / n) * abs(acc_b - conf_b)

    return {
        "ece": float(ece),
        "bin_centers": bin_centers,
        "bin_conf": bin_conf,
        "bin_acc": bin_acc,
        "bin_counts": bin_counts,
    }


def _threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    g_mean = float(np.sqrt(tpr * tnr))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tnr),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "g_mean": g_mean,
    }


def _sanitize_probs(y_prob: np.ndarray) -> Tuple[np.ndarray, bool]:
    arr = np.asarray(y_prob, dtype=np.float64).ravel()
    had_nan = bool(not np.all(np.isfinite(arr)))
    clean = np.clip(np.nan_to_num(arr, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return clean, had_nan


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select the exact validation threshold maximizing F1 across (0, 1) via PR curve.

    Using ``precision_recall_curve`` evaluates every unique candidate threshold
    (including <0.05 for extreme imbalance like creditcard 0.17% and >0.95 for
    probability-shifted losses like ASL/WBCE) in O(N log N). Ties are broken
    nearest 0.5.
    """
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_prob, _ = _sanitize_probs(y_prob)
    if len(np.unique(y_true)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    p_vals = precision[:-1]
    r_vals = recall[:-1]
    denom = p_vals + r_vals
    f1s = np.where(denom > 0.0, 2.0 * p_vals * r_vals / np.maximum(denom, 1e-12), 0.0)
    best_f1 = float(np.max(f1s))
    if best_f1 <= 0.0:
        return 0.5
    cand_idx = np.where(f1s >= best_f1 - 1e-12)[0]
    cand_t = thresholds[cand_idx]
    best_t = float(cand_t[int(np.argmin(np.abs(cand_t - 0.5)))])
    return best_t


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    opt_threshold: Optional[float] = None,
    agl_eps: Optional[float] = None,
    cal_mode: str = "agl",
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute discrimination, threshold-tuned, and calibration metrics."""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_prob, had_nan = _sanitize_probs(y_prob)

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else float("nan")
    brier = float(brier_score_loss(y_true, y_prob))
    cal_info = compute_ece_and_bins(y_true, y_prob, n_bins=n_bins)

    out: Dict[str, Any] = {
        **_threshold_metrics(y_true, y_prob, threshold=threshold),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "ece": cal_info["ece"],
        "had_nan": had_nan,
        "reliability_bins": cal_info,
    }

    if opt_threshold is not None:
        opt_tm = _threshold_metrics(y_true, y_prob, threshold=float(opt_threshold))
        out.update(
            {
                "opt_threshold": float(opt_threshold),
                "opt_accuracy": opt_tm["accuracy"],
                "opt_precision": opt_tm["precision"],
                "opt_recall": opt_tm["recall"],
                "opt_f1": opt_tm["f1"],
                "opt_g_mean": opt_tm["g_mean"],
            }
        )

    if agl_eps is not None and agl_eps > 0.0:
        eps_f = float(agl_eps)
        if cal_mode == "bce_eps":
            # Exact inverse of symmetric BCE+eps Bayes minimizer: y* = (1 + 2*eps)*eta - eps
            y_cal = np.clip((y_prob + eps_f) / (1.0 + 2.0 * eps_f), 0.0, 1.0)
        else:
            # Closed-form analytic AGL de-biasing derived in Sec. III: eta_cal = clip(y_hat - eps, 0, 1)
            y_cal = np.clip(y_prob - eps_f, 0.0, 1.0)
        cal_tm = _threshold_metrics(y_true, y_cal, threshold=threshold)
        cal_brier = float(brier_score_loss(y_true, y_cal))
        cal_bins = compute_ece_and_bins(y_true, y_cal, n_bins=n_bins)
        out.update(
            {
                "cal_accuracy": cal_tm["accuracy"],
                "cal_precision": cal_tm["precision"],
                "cal_recall": cal_tm["recall"],
                "cal_f1": cal_tm["f1"],
                "cal_g_mean": cal_tm["g_mean"],
                "cal_brier": cal_brier,
                "cal_ece": cal_bins["ece"],
                "cal_reliability_bins": cal_bins,
            }
        )

    return out


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64).ravel(), -60.0, 60.0)
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_true: np.ndarray,
    t_min: float = 0.05,
    t_max: float = 20.0,
) -> float:
    """Fit 1-parameter scalar temperature T > 0 minimizing binary NLL on validation logits.

    Uses pure NumPy golden-section search in log(T) over [log(t_min), log(t_max)],
    requiring zero external optimization libraries and guaranteeing finite T*.
    """
    z = np.asarray(val_logits, dtype=np.float64).ravel()
    y = np.asarray(val_true, dtype=np.float64).ravel()
    finite = np.isfinite(z) & np.isfinite(y)
    if finite.sum() < 2:
        return 1.0
    z = np.clip(z[finite], -60.0, 60.0)
    y = y[finite]

    def nll_at_log_t(log_t: float) -> float:
        t = float(np.exp(log_t))
        s = z / t
        # Numerically stable binary NLL: softplus(s) - y * s (warning-free across all s)
        sp = np.maximum(s, 0.0) + np.log1p(np.exp(-np.abs(s)))
        return float(np.mean(sp - y * s))

    # Coarse grid to bracket global minimum safely, then golden-section refinement
    grid = np.linspace(np.log(t_min), np.log(t_max), 81)
    vals = [nll_at_log_t(g) for g in grid]
    best_i = int(np.argmin(vals))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])
    phi = 0.5 * (np.sqrt(5.0) - 1.0)
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = nll_at_log_t(c), nll_at_log_t(d)
    for _ in range(50):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = nll_at_log_t(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = nll_at_log_t(d)
    best_log_t = 0.5 * (lo + hi)
    return float(np.exp(best_log_t))


def apply_closed_form_inverse(
    y_prob: np.ndarray,
    loss_name: str,
    *,
    eps: float = 0.01,
    pos_weight: float = 1.0,
    pos_rate: float = 0.5,
    q: float = 0.7,
    smoothing: float = 0.1,
    tau: float = 1.0,
    logits: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Return exact zero-parameter closed-form calibrated posterior estimate if it exists."""
    p, _ = _sanitize_probs(y_prob)
    key = loss_name.lower().strip()
    if key in ("agl", "agl_05"):
        e = 0.05 if key == "agl_05" else float(eps)
        return np.clip(p - e, 0.0, 1.0)
    if key == "bce_eps":
        e = float(eps)
        return np.clip((p + e) / (1.0 + 2.0 * e), 0.0, 1.0)
    if key == "wbce":
        w = max(float(pos_weight), 1e-8)
        denom = p + w * (1.0 - p)
        return np.clip(p / np.maximum(denom, 1e-12), 0.0, 1.0)
    if key == "logit_adj":
        pi = min(max(float(pos_rate), 1e-6), 1.0 - 1e-6)
        offset = float(tau) * float(np.log(pi / (1.0 - pi)))
        if logits is not None:
            return _sigmoid_np(np.asarray(logits, dtype=np.float64).ravel() + offset)
        w = ((1.0 - pi) / pi) ** float(tau)
        denom = p + w * (1.0 - p)
        return np.clip(p / np.maximum(denom, 1e-12), 0.0, 1.0)
    if key == "gce":
        # Exact inverse of y* = eta^{1/(1-q)} / (eta^{1/(1-q)} + (1-eta)^{1/(1-q)})
        power = 1.0 - float(q)
        p_safe = np.clip(p, 0.0, 1.0)
        a = np.power(p_safe, power)
        b = np.power(1.0 - p_safe, power)
        return np.clip(a / np.maximum(a + b, 1e-12), 0.0, 1.0)
    if key == "label_smoothing":
        # Exact inverse of y* = (1 - alpha) * eta + alpha / 2
        alpha = float(smoothing)
        return np.clip((p - 0.5 * alpha) / max(1.0 - alpha, 1e-8), 0.0, 1.0)
    return None


def compute_calibration_suite_metrics(
    test_true: np.ndarray,
    test_logits: np.ndarray,
    val_true: np.ndarray,
    val_logits: np.ndarray,
    loss_name: str,
    *,
    eps: float = 0.01,
    pos_weight: float = 1.0,
    pos_rate: float = 0.5,
    q: float = 0.7,
    smoothing: float = 0.1,
    tau: float = 1.0,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute raw, closed-form de-biased, temperature-scaled, and shifted-threshold metrics."""
    val_prob = _sigmoid_np(val_logits)
    test_prob = _sigmoid_np(test_logits)
    opt_t = find_optimal_threshold(val_true, val_prob)

    base = compute_all_metrics(
        test_true,
        test_prob,
        threshold=0.5,
        opt_threshold=opt_t,
        agl_eps=None,
        n_bins=n_bins,
    )

    # 1. Exact closed-form inverse (for AGL, BCE+eps, WBCE, LogitAdj, GCE, Label Smoothing)
    cf_prob = apply_closed_form_inverse(
        test_prob,
        loss_name,
        eps=eps,
        pos_weight=pos_weight,
        pos_rate=pos_rate,
        q=q,
        smoothing=smoothing,
        tau=tau,
        logits=test_logits,
    )
    if cf_prob is not None:
        cf_tm = _threshold_metrics(test_true, cf_prob, threshold=0.5)
        cf_bins = compute_ece_and_bins(test_true, cf_prob, n_bins=n_bins)
        base.update(
            {
                "cf_available": True,
                "cf_recall": cf_tm["recall"],
                "cf_f1": cf_tm["f1"],
                "cf_ece": cf_bins["ece"],
                "cf_brier": float(brier_score_loss(test_true, cf_prob)),
            }
        )
    else:
        base["cf_available"] = False

    # 2. 1-parameter validation-fitted temperature scaling (every loss)
    t_star = fit_temperature_scaling(val_logits, val_true)
    ts_prob = _sigmoid_np(np.asarray(test_logits, dtype=np.float64).ravel() / t_star)
    ts_tm = _threshold_metrics(test_true, ts_prob, threshold=0.5)
    ts_bins = compute_ece_and_bins(test_true, ts_prob, n_bins=n_bins)
    base.update(
        {
            "ts_temperature": float(t_star),
            "ts_recall": ts_tm["recall"],
            "ts_f1": ts_tm["f1"],
            "ts_ece": ts_bins["ece"],
            "ts_brier": float(brier_score_loss(test_true, ts_prob)),
        }
    )

    # 3. Direct post-hoc threshold shifts tau = 0.5 - eps (especially for BCE vs AGL comparison)
    shifted = {}
    for sh_eps in (0.01, 0.03, 0.05, 0.10):
        sh_t = 0.5 - sh_eps
        tm_raw = _threshold_metrics(test_true, test_prob, threshold=sh_t)
        tm_ts = _threshold_metrics(test_true, ts_prob, threshold=sh_t)
        shifted[f"eps_{sh_eps}"] = {
            "threshold": sh_t,
            "raw_recall": tm_raw["recall"],
            "raw_f1": tm_raw["f1"],
            "ts_recall": tm_ts["recall"],
            "ts_f1": tm_ts["f1"],
        }
    base["shifted_thresholds"] = shifted
    return base
