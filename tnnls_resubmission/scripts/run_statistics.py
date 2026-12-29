"""Pure stdlib + NumPy statistical validation and IEEE LaTeX table generator.

Computes 3-seed mean +- std summaries across all 5 GPU benchmark suites
(1,470 runs total), applies the Demšar (2006) two-level statistical framework
at both the task level (N=18 model-dataset pairs) and the strictly independent
dataset-averaged level (N=9 datasets), and exports publication-ready IEEE
booktabs LaTeX tables directly to ``manuscript/tables/`` and
``results/stats_summary/``.

Zero external dependencies beyond Python stdlib and NumPy.

Usage (from tnnls_resubmission/):
  python3 scripts/run_statistics.py
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "results"
OUT_DIR = RESULTS_ROOT / "stats_summary"
TEX_DIR = ROOT / "manuscript" / "tables"

LOSS_ORDER = ["bce", "wbce", "focal", "gce", "asl", "agce", "jal", "agl"]
LOSS_SHORT = {
    "bce": "BCE",
    "wbce": "WBCE",
    "focal": "Focal",
    "gce": "GCE",
    "asl": "ASL",
    "agce": "AGCE",
    "jal": "JAL",
    "agl": r"\textbf{AGL}",
}
LOSS_YEAR = {
    "bce": "BCE",
    "wbce": "WBCE",
    "focal": "Focal (2017)",
    "gce": "GCE (2018)",
    "asl": "ASL (2021)",
    "agce": "AGCE (2023)",
    "jal": "JAL (2025)",
    "agl": r"\textbf{AGL (Ours)}",
}
LOSS_PLAIN = {
    "bce": "BCE",
    "wbce": "WBCE",
    "focal": "Focal",
    "gce": "GCE",
    "sce": "SCE",
    "asl": "ASL",
    "agce": "AGCE",
    "jal": "JAL",
    "label_smoothing": "Label Smooth.",
    "bce_eps": r"$\mathcal{L}_{\mathrm{BCE},\epsilon}$",
    "logit_adj": "Logit Adj.",
    "agl": r"\textbf{AGL}",
    "agl_05": r"\textbf{AGL-0.05}",
}

DS_DISPLAY = {
    "adult": "Adult",
    "cdc_diabetes": "CDC Diabetes",
    "creditcard": "Credit Card",
    "cats_dogs": "Cats vs.\\ Dogs",
    "pcam": "PCam",
    "celeba": "CelebA",
    "sst2": "SST-2",
    "imdb": "IMDB",
    "civil_comments": "CivilComments",
    "cifar10_bin": "CIFAR-10 Bin.",
}

MODEL_DISPLAY = {
    "mlp": "MLP",
    "resnet18": "ResNet-18",
    "efficientnet_b0": "EffNet-B0",
    "bert": "BERT",
    "distilbert": "DistilBERT",
    "bilstm": "BiLSTM",
    "cifar_resnet18": "CIFAR-R18",
}

DOMAIN_ORDER = ["tabular", "vision", "text"]
DATASET_ORDER = [
    "adult",
    "cdc_diabetes",
    "creditcard",
    "cats_dogs",
    "pcam",
    "celeba",
    "sst2",
    "imdb",
    "civil_comments",
]
MODEL_ORDER = ["mlp", "resnet18", "efficientnet_b0", "bert", "distilbert", "bilstm"]


# ---------------------------------------------------------------------------
# Basic I/O & Numerics
# ---------------------------------------------------------------------------

def load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def safe_float(val: Any) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        x = float(val)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return float("nan"), float("nan")
    arr = np.asarray(clean, dtype=np.float64)
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return m, s


def fmt_val(val: float, digits: int = 3) -> str:
    if not math.isfinite(val):
        return "--"
    return f"{val:.{digits}f}"


def fmt_ms(m: float, s: float, digits: int = 3, bold: bool = False) -> str:
    if not math.isfinite(m):
        return "--"
    sd = 0.0 if not math.isfinite(s) else s
    txt = f"{m:.{digits}f}$\\pm${sd:.{digits}f}"
    return rf"\textbf{{{txt}}}" if bold else txt


def is_display_best(val: float, best: float, digits: int = 3) -> bool:
    return math.isfinite(val) and math.isfinite(best) and (f"{val:.{digits}f}" == f"{best:.{digits}f}")


def fmt_p(p: float, wrap_math: bool = True, bold: bool = False) -> str:
    if not math.isfinite(p):
        return "--"
    if p < 1e-4:
        body = r"\boldsymbol{<10^{-4}}" if bold else "<10^{-4}"
        return f"${body}$" if wrap_math else body
    if p < 0.001:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10.0 ** exp)
        raw = f"{mant:.1f}\\!\\times\\!10^{{{exp}}}"
        body = rf"\boldsymbol{{{raw}}}" if bold else raw
        return f"${body}$" if wrap_math else body
    return rf"\textbf{{{p:.4f}}}" if bold else f"{p:.4f}"


def fmt_bf(bf: float) -> str:
    if not math.isfinite(bf):
        return "--"
    if bf >= 100.0:
        return f"{bf:.1f}"
    if bf >= 10.0:
        return f"{bf:.1f}"
    return f"{bf:.2f}"


# ---------------------------------------------------------------------------
# Exact Statistical Tests (Pure NumPy + Math)
# ---------------------------------------------------------------------------

def avg_ranks(mat: np.ndarray, ascending: bool = False) -> np.ndarray:
    """Compute tie-adjusted average ranks (rank 1 = best) across rows of ``mat``."""
    n, k = mat.shape
    rmat = np.empty_like(mat, dtype=np.float64)
    for i in range(n):
        vals = mat[i] if ascending else -mat[i]
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(k, dtype=np.float64)
        idx = 0
        while idx < k:
            j = idx
            while j + 1 < k and abs(vals[order[j + 1]] - vals[order[idx]]) < 1e-12:
                j += 1
            r = 0.5 * (idx + j) + 1.0
            for t in range(idx, j + 1):
                ranks[order[t]] = r
            idx = j + 1
        rmat[i] = ranks
    return rmat


def chi2_survival(x: float, df: int) -> float:
    """Exact survival function P(X >= x) for chi-square(df) via numerical integration."""
    if x <= 0.0:
        return 1.0
    # Upper tail integral over [x, upper] using fine grid (and adaptive upper bound)
    upper = max(x + 120.0, float(df) + 15.0 * math.sqrt(2.0 * df) + 60.0)
    # Use log-spaced shifted grid near x for sharp resolution
    u = np.linspace(0.0, math.log1p(upper - x), 80001)
    xs = x + np.expm1(u)
    log_pdf = (
        (0.5 * df - 1.0) * np.log(np.maximum(xs, 1e-300))
        - 0.5 * xs
        - 0.5 * df * math.log(2.0)
        - math.lgamma(0.5 * df)
    )
    pdf = np.exp(np.clip(log_pdf, -700.0, 50.0))
    return float(min(1.0, max(0.0, np.trapezoid(pdf, xs))))


def student_t_two_sided_p(t_val: float, df: int) -> float:
    """Exact two-sided p-value for Student-t(df) via numerical integration."""
    if df < 1 or not math.isfinite(t_val):
        return float("nan")
    t_abs = abs(float(t_val))
    if t_abs == 0.0:
        return 1.0
    log_const = (
        math.lgamma(0.5 * (df + 1))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )
    # Integrate CDF from 0 to t_abs so range is compact and super accurate
    if t_abs <= 50.0:
        xs = np.linspace(0.0, t_abs, 40001)
        log_pdf = log_const - 0.5 * (df + 1) * np.log1p((xs * xs) / df)
        half_cdf = float(np.trapezoid(np.exp(log_pdf), xs))
        return float(min(1.0, max(0.0, 1.0 - 2.0 * half_cdf)))
    # Far upper tail: integrate directly over [t_abs, inf) using x = t_abs + expm1(u)
    upper = max(t_abs * 20.0, 1e4)
    u = np.linspace(0.0, math.log1p(upper - t_abs), 40001)
    xs = t_abs + np.expm1(u)
    log_pdf = log_const - 0.5 * (df + 1) * np.log1p((xs * xs) / df)
    tail = float(np.trapezoid(np.exp(np.clip(log_pdf, -700.0, 50.0)), xs))
    return float(min(1.0, max(0.0, 2.0 * tail)))


def friedman_test(mat: np.ndarray, ascending: bool = False) -> Tuple[float, float, np.ndarray]:
    """Friedman omnibus test with tie-correction factor."""
    n, k = mat.shape
    rmat = avg_ranks(mat, ascending=ascending)
    r_bar = rmat.mean(axis=0)
    chi2_raw = (12.0 * n / (k * (k + 1.0))) * float(np.sum((r_bar - 0.5 * (k + 1.0)) ** 2))

    # Standard tie correction C = 1 - sum(t^3 - t) / (n * k * (k^2 - 1))
    tie_sum = 0.0
    for i in range(n):
        vals = np.sort(mat[i])
        idx = 0
        while idx < k:
            j = idx
            while j + 1 < k and abs(vals[j + 1] - vals[idx]) < 1e-12:
                j += 1
            t = j - idx + 1
            if t > 1:
                tie_sum += float(t ** 3 - t)
            idx = j + 1
    denom = 1.0 - tie_sum / float(n * k * (k * k - 1))
    chi2 = chi2_raw / denom if denom > 0.0 else chi2_raw
    p_val = chi2_survival(chi2, k - 1)
    return float(chi2), float(p_val), r_bar


def exact_wilcoxon(diffs: np.ndarray) -> Tuple[float, float]:
    """Exact two-sided Wilcoxon signed-rank test (zero_method='wilcox')."""
    nz = np.asarray([float(d) for d in diffs if abs(d) > 1e-12], dtype=np.float64)
    n = len(nz)
    if n == 0:
        return 0.0, 1.0
    abs_nz = np.abs(nz)
    order = np.argsort(abs_nz, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_nz[order[j + 1]] - abs_nz[order[i]]) < 1e-12:
            j += 1
        r = 0.5 * (i + j) + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = r
        i = j + 1
    w_pos = float(ranks[nz > 0.0].sum())
    w_neg = float(ranks[nz < 0.0].sum())
    w_stat = min(w_pos, w_neg)

    # Exact DP enumeration over doubled integer ranks (exact even with half-rank ties)
    int_r = np.round(ranks * 2.0).astype(np.int64)
    max_s = int(int_r.sum())
    dp = np.zeros(max_s + 1, dtype=np.float64)
    dp[0] = 1.0
    for r_i in int_r:
        dp[r_i:] += dp[:-r_i]
    w2 = int(round(w_stat * 2.0))
    tail = float(dp[: w2 + 1].sum())
    p_val = min(1.0, 2.0 * tail / (2.0 ** n))
    return float(w_stat), float(p_val)


def jzs_bayes_factor_t(t_val: float, n: int, r: float = 0.707) -> float:
    """Exact two-sided JZS Bayes factor BF10 via Rouder et al. (2009)."""
    if n < 2 or not math.isfinite(t_val):
        return float("nan")
    df = n - 1
    t2 = t_val * t_val
    u = np.linspace(-25.0, 25.0, 40001)
    g = np.exp(u)
    log_term1 = -0.5 * np.log1p(n * g)
    log_term2 = -0.5 * (df + 1) * np.log1p(t2 / (df * (1.0 + n * g)))
    log_prior = math.log(r / math.sqrt(2.0 * math.pi)) - 0.5 * u - (r * r) / (2.0 * g)
    log_integrand = log_term1 + log_term2 + log_prior
    m = float(np.max(log_integrand))
    h1 = math.exp(m) * float(np.trapezoid(np.exp(log_integrand - m), u))
    log_h0 = -0.5 * (df + 1) * math.log1p(t2 / df)
    return float(h1 / math.exp(log_h0))


def rank_biserial_r(diffs: np.ndarray) -> float:
    """Exact rank-biserial correlation effect size r_rb = (W+ - W-) / (W+ + W-) in [-1, 1]."""
    nz = np.asarray([float(d) for d in diffs if abs(d) > 1e-12], dtype=np.float64)
    n = len(nz)
    if n == 0:
        return 0.0
    abs_nz = np.abs(nz)
    order = np.argsort(abs_nz, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_nz[order[j + 1]] - abs_nz[order[i]]) < 1e-12:
            j += 1
        r = 0.5 * (i + j) + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = r
        i = j + 1
    w_pos = float(ranks[nz > 0.0].sum())
    w_neg = float(ranks[nz < 0.0].sum())
    denom = w_pos + w_neg
    return float((w_pos - w_neg) / denom) if denom > 0.0 else 0.0


def bayesian_signed_rank(
    diffs: np.ndarray,
    rope: float = 0.005,
    prior_strength: float = 1.0,
    n_samples: int = 50000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Non-parametric Bayesian Signed-Rank test with ROPE (Benavoli et al., JMLR 2017).

    Returns (P(AGL > Base), P(ROPE), P(Base > AGL)) over the 2-simplex using a
    Dirichlet Process DP(prior_strength, delta_0) prior. Positive diffs favor AGL.
    """
    z = np.concatenate(([0.0], np.asarray(diffs, dtype=np.float64)))
    m_avg = 0.5 * (z[:, None] + z[None, :])
    i_right = (m_avg > rope).astype(np.float64)
    i_rope = (np.abs(m_avg) <= rope).astype(np.float64)
    i_left = (m_avg < -rope).astype(np.float64)

    alpha = np.ones(len(z), dtype=np.float64)
    alpha[0] = float(prior_strength)
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(alpha, size=n_samples)

    # Vectorized quadratic forms w^T I w across all Monte Carlo draws
    th_right = np.einsum("mi,ij,mj->m", weights, i_right, weights, optimize=True)
    th_rope = np.einsum("mi,ij,mj->m", weights, i_rope, weights, optimize=True)
    th_left = np.einsum("mi,ij,mj->m", weights, i_left, weights, optimize=True)

    stacked = np.stack([th_right, th_rope, th_left], axis=1)
    winners = np.argmax(stacked, axis=1)
    p_agl = float(np.mean(winners == 0))
    p_rope = float(np.mean(winners == 1))
    p_base = float(np.mean(winners == 2))
    return p_agl, p_rope, p_base


def verify_statistical_routines() -> None:
    """Self-test exact chi2, Student-t, Wilcoxon, r_rb, JZS BF10, and Bayesian Signed-Rank."""
    p_chi2 = chi2_survival(14.06714, 7)
    assert abs(p_chi2 - 0.05) < 1e-4, f"chi2(7) test failed: {p_chi2}"
    p_chi2_hi = chi2_survival(18.47531, 7)
    assert abs(p_chi2_hi - 0.01) < 1e-4, f"chi2(7, 0.01) test failed: {p_chi2_hi}"
    p_t9 = student_t_two_sided_p(2.26216, 9)
    assert abs(p_t9 - 0.05) < 1e-4, f"t(9) test failed: {p_t9}"
    p_t17 = student_t_two_sided_p(2.10982, 17)
    assert abs(p_t17 - 0.05) < 1e-4, f"t(17) test failed: {p_t17}"
    w, pw = exact_wilcoxon(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]))
    assert w == 0.0 and abs(pw - 2.0 / 512.0) < 1e-12, f"Wilcoxon exact test failed: {w}, {pw}"
    assert abs(rank_biserial_r(np.array([1.0, 2.0, 3.0])) - 1.0) < 1e-12
    assert abs(rank_biserial_r(np.array([-1.0, -2.0, -3.0])) + 1.0) < 1e-12
    bf_null = jzs_bayes_factor_t(0.0, 18, r=0.707)
    assert 0.23 < bf_null < 0.26, f"JZS BF10(t=0, n=18) expected ~0.243, got {bf_null}"
    pa, pr, pb = bayesian_signed_rank(np.full(9, 0.05), rope=0.005, n_samples=10000, seed=42)
    assert pa > 0.99 and abs(pa + pr + pb - 1.0) < 1e-12, f"BSR strong-win test failed: {(pa, pr, pb)}"
    pa0, pr0, pb0 = bayesian_signed_rank(np.zeros(9), rope=0.005, n_samples=10000, seed=42)
    assert pr0 == 1.0 and pa0 == 0.0 and pb0 == 0.0, f"BSR exact-zero test failed: {(pa0, pr0, pb0)}"
    print("[OK] Statistical self-tests passed (chi2, Student-t, exact Wilcoxon DP, r_rb, JZS BF10, Bayesian Signed-Rank).")


# ---------------------------------------------------------------------------
# Aggregation Helpers
# ---------------------------------------------------------------------------

def sort_tasks(tasks: Sequence[Tuple[str, str, str]]) -> List[Tuple[str, str, str]]:
    def key(t: Tuple[str, str, str]) -> Tuple[int, int, int]:
        dom, ds, mdl = t
        return (
            DOMAIN_ORDER.index(dom) if dom in DOMAIN_ORDER else 99,
            DATASET_ORDER.index(ds) if ds in DATASET_ORDER else 99,
            MODEL_ORDER.index(mdl) if mdl in MODEL_ORDER else 99,
        )
    return sorted(tasks, key=key)


def summarize_grouped(
    rows: List[Dict[str, str]],
    group_cols: List[str],
    metrics: List[str],
) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, ...], List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(c, "") for c in group_cols)].append(r)

    out: List[Dict[str, Any]] = []
    for key, rs in groups.items():
        rec: Dict[str, Any] = {c: v for c, v in zip(group_cols, key)}
        rec["n_seeds"] = len(rs)
        for m in metrics:
            mm, ss = mean_std([safe_float(x.get(m, "")) for x in rs])
            rec[f"{m}_mean"] = mm
            rec[f"{m}_std"] = ss
        out.append(rec)
    return out


def build_main_matrix(
    main_summary: List[Dict[str, Any]],
    metric: str,
    level: str = "task",
    use_cal_for_agl: bool = False,
) -> Tuple[List[str], np.ndarray]:
    lookup: Dict[Tuple[str, str, str], Dict[str, Any]] = {
        (r["dataset"], r["model"], r["loss"]): r for r in main_summary
    }
    task_pairs = sorted(set((r["dataset"], r["model"]) for r in main_summary),
                        key=lambda dm: (DATASET_ORDER.index(dm[0]) if dm[0] in DATASET_ORDER else 99,
                                        MODEL_ORDER.index(dm[1]) if dm[1] in MODEL_ORDER else 99))

    if level == "task":
        labels = [f"{ds}__{mdl}" for ds, mdl in task_pairs]
        mat = np.empty((len(task_pairs), len(LOSS_ORDER)), dtype=np.float64)
        for i, (ds, mdl) in enumerate(task_pairs):
            for j, l in enumerate(LOSS_ORDER):
                rec = lookup[(ds, mdl, l)]
                col = f"cal_{metric}_mean" if (use_cal_for_agl and l == "agl") else f"{metric}_mean"
                val = rec.get(col, float("nan"))
                mat[i, j] = float(val) if math.isfinite(float(val)) else float(rec[f"{metric}_mean"])
        return labels, mat

    ds_list = [d for d in DATASET_ORDER if any(r["dataset"] == d for r in main_summary)]
    mat = np.empty((len(ds_list), len(LOSS_ORDER)), dtype=np.float64)
    for i, ds in enumerate(ds_list):
        mdls = [m for m in MODEL_ORDER if any(r["dataset"] == ds and r["model"] == m for r in main_summary)]
        for j, l in enumerate(LOSS_ORDER):
            vals = []
            for m in mdls:
                rec = lookup[(ds, m, l)]
                col = f"cal_{metric}_mean" if (use_cal_for_agl and l == "agl") else f"{metric}_mean"
                v = float(rec.get(col, float("nan")))
                vals.append(v if math.isfinite(v) else float(rec[f"{metric}_mean"]))
            mat[i, j] = float(np.mean(vals))
    return ds_list, mat


def run_demsar(
    main_summary: List[Dict[str, Any]],
    metric: str,
    ascending: bool,
    level: str,
    use_cal_for_agl: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float, float]:
    units, mat = build_main_matrix(main_summary, metric=metric, level=level, use_cal_for_agl=use_cal_for_agl)
    chi2, p_f, r_bar = friedman_test(mat, ascending=ascending)
    agl_idx = LOSS_ORDER.index("agl")
    ref = mat[:, agl_idx]
    n = len(units)

    comps: List[Dict[str, Any]] = []
    for j, base in enumerate(LOSS_ORDER):
        if base == "agl":
            continue
        bv = mat[:, j]
        diff = (bv - ref) if ascending else (ref - bv)
        wins = int(np.sum(diff > 1e-12))
        ties = int(np.sum(np.abs(diff) <= 1e-12))
        losses_cnt = int(np.sum(diff < -1e-12))
        m_diff = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1))
        t_stat = m_diff / (sd_diff / math.sqrt(n)) if sd_diff > 1e-15 else 0.0
        p_t = student_t_two_sided_p(t_stat, n - 1)
        w_stat, p_w = exact_wilcoxon(diff)
        r_rb = rank_biserial_r(diff)
        bf10 = jzs_bayes_factor_t(t_stat, n, r=0.707)
        p_agl, p_rope, p_base = bayesian_signed_rank(
            diff, rope=0.005, prior_strength=1.0, n_samples=50000, seed=42
        )
        comps.append(
            {
                "metric": f"{metric}_cal" if use_cal_for_agl else metric,
                "level": level,
                "baseline": base,
                "n_units": n,
                "mean_agl_gain": m_diff,
                "wins": wins,
                "ties": ties,
                "losses": losses_cnt,
                "wins_ties_losses": f"{wins}/{ties}/{losses_cnt}",
                "paired_t": t_stat,
                "p_ttest": p_t,
                "wilcoxon_W": w_stat,
                "p_wilcoxon": p_w,
                "rank_biserial": r_rb,
                "BF10": bf10,
                "bsr_agl": p_agl,
                "bsr_rope": p_rope,
                "bsr_base": p_base,
                "friedman_chi2": chi2,
                "friedman_p": p_f,
            }
        )

    rank_rows = sorted(
        [{"loss": LOSS_ORDER[j], "avg_rank": float(r_bar[j])} for j in range(len(LOSS_ORDER))],
        key=lambda x: x["avg_rank"],
    )
    return comps, rank_rows, chi2, p_f


# ---------------------------------------------------------------------------
# LaTeX Table Generators (Main Paper)
# ---------------------------------------------------------------------------

def export_main_discrim_table(main_summary: List[Dict[str, Any]], out_path: Path) -> None:
    """Table III: 18 tasks x 8 losses showing Opt-F1 / PR-AUC (3-seed mean) + Mean Rank."""
    lookup = {(r["dataset"], r["model"], r["loss"]): r for r in main_summary}
    tasks = sort_tasks(list(set((r["domain"], r["dataset"], r["model"]) for r in main_summary)))
    _, mat_opt = build_main_matrix(main_summary, "opt_f1", level="task")
    _, mat_pr = build_main_matrix(main_summary, "pr_auc", level="task")
    rb_opt = avg_ranks(mat_opt, ascending=False).mean(axis=0)
    rb_pr = avg_ranks(mat_pr, ascending=False).mean(axis=0)

    hdr_losses = " & ".join(rf"\textbf{{{LOSS_SHORT[l]}}}" if l != "agl" else r"\textbf{AGL}" for l in LOSS_ORDER)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Main Multi-Domain Benchmark (18 Tasks $\times$ 8 Losses; 3 Matched Seeds, AdamW): Validation-Tuned \texttt{Opt-F1} / \texttt{PR-AUC} (3-Seed Mean; Higher Is Better). Bold Indicates Best Per Row (First Value: \texttt{Opt-F1}; Second: \texttt{PR-AUC}). Expanded Mean $\pm$ Std Tables Are in the Supplementary Material.}",
        r"\label{tab:main_discrim}",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        rf"\textbf{{Dataset}} & \textbf{{Model}} & {hdr_losses} \\",
        r"\midrule",
    ]

    prev_dom = None
    for dom, ds, mdl in tasks:
        if prev_dom is not None and dom != prev_dom:
            lines.append(r"\midrule")
        prev_dom = dom
        opt_vals = [float(lookup[(ds, mdl, l)]["opt_f1_mean"]) for l in LOSS_ORDER]
        pr_vals = [float(lookup[(ds, mdl, l)]["pr_auc_mean"]) for l in LOSS_ORDER]
        best_opt = max(opt_vals)
        best_pr = max(pr_vals)
        cells = []
        for ov, pv in zip(opt_vals, pr_vals):
            os_ = rf"\textbf{{{ov:.3f}}}" if is_display_best(ov, best_opt, 3) else f"{ov:.3f}"
            ps_ = rf"\textbf{{{pv:.3f}}}" if is_display_best(pv, best_pr, 3) else f"{pv:.3f}"
            cells.append(f"{os_}/{ps_}")
        lines.append(f"{DS_DISPLAY[ds]} & {MODEL_DISPLAY[mdl]} & " + " & ".join(cells) + r" \\")

    lines.append(r"\midrule")
    best_ro = min(rb_opt)
    best_rp = min(rb_pr)
    rank_cells = []
    for ro, rp in zip(rb_opt, rb_pr):
        s_o = rf"\textbf{{{ro:.2f}}}" if is_display_best(ro, best_ro, 2) else f"{ro:.2f}"
        s_p = rf"\textbf{{{rp:.2f}}}" if is_display_best(rp, best_rp, 2) else f"{rp:.2f}"
        rank_cells.append(f"{s_o}/{s_p}")
    lines.append(r"\multicolumn{2}{l}{\textbf{Mean Rank ($N\!=\!18$, $\downarrow$)}} & " + " & ".join(rank_cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_main_calib_table(main_summary: List[Dict[str, Any]], out_path: Path) -> None:
    """Table IV: 18 tasks x 8 losses showing ECE (lower is better; AGL shows raw (AGL-Cal))."""
    lookup = {(r["dataset"], r["model"], r["loss"]): r for r in main_summary}
    tasks = sort_tasks(list(set((r["domain"], r["dataset"], r["model"]) for r in main_summary)))
    _, mat_ece = build_main_matrix(main_summary, "ece", level="task", use_cal_for_agl=False)
    _, mat_ece_cal = build_main_matrix(main_summary, "ece", level="task", use_cal_for_agl=True)
    rb_ece = avg_ranks(mat_ece, ascending=True).mean(axis=0)
    rb_cal = avg_ranks(mat_ece_cal, ascending=True).mean(axis=0)

    hdr_losses = " & ".join(rf"\textbf{{{LOSS_SHORT[l]}}}" if l != "agl" else r"\textbf{AGL (Cal)}" for l in LOSS_ORDER)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Probability Calibration Comparison Across 18 Tasks $\times$ 8 Losses (3 Matched Seeds, AdamW): 15-Bin Test \texttt{ECE} $\downarrow$ (3-Seed Mean). For AGL, Closed-Form \texttt{AGL-Cal} ($\clip(\yhat-\epsilon,0,1)$ at $\epsilon=0.01$) Appears in Parentheses. $\dagger$Indicates Collapsed Predictor (Table~\ref{tab:main_discrim}).}",
        r"\label{tab:main_calib}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        rf"\textbf{{Dataset}} & \textbf{{Model}} & {hdr_losses} \\",
        r"\midrule",
    ]

    prev_dom = None
    for dom, ds, mdl in tasks:
        if prev_dom is not None and dom != prev_dom:
            lines.append(r"\midrule")
        prev_dom = dom
        ece_vals = [float(lookup[(ds, mdl, l)]["ece_mean"]) for l in LOSS_ORDER]
        pr_vals = [float(lookup[(ds, mdl, l)]["pr_auc_mean"]) for l in LOSS_ORDER]
        agl_cal = float(lookup[(ds, mdl, "agl")]["cal_ece_mean"])
        best_e = min(ece_vals)
        cells = []
        for l, ev, pv in zip(LOSS_ORDER, ece_vals, pr_vals):
            digits = 4 if ds == "creditcard" else 3
            s_e = f"{ev:.{digits}f}"
            if (pv < 0.15 and l in ("agce", "jal")) or (ds == "sst2" and mdl == "bilstm" and l == "agce"):
                s_e += r"$^\dagger$"
            if is_display_best(ev, best_e, digits):
                s_e = rf"\textbf{{{s_e}}}"
            if l == "agl":
                s_c = f"{agl_cal:.{digits}f}"
                cells.append(f"{s_e} ({s_c})")
            else:
                cells.append(s_e)
        lines.append(f"{DS_DISPLAY[ds]} & {MODEL_DISPLAY[mdl]} & " + " & ".join(cells) + r" \\")

    lines.append(r"\midrule")
    best_re = min(rb_ece)
    rank_cells = []
    for l, re_, rc_ in zip(LOSS_ORDER, rb_ece, rb_cal):
        s_r = rf"\textbf{{{re_:.2f}}}" if is_display_best(re_, best_re, 2) else f"{re_:.2f}"
        if l == "agl":
            rank_cells.append(f"{s_r} ({rc_:.2f})")
        else:
            rank_cells.append(s_r)
    lines.append(r"\multicolumn{2}{l}{\textbf{Mean Rank ($N\!=\!18$, $\downarrow$)}} & " + " & ".join(rank_cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_cal_sweep_table(cal_summary: List[Dict[str, Any]], out_path: Path) -> None:
    """Table V: Calibration eps-sweep on CDC Diabetes (253k) & Adult (48.8k)."""
    def find_row(ds: str, loss: str, eps: Optional[float] = None) -> Dict[str, Any]:
        for r in cal_summary:
            if r["dataset"] == ds and r["loss"] == loss:
                if eps is None:
                    return r
                if abs(safe_float(r["agl_eps"]) - eps) < 1e-12:
                    return r
        raise KeyError(f"Missing cal row: {ds}, {loss}, {eps}")

    spec = [
        ("BCE (ref.)", "bce", None, False),
        ("Focal ($\\gamma\\!=\\!2$)", "focal", None, False),
        ("ASL", "asl", None, False),
        ("Label Smooth.", "label_smoothing", None, False),
        (r"$\Lbceeps$ ($\epsilon\!=\!0.05$)", "bce_eps", 0.05, True),
        (r"$\Lbceeps$ ($\epsilon\!=\!0.10$)", "bce_eps", 0.10, True),
        (r"AGL ($\epsilon\!=\!10^{-7}$)", "agl", 1e-7, True),
        (r"AGL ($\epsilon\!=\!10^{-3}$)", "agl", 1e-3, True),
        (r"AGL ($\epsilon\!=\!0.01$)", "agl", 0.01, True),
        (r"AGL ($\epsilon\!=\!0.03$)", "agl", 0.03, True),
        (r"AGL ($\epsilon\!=\!0.05$)", "agl", 0.05, True),
        (r"AGL ($\epsilon\!=\!0.10$)", "agl", 0.10, True),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Verification of Theorem~\ref{thm:bayes} Across Asymmetry Margins $\epsilon$ (3 Matched Seeds, AdamW): Raw vs.\ Closed-Form De-Biased (\texttt{Cal}) Probability Calibration on CDC Diabetes (253.7k, 13.9\% Pos.) and Adult (48.8k, 23.9\% Pos.). Closed-Form Recovery Uses $\clip(\yhat-\epsilon,0,1)$ for AGL and $\clip((\yhat+\epsilon)/(1+2\epsilon),0,1)$ for $\Lbceeps$.}",
        r"\label{tab:cal_sweep}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{l|cccc|cccc}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{CDC Diabetes (253.7k, 13.9\% Pos.)}} & \multicolumn{4}{c}{\textbf{Adult (48.8k, 23.9\% Pos.)}} \\",
        r"\textbf{Loss / Margin} & \textbf{Rec.\ $\uparrow$} & \textbf{F1 $\uparrow$} & \textbf{ECE $\to$ Cal $\downarrow$} & \textbf{Brier $\to$ Cal $\downarrow$} & \textbf{Rec.\ $\uparrow$} & \textbf{F1 $\uparrow$} & \textbf{ECE $\to$ Cal $\downarrow$} & \textbf{Brier $\to$ Cal $\downarrow$} \\",
        r"\midrule",
    ]

    for idx, (label, l_name, eps, has_cal) in enumerate(spec):
        if idx in (4, 6):
            lines.append(r"\midrule")
        parts = [label]
        for ds in ("cdc_diabetes", "adult"):
            r = find_row(ds, l_name, eps)
            rec = float(r["recall_mean"])
            f1 = float(r["f1_mean"])
            ece = float(r["ece_mean"])
            bri = float(r["brier_mean"])
            if has_cal:
                cece = float(r["cal_ece_mean"])
                cbri = float(r["cal_brier_mean"])
                e_str = f"{ece:.4f}$\\to$\\textbf{{{cece:.4f}}}" if cece + 1e-4 < ece else f"{ece:.4f}$\\to${cece:.4f}"
                b_str = f"{bri:.4f}$\\to${cbri:.4f}"
            else:
                e_str = f"{ece:.4f}"
                b_str = f"{bri:.4f}"
            parts.extend([f"{rec:.3f}", f"{f1:.3f}", e_str, b_str])
        lines.append(" & ".join(parts) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_demsar_summary_table(
    all_comps: Dict[Tuple[str, str], List[Dict[str, Any]]],
    omnibus: Dict[Tuple[str, str], Tuple[float, float]],
    out_path: Path,
) -> None:
    """Table VI: Compact two-level Demšar frequentist & JZS Bayesian summary."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Two-Level Dem\v{s}ar Frequentist and JZS Bayesian Statistical Comparisons of AGL ($\epsilon=0.01$) vs.\ All 7 Baselines Across Task Level ($N\!=\!18$ Model--Dataset Pairs) and Strictly Independent Dataset Level ($N\!=\!9$ Datasets). Positive Gain Favors AGL; W/T/L Counts Unrounded 3-Seed Means (Tolerance $10^{-12}$, Hence Zero Exact Ties); \texttt{ECE} Uses Raw AGL ($\epsilon=0.01$). Bold $p$-Values Indicate Two-Sided Exact Wilcoxon $p\!<\!0.05$ (All Panel~A Wins and All Panel~B 9/0/0 Wins Also Survive Per-Metric Holm--Bonferroni Correction Across $m\!=\!7$ Baselines at $\alpha\!=\!0.05$). $\ddagger$Parametric JZS $\mathrm{BF}_{10}\!<\!1$ Despite Uniform 9/0/0 or 8/0/1 Non-Parametric Wins Reflects Heavy-Tailed Outlier Variance From CivilComments Collapse; Complete Paired-$t$, Rank-Biserial $r_{\mathrm{rb}}$, Full $N\!=\!9$ Ranks, and Non-Parametric Bayesian Signed-Rank / ROPE ($\pm 0.005$) Results Appear in Supplementary Table~S14 (Appendix~F).}",
        r"\label{tab:demsar_summary}",
        r"\setlength{\tabcolsep}{1.7pt}",
        r"\begin{tabular}{l|cccc|cccc|cccc}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{\texttt{Opt-F1} $\uparrow$}} & \multicolumn{4}{c|}{\textbf{\texttt{PR-AUC} $\uparrow$}} & \multicolumn{4}{c}{\textbf{\texttt{ECE} $\downarrow$ (AGL Raw)}} \\",
        r"\textbf{AGL vs.} & \textbf{Gain} & \textbf{W/T/L} & \textbf{Wilc.\ $p$} & \textbf{BF$_{10}$} & \textbf{Gain} & \textbf{W/T/L} & \textbf{Wilc.\ $p$} & \textbf{BF$_{10}$} & \textbf{Gain} & \textbf{W/T/L} & \textbf{Wilc.\ $p$} & \textbf{BF$_{10}$} \\",
        r"\midrule",
    ]

    def fmt_p_eq(pv: float) -> str:
        return "p<10^{-4}" if pv < 1e-4 else f"p={fmt_p(pv, wrap_math=False)}"

    for level, title in [
        ("task", r"\multicolumn{13}{l}{\textit{Panel A: Task Level ($N\!=\!18$; Friedman: \texttt{Opt-F1} $\chi^2\!=\!%.2f$, $%s$; \texttt{PR-AUC} $\chi^2\!=\!%.2f$, $%s$; \texttt{ECE} $\chi^2\!=\!%.2f$, $%s$)}} \\"),
        ("dataset", r"\multicolumn{13}{l}{\textit{Panel B: Dataset Level ($N\!=\!9$; Friedman: \texttt{Opt-F1} $\chi^2\!=\!%.2f$, $%s$; \texttt{PR-AUC} $\chi^2\!=\!%.2f$, $%s$; \texttt{ECE} $\chi^2\!=\!%.2f$, $%s$)}} \\"),
    ]:
        if level == "dataset":
            lines.append(r"\midrule")
        c_opt, p_opt = omnibus[(level, "opt_f1")]
        c_pr, p_pr = omnibus[(level, "pr_auc")]
        c_ec, p_ec = omnibus[(level, "ece")]
        lines.append(title % (c_opt, fmt_p_eq(p_opt), c_pr, fmt_p_eq(p_pr), c_ec, fmt_p_eq(p_ec)))
        lines.append(r"\midrule")
        by_m = {m: {r["baseline"]: r for r in all_comps[(level, m)]} for m in ("opt_f1", "pr_auc", "ece")}
        for base in [l for l in LOSS_ORDER if l != "agl"]:
            cells = [LOSS_YEAR[base]]
            for m in ("opt_f1", "pr_auc", "ece"):
                r = by_m[m][base]
                is_sig_p = r["p_wilcoxon"] < 0.05 and r["mean_agl_gain"] > 0
                p_str = fmt_p(r["p_wilcoxon"], wrap_math=True, bold=is_sig_p)
                bf_str = fmt_bf(r["BF10"])
                if r["BF10"] >= 3.0 and r["mean_agl_gain"] > 0:
                    bf_str = rf"\textbf{{{bf_str}}}"
                elif r["p_wilcoxon"] < 0.05 and r["mean_agl_gain"] > 0 and r["BF10"] < 1.0:
                    bf_str = rf"{bf_str}$^\ddagger$"
                cells.extend([f"{r['mean_agl_gain']:+.4f}", r["wins_ties_losses"], p_str, bf_str])
            lines.append(" & ".join(cells) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# LaTeX Table Generators (Supplementary Material)
# ---------------------------------------------------------------------------

def export_supp_main_domain_table(
    main_summary: List[Dict[str, Any]],
    datasets: Sequence[str],
    caption: str,
    label: str,
    out_path: Path,
) -> None:
    lookup = {(r["dataset"], r["model"], r["loss"]): r for r in main_summary}
    tasks = sort_tasks(
        list(set((r["domain"], r["dataset"], r["model"]) for r in main_summary if r["dataset"] in datasets))
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{lllccccccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Model} & \textbf{Loss} & \textbf{Recall $\uparrow$} & \textbf{F1 $\uparrow$} & \textbf{Opt-F1 $\uparrow$} & \textbf{ROC-AUC $\uparrow$} & \textbf{PR-AUC $\uparrow$} & \textbf{ECE (Cal) $\downarrow$} & \textbf{Brier $\downarrow$} \\",
        r"\midrule",
    ]

    for t_idx, (_, ds, mdl) in enumerate(tasks):
        digits = 4 if ds == "creditcard" else 3
        best_opt = max(float(lookup[(ds, mdl, l)]["opt_f1_mean"]) for l in LOSS_ORDER)
        best_pr = max(float(lookup[(ds, mdl, l)]["pr_auc_mean"]) for l in LOSS_ORDER)
        best_ece = min(float(lookup[(ds, mdl, l)]["ece_mean"]) for l in LOSS_ORDER)
        for li, l in enumerate(LOSS_ORDER):
            r = lookup[(ds, mdl, l)]
            ds_c = DS_DISPLAY[ds] if li == 0 else ""
            mdl_c = MODEL_DISPLAY[mdl] if li == 0 else ""
            rec_s = fmt_ms(r["recall_mean"], r["recall_std"], 3)
            f1_s = fmt_ms(r["f1_mean"], r["f1_std"], 3)
            opt_s = fmt_ms(r["opt_f1_mean"], r["opt_f1_std"], 3, bold=is_display_best(r["opt_f1_mean"], best_opt, 3))
            auc_s = fmt_ms(r["roc_auc_mean"], r["roc_auc_std"], 3)
            pr_s = fmt_ms(r["pr_auc_mean"], r["pr_auc_std"], 3, bold=is_display_best(r["pr_auc_mean"], best_pr, 3))
            ece_s = fmt_ms(r["ece_mean"], r["ece_std"], digits, bold=is_display_best(r["ece_mean"], best_ece, digits))
            if l == "agl":
                ece_s += f" ({r['cal_ece_mean']:.{digits}f})"
            bri_s = fmt_ms(r["brier_mean"], r["brier_std"], digits)
            lines.append(f"{ds_c} & {mdl_c} & {LOSS_SHORT[l]} & {rec_s} & {f1_s} & {opt_s} & {auc_s} & {pr_s} & {ece_s} & {bri_s} \\\\")
        if t_idx + 1 < len(tasks):
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_supp_runtime_table(main_summary: List[Dict[str, Any]], out_path: Path) -> None:
    lookup = {(r["dataset"], r["model"], r["loss"]): r for r in main_summary}
    tasks = sort_tasks(list(set((r["domain"], r["dataset"], r["model"]) for r in main_summary)))
    hdr = " & ".join(LOSS_SHORT[l] if l == "agl" else rf"\textbf{{{LOSS_SHORT[l]}}}" for l in LOSS_ORDER)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Empirical Wall-Clock Runtime (Seconds per Single-Seed Run, 3-Seed Mean) Across All 18 Main Benchmark Tasks on Shared NVIDIA GeForce RTX 5090. Confirms AGL Has Full Practical Parity with Standard BCE (Remark~1 of Main Paper).}",
        r"\label{tab:supp_runtime}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        rf"\textbf{{Dataset}} & \textbf{{Model}} & {hdr} \\",
        r"\midrule",
    ]
    for _, ds, mdl in tasks:
        vals = [f"{float(lookup[(ds, mdl, l)]['elapsed_sec_mean']):.1f}" for l in LOSS_ORDER]
        lines.append(f"{DS_DISPLAY[ds]} & {MODEL_DISPLAY[mdl]} & " + " & ".join(vals) + r" \\")
    lines.append(r"\midrule")
    means = [f"{float(np.mean([float(lookup[(ds, mdl, l)]['elapsed_sec_mean']) for _, ds, mdl in tasks])):.1f}" for l in LOSS_ORDER]
    lines.append(r"\multicolumn{2}{l}{\textbf{Overall Mean (s/run)}} & " + " & ".join(means) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_supp_cal_cifar_table(cal_summary: List[Dict[str, Any]], out_path: Path) -> None:
    """Table S6: Complete CIFAR-10 Binary calibration eps-sweep (18 rows)."""
    def find_row(loss: str, eps: Optional[float] = None) -> Dict[str, Any]:
        for r in cal_summary:
            if r["dataset"] == "cifar10_bin" and r["loss"] == loss:
                if eps is None:
                    return r
                if abs(safe_float(r["agl_eps"]) - eps) < 1e-12:
                    return r
        raise KeyError(f"Missing cifar10_bin cal row: {loss}, {eps}")

    eps_vals = [
        (r"10^{-7}", 1e-7),
        (r"10^{-4}", 1e-4),
        (r"10^{-3}", 1e-3),
        ("0.01", 0.01),
        ("0.03", 0.03),
        ("0.05", 0.05),
        ("0.10", 0.10),
    ]
    spec: List[Tuple[str, str, Optional[float], bool]] = [
        ("BCE (ref.)", "bce", None, False),
        (r"Focal ($\gamma\!=\!2$)", "focal", None, False),
        ("ASL", "asl", None, False),
        ("Label Smooth.", "label_smoothing", None, False),
    ]
    for elbl, ev in eps_vals:
        spec.append((rf"$\Lbceeps$ ($\epsilon\!=\!{elbl}$)", "bce_eps", ev, True))
    for elbl, ev in eps_vals:
        spec.append((rf"AGL ($\epsilon\!=\!{elbl}$)", "agl", ev, True))

    rows_data = [find_row(l_name, eps) for _, l_name, eps, _ in spec]
    best_f1 = max(float(r["f1_mean"]) for r in rows_data)
    best_opt = max(float(r["opt_f1_mean"]) for r in rows_data)
    best_pr = max(float(r["pr_auc_mean"]) for r in rows_data)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Complete Calibration $\epsilon$-Sweep on Binary CIFAR-10 (ResNet-18, 3 Matched Seeds, AdamW): Discrimination and Raw vs.\ Closed-Form De-Biased (\texttt{Cal}) Probability Calibration. Unlike Tabular CDC Diabetes and Adult (Table~V of Main Paper), Overconfident Visual Logits (Raw BCE \texttt{ECE}$=0.0837$) Dominate the Additive $+\epsilon$ Bias, So Linear \texttt{AGL-Cal} Subtraction Provides Only Modest Reduction While Implicit Logit Regularizers (Focal, Label Smoothing) and Symmetric Outward-Shrinkage $\Lbceeps$ Inversion Reduce Overconfidence Further.}",
        r"\label{tab:supp_cal_cifar}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Loss / Margin} & \textbf{Recall $\uparrow$} & \textbf{F1 $\uparrow$} & \textbf{Opt-F1 $\uparrow$} & \textbf{PR-AUC $\uparrow$} & \textbf{ECE $\to$ Cal $\downarrow$} & \textbf{Brier $\to$ Cal $\downarrow$} \\",
        r"\midrule",
    ]
    for idx, ((label, _, _, has_cal), r) in enumerate(zip(spec, rows_data)):
        if idx in (4, 11):
            lines.append(r"\midrule")
        rec_s = fmt_ms(r["recall_mean"], r["recall_std"], 3)
        f1_s = fmt_ms(r["f1_mean"], r["f1_std"], 3, bold=is_display_best(r["f1_mean"], best_f1, 3))
        opt_s = fmt_ms(r["opt_f1_mean"], r["opt_f1_std"], 3, bold=is_display_best(r["opt_f1_mean"], best_opt, 3))
        pr_s = fmt_ms(r["pr_auc_mean"], r["pr_auc_std"], 3, bold=is_display_best(r["pr_auc_mean"], best_pr, 3))
        ece = float(r["ece_mean"])
        bri = float(r["brier_mean"])
        if has_cal:
            cece = float(r["cal_ece_mean"])
            cbri = float(r["cal_brier_mean"])
            e_str = f"{ece:.4f}$\\to$\\textbf{{{cece:.4f}}}" if cece + 1e-4 < ece else f"{ece:.4f}$\\to${cece:.4f}"
            b_str = f"{bri:.4f}$\\to${cbri:.4f}"
        else:
            e_str = f"{ece:.4f}"
            b_str = f"{bri:.4f}"
        lines.append(f"{label} & {rec_s} & {f1_s} & {opt_s} & {pr_s} & {e_str} & {b_str} \\\\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_supp_imbalance_table(imb_summary: List[Dict[str, Any]], out_path: Path) -> None:
    ratios = ["ratio_1to1", "ratio_1to10", "ratio_1to25", "ratio_1to50", "ratio_1to100"]
    rlbl = ["1:1", "1:10", "1:25", "1:50", "1:100"]
    losses = ["bce", "wbce", "focal", "gce", "asl", "agce", "jal", "agl", "agl_05"]
    lookup = {(r["dataset"], r["loss"], r["setting"]): r for r in imb_summary}

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Controlled Class-Imbalance Sweep (\texttt{PR-AUC} $\uparrow$, 3-Seed Mean $\pm$ Std) on Adult (MLP) and Binary CIFAR-10 (ResNet-18).}",
        r"\label{tab:supp_imbalance}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Loss} & " + " & ".join(rf"\textbf{{{x}}}" for x in rlbl) + r" \\",
        r"\midrule",
    ]
    for di, ds in enumerate(("adult", "cifar10_bin")):
        bests = [max(float(lookup[(ds, l, rt)]["pr_auc_mean"]) for l in losses) for rt in ratios]
        for li, l in enumerate(losses):
            ds_c = DS_DISPLAY[ds] if li == 0 else ""
            cells = [
                fmt_ms(lookup[(ds, l, rt)]["pr_auc_mean"], lookup[(ds, l, rt)]["pr_auc_std"], 3,
                       bold=is_display_best(lookup[(ds, l, rt)]["pr_auc_mean"], bests[ri], 3))
                for ri, rt in enumerate(ratios)
            ]
            lines.append(f"{ds_c} & {LOSS_PLAIN[l]} & " + " & ".join(cells) + r" \\")
        if di == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_supp_noise_table(noi_summary: List[Dict[str, Any]], out_path: Path) -> None:
    settings = ["clean", "asym_1to0_20pct", "asym_1to0_40pct", "symmetric_20pct", "symmetric_40pct", "asym_0to1_20pct", "asym_0to1_40pct"]
    slbl = ["Clean", r"$1\!\to\!0$ 20\%", r"$1\!\to\!0$ 40\%", "Sym. 20\\%", "Sym. 40\\%", r"$0\!\to\!1$ 20\%", r"$0\!\to\!1$ 40\%"]
    losses = ["bce", "wbce", "focal", "gce", "sce", "asl", "agce", "jal", "label_smoothing", "agl", "agl_05"]
    lookup = {(r["dataset"], r["loss"], r["setting"]): r for r in noi_summary}

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Controlled Label-Noise Sweep (Clean Test \texttt{F1} $\uparrow$, 3-Seed Mean $\pm$ Std) on Binary CIFAR-10 (ResNet-18) and Adult (MLP).}",
        r"\label{tab:supp_noise}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Loss} & " + " & ".join(rf"\textbf{{{x}}}" for x in slbl) + r" \\",
        r"\midrule",
    ]
    for di, ds in enumerate(("cifar10_bin", "adult")):
        bests = [max(float(lookup[(ds, l, st)]["f1_mean"]) for l in losses) for st in settings]
        for li, l in enumerate(losses):
            ds_c = DS_DISPLAY[ds] if li == 0 else ""
            cells = [
                fmt_ms(lookup[(ds, l, st)]["f1_mean"], lookup[(ds, l, st)]["f1_std"], 3,
                       bold=is_display_best(lookup[(ds, l, st)]["f1_mean"], bests[si], 3))
                for si, st in enumerate(settings)
            ]
            lines.append(f"{ds_c} & {LOSS_PLAIN[l]} & " + " & ".join(cells) + r" \\")
        if di == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_supp_optimizer_table(opt_summary: List[Dict[str, Any]], out_path: Path) -> None:
    lookup = {(r["dataset"], r["optimizer"], r["loss"]): r for r in opt_summary}
    hdr = " & ".join(LOSS_SHORT[l] if l == "agl" else rf"\textbf{{{LOSS_SHORT[l]}}}" for l in LOSS_ORDER)
    opt_lbl = {"adamw": "AdamW", "sgd": "SGD+M", "rmsprop": "RMSProp"}
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Optimizer-Invariance Verification (Test \texttt{F1} $\uparrow$, 3-Seed Mean $\pm$ Std) Across AdamW, SGD+Momentum, and RMSProp.}",
        r"\label{tab:supp_optimizer}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        rf"\textbf{{Dataset}} & \textbf{{Opt.}} & {hdr} \\",
        r"\midrule",
    ]
    for di, ds in enumerate(("adult", "cifar10_bin")):
        for oi, opt in enumerate(("adamw", "sgd", "rmsprop")):
            ds_c = DS_DISPLAY[ds] if oi == 0 else ""
            best = max(float(lookup[(ds, opt, l)]["f1_mean"]) for l in LOSS_ORDER)
            cells = [
                fmt_ms(lookup[(ds, opt, l)]["f1_mean"], lookup[(ds, opt, l)]["f1_std"], 3,
                       bold=is_display_best(lookup[(ds, opt, l)]["f1_mean"], best, 3))
                for l in LOSS_ORDER
            ]
            lines.append(f"{ds_c} & {opt_lbl[opt]} & " + " & ".join(cells) + r" \\")
        if di == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_supp_cal_tabular_table(cal_summary: List[Dict[str, Any]], out_path: Path) -> None:
    """Table S10: Complete 7-point calibration eps-sweep (mean +- std) on CDC Diabetes & Adult."""
    def find_row(ds: str, loss: str, eps: Optional[float] = None) -> Dict[str, Any]:
        for r in cal_summary:
            if r["dataset"] == ds and r["loss"] == loss:
                if eps is None:
                    return r
                if abs(safe_float(r["agl_eps"]) - eps) < 1e-12:
                    return r
        raise KeyError(f"Missing cal row: {ds}, {loss}, {eps}")

    eps_vals = [
        (r"10^{-7}", 1e-7),
        (r"10^{-4}", 1e-4),
        (r"10^{-3}", 1e-3),
        ("0.01", 0.01),
        ("0.03", 0.03),
        ("0.05", 0.05),
        ("0.10", 0.10),
    ]
    spec: List[Tuple[str, str, Optional[float], bool]] = [
        ("BCE (ref.)", "bce", None, False),
        (r"Focal ($\gamma\!=\!2$)", "focal", None, False),
        ("ASL", "asl", None, False),
        ("Label Smooth.", "label_smoothing", None, False),
    ]
    for elbl, ev in eps_vals:
        spec.append((rf"$\Lbceeps$ ($\epsilon\!=\!{elbl}$)", "bce_eps", ev, True))
    for elbl, ev in eps_vals:
        spec.append((rf"AGL ($\epsilon\!=\!{elbl}$)", "agl", ev, True))

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Complete 7-Point Tabular Calibration $\epsilon$-Sweep on CDC Diabetes (253.7k) and Adult (48.8k) (3 Matched Seeds, AdamW; Mean $\pm$ Std). Complements Table~V of the Main Paper With All Intermediate $\epsilon$ Values and Full Seed Dispersion.}",
        r"\label{tab:supp_cal_tabular}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{l|cccc|cccc}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{CDC Diabetes (253.7k)}} & \multicolumn{4}{c}{\textbf{Adult (48.8k)}} \\",
        r"\textbf{Loss / Margin} & \textbf{Recall $\uparrow$} & \textbf{F1 $\uparrow$} & \textbf{ECE $\downarrow$} & \textbf{Cal-ECE $\downarrow$} & \textbf{Recall $\uparrow$} & \textbf{F1 $\uparrow$} & \textbf{ECE $\downarrow$} & \textbf{Cal-ECE $\downarrow$} \\",
        r"\midrule",
    ]
    for idx, (label, l_name, eps, has_cal) in enumerate(spec):
        if idx in (4, 11):
            lines.append(r"\midrule")
        parts = [label]
        for ds in ("cdc_diabetes", "adult"):
            r = find_row(ds, l_name, eps)
            rec_s = fmt_ms(r["recall_mean"], r["recall_std"], 3)
            f1_s = fmt_ms(r["f1_mean"], r["f1_std"], 3)
            ece_s = fmt_ms(r["ece_mean"], r["ece_std"], 4)
            cece_s = fmt_ms(r["cal_ece_mean"], r["cal_ece_std"], 4) if has_cal else "--"
            parts.extend([rec_s, f1_s, ece_s, cece_s])
        lines.append(" & ".join(parts) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_supp_noise_ranking_table(noi_summary: List[Dict[str, Any]], out_path: Path) -> None:
    """Table S11: Complete noise-suite threshold-free PR-AUC / ROC-AUC (3-seed mean)."""
    settings = ["clean", "asym_1to0_20pct", "asym_1to0_40pct", "symmetric_20pct", "symmetric_40pct", "asym_0to1_20pct", "asym_0to1_40pct"]
    slbl = ["Clean", r"$1\!\to\!0$ 20\%", r"$1\!\to\!0$ 40\%", "Sym. 20\\%", "Sym. 40\\%", r"$0\!\to\!1$ 20\%", r"$0\!\to\!1$ 40\%"]
    losses = ["bce", "wbce", "focal", "gce", "sce", "asl", "agce", "jal", "label_smoothing", "agl", "agl_05"]
    lookup = {(r["dataset"], r["loss"], r["setting"]): r for r in noi_summary}

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Controlled Label-Noise Sweep: Threshold-Free Ranking Quality (\texttt{PR-AUC} / \texttt{ROC-AUC} $\uparrow$, 3-Seed Mean; Computed Directly on Raw Uncalibrated Probabilities) Across All 11 Losses on Binary CIFAR-10 (ResNet-18) and Adult (MLP). Bold Indicates Best Per Column (First: \texttt{PR-AUC}; Second: \texttt{ROC-AUC}).}",
        r"\label{tab:supp_noise_ranking}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Loss} & " + " & ".join(rf"\textbf{{{x}}}" for x in slbl) + r" \\",
        r"\midrule",
    ]
    for di, ds in enumerate(("cifar10_bin", "adult")):
        best_pr = [max(float(lookup[(ds, l, st)]["pr_auc_mean"]) for l in losses) for st in settings]
        best_roc = [max(float(lookup[(ds, l, st)]["roc_auc_mean"]) for l in losses) for st in settings]
        for li, l in enumerate(losses):
            ds_c = DS_DISPLAY[ds] if li == 0 else ""
            cells = []
            for si, st in enumerate(settings):
                pr_v = float(lookup[(ds, l, st)]["pr_auc_mean"])
                roc_v = float(lookup[(ds, l, st)]["roc_auc_mean"])
                ps = rf"\textbf{{{pr_v:.3f}}}" if is_display_best(pr_v, best_pr[si], 3) else f"{pr_v:.3f}"
                rs = rf"\textbf{{{roc_v:.3f}}}" if is_display_best(roc_v, best_roc[si], 3) else f"{roc_v:.3f}"
                cells.append(f"{ps}/{rs}")
            lines.append(f"{ds_c} & {LOSS_PLAIN[l]} & " + " & ".join(cells) + r" \\")
        if di == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_supp_noise_optf1_table(noi_summary: List[Dict[str, Any]], out_path: Path) -> None:
    """Table S12: Complete noise-suite validation-tuned Opt-F1 (3-seed mean +- std)."""
    settings = ["clean", "asym_1to0_20pct", "asym_1to0_40pct", "symmetric_20pct", "symmetric_40pct", "asym_0to1_20pct", "asym_0to1_40pct"]
    slbl = ["Clean", r"$1\!\to\!0$ 20\%", r"$1\!\to\!0$ 40\%", "Sym. 20\\%", "Sym. 40\\%", r"$0\!\to\!1$ 20\%", r"$0\!\to\!1$ 40\%"]
    losses = ["bce", "wbce", "focal", "gce", "sce", "asl", "agce", "jal", "label_smoothing", "agl", "agl_05"]
    lookup = {(r["dataset"], r["loss"], r["setting"]): r for r in noi_summary}

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Controlled Label-Noise Sweep: Validation-Tuned Clean Test \texttt{Opt-F1} $\uparrow$ (3-Seed Mean $\pm$ Std) Across All 11 Losses on Binary CIFAR-10 (ResNet-18) and Adult (MLP), Decoupling Ranking Quality From Fixed-Threshold $\tau=0.5$ Prior Shifts.}",
        r"\label{tab:supp_noise_optf1}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Loss} & " + " & ".join(rf"\textbf{{{x}}}" for x in slbl) + r" \\",
        r"\midrule",
    ]
    for di, ds in enumerate(("cifar10_bin", "adult")):
        bests = [max(float(lookup[(ds, l, st)]["opt_f1_mean"]) for l in losses) for st in settings]
        for li, l in enumerate(losses):
            ds_c = DS_DISPLAY[ds] if li == 0 else ""
            cells = [
                fmt_ms(lookup[(ds, l, st)]["opt_f1_mean"], lookup[(ds, l, st)]["opt_f1_std"], 3,
                       bold=is_display_best(lookup[(ds, l, st)]["opt_f1_mean"], bests[si], 3))
                for si, st in enumerate(settings)
            ]
            lines.append(f"{ds_c} & {LOSS_PLAIN[l]} & " + " & ".join(cells) + r" \\")
        if di == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_supp_noise_memorization_table(out_path: Path) -> None:
    """Table S13: Best-epoch vs. Final-epoch clean-validation F1 memorization drop from raw noise JSONs."""
    settings = ["asym_1to0_20pct", "asym_1to0_40pct", "symmetric_20pct", "symmetric_40pct", "asym_0to1_20pct", "asym_0to1_40pct"]
    slbl = [r"$1\!\to\!0$ 20\%", r"$1\!\to\!0$ 40\%", "Sym. 20\\%", "Sym. 40\\%", r"$0\!\to\!1$ 20\%", r"$0\!\to\!1$ 40\%"]
    losses = ["bce", "wbce", "focal", "gce", "sce", "asl", "agce", "jal", "label_smoothing", "agl", "agl_05"]

    groups: Dict[Tuple[str, str, str], List[Tuple[float, float]]] = defaultdict(list)
    for fp in sorted((RESULTS_ROOT / "noise").glob("*.json")):
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        curve = d.get("val_score_curve", [])
        if curve:
            groups[(d["dataset"], d["loss"], d["setting"])].append((float(max(curve)), float(curve[-1])))

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Late-Epoch Memorization Diagnostic Extracted From Recorded Per-Epoch Validation Curves (\texttt{val\_score\_curve}, 3-Seed Mean Clean-Validation \texttt{F1}): Peak Epoch $\to$ Final Epoch (Epoch~30 on CIFAR-10; Epoch~40 on Adult). Bold Highlights Highest Final-Epoch Clean-Validation \texttt{F1} per Column, Isolating Noise-Memorization Resistance Without Early-Stopping Protection.}",
        r"\label{tab:supp_noise_mem}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Loss} & " + " & ".join(rf"\textbf{{{x}}}" for x in slbl) + r" \\",
        r"\midrule",
    ]
    for di, ds in enumerate(("cifar10_bin", "adult")):
        best_fin = [
            max(float(np.mean([x[1] for x in groups[(ds, l, st)]])) for l in losses)
            for st in settings
        ]
        for li, l in enumerate(losses):
            ds_c = DS_DISPLAY[ds] if li == 0 else ""
            cells = []
            for si, st in enumerate(settings):
                vals = groups[(ds, l, st)]
                mb = float(np.mean([x[0] for x in vals]))
                mf = float(np.mean([x[1] for x in vals]))
                f_str = rf"\textbf{{{mf:.3f}}}" if is_display_best(mf, best_fin[si], 3) else f"{mf:.3f}"
                cells.append(f"{mb:.3f}$\\to${f_str}")
            lines.append(f"{ds_c} & {LOSS_PLAIN[l]} & " + " & ".join(cells) + r" \\")
        if di == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_supp_n9_stats_table(
    all_comps: Dict[Tuple[str, str], List[Dict[str, Any]]],
    all_ranks: Dict[Tuple[str, str], Dict[str, float]],
    out_path: Path,
) -> None:
    """Table S14: Full N=18 & N=9 mean ranks + paired t, rank-biserial r_rb, and Bayesian Signed-Rank / ROPE."""
    hdr_losses = " & ".join(LOSS_SHORT[l] if l == "agl" else rf"\textbf{{{LOSS_SHORT[l]}}}" for l in LOSS_ORDER)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Extended Two-Level Statistical Comparisons Complementing Table~VI of the Main Paper: (Panel~A) Complete Friedman Mean Ranks ($\downarrow$) Across All 8 Losses at Both Task Level ($N\!=\!18$) and Strictly Independent Dataset Level ($N\!=\!9$), Including Closed-Form \texttt{AGL-Cal}; (Panel~B) Paired Student's $t$-Test ($t, p_t$), Non-Parametric Rank-Biserial Effect Size ($r_{\mathrm{rb}} \in [-1,1]$, Positive Favors AGL), and Non-Parametric Bayesian Signed-Rank Posterior Probabilities ($P_{\mathrm{AGL}} / P_{\mathrm{ROPE}} / P_{\mathrm{Base}}$, Benavoli et~al., 2017; ROPE $=\pm 0.005$, 50{,}000 Dirichlet Draws, Seed 42). Resolves Heavy-Tailed Outlier Variance Inflation in Parametric JZS $\mathrm{BF}_{10}$.}",
        r"\label{tab:supp_n9_stats}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"\multicolumn{10}{l}{\textit{Panel A: Complete Friedman Mean Ranks Across All 8 Losses ($\downarrow$; Lower Is Better)}} \\",
        r"\midrule",
        rf"\textbf{{Level}} & \textbf{{Metric}} & {hdr_losses} \\",
        r"\midrule",
    ]
    rank_specs = [
        ("task", "Task ($N\\!=\\!18$)", "opt_f1", r"\texttt{Opt-F1}"),
        ("task", "", "pr_auc", r"\texttt{PR-AUC}"),
        ("task", "", "ece", r"\texttt{ECE} (Raw)"),
        ("task", "", "ece_cal", r"\texttt{ECE} (\texttt{AGL-Cal})"),
        ("dataset", "Dataset ($N\\!=\\!9$)", "opt_f1", r"\texttt{Opt-F1}"),
        ("dataset", "", "pr_auc", r"\texttt{PR-AUC}"),
        ("dataset", "", "ece", r"\texttt{ECE} (Raw)"),
        ("dataset", "", "ece_cal", r"\texttt{ECE} (\texttt{AGL-Cal})"),
    ]
    for idx, (lvl, llbl, mkey, mlbl) in enumerate(rank_specs):
        if idx == 4:
            lines.append(r"\midrule")
        rmap = all_ranks[(lvl, mkey)]
        best_r = min(rmap.values())
        cells = [
            rf"\textbf{{{rmap[l]:.2f}}}" if is_display_best(rmap[l], best_r, 2) else f"{rmap[l]:.2f}"
            for l in LOSS_ORDER
        ]
        lines.append(f"{llbl} & {mlbl} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])

    lines.extend([
        r"\vspace{4pt}",
        r"\setlength{\tabcolsep}{1.7pt}",
        r"\begin{tabular}{l|ccc|ccc|ccc}",
        r"\toprule",
        r"\multicolumn{10}{l}{\textit{Panel B: Paired $t$-Test ($t / p_t$), Rank-Biserial $r_{\mathrm{rb}}$, and Bayesian Signed-Rank ($P_{\mathrm{AGL}} / P_{\mathrm{ROPE}} / P_{\mathrm{Base}}$, ROPE $\pm 0.005$)}} \\",
        r"\midrule",
        r"& \multicolumn{3}{c|}{\textbf{\texttt{Opt-F1} $\uparrow$}} & \multicolumn{3}{c|}{\textbf{\texttt{PR-AUC} $\uparrow$}} & \multicolumn{3}{c}{\textbf{\texttt{ECE} $\downarrow$ (AGL Raw)}} \\",
        r"\textbf{AGL vs.} & \textbf{$t$ ($p_t$)} & \textbf{$r_{\mathrm{rb}}$} & \textbf{BSR (A/R/B)} & \textbf{$t$ ($p_t$)} & \textbf{$r_{\mathrm{rb}}$} & \textbf{BSR (A/R/B)} & \textbf{$t$ ($p_t$)} & \textbf{$r_{\mathrm{rb}}$} & \textbf{BSR (A/R/B)} \\",
        r"\midrule",
    ])
    for lvl, banner in [
        ("task", r"\multicolumn{10}{l}{\textit{Task Level ($N\!=\!18$ Model--Dataset Pairs)}} \\"),
        ("dataset", r"\multicolumn{10}{l}{\textit{Strictly Independent Dataset Level ($N\!=\!9$ Datasets)}} \\"),
    ]:
        if lvl == "dataset":
            lines.append(r"\midrule")
        lines.append(banner)
        lines.append(r"\midrule")
        by_m = {m: {r["baseline"]: r for r in all_comps[(lvl, m)]} for m in ("opt_f1", "pr_auc", "ece")}
        for base in [l for l in LOSS_ORDER if l != "agl"]:
            cells = [LOSS_YEAR[base]]
            for m in ("opt_f1", "pr_auc", "ece"):
                r = by_m[m][base]
                pt_s = fmt_p(r["p_ttest"], wrap_math=True, bold=False)
                t_cell = f"{r['paired_t']:+.2f} ({pt_s})"
                rrb_cell = f"{r['rank_biserial']:+.2f}"
                bsr_cell = f"{r['bsr_agl']:.2f}/{r['bsr_rope']:.2f}/{r['bsr_base']:.2f}"
                if r["bsr_agl"] >= 0.90:
                    bsr_cell = rf"\textbf{{{bsr_cell}}}"
                cells.extend([t_cell, rrb_cell, bsr_cell])
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# R2 Follow-Up Summarization & LaTeX Table Generators (Tables S15-S18)
# ---------------------------------------------------------------------------

def _export_r2_cal_ts(r2_root: Path, main_summary: List[Dict[str, Any]]) -> None:
    cal_dir = r2_root / "calibration_ts"
    if not cal_dir.exists():
        return
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for fp in sorted(cal_dir.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        groups[(d["dataset"], d["loss"], d["setting"])].append(d)

    # Export CSV summary
    csv_rows: List[Dict[str, Any]] = []
    for (ds, loss, st), rs in sorted(groups.items()):
        rec_row: Dict[str, Any] = {"dataset": ds, "loss": loss, "setting": st, "n_seeds": len(rs)}
        for mk in ("recall", "f1", "opt_f1", "pr_auc", "ece", "brier", "cf_ece", "cf_brier", "ts_ece", "ts_brier", "ts_temperature"):
            m, s = mean_std([safe_float(r["test_metrics"].get(mk)) for r in rs])
            rec_row[f"{mk}_mean"] = m
            rec_row[f"{mk}_std"] = s
        csv_rows.append(rec_row)
    fields = ["dataset", "loss", "setting", "n_seeds"] + [
        f"{mk}_{s}" for mk in ("recall", "f1", "opt_f1", "pr_auc", "ece", "brier", "cf_ece", "cf_brier", "ts_ece", "ts_brier", "ts_temperature") for s in ("mean", "std")
    ]
    write_csv(OUT_DIR / "r2_calibration_ts_mean_std.csv", fields, csv_rows)

    spec = [
        ("BCE (ref.)", "bce", "baseline", False),
        ("WBCE", "wbce", "baseline", True),
        ("Logit Adj.\\ (2021)", "logit_adj", "baseline", True),
        (r"Focal ($\gamma\!=\!2$)", "focal", "baseline", False),
        (r"GCE ($q\!=\!0.7$)", "gce", "baseline", True),
        ("ASL", "asl", "baseline", False),
        (r"Label Smooth.\ ($0.1$)", "label_smoothing", "baseline", True),
        (r"$\Lbceeps$ ($\epsilon\!=\!0.01$)", "bce_eps", "eps_0.01", True),
        (r"$\Lbceeps$ ($\epsilon\!=\!0.05$)", "bce_eps", "eps_0.05", True),
        (r"$\Lbceeps$ ($\epsilon\!=\!0.10$)", "bce_eps", "eps_0.1", True),
        (r"\textbf{AGL} ($\epsilon\!=\!0.01$)", "agl", "eps_0.01", True),
        (r"\textbf{AGL} ($\epsilon\!=\!0.03$)", "agl", "eps_0.03", True),
        (r"\textbf{AGL} ($\epsilon\!=\!0.05$)", "agl", "eps_0.05", True),
        (r"\textbf{AGL} ($\epsilon\!=\!0.10$)", "agl", "eps_0.1", True),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Targeted Calibration Follow-Up Comparing Raw \texttt{ECE}, Exact Zero-Parameter Closed-Form Inversion (\texttt{CF}), and 1-Parameter Validation Temperature Scaling (\texttt{TS}, Fitted by Golden-Section NLL Minimization) Across CDC Diabetes (253.7k), Adult (48.8k), and Binary CIFAR-10 (3 Matched Seeds, AdamW). Bottom Rows Show Post-Hoc Threshold-Shifted BCE ($\tau=0.5-\epsilon$) From the Same BCE Models. Bold Marks Lowest \texttt{ECE} Between \texttt{CF} and \texttt{TS} per Invertible Row; \texttt{AGL-Cal} Outperforms Shifted-Model \texttt{TS} Across Non-Trivial Tabular Shifts ($\epsilon \ge 0.03$, Tying Within $0.0004$ at $\epsilon=0.01$; Matching Unshifted \texttt{BCE+TS} at $0.0054$ CDC and $0.0222$ Adult) While \texttt{TS} Dominates Overconfident Visual Logits on CIFAR-10.}",
        r"\label{tab:supp_r2_cal_ts}",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular}{l|cccc|cccc|cccc}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{CDC Diabetes (253.7k)}} & \multicolumn{4}{c|}{\textbf{Adult (48.8k)}} & \multicolumn{4}{c}{\textbf{CIFAR-10 Bin.\ (ResNet-18)}} \\",
        r"\textbf{Loss / Margin} & \textbf{Rec.} & \textbf{Raw} & \textbf{CF} & \textbf{TS} & \textbf{Rec.} & \textbf{Raw} & \textbf{CF} & \textbf{TS} & \textbf{Rec.} & \textbf{Raw} & \textbf{CF} & \textbf{TS} \\",
        r"\midrule",
    ]
    for idx, (lbl, l_name, st, has_cf) in enumerate(spec):
        if idx in (7, 10):
            lines.append(r"\midrule")
        parts = [lbl]
        for ds in ("cdc_diabetes", "adult", "cifar10_bin"):
            rs = groups[(ds, l_name, st)]
            rec = mean_std([safe_float(r["test_metrics"]["recall"]) for r in rs])[0]
            raw_e = mean_std([safe_float(r["test_metrics"]["ece"]) for r in rs])[0]
            cf_e = mean_std([safe_float(r["test_metrics"].get("cf_ece")) for r in rs])[0]
            ts_e = mean_std([safe_float(r["test_metrics"]["ts_ece"]) for r in rs])[0]
            if has_cf and math.isfinite(cf_e):
                if cf_e + 1e-4 < ts_e:
                    cf_s = rf"\textbf{{{cf_e:.4f}}}"
                    ts_s = f"{ts_e:.4f}"
                elif ts_e + 1e-4 < cf_e:
                    cf_s = f"{cf_e:.4f}"
                    ts_s = rf"\textbf{{{ts_e:.4f}}}"
                else:
                    cf_s = f"{cf_e:.4f}"
                    ts_s = f"{ts_e:.4f}"
            else:
                cf_s = "--"
                ts_s = f"{ts_e:.4f}"
            parts.extend([f"{rec:.3f}", f"{raw_e:.4f}", cf_s, ts_s])
        lines.append(" & ".join(parts) + r" \\")

    lines.append(r"\midrule")
    for ek, tau_lbl in [("eps_0.01", "0.49"), ("eps_0.03", "0.47"), ("eps_0.05", "0.45"), ("eps_0.1", "0.40")]:
        parts = [rf"BCE post-hoc ($\tau\!=\!{tau_lbl}$)"]
        for ds in ("cdc_diabetes", "adult", "cifar10_bin"):
            rs = groups[(ds, "bce", "baseline")]
            srec = mean_std([safe_float(r["test_metrics"]["shifted_thresholds"][ek]["raw_recall"]) for r in rs])[0]
            sf1 = mean_std([safe_float(r["test_metrics"]["shifted_thresholds"][ek]["raw_f1"]) for r in rs])[0]
            parts.extend([f"{srec:.3f}", rf"\multicolumn{{3}}{{c{'|' if ds != 'cifar10_bin' else ''}}}{{\texttt{{F1}}$={sf1:.3f}$}}"])
        lines.append(" & ".join(parts) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TEX_DIR / "table_supp_r2_cal_ts.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_r2_imbalance_la(r2_root: Path) -> None:
    imb_dir = r2_root / "imbalance_la"
    if not imb_dir.exists():
        return
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for fp in sorted(imb_dir.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        groups[(d["dataset"], d["loss"], d["setting"])].append(d)

    ratios = ["ratio_1to1", "ratio_1to10", "ratio_1to25", "ratio_1to50", "ratio_1to100"]
    rlbl = ["1:1", "1:10", "1:25", "1:50", "1:100"]
    ilosses = ["bce", "wbce", "logit_adj", "focal", "asl", "agl", "agl_05"]

    csv_rows: List[Dict[str, Any]] = []
    for ds in ("adult", "cifar10_bin"):
        for l in ilosses:
            for rt in ratios:
                rs = groups[(ds, l, rt)]
                row: Dict[str, Any] = {"dataset": ds, "loss": l, "setting": rt, "n_seeds": len(rs)}
                for mk in ("pr_auc", "opt_f1", "f1", "ece", "cf_ece", "ts_ece"):
                    m, s = mean_std([safe_float(r["test_metrics"].get(mk)) for r in rs])
                    row[f"{mk}_mean"] = m
                    row[f"{mk}_std"] = s
                csv_rows.append(row)
    fields = ["dataset", "loss", "setting", "n_seeds"] + [
        f"{mk}_{s}" for mk in ("pr_auc", "opt_f1", "f1", "ece", "cf_ece", "ts_ece") for s in ("mean", "std")
    ]
    write_csv(OUT_DIR / "r2_imbalance_la_mean_std.csv", fields, csv_rows)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Expanded 5-Seed Controlled Class-Imbalance Sweep Including Logit Adjustment (Menon et~al., ICLR 2021; Seeds \texttt{42, 123, 456, 789, 1024}, AdamW) on Adult (MLP) and Binary CIFAR-10 (ResNet-18). Panel~A Reports Clean Test \texttt{PR-AUC} $\uparrow$ and Panel~B Reports Validation-Tuned \texttt{Opt-F1} $\uparrow$ (5-Seed Mean $\pm$ Std). Bold Indicates Best Per Column. Confirms Logit Adjustment and ASL Outperform Additive AGL on Extreme $1{:}25$--$1{:}100$ Visual Scarcity While AGL Remains Competitive Through $1{:}10$ and Leads Adult $1{:}1$/$1{:}10$ \texttt{Opt-F1}.}",
        r"\label{tab:supp_r2_imbalance_la}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Loss} & " + " & ".join(rf"\textbf{{{x}}}" for x in rlbl) + r" \\",
        r"\midrule",
    ]
    for p_idx, (mkey, banner) in enumerate([
        ("pr_auc", r"\multicolumn{7}{l}{\textit{Panel A: Clean Test \texttt{PR-AUC} $\uparrow$ (5-Seed Mean $\pm$ Std)}} \\"),
        ("opt_f1", r"\multicolumn{7}{l}{\textit{Panel B: Validation-Tuned \texttt{Opt-F1} $\uparrow$ (5-Seed Mean $\pm$ Std)}} \\"),
    ]):
        if p_idx > 0:
            lines.append(r"\midrule")
        lines.append(banner)
        lines.append(r"\midrule")
        for di, ds in enumerate(("adult", "cifar10_bin")):
            bests = [
                max(mean_std([safe_float(r["test_metrics"][mkey]) for r in groups[(ds, l, rt)]])[0] for l in ilosses)
                for rt in ratios
            ]
            for li, l in enumerate(ilosses):
                ds_c = DS_DISPLAY[ds] if li == 0 else ""
                cells = []
                for ri, rt in enumerate(ratios):
                    m, s = mean_std([safe_float(r["test_metrics"][mkey]) for r in groups[(ds, l, rt)]])
                    cells.append(fmt_ms(m, s, 3, bold=is_display_best(m, bests[ri], 3)))
                lines.append(f"{ds_c} & {LOSS_PLAIN[l]} & " + " & ".join(cells) + r" \\")
            if di == 0:
                lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TEX_DIR / "table_supp_r2_imbalance_la.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_r2_noise_5seed(r2_root: Path) -> None:
    noi_dir = r2_root / "noise_5seed"
    if not noi_dir.exists():
        return
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for fp in sorted(noi_dir.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        groups[(d["dataset"], d["loss"], d["setting"])].append(d)

    settings_all = ["clean", "asym_1to0_20pct", "asym_1to0_40pct", "symmetric_20pct", "symmetric_40pct", "asym_0to1_40pct"]
    settings_tbl = ["asym_1to0_20pct", "asym_1to0_40pct", "symmetric_20pct", "symmetric_40pct", "asym_0to1_40pct"]
    slbl = [r"$1\!\to\!0$ 20\%", r"$1\!\to\!0$ 40\%", "Sym. 20\\%", "Sym. 40\\%", r"$0\!\to\!1$ 40\%"]
    nlosses = ["bce", "wbce", "focal", "gce", "sce", "asl", "agce", "jal", "label_smoothing", "agl", "agl_05"]

    csv_rows: List[Dict[str, Any]] = []
    for ds in ("cifar10_bin", "adult"):
        for l in nlosses:
            for st in settings_all:
                rs = groups[(ds, l, st)]
                row: Dict[str, Any] = {"dataset": ds, "loss": l, "setting": st, "n_seeds": len(rs)}
                for ck, prefix in [("test_final_epoch", "fin"), ("test_noisy_val", "nval"), ("test_clean_val", "cval")]:
                    for mk in ("f1", "opt_f1", "pr_auc", "roc_auc"):
                        m, s = mean_std([safe_float(r[ck].get(mk)) for r in rs])
                        row[f"{prefix}_{mk}_mean"] = m
                        row[f"{prefix}_{mk}_std"] = s
                row["wbce_pw"] = float(rs[0]["wbce_pos_weight_used"]) if l == "wbce" else float("nan")
                csv_rows.append(row)
    fields = ["dataset", "loss", "setting", "n_seeds", "wbce_pw"] + [
        f"{p}_{mk}_{s}" for p in ("fin", "nval", "cval") for mk in ("f1", "opt_f1", "pr_auc", "roc_auc") for s in ("mean", "std")
    ]
    write_csv(OUT_DIR / "r2_noise_5seed_mean_std.csv", fields, csv_rows)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{De-Confounded 5-Seed Label-Noise Benchmark (Seeds \texttt{42, 123, 456, 789, 1024}, AdamW) on Binary CIFAR-10 (ResNet-18, Epoch~30) and Adult (MLP, Epoch~40) With WBCE Weight $w_+$ Computed Strictly From Observed Noisy Training Labels ($w_+\!=\!1.50/2.33/0.43$ on CIFAR-10 and $4.22/5.96/0.84$ on Adult under $1\!\to\!0$ 20\%/40\% and $0\!\to\!1$ 40\%). Entries Show Clean Test \texttt{F1} / \texttt{PR-AUC} (5-Seed Mean) Under Panel~A (Final Epoch, Zero Early Stopping) and Panel~B (Noisy-Validation Checkpoint Selection). \texttt{BCE@0.45} Reports Post-Hoc Shifted Threshold $\tau\!=\!0.45$ on the Same BCE Models. Bold Marks Best Per Column (First: \texttt{F1}; Second: \texttt{PR-AUC}).}",
        r"\label{tab:supp_r2_noise_5seed}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Loss} & " + " & ".join(rf"\textbf{{{x}}}" for x in slbl) + r" \\",
        r"\midrule",
    ]
    for p_idx, (ck, banner) in enumerate([
        ("test_final_epoch", r"\multicolumn{7}{l}{\textit{Panel A: Final-Epoch Evaluation (Zero Early Stopping) --- Clean Test \texttt{F1} / \texttt{PR-AUC}}} \\"),
        ("test_noisy_val", r"\multicolumn{7}{l}{\textit{Panel B: Noisy-Validation Selection --- Clean Test \texttt{F1} / \texttt{PR-AUC}}} \\"),
    ]):
        if p_idx > 0:
            lines.append(r"\midrule")
        lines.append(banner)
        lines.append(r"\midrule")
        for di, ds in enumerate(("cifar10_bin", "adult")):
            best_f1 = [
                max(mean_std([safe_float(r[ck]["f1"]) for r in groups[(ds, l, st)]])[0] for l in nlosses)
                for st in settings_tbl
            ]
            best_pr = [
                max(mean_std([safe_float(r[ck]["pr_auc"]) for r in groups[(ds, l, st)]])[0] for l in nlosses)
                for st in settings_tbl
            ]
            for li, l in enumerate(nlosses):
                ds_c = DS_DISPLAY[ds] if li == 0 else ""
                cells = []
                for si, st in enumerate(settings_tbl):
                    f1m = mean_std([safe_float(r[ck]["f1"]) for r in groups[(ds, l, st)]])[0]
                    prm = mean_std([safe_float(r[ck]["pr_auc"]) for r in groups[(ds, l, st)]])[0]
                    fs = rf"\textbf{{{f1m:.3f}}}" if is_display_best(f1m, best_f1[si], 3) else f"{f1m:.3f}"
                    ps = rf"\textbf{{{prm:.3f}}}" if is_display_best(prm, best_pr[si], 3) else f"{prm:.3f}"
                    cells.append(f"{fs}/{ps}")
                lines.append(f"{ds_c} & {LOSS_PLAIN[l]} & " + " & ".join(cells) + r" \\")
            # Append BCE@0.45 post-hoc shifted reference row
            sh_cells = []
            for st in settings_tbl:
                rs_b = groups[(ds, "bce", st)]
                sh_f1 = mean_std([safe_float(r[ck]["bce_shifted"]["tau_0.45"]["f1"]) for r in rs_b])[0]
                sh_cells.append(f"{sh_f1:.3f}/--")
            lines.append(r" & \textit{BCE@0.45 (ref.)} & " + " & ".join(sh_cells) + r" \\")
            if di == 0:
                lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TEX_DIR / "table_supp_r2_noise_5seed.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_r2_collapse_tuning(r2_root: Path, main_summary: List[Dict[str, Any]]) -> None:
    tune_dir = r2_root / "collapse_tuning"
    if not tune_dir.exists():
        return
    groups: Dict[Tuple[str, str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for fp in sorted(tune_dir.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        groups[(d["dataset"], d["model"], d["setting"], d["loss"], d["hp_tag"])].append(d)

    csv_rows: List[Dict[str, Any]] = []
    for (ds, mdl, st, loss, tag), rs in sorted(groups.items()):
        row: Dict[str, Any] = {"dataset": ds, "model": mdl, "setting": st, "loss": loss, "hp_tag": tag, "n_seeds": len(rs)}
        for mk in ("f1", "opt_f1", "pr_auc", "ece"):
            m, s = mean_std([safe_float(r["test_metrics"][mk]) for r in rs])
            row[f"{mk}_mean"] = m
            row[f"{mk}_std"] = s
        row["non_collapsed_seeds"] = sum(1 for r in rs if safe_float(r["test_metrics"]["f1"]) > 0.05)
        csv_rows.append(row)
    fields = ["dataset", "model", "setting", "loss", "hp_tag", "n_seeds", "non_collapsed_seeds"] + [
        f"{mk}_{s}" for mk in ("f1", "opt_f1", "pr_auc", "ece") for s in ("mean", "std")
    ]
    write_csv(OUT_DIR / "r2_collapse_tuning_mean_std.csv", fields, csv_rows)

    main_lu = {(r["dataset"], r["model"], r["loss"]): r for r in main_summary}
    # Get CIFAR-10 40% 1->0 AGL references (matched 3-seed default eps=0.01 + 5-seed eps=0.05) from noise_5seed
    agl_c10_refs: List[Tuple[str, str, Dict[str, Tuple[float, float]], str]] = []
    n5_01_files = sorted(
        p for p in (r2_root / "noise_5seed").glob("cifar10_bin__cifar_resnet18__agl__asym_1to0_40pct__*.json")
        if any(p.stem.endswith(f"__seed{s}") for s in (42, 123, 456))
    )
    if n5_01_files:
        n5_01_rs = [json.loads(p.read_text(encoding="utf-8")) for p in n5_01_files]
        agl_c10_refs.append((
            r"\textbf{AGL (ref.)}",
            r"$\epsilon\!=\!0.01$ (default, 3-seed)",
            {mk: mean_std([safe_float(r["test_clean_val"][mk]) for r in n5_01_rs]) for mk in ("f1", "opt_f1", "pr_auc", "ece")},
            r"\textbf{3/3}",
        ))
    n5_05_files = sorted((r2_root / "noise_5seed").glob("cifar10_bin__cifar_resnet18__agl_05__asym_1to0_40pct__*.json"))
    if n5_05_files:
        n5_05_rs = [json.loads(p.read_text(encoding="utf-8")) for p in n5_05_files]
        agl_c10_refs.append((
            r"\textbf{AGL-0.05 (ref.)}",
            r"$\epsilon\!=\!0.05$ (5-seed)",
            {mk: mean_std([safe_float(r["test_clean_val"][mk]) for r in n5_05_rs]) for mk in ("f1", "opt_f1", "pr_auc", "ece")},
            r"\textbf{5/5}",
        ))

    hp_display = {
        "a1.0_q1.5_default": r"$a\!=\!1.0, q\!=\!1.5$ (default)",
        "a0.1_q0.5": r"$a\!=\!0.1, q\!=\!0.5$",
        "a0.5_q0.5": r"$a\!=\!0.5, q\!=\!0.5$",
        "a1.0_q0.5": r"$a\!=\!1.0, q\!=\!0.5$",
        "a2.0_q0.5": r"$a\!=\!2.0, q\!=\!0.5$",
        "al1.0_be1.0_a2.0_default": r"$\alpha\!=\!1, \beta\!=\!1, a\!=\!2.0$ (default)",
        "al1.0_be0.1_a2.0": r"$\alpha\!=\!1, \beta\!=\!0.1, a\!=\!2.0$",
        "al5.0_be1.0_a2.0": r"$\alpha\!=\!5, \beta\!=\!1, a\!=\!2.0$",
        "al1.0_be1.0_a1.0": r"$\alpha\!=\!1, \beta\!=\!1, a\!=\!1.0$",
    }
    hp_order = [
        ("agce", "a1.0_q1.5_default"),
        ("agce", "a0.1_q0.5"),
        ("agce", "a0.5_q0.5"),
        ("agce", "a1.0_q0.5"),
        ("agce", "a2.0_q0.5"),
        ("jal", "al1.0_be1.0_a2.0_default"),
        ("jal", "al1.0_be0.1_a2.0"),
        ("jal", "al5.0_be1.0_a2.0"),
        ("jal", "al1.0_be1.0_a1.0"),
    ]
    tasks_spec = [
        ("civil_comments", "bilstm", "clean", "CivilComments / BiLSTM"),
        ("civil_comments", "distilbert", "clean", "CivilComments / DistilBERT"),
        ("cifar10_bin", "cifar_resnet18", "asym_1to0_40pct", r"CIFAR-10 ($40\%$ $1\!\to\!0$)"),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Hyperparameter Sensitivity Probe for AGCE ($a, q$) and JAL ($\alpha, \beta, a$) on Collapse-Prone Regimes (3 Matched Seeds, AdamW; Mean $\pm$ Std). Untuned AGL Reference Rows ($\epsilon\!=\!0.01$ Default, Plus $\epsilon\!=\!0.05$ on CIFAR-10 Noise) Are Shown for Direct Reference. AGCE Collapses Across All 5 Tested Configurations on Both CivilComments Architectures (30/30 Runs) and Fails Clean Convergence on 4/5 CIFAR-10 $40\%$ $1\!\to\!0$ Configs (3/5 at 0/3 Seeds Plus Partial 2/3-Seed Collapse at $a\!=\!0.5, q\!=\!0.5$ Where 1/3 Seed Converged; Only $a\!=\!0.1, q\!=\!0.5$ Reaches 3/3); on CivilComments, JAL Collapses Across 3/4 Tested Configs ($a\!=\!2.0$) and Recovers at $a\!=\!1.0$, Yet Still Trails Untuned AGL on Every CivilComments Metric and on All CIFAR-10 Discrimination Metrics.}",
        r"\label{tab:supp_r2_collapse_tuning}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{lllccccc}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Loss} & \textbf{Hyperparameters} & \textbf{F1 $\uparrow$} & \textbf{Opt-F1 $\uparrow$} & \textbf{PR-AUC $\uparrow$} & \textbf{ECE $\downarrow$} & \textbf{Conv.\ Seeds} \\",
        r"\midrule",
    ]
    for ti, (ds, mdl, st, tlbl) in enumerate(tasks_spec):
        if ti > 0:
            lines.append(r"\midrule")
        # Gather all rows for this task block (9 tuned configs + AGL ref) to bold strictly best per metric
        block_rows: List[Tuple[str, str, Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float], str]] = []
        for loss, tag in hp_order:
            rs = groups[(ds, mdl, st, loss, tag)]
            f1 = mean_std([safe_float(r["test_metrics"]["f1"]) for r in rs])
            of = mean_std([safe_float(r["test_metrics"]["opt_f1"]) for r in rs])
            pr = mean_std([safe_float(r["test_metrics"]["pr_auc"]) for r in rs])
            ec = mean_std([safe_float(r["test_metrics"]["ece"]) for r in rs])
            conv = sum(1 for r in rs if safe_float(r["test_metrics"]["f1"]) > 0.05)
            block_rows.append((LOSS_PLAIN[loss], hp_display[tag], f1, of, pr, ec, f"{conv}/3"))
        if ds == "civil_comments":
            r_agl = main_lu[(ds, mdl, "agl")]
            block_rows.append((
                r"\textbf{AGL (ref.)}",
                r"$\epsilon\!=\!0.01$ (default)",
                (r_agl["f1_mean"], r_agl["f1_std"]),
                (r_agl["opt_f1_mean"], r_agl["opt_f1_std"]),
                (r_agl["pr_auc_mean"], r_agl["pr_auc_std"]),
                (r_agl["ece_mean"], r_agl["ece_std"]),
                r"\textbf{3/3}",
            ))
        elif agl_c10_refs:
            for ref_lbl, ref_hp, ref_m, ref_cv in agl_c10_refs:
                block_rows.append((
                    ref_lbl,
                    ref_hp,
                    ref_m["f1"],
                    ref_m["opt_f1"],
                    ref_m["pr_auc"],
                    ref_m["ece"],
                    ref_cv,
                ))
        best_f1 = max(r[2][0] for r in block_rows)
        best_of = max(r[3][0] for r in block_rows)
        best_pr = max(r[4][0] for r in block_rows)
        # Only consider non-collapsed models (F1 > 0.05) when bolding lowest ECE
        non_col_ece = [r[5][0] for r in block_rows if r[2][0] > 0.05]
        best_ec = min(non_col_ece) if non_col_ece else min(r[5][0] for r in block_rows)
        for idx, (l_lbl, hp_lbl, f1, of, pr, ec, cv) in enumerate(block_rows):
            tc = tlbl if idx == 0 else ""
            ec_bold = (f1[0] > 0.05) and is_display_best(ec[0], best_ec, 4)
            lines.append(
                f"{tc} & {l_lbl} & {hp_lbl} & "
                f"{fmt_ms(*f1, 3, bold=is_display_best(f1[0], best_f1, 3))} & "
                f"{fmt_ms(*of, 3, bold=is_display_best(of[0], best_of, 3))} & "
                f"{fmt_ms(*pr, 3, bold=is_display_best(pr[0], best_pr, 3))} & "
                f"{fmt_ms(*ec, 4, bold=ec_bold)} & {cv} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TEX_DIR / "table_supp_r2_collapse_tuning.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def process_r2_followup(main_summary: List[Dict[str, Any]]) -> None:
    r2_root = RESULTS_ROOT / "r2_followup"
    if not r2_root.exists():
        return
    _export_r2_cal_ts(r2_root, main_summary)
    _export_r2_imbalance_la(r2_root)
    _export_r2_noise_5seed(r2_root)
    _export_r2_collapse_tuning(r2_root, main_summary)
    print("[OK] Exported R2 follow-up CSVs and Supplementary Tables S15-S18.")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    verify_statistical_routines()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Summarize all 5 suites
    metrics_all = ["accuracy", "recall", "precision", "f1", "opt_f1", "roc_auc", "pr_auc", "ece", "brier", "cal_ece", "cal_brier", "cal_f1", "cal_recall", "elapsed_sec"]

    main_rows = load_csv(RESULTS_ROOT / "main" / "summary.csv")
    main_summary = summarize_grouped(main_rows, ["dataset", "domain", "model", "loss"], metrics_all)
    main_fields = ["dataset", "domain", "model", "loss", "n_seeds"] + [f"{m}_{s}" for m in metrics_all for s in ("mean", "std")]
    write_csv(OUT_DIR / "main_mean_std.csv", main_fields, main_summary)

    # Runtime matrix CSV
    lookup = {(r["dataset"], r["model"], r["loss"]): r for r in main_summary}
    tasks = sort_tasks(list(set((r["domain"], r["dataset"], r["model"]) for r in main_summary)))
    rt_rows = [{"dataset": ds, "model": mdl, **{l: f"{lookup[(ds, mdl, l)]['elapsed_sec_mean']:.2f}" for l in LOSS_ORDER}} for _, ds, mdl in tasks]
    write_csv(OUT_DIR / "runtime_sec_per_run.csv", ["dataset", "model"] + LOSS_ORDER, rt_rows)

    # Auxiliary suites
    cal_rows = load_csv(RESULTS_ROOT / "calibration" / "summary.csv")
    cal_summary = summarize_grouped(cal_rows, ["dataset", "model", "loss", "setting", "agl_eps"], metrics_all)
    write_csv(OUT_DIR / "calibration_mean_std.csv", ["dataset", "model", "loss", "setting", "agl_eps", "n_seeds"] + [f"{m}_{s}" for m in metrics_all for s in ("mean", "std")], cal_summary)

    imb_rows = load_csv(RESULTS_ROOT / "imbalance" / "summary.csv")
    imb_summary = summarize_grouped(imb_rows, ["dataset", "model", "loss", "setting"], metrics_all)
    write_csv(OUT_DIR / "imbalance_mean_std.csv", ["dataset", "model", "loss", "setting", "n_seeds"] + [f"{m}_{s}" for m in metrics_all for s in ("mean", "std")], imb_summary)

    noi_rows = load_csv(RESULTS_ROOT / "noise" / "summary.csv")
    noi_summary = summarize_grouped(noi_rows, ["dataset", "model", "loss", "setting"], metrics_all)
    write_csv(OUT_DIR / "noise_mean_std.csv", ["dataset", "model", "loss", "setting", "n_seeds"] + [f"{m}_{s}" for m in metrics_all for s in ("mean", "std")], noi_summary)

    opt_rows = load_csv(RESULTS_ROOT / "optimizer" / "summary.csv")
    opt_summary = summarize_grouped(opt_rows, ["dataset", "model", "optimizer", "loss"], metrics_all)
    write_csv(OUT_DIR / "optimizer_mean_std.csv", ["dataset", "model", "optimizer", "loss", "n_seeds"] + [f"{m}_{s}" for m in metrics_all for s in ("mean", "std")], opt_summary)

    # 2. Demšar two-level tests
    all_comps: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    all_ranks: Dict[Tuple[str, str], Dict[str, float]] = {}
    omnibus: Dict[Tuple[str, str], Tuple[float, float]] = {}
    metric_specs = [
        ("f1", False, False),
        ("opt_f1", False, False),
        ("pr_auc", False, False),
        ("roc_auc", False, False),
        ("recall", False, False),
        ("ece", True, False),
        ("ece", True, True),
        ("brier", True, False),
    ]
    comp_fields = [
        "metric", "level", "baseline", "n_units", "mean_agl_gain",
        "wins", "ties", "losses", "wins_ties_losses",
        "paired_t", "p_ttest", "wilcoxon_W", "p_wilcoxon", "rank_biserial",
        "BF10", "bsr_agl", "bsr_rope", "bsr_base",
        "friedman_chi2", "friedman_p",
    ]
    for level in ("task", "dataset"):
        suffix = "" if level == "task" else "_by_dataset"
        for m, asc, use_cal in metric_specs:
            comps, rank_rows, chi2, p_f = run_demsar(main_summary, m, asc, level, use_cal_for_agl=use_cal)
            key_m = f"{m}_cal" if use_cal else m
            all_comps[(level, key_m)] = comps
            all_ranks[(level, key_m)] = {r["loss"]: r["avg_rank"] for r in rank_rows}
            omnibus[(level, key_m)] = (chi2, p_f)
            write_csv(OUT_DIR / f"demsar_{key_m}{suffix}.csv", comp_fields, comps)
            write_csv(OUT_DIR / f"ranks_{key_m}{suffix}.csv", ["loss", "avg_rank"], rank_rows)
            if key_m in ("opt_f1", "pr_auc", "ece", "ece_cal"):
                rstr = " ".join(f"{r['loss']}:{r['avg_rank']:.2f}" for r in rank_rows)
                print(f"[{level:7s} | {key_m:7s}] Friedman chi2={chi2:6.2f} p={p_f:.2e} | {rstr}")
                for c in comps:
                    print(f"    vs {c['baseline']:5s}: gain={c['mean_agl_gain']:+.4f} W/T/L={c['wins_ties_losses']:7s} t={c['paired_t']:+6.2f} p_t={c['p_ttest']:.4f} r_rb={c['rank_biserial']:+.2f} p_W={c['p_wilcoxon']:.4f} BF10={c['BF10']:6.2f} BSR={c['bsr_agl']:.2f}/{c['bsr_rope']:.2f}/{c['bsr_base']:.2f}")

    # 3. Export Main & Supplementary LaTeX Tables
    export_main_discrim_table(main_summary, TEX_DIR / "table_main_discrim.tex")
    export_main_calib_table(main_summary, TEX_DIR / "table_main_calib.tex")
    export_cal_sweep_table(cal_summary, TEX_DIR / "table_cal_sweep.tex")
    export_demsar_summary_table(all_comps, omnibus, TEX_DIR / "table_demsar_summary.tex")

    export_supp_main_domain_table(
        main_summary, ["adult", "cdc_diabetes", "creditcard"],
        r"Complete Tabular Benchmark Results Across 8 Losses (3 Matched Seeds, AdamW; Mean $\pm$ Std). AGL ECE Shows Raw (\texttt{AGL-Cal}).",
        "tab:supp_tabular",
        TEX_DIR / "table_supp_tabular.tex",
    )
    export_supp_main_domain_table(
        main_summary, ["cats_dogs", "pcam", "celeba"],
        r"Complete Large-Scale Vision Benchmark Results Across 8 Losses (3 Matched Seeds, AdamW; Mean $\pm$ Std). AGL ECE Shows Raw (\texttt{AGL-Cal}).",
        "tab:supp_vision",
        TEX_DIR / "table_supp_vision.tex",
    )
    export_supp_main_domain_table(
        main_summary, ["sst2", "imdb"],
        r"Complete Text Sentiment Benchmark Results (SST-2 and IMDB) Across 8 Losses (3 Matched Seeds, AdamW; Mean $\pm$ Std). AGL ECE Shows Raw (\texttt{AGL-Cal}).",
        "tab:supp_text_sent",
        TEX_DIR / "table_supp_text_sent.tex",
    )
    export_supp_main_domain_table(
        main_summary, ["civil_comments"],
        r"Complete Text Toxicity Benchmark Results (CivilComments, 90k Stratified Subset, 8.0\% Pos.) Across 8 Losses (3 Matched Seeds, AdamW; Mean $\pm$ Std). AGL ECE Shows Raw (\texttt{AGL-Cal}).",
        "tab:supp_text_tox",
        TEX_DIR / "table_supp_text_tox.tex",
    )
    export_supp_runtime_table(main_summary, TEX_DIR / "table_supp_runtime.tex")
    export_supp_cal_cifar_table(cal_summary, TEX_DIR / "table_supp_cal_cifar.tex")
    export_supp_imbalance_table(imb_summary, TEX_DIR / "table_supp_imbalance.tex")
    export_supp_noise_table(noi_summary, TEX_DIR / "table_supp_noise.tex")
    export_supp_optimizer_table(opt_summary, TEX_DIR / "table_supp_optimizer.tex")
    export_supp_cal_tabular_table(cal_summary, TEX_DIR / "table_supp_cal_tabular.tex")
    export_supp_noise_ranking_table(noi_summary, TEX_DIR / "table_supp_noise_ranking.tex")
    export_supp_noise_optf1_table(noi_summary, TEX_DIR / "table_supp_noise_optf1.tex")
    export_supp_noise_memorization_table(TEX_DIR / "table_supp_noise_memorization.tex")
    export_supp_n9_stats_table(all_comps, all_ranks, TEX_DIR / "table_supp_n9_stats.tex")
    process_r2_followup(main_summary)

    # Mirror generated .tex tables inside results/stats_summary/ as well
    for tf in TEX_DIR.glob("*.tex"):
        shutil.copy2(tf, OUT_DIR / tf.name)

    print(f"\n[OK] Exported all stats CSVs to {OUT_DIR} and {len(list(TEX_DIR.glob('*.tex')))} IEEE LaTeX tables to {TEX_DIR}")


if __name__ == "__main__":
    main()
