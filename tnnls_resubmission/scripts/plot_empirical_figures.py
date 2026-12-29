"""Generate publication-grade IEEE vector PDF figures from GPU results.

Uses pure Python stdlib + NumPy + Matplotlib (zero pandas dependency).
Outputs vector PDFs to ``tnnls_resubmission/manuscript/Figures/``.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"
FIG_DIR = Path(__file__).resolve().parents[1] / "manuscript" / "Figures"

PALETTE = {
    "agl": ("#0072B2", "-", "o", "AGL (0.01)"),
    "agl_05": ("#004D7A", "-", "^", "AGL (0.05)"),
    "agl_cal": ("#009E73", "-", "s", "AGL-Cal (Closed-Form)"),
    "bce": ("#333333", "--", "^", "BCE"),
    "bce_eps": ("#56B4E9", "-.", "v", r"$\mathcal{L}_{\mathrm{BCE},\epsilon}$"),
    "wbce": ("#E69F00", ":", "d", "WBCE"),
    "focal": ("#CC79A7", "-.", "P", "Focal"),
    "gce": ("#8C564B", "--", "X", "GCE"),
    "sce": ("#9467BD", ":", "*", "SCE"),
    "asl": ("#D55E00", "-", "D", "ASL"),
    "agce": ("#17BECF", "-.", "<", "AGCE (2023)"),
    "jal": ("#9A9A00", "-", "p", "JAL (2025)"),
    "label_smoothing": ("#7F7F7F", "--", ">", "Label Smooth."),
    "logit_adj": ("#2CA02C", "-.", "s", "Logit Adj."),
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 6.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _flt(val: str) -> float:
    try:
        x = float(val)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return float("nan"), 0.0
    arr = np.asarray(clean, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def plot_calibration_suite() -> None:
    csv_path = RESULTS_ROOT / "calibration" / "summary.csv"
    if not csv_path.exists():
        return
    rows = _load_csv(csv_path)

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.60), dpi=300)
    fig.subplots_adjust(wspace=0.40, bottom=0.22, top=0.86)

    # Helper to gather (eps_list, mean_list, std_list)
    def sweep_series(ds: str, loss: str, metric: str):
        by_eps: Dict[float, List[float]] = defaultdict(list)
        for r in rows:
            if r["dataset"] == ds and r["loss"] == loss:
                e = _flt(r["agl_eps"])
                if math.isfinite(e):
                    by_eps[e].append(_flt(r[metric]))
        eps_s = sorted(by_eps.keys())
        means, stds = [], []
        for e in eps_s:
            m, s = _mean_std(by_eps[e])
            means.append(m)
            stds.append(s)
        return np.array(eps_s), np.array(means), np.array(stds)

    # (a) Recall vs eps: AGL (solid) vs BCE+eps (dashed) on CDC Diabetes & Adult
    ax = axes[0]
    for ds, color, label_base in [
        ("cdc_diabetes", "#0072B2", "CDC"),
        ("adult", "#D55E00", "Adult"),
    ]:
        e_a, m_a, s_a = sweep_series(ds, "agl", "recall")
        e_b, m_b, _ = sweep_series(ds, "bce_eps", "recall")
        ax.semilogx(e_a, m_a, "-o", color=color, lw=1.6, ms=3.5, label=f"{label_base}: AGL")
        ax.semilogx(e_b, m_b, "--^", color=color, lw=1.2, ms=3.0, alpha=0.8, label=rf"{label_base}: $\mathcal{{L}}_{{\mathrm{{BCE}},\epsilon}}$")
        # Horizontal BCE reference
        bce_rec = _mean_std([_flt(r["recall"]) for r in rows if r["dataset"] == ds and r["loss"] == "bce"])[0]
        ax.axhline(bce_rec, color=color, ls=":", lw=0.9, alpha=0.55)
    ax.set_ylim(0.12, 0.75)
    ax.set_xlabel(r"Asymmetry margin $\epsilon$")
    ax.set_ylabel(r"Test Recall $\uparrow$")
    ax.set_title(r"(a) Recall Lift vs. $\epsilon$")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(frameon=True, framealpha=0.95, loc="center left", fontsize=6.0)

    # (b) Log-log Raw ECE vs AGL-Cal ECE on CDC Diabetes
    ax = axes[1]
    e_cdc, raw_ece, raw_sd = sweep_series("cdc_diabetes", "agl", "ece")
    _, cal_ece, _ = sweep_series("cdc_diabetes", "agl", "cal_ece")
    bce_ece = _mean_std([_flt(r["ece"]) for r in rows if r["dataset"] == "cdc_diabetes" and r["loss"] == "bce"])[0]
    ax.loglog(e_cdc, np.maximum(raw_ece, 1e-4), "-o", color="#0072B2", lw=1.7, ms=3.6, label="AGL Raw ECE")
    ax.loglog(e_cdc, np.maximum(cal_ece, 1e-4), "-s", color="#009E73", lw=1.7, ms=3.5, label="AGL-Cal ECE")
    ax.loglog(e_cdc, np.maximum(e_cdc, 1e-4), ":", color="#555555", lw=1.1, label=r"Bound $y = \epsilon$")
    ax.axhline(bce_ece, color="#333333", ls="--", lw=1.0, alpha=0.75, label=f"BCE ({bce_ece:.4f})")
    ax.set_ylim(2e-3, 2.5e-1)
    ax.set_xlim(5e-8, 2e-1)
    ax.set_xlabel(r"Asymmetry margin $\epsilon$")
    ax.set_ylabel(r"15-Bin ECE $\downarrow$")
    ax.set_title("(b) Closed-Form Recovery (CDC)")
    ax.grid(True, which="both", ls=":", alpha=0.30)
    ax.legend(frameon=True, framealpha=0.95, loc="upper left", fontsize=6.0)

    # (c) Reliability diagram at eps=0.05 on CDC Diabetes (seed 42 JSON)
    ax = axes[2]
    ax.plot([0, 1], [0, 1], "--", color="#444444", lw=1.0, label="Ideal")
    cal_dir = RESULTS_ROOT / "calibration"
    rel_specs = [
        ("cdc_diabetes__mlp__bce__baseline__seed42.json", "#333333", ":", "^", "BCE", "reliability_bins"),
        ("cdc_diabetes__mlp__focal__baseline__seed42.json", "#CC79A7", "-.", "P", "Focal", "reliability_bins"),
        ("cdc_diabetes__mlp__asl__baseline__seed42.json", "#D55E00", "-.", "D", "ASL", "reliability_bins"),
        ("cdc_diabetes__mlp__agl__eps_0.05__seed42.json", "#0072B2", "-", "o", "AGL Raw (0.05)", "reliability_bins"),
        ("cdc_diabetes__mlp__agl__eps_0.05__seed42.json", "#009E73", "-", "s", "AGL-Cal (0.05)", "cal_reliability_bins"),
    ]
    for fname, color, ls, mk, lbl, key in rel_specs:
        fp = cal_dir / fname
        if not fp.exists():
            continue
        rec = json.loads(fp.read_text(encoding="utf-8"))
        rb = rec["test_metrics"][key]
        # Keep only populated bins with >= 25 samples for clean visual clarity
        pts = [(c, a) for c, a, cnt in zip(rb["bin_conf"], rb["bin_acc"], rb["bin_counts"])
               if c is not None and a is not None and cnt >= 25]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, ls=ls, marker=mk, ms=2.8, lw=1.35, color=color, label=lbl)
    ax.set_xlim(0.0, 0.95)
    ax.set_ylim(0.0, 0.95)
    ax.set_xlabel("Mean predicted prob.")
    ax.set_ylabel("Empirical positive freq.")
    ax.set_title(r"(c) Reliability (CDC, $\epsilon=0.05$)")
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(frameon=True, framealpha=0.95, loc="upper left", fontsize=5.5)

    out = FIG_DIR / "fig_cal_eps_sweep.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_imbalance_suite() -> None:
    csv_path = RESULTS_ROOT / "imbalance" / "summary.csv"
    if not csv_path.exists():
        return
    rows = _load_csv(csv_path)
    ratios = [1, 10, 25, 50, 100]
    losses = ["bce", "wbce", "focal", "gce", "asl", "agce", "jal", "agl", "agl_05"]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), dpi=300)
    fig.subplots_adjust(wspace=0.25, bottom=0.28, top=0.88)
    for col_i, ds in enumerate(("adult", "cifar10_bin")):
        ax = axes[col_i]
        for loss_name in losses:
            means, stds = [], []
            for r_val in ratios:
                vals = [
                    _flt(r["pr_auc"]) for r in rows
                    if r["dataset"] == ds and r["loss"] == loss_name and r["setting"] == f"ratio_1to{r_val}"
                ]
                m, s = _mean_std(vals)
                means.append(m)
                stds.append(s)
            c, ls, mk, lbl = PALETTE[loss_name]
            lw = 1.9 if loss_name in ("agl", "agl_05") else 1.25
            zord = 5 if loss_name in ("agl", "agl_05") else 3
            ax.errorbar(ratios, means, yerr=stds, color=c, ls=ls, marker=mk, ms=3.5, lw=lw, capsize=1.8, alpha=0.92, label=lbl, zorder=zord)
        ax.set_xscale("log")
        ax.set_xticks(ratios)
        ax.set_xticklabels(["1:1", "1:10", "1:25", "1:50", "1:100"])
        ax.set_xlabel("Neg:Pos Training Imbalance Ratio")
        ax.set_ylabel(r"Clean Test PR-AUC $\uparrow$")
        titles = {"adult": "(a) Adult Income (Tabular MLP)", "cifar10_bin": "(b) CIFAR-10 Binary (ResNet-18)"}
        ax.set_title(titles[ds])
        ax.grid(True, ls=":", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=5, frameon=True, framealpha=0.95, fontsize=6.8)
    out = FIG_DIR / "fig_imbalance_sweep.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_noise_suite() -> None:
    csv_path = RESULTS_ROOT / "noise" / "summary.csv"
    if not csv_path.exists():
        return
    rows = _load_csv(csv_path)
    modes = ["asym_1to0", "symmetric", "asym_0to1"]
    rates = [0, 20, 40]
    losses = ["bce", "wbce", "focal", "gce", "sce", "asl", "agce", "jal", "label_smoothing", "agl", "agl_05"]

    for ds_target, out_name in [("cifar10_bin", "fig_noise_sweep.pdf"), ("adult", "fig_noise_sweep_adult.pdf")]:
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.75), dpi=300, sharey=True)
        fig.subplots_adjust(wspace=0.14, bottom=0.32, top=0.87)
        for idx, mode in enumerate(modes):
            ax = axes[idx]
            for loss_name in losses:
                means, stds = [], []
                for rate in rates:
                    setting = "clean" if rate == 0 else f"{mode}_{rate}pct"
                    vals = [
                        _flt(r["f1"]) for r in rows
                        if r["dataset"] == ds_target and r["loss"] == loss_name and r["setting"] == setting
                    ]
                    m, s = _mean_std(vals)
                    means.append(m)
                    stds.append(s)
                c, ls, mk, lbl = PALETTE[loss_name]
                lw = 1.9 if loss_name in ("agl", "agl_05") else 1.2
                zord = 5 if loss_name in ("agl", "agl_05") else 3
                ax.errorbar(rates, means, yerr=stds, color=c, ls=ls, marker=mk, ms=3.5, lw=lw, capsize=1.8, alpha=0.92, label=lbl, zorder=zord)
            ax.set_xticks(rates)
            ax.set_xticklabels(["0%", "20%", "40%"])
            ax.set_xlabel("Training Label Noise Rate")
            if idx == 0:
                ax.set_ylabel(r"Clean Test F1 $\uparrow$")
            titles = {
                "asym_1to0": r"(a) Asym. $1 \to 0$ (FN Noise)",
                "symmetric": "(b) Symmetric Noise",
                "asym_0to1": r"(c) Asym. $0 \to 1$ (FP Boundary)",
            }
            ax.set_title(titles[mode])
            ax.grid(True, ls=":", alpha=0.35)
        if ds_target == "cifar10_bin":
            axes[0].set_ylim(-0.04, 0.94)
        else:
            axes[0].set_ylim(0.34, 0.72)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=6, frameon=True, framealpha=0.95, fontsize=6.4)
        out = FIG_DIR / out_name
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved {out}")


def plot_optimizer_suite() -> None:
    csv_path = RESULTS_ROOT / "optimizer" / "summary.csv"
    if not csv_path.exists():
        return
    rows = _load_csv(csv_path)
    opts = ["adamw", "sgd", "rmsprop"]
    opt_colors = {"adamw": "#0072B2", "sgd": "#D55E00", "rmsprop": "#009E73"}
    opt_labels = {"adamw": "AdamW", "sgd": "SGD+Momentum", "rmsprop": "RMSProp"}
    losses = ["bce", "wbce", "focal", "gce", "asl", "agce", "jal", "agl"]
    loss_disp = ["BCE", "WBCE", "Focal", "GCE", "ASL", "AGCE", "JAL", "AGL"]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65), dpi=300)
    fig.subplots_adjust(wspace=0.25, bottom=0.28, top=0.88)
    x = np.arange(len(losses))
    width = 0.25

    for col_i, ds in enumerate(("adult", "cifar10_bin")):
        ax = axes[col_i]
        for j, opt in enumerate(opts):
            means, stds = [], []
            for l_name in losses:
                vals = [
                    _flt(r["f1"]) for r in rows
                    if r["dataset"] == ds and r["optimizer"] == opt and r["loss"] == l_name
                ]
                m, s = _mean_std(vals)
                means.append(m)
                stds.append(s)
            offset = (j - 1) * width
            # Asymmetric lower errorbar clip at 0 so bars never extend into negative F1
            yerr_low = [min(s, m) for m, s in zip(means, stds)]
            yerr_hi = [min(s, 1.0 - m) for m, s in zip(means, stds)]
            ax.bar(
                x + offset,
                means,
                width=width * 0.92,
                yerr=[yerr_low, yerr_hi],
                capsize=1.8,
                color=opt_colors[opt],
                label=opt_labels[opt],
                alpha=0.92,
                edgecolor="none",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(loss_disp, rotation=22, ha="right", fontsize=7.0)
        ax.set_ylabel(r"Test F1 $\uparrow$")
        if ds == "adult":
            ax.set_ylim(0.60, 0.70)
            ax.set_title("(a) Adult Income (Tabular MLP)")
        else:
            ax.set_ylim(0.0, 0.98)
            ax.set_title("(b) CIFAR-10 Binary (ResNet-18)")
        ax.grid(True, axis="y", ls=":", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, frameon=True, framealpha=0.95, fontsize=7.0)
    out = FIG_DIR / "fig_optimizer_invariance.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_r2_followup_figures() -> None:
    """Generate Supplementary Figs. S2 (5-seed noise memorization curves) and S3 (CF vs. TS calibration)."""
    r2_root = RESULTS_ROOT / "r2_followup"
    if not r2_root.exists():
        return

    # --- Fig. S2: 5-seed epoch-by-epoch clean-test F1 & PR-AUC trajectories under 40% noise ---
    noi_dir = r2_root / "noise_5seed"
    if noi_dir.exists():
        panels = [
            ("cifar10_bin", "asym_1to0_40pct", "test_f1", r"(a) CIFAR-10 $40\%$ $1\!\to\!0$ (Test F1)"),
            ("adult", "asym_1to0_40pct", "test_pr_auc", r"(b) Adult $40\%$ $1\!\to\!0$ (Test PR-AUC)"),
            ("cifar10_bin", "symmetric_40pct", "test_f1", r"(c) CIFAR-10 $40\%$ Sym. (Test F1)"),
        ]
        show_losses = ["bce", "wbce", "focal", "gce", "asl", "jal", "agl", "agl_05"]
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.65), dpi=300)
        fig.subplots_adjust(wspace=0.33, bottom=0.28, top=0.86)
        for ax, (ds, st, mkey, title) in zip(axes, panels):
            for l_name in show_losses:
                fps = sorted(noi_dir.glob(f"{ds}__*__{l_name}__{st}__*.json"))
                if not fps:
                    continue
                curves = []
                for fp in fps:
                    d = json.loads(fp.read_text(encoding="utf-8"))
                    curves.append([ep[mkey] for ep in d["epoch_curves"]])
                arr = np.asarray(curves, dtype=np.float64)
                epochs = np.arange(1, arr.shape[1] + 1)
                mean = arr.mean(axis=0)
                sd = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
                c, ls, _, lbl = PALETTE[l_name]
                lw = 1.8 if l_name in ("agl", "agl_05") else 1.15
                zord = 5 if l_name in ("agl", "agl_05") else 3
                ax.plot(epochs, mean, color=c, ls=ls, lw=lw, label=lbl, zorder=zord)
                ax.fill_between(epochs, mean - sd, mean + sd, color=c, alpha=0.08, zorder=zord - 1)
            ax.set_xlabel("Training Epoch")
            ax.set_ylabel("Clean Test Metric" if ax is axes[0] else "")
            ax.set_title(title, fontsize=7.5)
            ax.grid(True, ls=":", alpha=0.35)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, frameon=True, framealpha=0.95, fontsize=6.6)
        out = FIG_DIR / "fig_r2_noise_trajectories.pdf"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved {out}")

    # --- Fig. S3: Raw vs. Closed-Form vs. Temperature Scaling ECE across 3 datasets ---
    cal_dir = r2_root / "calibration_ts"
    if cal_dir.exists():
        groups: Dict[Tuple[str, str, str], List[Dict]] = defaultdict(list)
        for fp in sorted(cal_dir.glob("*.json")):
            d = json.loads(fp.read_text(encoding="utf-8"))
            groups[(d["dataset"], d["loss"], d["setting"])].append(d)

        items = [
            ("BCE", "bce", "baseline"),
            ("Focal", "focal", "baseline"),
            ("WBCE", "wbce", "baseline"),
            ("LogitAdj", "logit_adj", "baseline"),
            ("LS(0.1)", "label_smoothing", "baseline"),
            ("AGL(.05)", "agl", "eps_0.05"),
            ("AGL(.10)", "agl", "eps_0.1"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55), dpi=300)
        fig.subplots_adjust(wspace=0.28, bottom=0.30, top=0.86)
        x = np.arange(len(items))
        w = 0.27
        for ax, (ds, title) in zip(axes, [
            ("cdc_diabetes", "(a) CDC Diabetes (253.7k)"),
            ("adult", "(b) Adult Income (48.8k)"),
            ("cifar10_bin", "(c) CIFAR-10 Bin. (ResNet-18)"),
        ]):
            raw_v, cf_v, ts_v = [], [], []
            for _, l_name, st in items:
                rs = groups[(ds, l_name, st)]
                raw_v.append(_mean_std([float(r["test_metrics"]["ece"]) for r in rs])[0])
                cf_list = [r["test_metrics"].get("cf_ece") for r in rs if r["test_metrics"].get("cf_ece") is not None]
                cf_v.append(_mean_std([float(v) for v in cf_list])[0] if cf_list else float("nan"))
                ts_v.append(_mean_std([float(r["test_metrics"]["ts_ece"]) for r in rs])[0])
            ax.bar(x - w, raw_v, width=w * 0.92, color="#888888", label="Raw ECE")
            ax.bar(x, np.nan_to_num(cf_v, nan=0.0), width=w * 0.92, color="#009E73", label="Closed-Form (Zero-Param)")
            ax.bar(x + w, ts_v, width=w * 0.92, color="#0072B2", label="Temp. Scaling (Val-Fitted)")
            ax.set_xticks(x)
            ax.set_xticklabels([it[0] for it in items], rotation=28, ha="right", fontsize=6.6)
            if ax is axes[0]:
                ax.set_ylabel(r"15-Bin Test ECE $\downarrow$")
            ax.set_title(title, fontsize=8.3)
            ax.grid(True, axis="y", ls=":", alpha=0.35)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, frameon=True, framealpha=0.95, fontsize=6.8)
        out = FIG_DIR / "fig_r2_cal_ts_compare.pdf"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved {out}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()
    plot_calibration_suite()
    plot_imbalance_suite()
    plot_noise_suite()
    plot_optimizer_suite()
    plot_r2_followup_figures()


if __name__ == "__main__":
    main()
