"""Generate the finalized IEEE TNNLS Graphical Abstract for AGL Loss directly
from verified analytical equations (Sec. III) and raw RTX 5090 JSON logs.

Optimized for readability at the actual 660 x 295 px IEEE Xplore display size.
Runs purely on CPU with NumPy, Matplotlib, and Pillow.

Default outputs (in manuscript/Figures/graphical_abstract/):
  - gagraphic.svg           (editable vector SVG; text preserved as text)
  - gagraphic.pdf           (300-DPI vector PDF; TrueType embedded)
  - gagraphic_300dpi.png    (1980 x 885 px @ 300 DPI; exact 660:295 ratio)
  - gagraphic_300dpi.tif    (1980 x 885 px @ 300 DPI LZW-compressed TIFF)
  - gagraphic_660x295.png   (exact 660 x 295 px IEEE Xplore lossless preview)
  - gagraphic.jpg           (exact 660 x 295 px IEEE Xplore JPEG, < 45 KB)
  - gagraphic_caption.txt   (52-word accompanying IEEE ScholarOne caption)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
RES_DIR = BASE_DIR / "results"
DEFAULT_OUT_DIR = BASE_DIR / "manuscript" / "Figures" / "graphical_abstract"

CAPTION_TEXT = (
    "Domain-safe C^1 Asymmetric Generalized Logarithmic (AGL) loss acts as "
    "shifted-probability BCE (y_hat >= p_0) with a linear tangent continuation "
    "on y = 1, y_hat < p_0, combining redescending y = 0 logit-gradient damping "
    "with a clipped +eps Bayes shift and population-optimum calibration recovery "
    "(AGL-Cal), validated across 2,687 matched-seed runs (0 recorded "
    "NaN/nonfinite events) on nine benchmarks.\n"
)


# ---------------------------------------------------------------------------
# 1. Exact analytical equations from Sec. III (Theorems 1-2 & Proposition 1)
# ---------------------------------------------------------------------------
def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def agl_grad_logit(y: int, z: np.ndarray, eps: float, delta: float) -> np.ndarray:
    p = sigmoid(z)
    p0 = eps + delta
    if y == 1:
        safe_arg = np.maximum(p - eps, delta)
        dL_dp = np.where(p >= p0, -1.0 / safe_arg, -1.0 / delta)
    else:
        dL_dp = 1.0 / (1.0 - p + eps)
    return dL_dp * p * (1.0 - p)


def agl_bayes_optimal(eta: np.ndarray, eps: float, delta: float) -> np.ndarray:
    eta = np.asarray(eta, dtype=np.float64)
    eta_crit = delta / (1.0 + eps + delta)
    safe_eta = np.maximum(eta, 1e-12)
    mid = 1.0 + eps - ((1.0 - safe_eta) / safe_eta) * delta
    return np.where(
        eta <= eta_crit,
        0.0,
        np.where(eta < delta, mid, np.minimum(eta + eps, 1.0)),
    )


# ---------------------------------------------------------------------------
# 2. Load & verify raw experimental numbers directly from results/ JSONs
# ---------------------------------------------------------------------------
def _has_nonfinite(obj) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_nonfinite(v) for v in obj)
    return False


def load_verified_metrics(res_dir: Path = RES_DIR) -> dict:
    all_jsons = sorted(res_dir.rglob("*.json"))
    n_total = len(all_jsons)
    assert n_total == 2687, f"Expected 2687 JSONs, got {n_total}"

    had_nan = 0
    skipped = 0
    nonfinite = 0
    for fp in all_jsons:
        d = json.loads(fp.read_text(encoding="utf-8"))
        skipped += int(d.get("skipped_nan_batches", 0))
        for k in ("test_metrics", "test_final_epoch", "test_noisy_val", "test_clean_val"):
            if k in d and isinstance(d[k], dict) and d[k].get("had_nan", False):
                had_nan += 1
        if _has_nonfinite(d):
            nonfinite += 1
    assert had_nan == 0 and skipped == 0 and nonfinite == 0, (
        f"NaN/nonfinite detected: had_nan={had_nan}, skipped={skipped}, nonfinite={nonfinite}"
    )

    # Exact CDC Diabetes matched R2 calibration_ts suite (Table S15, eps=0.10, 3 seeds)
    r2_dir = res_dir / "r2_followup" / "calibration_ts"
    agl_rows = [
        json.loads(p.read_text(encoding="utf-8"))["test_metrics"]
        for p in sorted(r2_dir.glob("cdc_diabetes__mlp__agl__eps_0.1__seed*.json"))
    ]
    bce_rows = [
        json.loads(p.read_text(encoding="utf-8"))["test_metrics"]
        for p in sorted(r2_dir.glob("cdc_diabetes__mlp__bce__*seed*.json"))
    ]
    assert len(agl_rows) == 3 and len(bce_rows) == 3

    cdc_agl_raw = float(np.mean([r["ece"] for r in agl_rows]))
    cdc_agl_ts = float(np.mean([r["ts_ece"] for r in agl_rows]))
    cdc_agl_cal = float(np.mean([r["cf_ece"] for r in agl_rows]))
    cdc_bce_ts = float(np.mean([r["ts_ece"] for r in bce_rows]))

    return {
        "n_total": n_total,
        "cdc_agl_raw": cdc_agl_raw,
        "cdc_agl_ts": cdc_agl_ts,
        "cdc_agl_cal": cdc_agl_cal,
        "cdc_bce_ts": cdc_bce_ts,
        "cdc_raw_to_cal": cdc_agl_raw / cdc_agl_cal,
        "cdc_ts_to_cal": cdc_agl_ts / cdc_agl_cal,
    }


def add_card(fig, x, y, w, h, fc, ec, lw=0.95, rad=0.012, zorder=0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=fig.transFigure, zorder=zorder,
    )
    fig.add_artist(patch)
    return patch


def build_graphical_abstract(m: dict, out_dir: Path = DEFAULT_OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "svg.fonttype": "none",   # Editable text in SVG
        "pdf.fonttype": 42,       # Embedded TrueType fonts in PDF
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "xtick.color": "#0F172A",
        "ytick.color": "#0F172A",
    })

    # Exact IEEE 660:295 aspect ratio (6.60 in x 2.95 in @ 300 DPI -> 1980 x 885 px)
    fig = plt.figure(figsize=(6.60, 2.95), dpi=300, facecolor="#FFFFFF")

    # Colorblind-safe Okabe-Ito + high-contrast IEEE navy/slate palette
    NAVY = "#0F3D6E"
    BLUE = "#0072B2"
    VERM = "#D55E00"
    TEAL = "#008B66"
    AMBER = "#D97706"
    SLATE = "#475569"
    DARK = "#0F172A"
    BORDER = "#CBD5E1"

    # ---- Top Title Strip ----
    fig.text(
        0.50, 0.954,
        "Asymmetric Generalized Logarithmic (AGL) Loss: Redescending Damping & Calibration",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color=DARK, zorder=6,
    )

    # ---- Outer Three Panel Cards ----
    p_y, p_h = 0.022, 0.892
    hdr_h = 0.088
    hdr_y = p_y + p_h - hdr_h

    panels = [
        (0.010, 0.266, "1. Domain-Safe C¹-AGL"),
        (0.289, 0.398, "2. Exact Mechanisms (Prop. 1 & Thm. 2)"),
        (0.700, 0.290, "3. Multi-Domain Validation"),
    ]
    for px, pw, title in panels:
        add_card(fig, px, p_y, pw, p_h, fc="#FFFFFF", ec=BORDER, lw=1.0, rad=0.012, zorder=0)
        add_card(fig, px, hdr_y, pw, hdr_h, fc=NAVY, ec=NAVY, lw=0.5, rad=0.010, zorder=1)
        fig.text(
            px + pw / 2.0, hdr_y + hdr_h / 2.0, title,
            ha="center", va="center", fontsize=7.65, fontweight="bold", color="#FFFFFF", zorder=6,
        )

    # Connecting arrows between panels
    for x0, x1 in [(0.277, 0.288), (0.688, 0.699)]:
        arr = FancyArrowPatch(
            (x0, 0.465), (x1, 0.465),
            arrowstyle="-|>,head_length=3.8,head_width=2.6",
            color=NAVY, lw=1.45, transform=fig.transFigure, zorder=6,
        )
        fig.add_artist(arr)

    # =========================================================================
    # PANEL 1: Prominent Shifted-BCE Identity + Compact C^1 Tangent Inset
    # =========================================================================
    p1x, p1w = 0.010, 0.266
    p1cx = p1x + p1w / 2.0

    add_card(fig, p1x + 0.010, 0.506, p1w - 0.020, 0.300, fc="#EFF6FF", ec=BLUE, lw=1.1, rad=0.010, zorder=1)
    fig.text(p1cx, 0.768, r"Shifted-BCE ($\hat{y} \geq p_0$)",
             ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1E40AF", zorder=6)
    fig.text(p1cx, 0.658, r"$\mathcal{L}_{\mathrm{AGL}}(y,\hat{y}) = \mathcal{L}_{\mathrm{BCE}}(y,\,\hat{y}-\epsilon)$",
             ha="center", va="center", fontsize=8.45, fontweight="bold", color=DARK, zorder=6)
    fig.text(p1cx, 0.552, r"$\epsilon \in (0, 0.5)$ · Not proper in raw $\hat{y}$",
             ha="center", va="center", fontsize=6.45, color="#1E293B", zorder=6)

    add_card(fig, p1x + 0.010, 0.232, p1w - 0.020, 0.250, fc="#FFF7ED", ec=VERM, lw=0.95, rad=0.010, zorder=1)
    fig.text(p1cx, 0.448, r"$C^1$ Tangent ($y=1,\,\hat{y} < p_0$)",
             ha="center", va="center", fontsize=7.0, fontweight="bold", color="#9A3412", zorder=6)
    fig.text(p1cx, 0.358, r"$-\log\delta - (\hat{y}-p_0)/\delta$",
             ha="center", va="center", fontsize=8.1, fontweight="bold", color=DARK, zorder=6)
    fig.text(p1cx, 0.272, r"$p_0=\epsilon+\delta,\;\delta=\max(0.1\epsilon,10^{-6})$",
             ha="center", va="center", fontsize=6.25, color="#1E293B", zorder=6)

    fig.text(
        p1x + 0.012, 0.122,
        r"• $y=0$ cap ($-\log\epsilon$); $\hat{y}$-convex" + "\n"
        + r"• $C^1$ smooth; $L_{\hat{y}} = \max(1/\delta, 1/\epsilon)$",
        ha="left", va="center", fontsize=6.25, color=DARK, linespacing=1.42, zorder=6,
    )

    # =========================================================================
    # PANEL 2: All 3 Exact Manuscript Plots
    # =========================================================================
    eps_g, delta_g = 0.05, 0.005
    p0_g = eps_g + delta_g
    z_p0 = math.log(p0_g / (1.0 - p0_g))
    z_delta = math.log(delta_g / (1.0 - delta_g))
    z = np.linspace(-8.5, 10.5, 1000)
    pz = sigmoid(z)

    ax_g1 = fig.add_axes([0.330, 0.502, 0.146, 0.252], zorder=5)
    ax_g0 = fig.add_axes([0.330, 0.194, 0.146, 0.268], sharex=ax_g1, zorder=5)
    ax_g1.set_facecolor("#FFFFFF")
    ax_g0.set_facecolor("#FFFFFF")

    g_bce_1 = 1.0 - pz
    g_agl_1 = np.abs(agl_grad_logit(1, z, eps_g, delta_g))
    g_bce_0 = pz
    g_agl_0 = np.abs(agl_grad_logit(0, z, eps_g, delta_g))

    ax_g1.axvspan(-8.5, z_p0, color=BLUE, alpha=0.10, lw=0)
    ax_g1.plot(z, g_bce_1, "--", color=SLATE, lw=1.2)
    ax_g1.plot(z, g_agl_1, "-", color=BLUE, lw=1.95)
    ax_g1.plot([z_p0], [11.0 * (1.0 - p0_g)], "o", color=BLUE, ms=3.2)
    ax_g1.axvline(z_delta, color=BLUE, ls=":", lw=0.9, alpha=0.85)
    ax_g1.text(0.5, 10.9, "y=1\npeak 10.4", fontsize=6.2, color=BLUE, fontweight="bold", va="top")
    ax_g1.text(
        -8.3, 6.4, r"$\hat{y}<\delta$", fontsize=6.0, color="#1E40AF", fontweight="bold", va="center",
        bbox=dict(facecolor="#E8F3FA", edgecolor="none", pad=0.6, alpha=0.92),
    )
    ax_g1.set_ylim(0, 12.4)
    ax_g1.set_yticks([0, 10])
    ax_g1.tick_params(axis="x", labelbottom=False, length=2.2, pad=1.5)
    ax_g1.tick_params(axis="y", labelsize=6.5, length=2.2, pad=1.5)
    ax_g1.set_title(r"$|\partial\mathcal{L}/\partial z|$ ($\epsilon=0.05$)", fontsize=7.0, fontweight="bold", color=DARK, pad=4.0)
    ax_g1.spines["top"].set_visible(False)
    ax_g1.spines["right"].set_visible(False)
    ax_g1.grid(True, ls=":", alpha=0.35, lw=0.55)

    ax_g0.axvspan(1.52, 10.5, color=VERM, alpha=0.10, lw=0)
    ax_g0.plot(z, g_bce_0, "--", color=SLATE, lw=1.2)
    ax_g0.plot(z, g_agl_0, "-", color=VERM, lw=2.0)
    ax_g0.text(2.4, 0.78, "BCE→1", fontsize=6.15, color=SLATE, fontweight="bold")
    ax_g0.text(4.1, 0.25, "y=0\ndamp", fontsize=6.15, color="#9A3412", fontweight="bold", linespacing=1.08)
    ax_g0.set_xlim(-8.5, 10.5)
    ax_g0.set_ylim(0, 1.15)
    ax_g0.set_xticks([-8, 0, 8])
    ax_g0.set_yticks([0, 1])
    ax_g0.tick_params(labelsize=6.5, length=2.2, pad=1.5)
    ax_g0.set_xlabel(r"Logit $z$", fontsize=6.9, fontweight="bold", labelpad=1.5, color=DARK)
    ax_g0.spines["top"].set_visible(False)
    ax_g0.spines["right"].set_visible(False)
    ax_g0.grid(True, ls=":", alpha=0.35, lw=0.55)

    eps_b, delta_b = 0.10, 0.01
    eta = np.linspace(0.0, 1.0, 800)
    y_star = agl_bayes_optimal(eta, eps_b, delta_b)
    eta_cal = np.clip(y_star - eps_b, 0.0, 1.0)

    ax_b = fig.add_axes([0.528, 0.194, 0.145, 0.560], zorder=5)
    ax_b.set_facecolor("#FFFFFF")
    ax_b.axvspan(delta_b, 1.0 - eps_b, color=TEAL, alpha=0.09, lw=0)
    ax_b.plot(eta, eta, "-", color="#94A3B8", lw=1.1, zorder=2)
    ax_b.plot(eta, y_star, "-", color=BLUE, lw=2.05, zorder=3)
    ax_b.plot(eta, eta_cal, "--", color=TEAL, lw=2.0, zorder=4)

    ax_b.annotate(
        "", xy=(0.56, 0.56), xytext=(0.56, 0.66),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, color="#047857", lw=1.5),
        zorder=5,
    )
    ax_b.text(0.615, 0.605, r"$-\epsilon$", fontsize=6.9, fontweight="bold", color="#047857", va="center")
    ax_b.plot([0.40], [0.50], "o", color=BLUE, ms=3.2, zorder=5)
    ax_b.text(0.03, 0.96, r"$\hat{y}^*(\eta)$" + "\nclipped +ε", fontsize=6.15, fontweight="bold", color=BLUE, va="top", linespacing=1.12)
    ax_b.text(0.41, 0.21, "AGL-Cal\npop. exact\n" + r"$[\delta, 1-\epsilon]$", fontsize=6.05, fontweight="bold", color="#047857", va="center", linespacing=1.12)

    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.04)
    ax_b.set_xticks([0.0, 0.5, 1.0])
    ax_b.set_yticks([0.0, 0.5, 1.0])
    ax_b.tick_params(labelsize=6.5, length=2.2, pad=1.5)
    ax_b.set_xlabel(r"True posterior $\eta$", fontsize=6.9, fontweight="bold", labelpad=1.5, color=DARK)
    ax_b.set_title("Pop. Opt. & AGL-Cal", fontsize=7.0, fontweight="bold", color=DARK, pad=4.0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, ls=":", alpha=0.35, lw=0.55)

    fig.text(
        0.488, 0.062,
        r"Clipped $+\epsilon$ shift  |  Pop. inverse: $\hat{\eta}_{\mathrm{cal}}=\mathrm{clip}(\hat{y}-\epsilon,0,1)$",
        ha="center", va="center", fontsize=6.05, fontweight="bold", color="#1E293B", zorder=6,
    )

    # =========================================================================
    # PANEL 3: 9-Dataset Validation, Honest Stats & CDC Diabetes Example
    # =========================================================================
    p3x, p3w = 0.700, 0.290
    p3cx = p3x + p3w / 2.0

    add_card(fig, p3x + 0.009, 0.456, p3w - 0.018, 0.350, fc="#F8FAFC", ec=BORDER, lw=0.9, rad=0.010, zorder=1)
    fig.text(p3cx, 0.774, "9 Datasets · 18 Tasks · 2,687 Runs",
             ha="center", va="center", fontsize=6.25, fontweight="bold", color=NAVY, zorder=6)
    fig.text(p3cx, 0.712, "0 recorded NaN/nonfinite events",
             ha="center", va="center", fontsize=6.25, fontweight="bold", color="#047857", zorder=6)
    fig.text(
        p3x + 0.014, 0.576,
        r"• Clean ($N\!=\!9$): BCE parity ($\mathrm{BF}_{10}$ 0.33–0.59)" + "\n"
        + r"• ECE: $<$ GCE/AGCE/JAL (Holm 0.027)" + "\n"
        + "• Limits: Temp. Scaling on CNNs; Logit\n"
        + "  Adj./ASL on extreme visual imbalance",
        ha="left", va="center", fontsize=5.85, color=DARK, linespacing=1.30, zorder=6,
    )

    fig.text(p3cx, 0.412, "CDC Diabetes Example (ε = 0.10)",
             ha="center", va="center", fontsize=6.35, fontweight="bold", color=DARK, zorder=6)
    ax_c = fig.add_axes([0.772, 0.122, 0.198, 0.252], zorder=5)
    ax_c.set_facecolor("#FFFFFF")
    labels = ["BCE+TS", "AGL-Cal", "AGL+TS", "AGL raw"]
    vals = [m["cdc_bce_ts"], m["cdc_agl_cal"], m["cdc_agl_ts"], m["cdc_agl_raw"]]
    colors = ["#64748B", TEAL, AMBER, "#94A3B8"]

    y_pos = np.arange(len(labels))
    bars = ax_c.barh(y_pos, vals, height=0.64, color=colors, edgecolor="none")
    for bar, v, lbl in zip(bars, vals, labels):
        txt = f"{v:.4f} ({m['cdc_ts_to_cal']:.1f}× vs TS)" if lbl == "AGL-Cal" else f"{v:.4f}"
        ax_c.text(
            v + 0.0024, bar.get_y() + bar.get_height() / 2.0,
            txt, va="center", ha="left",
            fontsize=6.05, fontweight="bold" if lbl == "AGL-Cal" else "normal",
            color="#047857" if lbl == "AGL-Cal" else DARK,
        )

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(labels, fontsize=6.35, fontweight="bold", color=DARK)
    ax_c.set_xlim(0.0, 0.122)
    ax_c.set_xticks([0.0, 0.04, 0.08])
    ax_c.set_xticklabels(["0", "0.04", "0.08"], fontsize=6.25)
    ax_c.tick_params(axis="x", length=2.2, pad=1.2)
    ax_c.tick_params(axis="y", length=0, pad=2.5)
    ax_c.set_xlabel("15-bin ECE ↓ (Table S15)", fontsize=6.4, fontweight="bold", labelpad=1.2, color=DARK)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="x", ls=":", alpha=0.35, lw=0.55)

    # ---- Export All Required Formats ----
    svg_path = out_dir / "gagraphic.svg"
    pdf_path = out_dir / "gagraphic.pdf"
    png300_path = out_dir / "gagraphic_300dpi.png"
    tif300_path = out_dir / "gagraphic_300dpi.tif"
    png660_path = out_dir / "gagraphic_660x295.png"
    jpg660_path = out_dir / "gagraphic.jpg"
    cap_path = out_dir / "gagraphic_caption.txt"

    fig.savefig(svg_path, format="svg", facecolor="#FFFFFF")
    fig.savefig(pdf_path, format="pdf", dpi=300, facecolor="#FFFFFF")
    fig.savefig(png300_path, format="png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    im = Image.open(png300_path).convert("RGB")
    assert im.size == (1980, 885), f"Expected (1980, 885), got {im.size}"
    im.save(tif300_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))

    im_web = im.resize((660, 295), Image.Resampling.LANCZOS)
    im_web.save(png660_path, format="PNG", dpi=(300, 300), optimize=True)

    chosen_q = None
    for q in (92, 88, 85, 82, 78, 75, 72, 70):
        im_web.save(jpg660_path, format="JPEG", quality=q, optimize=True, subsampling=0, dpi=(300, 300))
        if jpg660_path.stat().st_size < 45 * 1024:
            chosen_q = q
            break
    if chosen_q is None:
        for q in (88, 84, 80, 76, 74, 72, 70, 68):
            im_web.save(jpg660_path, format="JPEG", quality=q, optimize=True, dpi=(300, 300))
            if jpg660_path.stat().st_size < 45 * 1024:
                chosen_q = q
                break

    cap_path.write_text(CAPTION_TEXT, encoding="utf-8")

    print(f"[OK] Graphical abstract generated in {out_dir}")
    for p in (svg_path, pdf_path, png300_path, tif300_path, png660_path, jpg660_path, cap_path):
        size_kb = p.stat().st_size / 1024.0
        extra = ""
        if p.suffix.lower() in (".png", ".tif", ".jpg"):
            with Image.open(p) as chk:
                extra = f" | {chk.size[0]}x{chk.size[1]} | dpi={chk.info.get('dpi')}"
        print(f"     {p.name:24s} ({size_kb:6.1f} KB{extra})")
    print(f"     JPEG quality: {chosen_q}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate IEEE TNNLS Graphical Abstract for AGL Loss.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    args = parser.parse_args()
    metrics = load_verified_metrics(RES_DIR)
    build_graphical_abstract(metrics, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
