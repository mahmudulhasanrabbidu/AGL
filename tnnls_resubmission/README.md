# AGL Loss — Benchmark, Statistical Pipeline, and Manuscript Sources

Self-contained workspace for:
*"Asymmetric Generalized Logarithmic Loss: Redescending False-Negative Damping, Closed-Form Calibration Recovery, and Multi-Domain Validation"*  
**Benchmark Status:** **2,687 / 2,687 GPU runs completed** (`1,470` primary + `1,217` extended stress-test runs; `0` `NaN`s, `0` skipped batches).

The archived initial manuscript snapshot and legacy small-scale experiments remain untouched in `../Optimizing_Binary_Classification_Draft_Transaction/` and `../codebase/`, and are tagged at `tnnls-2026-p-47149-submitted`.

---

## Contents

- **`manuscript/`** — Overleaf-ready `main.tex` (14 pages, 7 tables, 5 figures, 51 verified references), `Supplementary_Material.tex` (14 pages, Appendices A–G, Tables S1–S18, Figs. S1–S3), `reference.bib`, `IEEEtran.cls`, `Figures/` (8 vector PDFs + finalized IEEE Graphical Abstract under `Figures/graphical_abstract/`), and `tables/` (22 generated IEEE `booktabs` tables).
- **`experiments/`** — Resumable PyTorch GPU benchmark suite (`AdamW` default, Common Random Numbers across matched seeds, 8 primary losses spanning 2016–2025: `bce`, `wbce`, `focal`, `gce`, `asl`, `agce` [TPAMI 2023], `jal` [ICCV 2025], `agl`, plus `bce_eps`, `sce`, `label_smoothing`, `logit_adj`, and `agl_05` in targeted suites).
- **`results/`** — All **2,687 completed raw JSON logs** executed on **Ubuntu + NVIDIA GeForce RTX 5090 (32 GB, CUDA 13.2)** with `0` `had_nan`:
  - Primary suites (`1,470` runs, 3 seeds `[42, 123, 456]`): `main` (432), `calibration` (162), `imbalance` (270), `noise` (462), `optimizer` (144).
  - Extended stress-test suites (`1,217` runs under `results/r2_followup/`): `calibration_ts` (126), `imbalance_la` (350, 5 seeds), `noise_5seed` (660, 5 seeds), `collapse_tuning` (81).
  - Aggregated CSV and LaTeX exports under `results/stats_summary/`.
- **`scripts/`** — Pure-CPU theory verification (`generate_theory_figures.py`), Demšar / Holm / JZS $\mathrm{BF}_{10}$ / Bayesian Signed-Rank statistical analysis & table generator (`run_statistics.py`), empirical vector figure generator (`plot_empirical_figures.py`), and IEEE graphical abstract generator (`generate_graphical_abstract.py`).
- **`final_independent_audit_r2/`** — Standalone 50-digit `Decimal` mathematical verification, raw-JSON inventory audit, and independent statistical reproduction scripts and reports.

---

## 1. Environment Setup (Ubuntu + CUDA GPU)

Ensure at least **35 GB of free disk space** (`df -h`) for cached datasets (`CelebA` ~23.5 GB, `PCam` ~2.8 GB, `Cats-Dogs` ~1.5 GB, `CivilComments` ~1.0 GB, plus HuggingFace models).

```bash
git clone https://github.com/mahmudulhasanrabbidu/AGL.git
cd AGL/tnnls_resubmission

python3 -m venv .venv
source .venv/bin/activate

# RTX 5090 (Blackwell sm_120) requires PyTorch >= 2.7 with CUDA 12.8+
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r experiments/requirements.txt
```

Verify PyTorch CUDA and BF16 support:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), 'bf16:', torch.cuda.is_bf16_supported()); x = torch.randn(4, device='cuda'); print('CUDA kernel test OK:', (x @ x).item())"
```

---

## 2. Running the Benchmark Suites (GPU)

### Step A — Fast Smoke Test (~30 Seconds)
Verifies all loss functions, optimizers (`AdamW`, `SGD+M`, `RMSProp`), domains (Tabular MLP, Vision ResNet-18, Text BiLSTM), AMP BF16 / FP32-loss casting, `opt_f1`, `AGL-Cal`, and atomic JSON/CSV logging on synthetic data:

```bash
python experiments/run_benchmark.py --smoke-test
```

### Step B — Primary & Extended Suites (Resumable via `--resume`)

```bash
# Primary 5 suites (1,470 runs, 3 matched CRN seeds)
python -u experiments/run_benchmark.py --suite all --seeds 42 123 456 --resume 2>&1 | tee run_all.log

# Or run suites individually:
python -u experiments/run_benchmark.py --suite main --domain tabular --seeds 42 123 456 --resume
python -u experiments/run_benchmark.py --suite optimizer --seeds 42 123 456 --resume
python -u experiments/run_benchmark.py --suite calibration --seeds 42 123 456 --resume
python -u experiments/run_benchmark.py --suite imbalance --seeds 42 123 456 --resume
python -u experiments/run_benchmark.py --suite noise --seeds 42 123 456 --resume
python -u experiments/run_benchmark.py --suite main --domain text --seeds 42 123 456 --resume
python -u experiments/run_benchmark.py --suite main --domain vision --seeds 42 123 456 --resume

# Extended stress-test suites (1,217 runs: TS calibration, 5-seed LA imbalance & noise, collapse tuning)
python -u experiments/run_r2_followup.py --suite all --resume
```

---

## 3. CPU-Only Analysis, Tables, Figures & LaTeX Build

```bash
python3 scripts/generate_theory_figures.py
python3 scripts/run_statistics.py
python3 scripts/plot_empirical_figures.py
python3 scripts/generate_graphical_abstract.py

cd manuscript
pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode Supplementary_Material.tex && pdflatex -interaction=nonstopmode Supplementary_Material.tex
```
