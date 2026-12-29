# Experimental Forensic Audit (`EXPERIMENTAL_FORENSIC_AUDIT.md`)

**Target Project:** `/home/rabbi/Desktop/AGL/tnnls_resubmission/`  
**Audited Baseline:** Branch `main`, commit `cbf9112` (uncommitted Phase 11 minimal repairs verified in working tree)  
**Verification Script:** [`verify_experiments_and_stats.py`](file:///home/rabbi/Desktop/AGL/tnnls_resubmission/final_independent_audit_r2/verification_scripts/verify_experiments_and_stats.py)  
**Machine-Readable Output:** [`stats_reproduction_results.json`](file:///home/rabbi/Desktop/AGL/tnnls_resubmission/final_independent_audit_r2/verification_scripts/stats_reproduction_results.json)

---

## 1. Exhaustive Raw GPU JSON Inventory (`2,687` Unique Runs)

Every JSON file across all 9 subdirectories of `results/` was parsed directly from disk (without consulting any generated `summary.csv` or `stats_summary/*.csv`). Schema completeness, `had_nan`, `skipped_nan_batches`, epoch completion, duplicate run IDs, and seed-set completeness were checked independently.

### 1.1 Primary Benchmark Suite — R1 (`1,470` Runs, Seeds `{42, 123, 456}`)

| Subdirectory | JSON Files | Unique IDs | Configs | Seeds OK | `had_nan` | Skipped Batches | Incomplete Epochs | Max ECE Bin Recomp. Error |
|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| `results/main/` | 432 | 432 | 144 | PASS | 0 | 0 | 0 | `5.55e-17` |
| `results/calibration/` | 162 | 162 | 54 | PASS | 0 | 0 | 0 | `2.78e-17` |
| `results/imbalance/` | 270 | 270 | 90 | PASS | 0 | 0 | 0 | `1.11e-16` |
| `results/noise/` | 462 | 462 | 154 | PASS | 0 | 0 | 0 | `1.11e-16` |
| `results/optimizer/` | 144 | 144 | 48 | PASS | 0 | 0 | 0 | `5.55e-17` |
| **R1 Subtotal** | **1,470** | **1,470** | **490** | **PASS** | **0** | **0** | **0** | **`≤ 1.11e-16`** |

Recomputing ECE directly from the stored `reliability_bins` agrees with the logged `test_metrics["ece"]` to IEEE-754 float64 machine precision (`≤ 1.11e-16`) across all 1,470 R1 JSON files.

### 1.2 Extended R2 Follow-Up Suite (`1,217` Runs)

| Subdirectory | JSON Files | Unique IDs | Configs | Seed Set | Seeds OK | `had_nan` | Skipped Batches | Incomplete Epochs |
|---|---:|---:|---:|---|:---:|---:|---:|---:|
| `results/r2_followup/calibration_ts/` | 126 | 126 | 42 | `{42, 123, 456}` | PASS | 0 | 0 | 0 |
| `results/r2_followup/collapse_tuning/` | 81 | 81 | 27 | `{42, 123, 456}` | PASS | 0 | 0 | 0 |
| `results/r2_followup/imbalance_la/` | 350 | 350 | 70 | `{42, 123, 456, 789, 1024}` | PASS | 0 | 0 | 0 |
| `results/r2_followup/noise_5seed/` | 660 | 660 | 132 | `{42, 123, 456, 789, 1024}` | PASS | 0 | 0 | 0 |
| **R2 Subtotal** | **1,217** | **1,217** | **271** | — | **PASS** | **0** | **0** | **0** |

### 1.3 Grand Total Reconciliation

- **R1 (`1,470`) + R2 (`1,217`) = `2,687` unique JSON records** (`0` duplicates, `0` failed/incomplete runs, `0` NaNs, `0` skipped batches).
- Every R2 follow-up suite is stored in its own directory (`results/r2_followup/*`) and analyzed strictly separately from R1 (`results/*`), preventing double-counting in Demšar statistical tests or primary benchmark tables.

---

## 2. R1 vs. R2 Overlap & Cross-Runner Drift Audit

Because the R2 follow-up script (`scripts/run_r2_followup.py`) freshly re-executed matched baselines alongside new baselines/seeds (saving raw logits for calibration/TS and extending seeds from 3 to 5), `639` non-WBCE `(dataset, model, loss, setting, seed)` tuples appear in both R1 and R2:

| Paired Suite Comparison | Shared Tuples | Mean `|Δ|` | Max `|Δ|` | Root Cause / Assessment |
|---|---:|---:|---:|---|
| `calibration` vs. `r2_followup/calibration_ts` (ECE) | 99 | `0.0046` | `0.0342` | Independent 3-seed re-execution (`num_workers=4` vs. `0`, 1-step warmup index offset); strictly CRN-paired *within* each suite. |
| `imbalance` vs. `r2_followup/imbalance_la` (PR-AUC) | 180 | `0.0093` | `0.0884` | Independent re-execution; R2 uses noisy/imbalanced matched `Logit Adj.` and 5 seeds. |
| `noise` vs. `r2_followup/noise_5seed` (PR-AUC, incl. WBCE) | 396 | — | — | WBCE intentionally uses **noisy** training priors in R2 (see Sec. 2.1). |
| `noise` vs. `r2_followup/noise_5seed` (PR-AUC, excl. WBCE) | 360 | `0.0088` | `0.5408` | Max diff (`0.5408`) originates from unstable `AGCE` on `cifar10_bin` `asym_1to0_20pct` `seed=123`. |

### 2.1 R2 Noisy-Prior WBCE `pos_weight` Verification

Verified directly from `results/r2_followup/noise_5seed/` metadata that WBCE uses exact noisy-training positive weights (`N_neg / N_pos` computed strictly on the corrupted training labels, no clean-label leakage):

| Dataset / Noise Regime | Verified `pos_weight` |
|---|---:|
| `adult \| clean` | `3.1791` |
| `adult \| symmetric_20pct` | `1.9259` |
| `adult \| symmetric_40pct` | `1.2422` |
| `adult \| asym_1to0_20pct` | `4.2237` |
| `adult \| asym_1to0_40pct` | `5.9646` |
| `adult \| asym_0to1_40pct` | `0.8397` |
| `cifar10_bin \| clean` | `1.0000` |
| `cifar10_bin \| symmetric_20pct` | `1.0161` |
| `cifar10_bin \| symmetric_40pct` | `1.0123` |
| `cifar10_bin \| asym_1to0_20pct` | `1.5000` |
| `cifar10_bin \| asym_1to0_40pct` | `2.3333` |
| `cifar10_bin \| asym_0to1_40pct` | `0.4286` |

---

## 3. `run_r2_followup.log` Inspection

- File: [`run_r2_followup.log`](file:///home/rabbi/Desktop/AGL/tnnls_resubmission/results/r2_followup/run_r2_followup.log) (`1,570` lines).
- Termination line (`L1570`): `=== R2 Follow-Up Execution Completed ===`.
- Errors / tracebacks: **`0`**.
- Non-HF warnings: **`11`** occurrences of `experiments/metrics.py:215: RuntimeWarning: overflow encountered in exp` inside `fit_temperature_scaling`. This arose from eager evaluation of both branches of `np.where(s > 0, s + np.log1p(np.exp(-s)), np.log1p(np.exp(s)))` before selecting the finite branch (zero NaN/numerical corruption). Fixed in Phase 11 (`AUD-R2-08b`) with `np.maximum(s, 0.0) + np.log1p(np.exp(-np.abs(s)))`.

---

## 4. Deep Verification of High-Priority Scientific Claims (Phase 5)

### 4.1 `AGL-Cal` vs. Temperature Scaling (`Table S15`, `Fig. S3`)

- **R1 (`results/calibration/`):**
  - CDC Diabetes `AGL(0.10)`: recall `0.3123` vs. BCE `0.1683` (`+85.54%`); `F1` `0.3814` vs. `0.2586` (`+0.1228`); `ECE` `0.0812 → 0.0058` (`14.07×`), Brier `0.1051 → 0.0970`.
  - CDC Diabetes `AGL(0.05)`: `ECE` `0.0467 → 0.0071` (`6.63×`).
  - Adult `AGL(0.10)`: recall `0.7064` vs. BCE `0.6467` (`+9.23%`).
- **R2 (`results/r2_followup/calibration_ts/`, independent 3-seed logit-saving run):**
  - **CDC Diabetes (`BCE+TS = 0.0054`):**
    - `AGL(0.01)`: `CF = 0.0052` vs. `TS = 0.0071` (`1.37×`).
    - `AGL(0.03)`: `CF = 0.0053` vs. `TS = 0.0121` (`2.26×`).
    - `AGL(0.05)`: `CF = 0.0058` vs. `TS = 0.0140` (`2.43×`).
    - `AGL(0.10)`: `CF = 0.0056` vs. `TS = 0.0267` (`4.79×`).
  - **Adult (`BCE+TS = 0.0222`):**
    - `AGL(0.01)`: `CF = 0.0190` vs. `TS = 0.0194` (`1.02×`).
    - `AGL(0.03)`: `CF = 0.0184` vs. `TS = 0.0295` (`1.60×`).
    - `AGL(0.05)`: `CF = 0.0183` vs. `TS = 0.0378` (`2.07×`).
    - `AGL(0.10)`: `CF = 0.0219` vs. `TS = 0.0664` (`3.04×`).
  - **CIFAR-10 Binary / ResNet-18 (`BCE+TS = 0.0167`):** `TS` (`0.0344`–`0.0438`) beats `CF` (`0.0682`–`0.0812`) across all `ε ∈ {0.01, 0.03, 0.05, 0.10}` because visual CNN logits suffer multiplicative overconfidence (`T > 1`) rather than additive margin shift alone.
  - **Audit finding (`AUD-R2-02`, fixed):** The `2.1×–4.8×` advantage compares zero-parameter `AGL-Cal` against `TS` fitted on the *same shifted AGL model* at `ε ∈ {0.05, 0.10}`, **not** against unshifted `BCE+TS` (which achieves parity on `ECE` at `0.0054` CDC / `0.0222` Adult, while requiring validation NLL fitting and lacking raw recall shift unless paired with post-hoc thresholding). Both nuances are now explicitly stated across Abstract, Sec. V-B, Table S15, Table VII, Conclusion, and Response Letter.

### 4.2 `AGCE` / `JAL` Collapse Tuning (`Table S18`)

- **Collapse criterion:** `F1 ≤ 0.05` (degenerate near-constant negative prediction).
- **CivilComments (BiLSTM + DistilBERT):** `AGCE` collapses on **30/30** runs (`5` hyperparameter configs × `2` architectures × `3` seeds; every run has `F1 = 0.000`, `PR-AUC ≈ 0.079–0.081`, `ECE = 0.0799`). `JAL` fails on `a = 2.0` (`0/3` converged across all 3 `α, β` choices) and recovers only at `a = 1.0` (`3/3` converged: BiLSTM `Opt-F1 0.5571` vs. AGL `0.5966`; DistilBERT `0.6386` vs. `0.659`).
- **CIFAR-10 (`40% 1→0`):** `AGCE` fails clean convergence on 4/5 tested configs — 3/5 at `0/3` seeds plus partial `2/3`-seed collapse at `a = 0.5, q = 0.5` (1/3 seed converged at `F1 = 0.2776`, mean `0.093`), i.e., `11/15` runs collapsed; only `a = 0.1, q = 0.5` converges cleanly (`3/3`, `F1 = 0.7361`). `JAL` converges `3/3` at default `a = 2.0` (`F1 = 0.629`) and `a = 1.0` (`F1 = 0.675`, `Opt-F1 = 0.733`, `PR-AUC = 0.811`, `ECE = 0.1119`), `2/3` at `α = 5`, and `0/3` at `β = 0.1`.
- **Audit finding (`AUD-R2-05`, fixed):** Table S18 previously compared 3-seed CIFAR-10 baselines only against 5-seed `AGL-0.05` (`0.795/0.818/0.891/0.1131`). Added matched 3-seed default `AGL` (`ε = 0.01`: `0.788/0.812/0.880/0.1021`, `3/3`) and qualified that `JAL a = 1.0` trails untuned AGL on every CivilComments metric and all CIFAR-10 *discrimination* metrics (noting its `ECE = 0.1119` vs. `AGL-0.05` `0.1131`).
- **Scope note:** Tuning failure on these two tasks is **not** a claim of universal `AGCE`/`JAL` failure across all datasets/architectures; both CivilComments and imbalanced/noisy binary tasks remain empirical stress tests.

### 4.3 Five-Seed Label-Noise Suite (`Table S17`, `Fig. S2`)

- **Adult `40% 1→0` final-epoch `PR-AUC`:** `AGL-0.05 = 0.7430` vs. `BCE = 0.7231` (**#1/11** on **5/5** seeds). At epoch `15`, unplotted Label Smoothing (`0.75626`) slightly exceeds `AGL-0.05` (`0.75518`), after which `AGL-0.05` leads strictly from epoch `16` to epoch `40` (`AUD-R2-04b`, fixed in Fig. S2(b) caption).
- **CIFAR-10 `40% 1→0`:** Noisy-val `PR-AUC`: `AGL-0.05 = 0.9003` vs. `BCE = 0.8865` (`#1/11` mean, `5/5` vs. BCE, `#1` on `2/5` seeds). Final-epoch: `AGL-0.05` `F1 = 0.7555` vs. `BCE = 0.7261` (`5/5` seeds) and `PR-AUC = 0.8938` vs. `BCE = 0.8892` (`3/5` seeds: wins on seeds `123, 456, 1024`; losses on seeds `42, 789`); noisy-prior `WBCE` leads final `F1` (`0.8134`) and edges `PR-AUC` (`0.8945`). Clean-val oracle parity verified (`0.795` vs. `0.794` `F1`). At `20% 1→0` final-epoch, `AGL-0.05` beats `BCE` on `5/5` seeds in both `F1` (`0.8336 vs 0.8281`) and `PR-AUC` (`0.9161 vs 0.9079`).
- **CIFAR-10 `40%` symmetric:** Clean-val `AGL-0.05` `F1 = 0.6851` / `PR-AUC = 0.6764` vs. `BCE` `0.6738` / `0.6493`. Peak-to-final `test_f1` drop `AGL-0.05 = 0.0256` vs. `BCE = 0.0433` (mean-curve drop `0.0220` vs. `0.0335`).
- **`40% 0→1` inverse noise (expected trade-off confirmed):** Recall-favoring shift hurts precision under false-positive-heavy noise — final `F1`: CIFAR-10 `AGL-0.05 = 0.7646` vs. `BCE = 0.7812`; Adult `0.5359` vs. `0.5890`. Fully disclosed in Sec. V-D and Table VII.

### 4.4 Five-Seed Class Imbalance with Logit Adjustment (`Table S16`)

- **Adult:** `AGL` `Opt-F1`: `1:1 = 0.6863`, `1:10 = 0.6851`. At `1:100`, `Logit Adj.` leads `PR-AUC` (`0.7256` vs. `AGL = 0.7096`), while `BCE` leads `Opt-F1` (`0.6509` vs. `AGL = 0.6420`). Both metrics now separated cleanly (`AUD-R2-03a`).
- **CIFAR-10 `1:25 / 1:50 / 1:100` `PR-AUC`:** `Logit Adj.` `0.832 / 0.739 / 0.637`, `ASL` `0.813 / 0.751 / 0.640`, `Focal` `0.812 / 0.734 / 0.605`, `BCE` `0.777 / 0.707 / 0.630`, `AGL` `0.772 / 0.645 / 0.608`. Corrected `Focal 1:100` (`0.605` vs. `AGL 0.608`) in Sec. V-C (`AUD-R2-03b`).

### 4.5 Clean-Data Parity & Runtime (`Table S1–S5`, `Table S9`)

- Clean-data margins between `AGL` and `BCE` are small and practically equivalent within `±0.005` (`Opt-F1` gain `+0.0003` task / `-0.0001` dataset; `PR-AUC` `-0.0007` task / `-0.0014` dataset; `ECE` `+0.0010` task / `+0.0010` dataset).
- Mean training runtime across the 18 primary tasks: `AGL = 391.9 s` vs. `BCE = 403.3 s` (negligible difference, confirming zero asymptotic overhead).
- Optimizer invariance (`Table S9`): Adult `AGL` `0.676 / 0.678 / 0.677` vs. `BCE` `0.681 / 0.681 / 0.677`; CIFAR-10 `AGL` `0.875 / 0.795 / 0.876` vs. `BCE` `0.876 / 0.792 / 0.871` (while `AGCE` with SGD+Momentum collapses to `0.474 ± 0.413`).
- Additional primary-suite checks verified in ledger (`CLM-22`..`CLM-28`): CivilComments BiLSTM `AGL` (`0.5966 / 0.6406 / 0.0181`), CivilComments DistilBERT `AGL` `ECE` (`0.0200`), IMDB BiLSTM `AGCE` partial collapse (`0.533 ± 0.462`), CelebA EffNet-B0 `AGL` `ECE` (`0.0018` raw / `0.0016` cal), PCam R18 `AGL` `ECE` (`0.0953` vs. `BCE 0.1268`, `-24.8%`), PCam EffNet-B0 `AGL` `ECE` (`0.1412` raw / `0.1456` cal vs. `BCE 0.1378`), Credit Card `AGL` `ECE` (`0.0004` vs. Focal `0.0057` / ASL `0.0301`).

---

## 5. Verdict

**PASS WITH QUALIFICATION.** All `2,687` raw GPU records (`1,470` R1 + `1,217` R2) are genuine, complete, NaN-free, and internally consistent. The qualifications are transparently documented in the revised manuscript: (i) `AGL-Cal` vs. `TS` advantage holds against shifted-model `TS` at `ε ≥ 0.05` on tabular tasks (unshifted `BCE+TS` matches `ECE`, and `TS` wins on CIFAR-10); (ii) `AGL` does not lead under extreme visual class imbalance (`1:25–1:100`) or false-positive-heavy `0→1` noise; (iii) synthetic rather than real-world instance-dependent noise is tested.
