# Independent Statistical Reproduction (`STATISTICAL_REPRODUCTION.md`)

**Verification Script:** [`verify_experiments_and_stats.py`](file:///home/rabbi/Desktop/AGL/tnnls_resubmission/final_independent_audit_r2/verification_scripts/verify_experiments_and_stats.py) (zero dependency on `scripts/run_statistics.py`, `scipy`, or `pandas`)  
**Machine-Readable Output:** [`stats_reproduction_results.json`](file:///home/rabbi/Desktop/AGL/tnnls_resubmission/final_independent_audit_r2/verification_scripts/stats_reproduction_results.json)  
**Data Source:** Directly parsed from all `432` raw JSON files in `results/main/` (3 seeds averaged per task → `N = 18` tasks and `N = 9` datasets).

## 1. Independent Numerical Methods

- **Omnibus test:** Tie-adjusted Friedman $\chi^2$ across `k = 8` primary losses (`bce, wbce, focal, gce, asl, agce, jal, agl`).
- **Paired nonparametric test:** Exact two-sided Wilcoxon signed-rank test via full $2^N$ bitmask enumeration ($2^{18} = 262{,}144$ for tasks; $2^9 = 512$ for datasets), paired with rank-biserial correlation $r_{\mathrm{rb}}$.
- **Parametric & Bayesian tests:** Paired Student's $t$-test and default JZS Bayes factor $\mathrm{BF}_{10}$ (`r = √2 / 2`) integrated via 400-node Gauss–Legendre quadrature.
- **Multiple-comparison control:** Monotone Holm–Bonferroni step-down adjustment reported both **per metric** (`m = 7` baselines) and **family-wide** (`m = 21` across 3 primary metrics × 7 baselines).
- **Practical equivalence:** Bayesian Signed-Rank (BSR) Dirichlet posterior (`50,000` draws) evaluated at `ROPE = ±0.005` plus sensitivity sweep over `ROPE ∈ {±0.002, ±0.005, ±0.010}`.

---

## 2. Task-Level Reproduction (`N = 18` Dataset × Architecture Tasks)

### 2.1 `Opt-F1` ($\chi^2 = 32.5705$, $p = 3.183 \times 10^{-5}$)

**Average Ranks (lower is better):** `agl 3.4444` (#1) · `bce 3.6389` · `focal 3.6667` · `wbce 3.9722` · `gce 4.5556` · `jal 4.6389` · `asl 4.7778` · `agce 7.3056`

| AGL vs. | Mean Gain | W/T/L | $t$ ($p_t$) | $W$ (Exact $p$) | $r_{\mathrm{rb}}$ | $\mathrm{BF}_{10}$ | $p_{\mathrm{Holm}}$ ($m=7$) | BSR `±0.005` `[L, ROPE, R]` |
|---|---:|:---:|---:|---:|---:|---:|---:|:---:|
| `bce` | `+0.0003` | `8/0/10` | `0.393` (`0.6991`) | `76.0` (`0.7019`) | `+0.111` | `0.260` | `1.0000` | `[0.000, 1.000, 0.000]` |
| `wbce` | `+0.0016` | `11/0/7` | `2.174` (`0.0441`) | `47.0` (`0.0987`) | `+0.450` | `1.590` | `0.4937` | `[0.000, 1.000, 0.000]` |
| `focal` | `+0.0003` | `10/0/8` | `0.277` (`0.7850`) | `81.0` (`0.8650`) | `+0.053` | `0.252` | `1.0000` | `[0.000, 1.000, 0.000]` |
| `gce` | `+0.0063` | `13/0/5` | `1.630` (`0.1215`) | `51.0` (`0.1415`) | `+0.404` | `0.738` | `0.5661` | `[0.301, 0.694, 0.005]` |
| `asl` | `+0.0020` | `13/0/5` | `1.268` (`0.2218`) | `45.0` (`0.0814`) | `+0.474` | `0.485` | `0.4886` | `[0.048, 0.951, 0.001]` |
| `agce` | `+0.1035` | `16/0/2` | `2.396` (`0.0284`) | `9.0` (`0.0003`) | `+0.895` | `2.258` | **`0.0018`** | `[0.991, 0.009, 0.000]` |
| `jal` | `+0.0817` | `11/0/7` | `1.841` (`0.0831`) | `51.0` (`0.1415`) | `+0.404` | `0.977` | `0.5661` | `[0.290, 0.700, 0.010]` |

### 2.2 `PR-AUC` ($\chi^2 = 86.9721$, $p = 5.172 \times 10^{-16}$)

**Average Ranks:** `bce 2.6944` · `focal 2.7222` · `wbce 2.9167` · `agl 3.3889` · `asl 3.8333` · `gce 5.8889` · `jal 6.6111` · `agce 7.9444`

| AGL vs. | Mean Gain | W/T/L | $t$ ($p_t$) | $W$ (Exact $p$) | $r_{\mathrm{rb}}$ | $\mathrm{BF}_{10}$ | $p_{\mathrm{Holm}}$ ($m=7$) | BSR `±0.005` `[L, ROPE, R]` |
|---|---:|:---:|---:|---:|---:|---:|---:|:---:|
| `bce` | `-0.0007` | `7/0/11` | `-0.999` (`0.3320`) | `57.0` (`0.2288`) | `-0.333` | `0.376` | `0.9150` | `[0.000, 1.000, 0.000]` |
| `wbce` | `+0.0003` | `6/0/12` | `0.442` (`0.6642`) | `73.0` (`0.6095`) | `-0.146` | `0.265` | `1.0000` | `[0.000, 1.000, 0.000]` |
| `focal` | `-0.0002` | `8/0/10` | `-0.334` (`0.7424`) | `77.0` (`0.7337`) | `-0.099` | `0.256` | `1.0000` | `[0.000, 1.000, 0.000]` |
| `gce` | `+0.0155` | `17/0/1` | `3.027` (`0.0076`) | `4.0` (`0.0001`) | `+0.953` | `6.641` | **`0.0003`** | `[0.767, 0.233, 0.000]` |
| `asl` | `+0.0007` | `11/0/7` | `0.562` (`0.5815`) | `62.0` (`0.3247`) | `+0.275` | `0.280` | `0.9742` | `[0.000, 1.000, 0.000]` |
| `agce` | `+0.1615` | `18/0/0` | `2.975` (`0.0085`) | `0.0` (`<1e-4`) | `+1.000` | `6.051` | **`0.0001`** | `[1.000, 0.000, 0.000]` |
| `jal` | `+0.1137` | `16/0/2` | `2.060` (`0.0550`) | `5.0` (`0.0001`) | `+0.942` | `1.339` | **`0.0004`** | `[0.970, 0.030, 0.000]` |

### 2.3 Raw `ECE` ($\chi^2 = 56.7860$, $p = 6.593 \times 10^{-10}$) & `AGL-Cal` `ECE` ($\chi^2 = 54.1349$, $p = 2.212 \times 10^{-9}$)

**Raw Ranks:** `bce 2.3056` · `agl 2.3333` · `wbce 3.5833` · `focal 4.6667` · `gce 5.1111` · `jal 5.1111` · `agce 6.1667` · `asl 6.7222`  
**`AGL-Cal` Ranks:** `bce 2.3056` · `agl_cal 2.4444` · `wbce 3.6389` · `focal 4.6667` · `gce 5.0556` · `jal 5.0556` · `agce 6.1111` · `asl 6.7222`

| Raw AGL vs. | Mean Gain | W/T/L | $t$ ($p_t$) | $W$ (Exact $p$) | $r_{\mathrm{rb}}$ | $\mathrm{BF}_{10}$ | $p_{\mathrm{Holm}}$ ($m=7$) | BSR `±0.005` `[L, ROPE, R]` |
|---|---:|:---:|---:|---:|---:|---:|---:|:---:|
| `bce` | `+0.0010` | `9/0/9` | `0.530` (`0.6031`) | `78.0` (`0.7660`) | `-0.088` | `0.275` | `0.7660` | `[0.002, 0.998, 0.000]` |
| `wbce` | `+0.0243` | `12/0/6` | `1.845` (`0.0825`) | `48.0` (`0.1084`) | `+0.439` | `0.983` | `0.2168` | `[0.612, 0.388, 0.000]` |
| `focal` | `+0.0215` | `13/0/5` | `1.897` (`0.0749`) | `42.0` (`0.0599`) | `+0.509` | `1.058` | `0.1798` | `[0.958, 0.003, 0.039]` |
| `gce` | `+0.0277` | `18/0/0` | `4.482` (`0.0003`) | `0.0` (`<1e-4`) | `+1.000` | `98.757` | **`0.0001`** | `[1.000, 0.000, 0.000]` |
| `asl` | `+0.1006` | `15/0/3` | `4.207` (`0.0006`) | `14.0` (`0.0008`) | `+0.836` | `58.928` | **`0.0034`** | `[1.000, 0.000, 0.000]` |
| `agce` | `+0.0641` | `18/0/0` | `3.031` (`0.0075`) | `0.0` (`<1e-4`) | `+1.000` | `6.684` | **`0.0001`** | `[1.000, 0.000, 0.000]` |
| `jal` | `+0.0322` | `17/0/1` | `4.339` (`0.0004`) | `6.0` (`0.0001`) | `+0.930` | `75.541` | **`0.0005`** | `[0.999, 0.001, 0.000]` |

---

## 3. Dataset-Level Reproduction (`N = 9` Datasets)

| Metric | Friedman $\chi^2$ ($p$) | AGL Rank | `AGL-Cal` Rank | Key Exact Wilcoxon Comparisons ($m=7$ Holm) |
|---|---|---:|---:|---|
| `Opt-F1` | `18.9390` (`8.381e-3`) | **`2.7778` (#1)** | — | vs. `bce`: `6/0/3`, $p=0.5703$, $\mathrm{BF}_{10}=0.325$, `ROPE=1.000`; vs. `agce`: `9/0/0`, $p=0.0039$ ($p_{\mathrm{Holm}}=0.0273$), $r_{\mathrm{rb}}=+1.000$, $\mathrm{BF}_{10}=0.676$ |
| `PR-AUC` | `44.7109` (`1.556e-7`) | `3.6667` | — | vs. `bce`: `2/0/7`, $p=0.2031$, $\mathrm{BF}_{10}=0.594$, `ROPE=0.999`; vs. `gce`/`agce`: `9/0/0`, $p_{\mathrm{Holm}}=0.0273$; vs. `jal`: `8/0/1`, $p=0.0117$ ($p_{\mathrm{Holm}}=0.0586$) |
| Raw `ECE` | `31.1936` (`5.726e-5`) | `2.2222` (`bce 2.0000`) | — | vs. `bce`: `4/0/5`, $p=1.0000$, $\mathrm{BF}_{10}=0.369$, `ROPE=0.955`; vs. `gce`/`agce`/`jal`: `9/0/0`, $p_{\mathrm{Holm}}=0.0273$; vs. `asl`: `8/0/1`, $p=0.0195$ ($p_{\mathrm{Holm}}=0.0781$, $\mathrm{BF}_{10}=3.915$) |
| `AGL-Cal` `ECE` | `31.8249` (`4.377e-5`) | — | **`2.0000` (#1)** (`bce 2.1111`) | vs. `bce`: `5/0/4`, $p=0.4961$, $\mathrm{BF}_{10}=0.524$, `ROPE=0.990`; vs. `gce`/`agce`/`jal`: `9/0/0`, $p_{\mathrm{Holm}}=0.0273$ |

---

## 4. Family-Wide Holm (`m = 21`) & Mathematical Floor at `N = 9`

- **Task-level (`N = 18`, `m = 21`):** All **8** wins remain statistically significant at $p_{\mathrm{Holm}} < 0.05$:
  1. `pr_auc | agce`: `0.00016`
  2. `ece | gce`: `0.00016`
  3. `ece | agce`: `0.00016`
  4. `pr_auc | gce`: `0.00096`
  5. `pr_auc | jal`: `0.00130`
  6. `ece | jal`: `0.00171`
  7. `opt_f1 | agce`: `0.00378`
  8. `ece | asl`: `0.01175`
- **Dataset-level (`N = 9`, `m = 21`):** **`0` comparisons** reach `< 0.05` — a **mathematical floor** rather than absence of effect: the smallest attainable exact two-sided Wilcoxon $p$-value for $N = 9$ is $2 / 2^9 = 2 / 512 = 0.003906$, so $21 \times 0.003906 = 0.0820 > 0.05$.

---

## 5. Bayesian Equivalence & ROPE Sensitivity (`AGL vs. BCE`)

| Level & Metric | `ROPE = ±0.002` `[L, ROPE, R]` | `ROPE = ±0.005` `[L, ROPE, R]` | `ROPE = ±0.010` `[L, ROPE, R]` | JZS $\mathrm{BF}_{10}$ | Interpretation |
|---|:---:|:---:|:---:|---:|---|
| Task `Opt-F1` | `[0.004, 0.994, 0.002]` | `[0.000, 1.000, 0.000]` | `[0.000, 1.000, 0.000]` | `0.260` | Moderate null support; strong ROPE mass |
| Task `PR-AUC` | `[0.002, 0.977, 0.021]` | `[0.000, 1.000, 0.000]` | `[0.000, 1.000, 0.000]` | `0.376` | Anecdotal/modest null support; strong ROPE mass |
| Task `ECE` | `[0.017, 0.960, 0.023]` | `[0.002, 0.998, 0.000]` | `[0.002, 0.998, 0.000]` | `0.275` | Moderate null support; strong ROPE mass |
| Dataset `Opt-F1` | `[0.000, 0.951, 0.048]` | `[0.000, 1.000, 0.000]` | `[0.000, 1.000, 0.000]` | `0.325` | Anecdotal null support (near $N=9$ floor `~0.32`) |
| Dataset `PR-AUC` | `[0.000, 0.940, 0.060]` | `[0.000, 0.999, 0.001]` | `[0.000, 1.000, 0.000]` | `0.594` | Inconclusive JZS; strong ROPE mass |
| Dataset `ECE` | `[0.057, 0.942, 0.002]` | `[0.045, 0.955, 0.000]` | `[0.000, 1.000, 0.000]` | `0.369` | Anecdotal null support; strong ROPE mass |

**Audit interpretation check (`AUD-R2-09`, fixed):** Failure to reject the null hypothesis does **not** prove equivalence, and JZS $\mathrm{BF}_{10} \in [0.26, 0.38]$ ($N=18$) / $[0.33, 0.59]$ ($N=9$) supplies only *moderate-to-modest* evidence for the null. The revised manuscript explicitly pairs JZS $\mathrm{BF}_{10}$ with Bayesian Signed-Rank posterior mass inside `ROPE = ±0.005` instead of claiming parametric Bayes factors alone "confirm equivalence."

---

## 6. Cross-Check Against Manuscript Tables

All reproduced values match `manuscript/tables/table_demsar_stats.tex` (Table VI) and `manuscript/tables/table_supp_demsar_dataset.tex` (Table S14) identically to the published precision. **Status: `PASS`.**
