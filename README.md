# Asymmetric Generalized Logarithmic (AGL) Loss

Official code, raw experimental logs (**2,687** matched-seed GPU runs, zero `NaN`s), statistical reproduction pipeline, and LaTeX manuscript sources for:

> **Asymmetric Generalized Logarithmic Loss: Redescending False-Negative Damping, Closed-Form Calibration Recovery, and Multi-Domain Validation**  
> Md. Mahmudul Hasan Rabbi, Md Mehedi Hasan\*, Shifat E. Arman, and AKM Azad  
> *Department of Applied Mathematics & Department of Robotics and Mechatronics Engineering, University of Dhaka; Department of Mathematics and Statistics, IMSIU*

![AGL Loss Graphical Abstract](tnnls_resubmission/manuscript/Figures/graphical_abstract/gagraphic_300dpi.png)

---

## Method Summary

The domain-safe $C^1$ tangent-extended Asymmetric Generalized Logarithmic (AGL) loss is parameterized by an asymmetry margin $\epsilon \in (0, 0.5)$ with default tangent floor $\delta = \max(0.1\epsilon, 10^{-6})$ and knot $p_0 = \epsilon + \delta$:

$$
\mathcal{L}_{\mathrm{AGL}}(y, \hat{y}; \epsilon, \delta) =
\begin{cases}
-\log(\hat{y} - \epsilon), & y = 1,\ \hat{y} \ge p_0, \\
-\log\delta - \frac{\hat{y} - p_0}{\delta}, & y = 1,\ \hat{y} < p_0, \\
-\log(1 - \hat{y} + \epsilon), & y = 0,\ \hat{y} \in [0, 1].
\end{cases}
$$

AGL jointly unifies three theoretical properties controlled by $\epsilon$:
1. **Bounded redescending negative-label logit gradient:** capped at $-\log\epsilon$ with $\partial\mathcal{L}_{\mathrm{AGL}}(0,\sigma(z))/\partial z \sim e^{-z}/\epsilon \to 0$ as $z \to +\infty$, damping confident $1\to 0$ false-negative label-noise outliers.
2. **Uniform additive recall-favoring shift:** exact piecewise Bayes minimizer $\hat{y}^*(\eta) = \min(\eta + \epsilon, 1)$ on $[\delta, 1]$, shifting the $\tau=0.5$ decision boundary uniformly to $\eta \ge 0.5 - \epsilon$.
3. **Zero-parameter closed-form calibration recovery (`AGL-Cal`):** $\hat{\eta}_{\mathrm{cal}} = \mathrm{clip}(\hat{y} - \epsilon, 0, 1)$ recovers $\eta$ identically on $[\delta, 1 - \epsilon]$ without validation fitting or retraining.

---

## Repository Structure

```text
AGL/
├── LICENSE                                          # MIT License
├── README.md                                        # This overview
├── tnnls_resubmission/                              # Primary benchmark, R2 stress tests, stats & LaTeX
│   ├── README.md                                    # Detailed GPU/CPU reproduction instructions
│   ├── experiments/                                 # PyTorch losses, models, loaders, metrics & runners
│   ├── scripts/                                     # Pure-CPU theory assertions, stats, tables & figures
│   ├── results/                                     # 2,687 raw RTX 5090 JSON logs (1,470 R1 + 1,217 R2)
│   │   ├── main/                                    # 432 JSONs (9 datasets, 18 tasks, 8 losses, 3 seeds)
│   │   ├── calibration/                             # 162 JSONs (3 datasets, 7 eps points + baselines)
│   │   ├── imbalance/                               # 270 JSONs (1:1 -> 1:100 controlled subsampling)
│   │   ├── noise/                                   # 462 JSONs (0/20/40% across 1->0, sym., 0->1)
│   │   ├── optimizer/                               # 144 JSONs (AdamW, SGD+M, RMSProp invariance)
│   │   ├── r2_followup/                             # 1,217 JSONs (TS cal., 5-seed LA/noise, tuning grid)
│   │   └── stats_summary/                           # Generated statistical CSVs & IEEE LaTeX tables
│   ├── manuscript/                                  # main.tex, Supplementary_Material.tex, bib, Figs, tables
│   └── final_independent_audit_r2/                  # Independent math, raw-JSON & statistical verification
├── Optimizing_Binary_Classification_Draft_Transaction/  # Archived initial manuscript snapshot
└── codebase/                                        # Legacy 500/1,000-epoch small-scale notebooks & scripts
```

*(For continuity with Supplementary Appendix E, the archived initial manuscript snapshot and legacy small-scale experiments are tagged at [`tnnls-2026-p-47149-submitted`](https://github.com/mahmudulhasanrabbidu/AGL/tree/tnnls-2026-p-47149-submitted).)*

---

## Quick Verification on CPU (~20 Seconds, No GPU Required)

All theoretical assertions, statistical tables (Demšar Friedman, exact Wilcoxon, Holm–Bonferroni, paired $t$, JZS $\mathrm{BF}_{10}$, Bayesian Signed-Rank / ROPE), and vector PDF figures can be regenerated directly from the archived raw JSON logs using only Python 3.10+, `numpy`, and `matplotlib`:

```bash
cd tnnls_resubmission

# 1. Verify all 6 mathematical assertions (Theorems 1–2, Prop. 1) & regenerate Fig. 1
python3 scripts/generate_theory_figures.py

# 2. Run statistical self-tests & regenerate all 22 IEEE LaTeX tables from the 2,687 raw JSONs
python3 scripts/run_statistics.py

# 3. Regenerate all 7 empirical vector PDF figures (Figs. 2–5, Figs. S1–S3) & the IEEE Graphical Abstract
python3 scripts/plot_empirical_figures.py
python3 scripts/generate_graphical_abstract.py

# 4. Run standalone 50-digit Decimal math & raw-JSON/statistical verification
python3 final_independent_audit_r2/verification_scripts/verify_math_independent.py
python3 final_independent_audit_r2/verification_scripts/verify_experiments_and_stats.py
```

---

## Re-Running GPU Benchmarks From Scratch

See [`tnnls_resubmission/README.md`](tnnls_resubmission/README.md) for environment setup (PyTorch + CUDA) and resumable execution of all 1,470 primary runs (`experiments/run_benchmark.py`) and 1,217 extended stress-test runs (`experiments/run_r2_followup.py`).

## License

Released under the [MIT License](LICENSE). Third-party public datasets (Adult, CDC Diabetes, ULB Credit Card Fraud, Cats vs. Dogs, PCam, CelebA, SST-2, IMDB, CivilComments, CIFAR-10) are downloaded programmatically from their official mirrors and remain subject to their respective dataset licenses.
