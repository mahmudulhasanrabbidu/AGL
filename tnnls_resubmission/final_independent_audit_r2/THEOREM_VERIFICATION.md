# Independent Mathematical & Theoretical Verification Report (`THEOREM_VERIFICATION.md`)

**Manuscript:** *Asymmetric Generalized Logarithmic Loss: Redescending False-Negative Damping, Closed-Form Calibration Recovery, and Multi-Domain Validation* (`TNNLS-2026-P-47149`, Commit `cbf9112` + Phase 11 minimal working-tree clarifications)  
**Verification Method:** Independent from-scratch derivations + 50-digit `decimal.Decimal` arithmetic, `float64`/`float32` numerical stress checks across $z \in [-80, 80]$, golden-section risk minimization to `1e-13` tolerance, and algebraic baseline auditing (`verification_scripts/verify_math_independent.py` → `math_verification_results.json`). Zero imports from `experiments/` or `scripts/`.

---

## Summary Classification Table

| Item | Location (`main.tex`) | Independent Verdict | Key Finding / Qualification |
|---|---|---|---|
| **Eq. (1)** Raw unified $\mathcal{L}_{\mathrm{AGL}}^{\mathrm{raw}}$ | Sec. III-A, L127–L137 | **Verified** | Evaluates identically to $-\log(\hat{y}-\epsilon)$ ($y=1$) and $-\log(1-\hat{y}+\epsilon)$ ($y=0$); $y=1$ singular for $\hat{y}\le\epsilon$; $y=0$ negative on $\hat{y}<\epsilon$ (constant shift $\log(1+\epsilon)$ documented accurately for $y=0$). |
| **Eq. (2)** Domain-safe $C^1$ $\mathcal{L}_{\mathrm{AGL}}$ | Sec. III-A, L142–L150 | **Verified** | Matches `AGLLoss` (`experiments/losses.py` L185–L222) identically with safe inner clamp preventing unused-branch $0\times\infty=\mathrm{NaN}$ in reverse-mode autodiff. |
| **$\delta = \max(0.1\epsilon, 10^{-6})$ parameterization** | Sec. III-A, L141; Table I, L113 | **Verified with qualification** | $\delta \le \epsilon$ holds for **all $\epsilon \ge 10^{-6}$** (equality at $10^{-6}$), and **fails** at $\epsilon = 10^{-7}$ ($\delta = 10^{-6} = 10\epsilon > \epsilon$). Table I Row 12 updated from $\delta=0.1\epsilon$ to $\delta=\max(0.1\epsilon, 10^{-6})$ (`AUD-R2-01`). |
| **Theorem 1(1)** Global $C^1$ on $[0, 1]$ | Sec. III-B, L160–L168 | **Verified** | Left/right limits at $p_0=\epsilon+\delta$ equal $-\log\delta$ and derivatives equal $-1/\delta$ to $<10^{-45}$ (50-digit `Decimal`). |
| **Theorem 1(2)** Convexity in $\hat{y}$ on $[0, 1]$ | Sec. III-B, L169 | **Verified** | Strictly convex in $\hat{y}$ on $[0,1]$ ($y=0$) and $[p_0,1]$ ($y=1$); affine on $[0,p_0]$ ($y=1$). Properly qualified as **$\hat{y}$-convexity** (not logit-space $z$-convexity). |
| **Theorem 1(3)** Exact Lipschitz $L_{\hat{y}}=\max(1/\delta,1/\epsilon)$ | Sec. III-B, L170 | **Verified** | Exact for all $\epsilon\in(0,0.5), \delta\in(0,1-\epsilon)$. At $\epsilon=10^{-7}$ ($\delta=10^{-6}>\epsilon$), $L_{\hat{y}}=1/\epsilon=10^7 > 1/\delta=10^6$; at all $\epsilon\ge 10^{-6}$, $L_{\hat{y}}=1/\delta$. |
| **Proposition 1(1)** Three-regime $y=1$ logit grad | Sec. III-C, L203 | **Verified** | (1a) $[p_0,1)$: strictly decreasing, $>1-\hat{y}$; (1b) $[\delta,p_0)$: monotone increasing if $p_0\le 0.5$ to peak $p_0(1-p_0)/\delta$ ($11(1-p_0)$ when $\delta=0.1\epsilon$); (1c) $(0,\delta)$: drops **strictly below BCE** and vanishes as $\mathcal{O}(e^z/\delta)\to 0$. |
| **Proposition 1(2)** Redescending $y=0$ logit grad | Sec. III-C, L204–L211 | **Verified** | Strictly below BCE everywhere; unique peak at $\hat{y}_{\max}=1+\epsilon-\sqrt{\epsilon(1+\epsilon)}$ with value $1+2\epsilon-2\sqrt{\epsilon(1+\epsilon)}<1$; asymptotic ratio to $e^{-z}/\epsilon$ at $z=+40$ is `1.0000000000`. Note: "redescending" accurately describes the misclassified outlier tail ($z\to +\infty$ for $y=0$, and $z\to -\infty$ for $y=1$). |
| **Proposition 1(3)** Logit-space tail concavity | Sec. III-C, L212 | **Verified** | Strictly concave in $z$ for $\hat{y}>\hat{y}_{\max}$ ($y=0$) and $\hat{y}<\min(p_0,0.5)$ ($y=1$). Verified numerically via central $\partial^2\mathcal{L}/\partial z^2$. |
| **Theorem 2(1)** Uniform recall shift | Sec. III-D, L248 | **Verified** | Whenever $\epsilon<0.5$ and $\delta\le 0.5-\epsilon$, $\hat{y}^*(\eta)\ge 0.5 \iff \eta \ge 0.5-\epsilon$. |
| **Theorem 2(2)** Raw bias & population ECE bound | Sec. III-D, L249 | **Verified with qualification** | Pointwise $|\hat{y}^*-\eta|\le\max(\eta_{\mathrm{crit}},\epsilon)$ holds identically (equals $\epsilon$ iff $\delta\le\epsilon$, i.e. $\epsilon\ge 10^{-6}$). Population ECE $\le\epsilon$ holds at the **population Bayes optimum** via bin-expectation Jensen inequality—**not** guaranteed for finite-capacity/overconfident neural networks (e.g., CIFAR-10 ResNet-18 raw ECE `0.076–0.083`). |
| **Theorem 2(3)** Zero-param linear inverse | Sec. III-D, L250–L255 | **Verified** | $\operatorname{clip}(\hat{y}-\epsilon,0,1)=\eta$ identically on $[\delta,1-\epsilon]$; lower error $\le \frac{\delta}{1+\delta}<\delta$ (attained at $\eta_0=\frac{\delta}{1+\delta}$); upper saturation error $\le\epsilon$ on $(1-\epsilon,1]$. |
| **Remark 1** $\mathcal{O}(1)$ runtime parity | Sec. III-D, L273–L276 | **Verified** | Properly de-emphasized from a headline claim; empirical wall-clock mean is `391.9 s` (AGL) vs `403.3 s` (BCE). |
| **Fig. 1(a)** Caption $\delta$ value | Sec. III, L225 | **Verified (fixed)** | Plot uses illustrative $\delta=0.015$ at $\epsilon=0.08$ (not default $0.1\epsilon=0.008$); now explicitly labeled in caption (`AUD-R2-08a`). |

---

## 1. Detailed Edge-Case Verification: $\delta = \max(0.1\epsilon, 10^{-6})$

From `math_verification_results.json` (50-digit `Decimal`):

| $\epsilon$ | $\delta$ | $p_0 = \epsilon+\delta$ | $\delta \le \epsilon$? | $L_{\hat{y}} = \max(1/\delta, 1/\epsilon)$ | $1/\delta$ | $\eta_{\mathrm{crit}}$ | $\max_{\eta}|\hat{y}^*-\eta|$ |
|---:|---:|---:|:---:|---:|---:|---:|---:|
| `1e-7` | `1e-6` | `1.1e-6` | **False** | **`1.0e+07`** | `1.0e+06` | **`1.000e-06`** | **`1.000e-06`** |
| `1e-6` | `1e-6` | `2.0e-6` | True | `1.0e+06` | `1.0e+06` | `1.000e-06` | `1.000e-06` |
| `1e-5` | `1e-6` | `1.1e-5` | True | `1.0e+06` | `1.0e+06` | `1.000e-06` | `1.000e-05` |
| `1e-4` | `1e-5` | `1.1e-4` | True | `1.0e+05` | `1.0e+05` | `9.999e-06` | `1.000e-04` |
| `1e-3` | `1e-4` | `1.1e-3` | True | `1.0e+04` | `1.0e+04` | `9.989e-05` | `1.000e-03` |
| `0.01` | `0.001` | `0.011` | True | `1.0e+03` | `1.0e+03` | `9.891e-04` | `1.000e-02` |
| `0.03` | `0.003` | `0.033` | True | `3.3e+02` | `3.3e+02` | `2.904e-03` | `3.000e-02` |
| `0.05` | `0.005` | `0.055` | True | `2.0e+02` | `2.0e+02` | `4.739e-03` | `5.000e-02` |
| `0.10` | `0.010` | `0.110` | True | `1.0e+02` | `1.0e+02` | `9.009e-03` | `1.000e-01` |
| `0.49` | `0.049` | `0.539` | True | `2.0e+01` | `2.0e+01` | `3.184e-02` | `4.900e-01` |

**Audit takeaway:** Both Theorem 1(3) and Theorem 2(2) in `main.tex` explicitly state the exact qualifying condition `whenever \delta \le \epsilon (satisfied ... at all \epsilon \ge 10^{-6})`, which holds strictly across every point except $\epsilon = 10^{-7}$.

---

## 2. Numerical Precision & Logit-Space Checks

- **FP32 vs FP64 safety ($z \in [-80, +80]$, $\epsilon \in \{10^{-7}, 10^{-3}, 0.01, 0.05, 0.10\}$):** Zero `NaN` or `Inf` values in either `float32` or `float64`. The maximum absolute `float32` vs `float64` loss difference (`0.466`) occurs solely at extreme boundary $\epsilon = 10^{-7}$ where `1 - p` rounds to `0.0` at $z = +80$ in `float32` (`-log(1e-7)` vs `-log(1e-7 + 1e-16)` scaled by `1/delta` near $p=0$); at all non-trivial margins $\epsilon \ge 10^{-3}$, `float32` tracks `float64` tightly. (In `experiments/losses.py`, all loss evaluations cast logits and targets strictly to `float32`.)
- **Proposition 1 quantitative checks ($\epsilon=0.05, \delta=0.005$):**
  - Transition knots: $z(p_0) = -2.8438$, $z(\delta) = -5.2933$, $\hat{y}_{\max} = 0.8209$, $z(\hat{y}_{\max}) = +1.5223$.
  - Peak magnitudes: $|\partial_z \mathcal{L}(1,\sigma(z(p_0)))| = 10.3950$ (`11 * (1 - 0.055)`), $|\partial_z \mathcal{L}(0,\sigma(z(\hat{y}_{\max})))| = 0.6418$.
  - Tail attenuation at $z=+12$: $|\partial_z \mathcal{L}(0,\sigma(12))| = 1.228676\times 10^{-4}$ vs BCE `0.999994` (exact match to `main.tex` L220: `1.23e-4` vs `0.999994`).
  - Asymptotic ratios: at $z=+40$, $|\partial_z\mathcal{L}_0|/(e^{-z}/\epsilon) = 1.0000000000$; at $z=-40$, $|\partial_z\mathcal{L}_1|/(e^{z}/\delta) = 1.0000000000$.
  - Exact $y=1$ upper loss bound at $\hat{y}=0$: $-\log\delta + p_0/\delta = 16.2983$ (finite).
  - Logit-space concavity: $\partial^2_z \mathcal{L}_0 < 0$ at all tested $z > z(\hat{y}_{\max})$; $\partial^2_z \mathcal{L}_1 < 0$ at all tested $z < z(p_0)$.
- **Theorem 2 golden-section verification:** Across all 5 tested $\epsilon$ values (`1e-7, 1e-6, 0.01, 0.05, 0.10`), golden-section global minimization over $[0, p_0]$ and $[p_0, 1]$ matched Eq. (8) to $<10^{-7}$, calibration recovery error on $[\delta, 1-\epsilon]$ was $<10^{-14}$, lower error stayed strictly below $\eta_0 = \delta/(1+\delta) < \delta$, upper error stayed $\le \epsilon$, and simulated population 15-bin ECE on $\mathrm{Uniform}(0,1)$ satisfied $\mathrm{ECE} \le \max(\eta_{\mathrm{crit}}, \epsilon)$.

---

## 3. Binary ($K=2$) Baseline & Taxonomy Verification

1. **JAL ($K=2$) softmax vs 1-logit sigmoid equivalence:** Over 200 random 2-logit pairs $(z_0, z_1)$, `max |NCE_softmax - NCE_1logit| = 0.00e+00`, `max |AMSE_softmax - AMSE_1logit| = 2.22e-16` — confirming `JointAsymmetricLossBinary` in `experiments/losses.py` L241–L262 is an **exact** $K=2$ specialization (assuming scaled one-hot target vector $q = a\cdot e_y$).
2. **Closed-form inverses in Table I:** Max recovery errors on $\eta\in[0.02, 0.98]$: `BCE+eps` `<1e-15`, `Label Smoothing` `<1e-15`, `WBCE` `<1e-15`, `Logit Adj.` `<1e-15`, `GCE (q=0.7)` `<1e-15`.
3. **Canonical ASL ($\gamma_+=0,\gamma_-=4,m=0.05$):** Upper bound on $y=0$ is $-(1-0.05)^4\log(0.05) = 2.4392$, and $|\partial_z \mathcal{L}_0| / e^{-z} \to 0.0168$ at $z=+20$, confirming bounded $\mathcal{O}(e^{-z})\to 0$ behavior.
4. **Single-hyperparameter qualification:** AGL has **one tuned/primary hyperparameter** ($\epsilon$) and one **fixed deterministic coupling rule** ($\delta = \max(0.1\epsilon, 10^{-6})$). Calling AGL "single-hyperparameter" is accurate *provided* the $\delta$ coupling rule is stated explicitly (as done in Sec. III-A and Table I Row 12).
