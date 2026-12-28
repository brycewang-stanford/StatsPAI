# `sp.dml` and the DoubleML reference implementation

`sp.dml` is StatsPAI's implementation of the Double/Debiased Machine
Learning (DML) framework of Chernozhukov et al. (2018). The canonical
reference implementations are the [DoubleML][doubleml] R package
(Bach, Kurz, Chernozhukov, Spindler & Klaassen, JSS 108(3), 2024)
and the [doubleml-for-py][doubleml-py] Python package
(Bach, Chernozhukov, Kurz & Spindler, JMLR 23(53), 2022).

This guide covers (1) how the `sp.dml` API maps onto DoubleML, (2)
where the numbers agree, and (3) what the differences are and why
they exist.

[doubleml]: https://github.com/DoubleML/doubleml-for-r
[doubleml-py]: https://github.com/DoubleML/doubleml-for-py

**Learn the method.** [Chapter 17](https://brycewang-stanford.github.io/statspai-book/chapters/17-double-ml.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

## API mapping

`sp.dml` is a single dispatcher; the `model=` argument selects the
estimator and matches one of DoubleML's classes one-to-one.

| Model | `sp.dml(...)` | `doubleml.DoubleML*(...)` | DoubleML R |
| --- | --- | --- | --- |
| Partially linear regression | `sp.dml(model='plr', ml_g=..., ml_m=...)` | `DoubleMLPLR(ml_l=..., ml_m=...)` | `DoubleMLPLR$new(...)` |
| Interactive regression (AIPW ATE) | `sp.dml(model='irm', ml_g=..., ml_m=...)` | `DoubleMLIRM(ml_g=..., ml_m=...)` | `DoubleMLIRM$new(...)` |
| Partially linear IV | `sp.dml(model='pliv', instrument=..., ml_g=..., ml_m=..., ml_r=...)` | `DoubleMLPLIV(ml_l=..., ml_m=..., ml_r=...)` | `DoubleMLPLIV$new(...)` |
| Interactive IV (LATE) | `sp.dml(model='iivm', instrument=..., ml_g=..., ml_m=..., ml_r=...)` | `DoubleMLIIVM(ml_g=..., ml_m=..., ml_r=...)` | `DoubleMLIIVM$new(...)` |

Anything that takes a scikit-learn estimator on the DoubleML side also
works in `sp.dml`. StatsPAI additionally accepts string shortcuts
(`'rf'`, `'gbm'`, `'lasso'`, `'ridge'`, `'linear'`, `'logistic'`,
`'xgb'`, `'lgbm'`) for the common nuisance learners.

## Same-DGP, same-seed numerical agreement

The fixture in `tests/reference_parity/_fixtures/dml_data.csv` is a
seed-42 DGP with `n=1000`, `p=10`, true treatment effect `θ=0.5`. The
external parity test
[`tests/external_parity/test_dml_python_parity.py`](https://github.com/brycewang-stanford/StatsPAI/blob/main/tests/external_parity/test_dml_python_parity.py)
runs `sp.dml` and `doubleml-for-py` on this fixture with identical
scikit-learn learners (`LassoCV(cv=5)` for regression,
`LogisticRegressionCV(cv=5)` for binary propensity) under a fixed
seed.

The non-instrumented models (PLR, IRM) use `dml_data.csv`; the
instrumented models (PLIV, IIVM) use the companion `dml_iv_data.csv`
(n=2000, with a continuous instrument `z_c` and a binary instrument
`z_b`; see `_generate_dml_iv_data.py`). All four DoubleML model classes
are pinned against `doubleml-for-py`.

| Model | `sp.dml` (StatsPAI 1.17.0) | `doubleml-for-py` 0.11.3 | `DoubleML` R 1.0.2 (cv.glmnet) |
| --- | --- | --- | --- |
| **PLR** (continuous d) | **+0.5590 ± 0.0331** | **+0.5590 ± 0.0331** | +0.5368 ± 0.0335 |
| **IRM** (binary d, AIPW) | -0.0191 ± 0.0766 | -0.0267 ± 0.0742 | +0.0066 ± 0.0744 |
| **PLIV** (continuous d, instrument `z_c`) | **+0.5117 ± 0.0195** | **+0.5117 ± 0.0195** | — (not pinned on R side) |
| **IIVM** (binary d, instrument `z_b`, LATE) | +0.5495 ± 0.0924 | +0.5618 ± 0.0919 | — (not pinned on R side) |

- **PLR**: `sp.dml` and `doubleml-for-py` agree to **machine precision**
  on both the point estimate and the standard error — |Δ| = 1.1 × 10⁻¹⁶
  on the coefficient and 1.4 × 10⁻¹⁷ on the standard error, i.e. one
  float64 unit in the last place. This is exact numerical equivalence
  under shared scikit-learn folds — both implementations evaluate the
  same Neyman-orthogonal score on the same CV-fold partition under a
  fixed seed. The slight deviation from the R reference (~4.1%) reflects
  glmnet's penalty path differing fractionally from scikit-learn's
  `LassoCV`; the R reference is pinned by
  [`tests/reference_parity/test_dml_parity.py`](https://github.com/brycewang-stanford/StatsPAI/blob/main/tests/reference_parity/test_dml_parity.py)
  to within 7% relative.

- **IRM**: All three implementations land statistically at zero (the
  truth for this DGP). The table uses the same seed but not the same folds:
  `sp.dml` stratifies the folds of a binary-treatment model by treatment and
  `doubleml-for-py` does not. The estimates differ by 0.0076, about one-tenth
  of a standard error. Give both the same folds (`fold_indices=` here,
  `set_sample_splitting` there) and the difference is zero.

- **PLIV**: Like PLR, the partially linear IV estimator residualises
  `y`, `d`, and the instrument `z_c` on `X` and evaluates the same
  partialling-out score on a shared `KFold` partition. `sp.dml` and
  `doubleml-for-py` agree to **machine precision** on both the
  coefficient (|Δ| = 0) and the standard error (|Δ| ~ 3 × 10⁻¹⁷).

- **IIVM**: The same holds for the interactive-IV LATE estimator. With each
  package's own folds the estimates are about 0.012 apart (0.13 SE, 0.549
  against 0.562, true LATE 0.5). With shared folds they agree to rounding.

**Shared folds, checked on 2026-12-27** with StatsPAI 1.65.1 and
`doubleml-for-py` 0.11.5 on the two fixtures above: IRM with
`score='ATE'` and `'ATTE'`, IIVM, each with and without `normalize_ipw`, and PLR
with `score='IV-type'`. The largest difference in an estimate or a standard error
was 6 × 10⁻¹⁷. Earlier versions of this page put the gap down to the way the
scores are built. That was wrong: it is the folds. The
[package comparison](../tasks/dml-python-packages.md) has more models and data.

All four pins were re-verified on 2026-06-12 with StatsPAI 1.17.0
against `doubleml-for-py` 0.11.3 / scikit-learn 1.7.2 (4/4 passing,
PLR and PLIV at machine precision); the three score/IPW option pins
below were added against the same `doubleml-for-py` 0.11.3 (7/7
passing).

## DoubleML-compatible score and IPW options

`sp.dml` exposes the same score and inverse-propensity options as
DoubleML, with **defaults that reproduce the historical StatsPAI
estimate bit-for-bit** (so upgrading never moves a default result):

| Option | Models | Values (default **bold**) | DoubleML equivalent |
| --- | --- | --- | --- |
| `score` | `plr` | **`'partialling out'`**, `'IV-type'` | `DoubleMLPLR(score=...)` |
| `score` | `irm` | **`'ATE'`**, `'ATTE'` | `DoubleMLIRM(score=...)` |
| `normalize_ipw` | `irm`, `iivm` | **`False`**, `True` | `normalize_ipw=` |
| `trimming_threshold` | `irm`, `iivm` | **`0.01`** | `trimming_threshold=` (rule `'truncate'`) |

Each option is pinned against `doubleml-for-py` 0.11.5 in
[`tests/external_parity/test_dml_python_parity.py`](https://github.com/brycewang-stanford/StatsPAI/blob/main/tests/external_parity/test_dml_python_parity.py),
with the same seed. The gaps below come from different folds and vanish with
shared ones:

| Option path | `sp.dml` vs `doubleml-for-py` |
| --- | --- |
| PLR `score='partialling out'` (default) | machine precision (\|Δ\| = 0) |
| PLR `score='IV-type'` | ≈ 0.011 |
| IRM `score='ATE'` (default) | ≈ 6 × 10⁻⁴ |
| IRM `score='ATTE'` | ≈ 0.011 |
| IRM / IIVM `normalize_ipw=True` | tracks DoubleML's shift (≤ 0.01) |

Two implementation notes worth stating for an auditor:

- **PLR `'IV-type'`** swaps the moment denominator from `Σ v̂²` to
  `Σ v̂·D` (`v̂ = D − m̂(X)`), reusing the same `E[Y|X]` outcome
  nuisance — no extra learner.
- **`normalize_ipw`** normalizes the inverse-propensity weights within the
  arms whose propensity is fitted: the treatment `D` for the IRM, the
  instrument `Z` for the **IIVM**. DoubleML 0.11.3 and earlier (and
  StatsPAI through 1.61) used `D` for the IIVM too, which moved the LATE;
  DoubleML corrected it, and StatsPAI follows.
- **`score='ATTE'` with `sample_weight`** is rejected loudly: DoubleML's
  `weights` object is a GATE construct, not a survey weight, so the two
  are not silently combined.

## Sensitivity benchmarks and one-sided non-compliance

`sp.dml_sensitivity(fit, benchmark_covariates=[...])` is DoubleML's
`sensitivity_benchmark`: each entry (a covariate, or a list of covariates
left out together) is dropped, the same model is refitted on the same rows
and splits, and the table reports the gain statistics `cf_y_bench`,
`cf_d_bench`, `rho` and `delta_theta`. On the 401(k) data with shared folds
and linear learners the benchmark for `inc` is `cf_y = 0.0951`,
`cf_d = 0.0302`, `delta_theta = 6637.3` in both packages. Fits with sample
weights, a survey design, two-way clustering or supplied predictions cannot
be refitted and refuse the request. Two documented differences remain: the
standard errors of the two bounds are exchanged in DoubleML (StatsPAI's
assignment is checked by finite differences), and DoubleML finds the
robustness value with a root finder where StatsPAI uses the closed form
(7e-6 apart on the 401(k) fit).

With one-sided non-compliance (nobody takes the treatment without the
instrument, as with 401(k) eligibility and participation) the first-stage
classifier of the `Z = 0` arm sees one class. DoubleML needs
`subgroups={'always_takers': False, 'never_takers': True}` to be told so;
`sp.dml(model='iivm')` detects it, uses the arm's treatment share (zero) and
counts the folds in `model_info['diagnostics']['n_subgroup_fallback_r0']`.
The two agree to rounding.

## When to expect divergence

With the same learners, the same folds and columns in double precision, the
estimates and standard errors of the four models above agree to rounding. What
can still differ:

1. **Folds.** The same seed gives the same folds for PLR and PLIV with a single
   split. For IRM and IIVM `sp.dml` stratifies by treatment or instrument, so
   pass the folds explicitly to compare.
2. **Precision of the data.** `fetch_401K` returns single-precision columns.
   StatsPAI converts them to double. On that data the estimates differed by 0.03
   dollars until the data frame was converted before both calls.
3. **Convenience defaults**: `sp.dml`'s string aliases (`ml_g='rf'`, etc.) map
   to specific scikit-learn configurations. Passing an explicit estimator
   removes this layer.

Propensity trimming is not a source of divergence: both clip to
`[0.01, 0.99]` by default (`trimming_threshold=`). `n_rep > 1` aggregates by
the median in both.

## Estimation procedure and nuisance learners

**DML2, not DML1.** `sp.dml` solves the *pooled* moment equation across
all cross-fitting folds at once — i.e. the **DML2** estimator of
Chernozhukov et al. (2018, Def. 3.2), which is also DoubleML's default
`dml_procedure`. For the partially-linear models this is the closed-form
`theta = sum(d_tilde * y_tilde) / sum(d_tilde**2)` over *all* out-of-fold
residuals (not a per-fold DML1 average). This pooled identity, the
solved Neyman moment, and the sandwich-variance formula are checked
directly in `tests/test_dml_orthogonality_invariants.py`. The per-fold
DML1 procedure is not currently exposed; for well-sized folds the two
agree closely and DML2 is the recommended default.

**Nuisance learners.** Any scikit-learn-compatible estimator can be
passed to `ml_g` / `ml_m` / `ml_r`, exactly as in DoubleML; string
aliases (`'lasso'`, `'rf'`, `'gbm'`, …) are convenience shortcuts for
common configurations. The scikit-learn cross-validated `LassoCV` is
the default sparse-linear nuisance, and any custom estimator with a
`fit`/`predict` API can be supplied. Since 1.62.0 the default learners
and the string shortcuts rescale the data inside each fold (the lasso,
ridge and logistic ones are fitted on standardised covariates), so the
estimate does not depend on the units of the data. Since 1.67.0 the lasso and
ridge classifiers choose their penalty by cross-validated deviance, as R
`cv.glmnet` does; scikit-learn's `LogisticRegressionCV` counts correct labels
unless you pass `scoring="neg_log_loss"`, which says little about a propensity
when few units are treated. A learner you pass is fitted as it is,
as in DoubleML: put a `StandardScaler` in front of a penalised model,
a neural network or a nearest-neighbour rule if the columns have
different units.

**Check the learner out of fold.** Cross-fitting removes the bias from
using the same rows twice. It does not repair a learner that is badly tuned.
On the package's Track B design (n = 500, two covariates, true effect 1),
gradient boosting with scikit-learn's default 100 trees gives a 95% interval
that covers 88% of the time, in `sp.dml` and in R `DoubleML` 1.0.2 alike:

| 1,000 datasets | coverage | bias / Monte Carlo SD | mean SE / Monte Carlo SD |
| --- | ---: | ---: | ---: |
| `sp.dml`, 100 trees | 0.882 | -0.49 | 0.88 |
| R `DoubleML`, same trees, same folds | 0.879 | -0.50 | 0.88 |
| R `DoubleML`, same trees, its own folds | 0.879 | -0.53 | 0.90 |
| 10 trees | 0.764 | +1.39 | 1.09 |
| 20 trees | 0.954 | +0.16 | 1.01 |
| 40 trees | 0.940 | -0.22 | 0.95 |
| trees chosen by out-of-fold R2 | 0.945 | -0.08 | 0.96 |
| 100 trees, `score="IV-type"` | 0.948 | +0.10 | 0.98 |
| short stacking (default) | 0.949 | -0.05 | 1.01 |

The 100 trees overfit the treatment equation. Their out-of-fold R2 is 0.10;
20 trees reach 0.17 and a linear regression 0.19. Two things follow, and
each costs about three points of coverage. The errors of the two nuisances
move together, which pulls the estimate towards zero by half a standard
deviation. The standard error is also 12% too small. With no treatment effect
the bias is gone, but the standard error is still 10% too small and the
interval covers 92.4%. The output of a single fit shows neither. The
out-of-fold fit points to both, and it needs no knowledge of the truth:

```python
r = sp.dml(df, y="y", treat="d", covariates=["x1", "x2"], ml_g="gbm", ml_m="gbm")
sp.dml_diagnostics(r).nuisance_table   # r2, r2_linear, z_linear_better
```

`sp.dml_diagnostics` warns when a linear regression predicts a nuisance
better than the learner did. On this design that happened for the treatment
in 84% of the samples. A learner that passes is not cleared: a product of
two confounders that both miss stays invisible. More folds (10) and repeated
cross-fitting (`n_rep=5`) left the bias as it was, and two folds made it
worse. Five repetitions did raise the ratio of SE to SD to 0.94, and
coverage to 0.90. The script is
`tests/coverage_monte_carlo/mechanisms/dml_plr_boosting.py`.

**Rigorous / plug-in lasso (`hdm`).** The DML rate conditions are
stated for a theory-driven *plug-in* (rigorous) penalty rather than a
cross-validated one; the canonical implementation is the `rlasso` /
`rlassoIV` family in the R `hdm` package (Chernozhukov, Hansen &
Spindler, *The R Journal* 8(2), 2016 [@chernozhukov2016hdm]). StatsPAI
implements the Belloni–Chernozhukov–Hansen rigorous-penalty machinery
via the dedicated `sp.rlasso` module — a **faithful, parity-tested port
of `hdm`** (`hdm::rlasso` / `rlassoEffect` / `rlassoIV`). As of this
release:

- `sp.rlasso(X, y)` matches `hdm::rlasso` to **machine precision**
  (coefficients, `λ₀`, loadings, residuals and selected support are
  bit-exact across `post`/`intercept`/`homoscedastic` variants);
- `sp.rlasso_iv(y, d, z, x, select_Z=, select_X=)` reproduces
  `hdm::rlassoIV`'s selection exactly; on the `select_Z`-only path it
  departs from `hdm` 0.3.2 where the reference is wrong (on eminent domain
  hdm's pseudo-inverse prints 0.2274; the exact IV solve, equal to
  `AER::ivreg`, is 0.0154). See the guide linked below;
- `sp.dml(model='plr', ml_g='rlasso', ml_m='rlasso')` now wires the
  rigorous Lasso in as a drop-in nuisance learner
  (`sp.RlassoRegressor` / `sp.RlassoClassifier`, clone-safe across
  folds).

This **resolves** the previously-tracked divergence: the earlier
hand-rolled reconstruction (`iv.bch_post_lasso_iv`, with the asymptotic
penalty `λ = 2c√{2n log(2p/α)}`) does not reproduce `hdm`'s selection
because it used a different penalty and selected only instruments. `iv.bch_post_lasso_iv` retains its original numerics for
backward compatibility, but `sp.rlasso_iv` is the hdm-faithful path; see
[`docs/guides/rigorous_lasso_hdm.md`](rigorous_lasso_hdm.md). `LassoCV`
(CV-tuned) remains available as the alternative sparse-linear nuisance.

## Scope and known limitations

These are deliberate scope boundaries, declared up front so they are
discovered here rather than at runtime. Each one fails loudly (a
`ValueError` / `NotImplementedError` with a workaround in the message),
never silently.

1. **One scalar instrument per call (PLIV, IIVM).** The cross-fit
   reduced form `r(X) = E[Z|X]` is a scalar learner output, so
   `instrument=` accepts a single column. Passing a list of several
   instruments raises a `ValueError` that points to the escape hatch:
   `sp.scalar_iv_projection(data, treat=..., instruments=[...],
   covariates=...)` builds an OLS first-stage scalar index column you
   can pass as the instrument. Native vector-`Z` support (stacked
   moment + Cragg–Donald style first-stage diagnostics) is a tracked
   deferral — see `docs/ROADMAP.md` item 2.
2. **Several treatments for PLR only.** `treat=["d1", "d2"]` fits one partially
   linear model per treatment on the same folds, with the other treatments as
   controls and the joint covariance, as DoubleML does for several `d_cols`.
   It does not combine with clusters, sample weights, `n_rep > 1` or the
   IV-type score, and other models take one treatment. DoubleML also offers
   simultaneous bands by the multiplier bootstrap.
3. **Named scores, not arbitrary callables.** Both PLR scores
   (`'partialling out'`, `'IV-type'`) and both IRM scores (`'ATE'`,
   `'ATTE'`) are exposed via `score=` (see *DoubleML-compatible score
   and IPW options* above). DoubleML additionally accepts a fully custom
   callable score; `sp.dml` exposes the named scores, and a bespoke
   orthogonal score is added by subclassing `_DoubleMLBase` (see
   *Extending sp.dml with a custom score* below).
4. **DML2 only.** The pooled-moment DML2 procedure (both libraries'
   default) is the only one implemented; per-fold DML1 is not exposed
   (see [Estimation procedure](#estimation-procedure-and-nuisance-learners)).
5. **No DML for staggered adoption or for quantile effects, and no learner
   tuning.** DoubleML has all three.

Limits that older notes mention and that no longer hold: `fold_indices=` works
for all four models, and `cluster=` gives one-way and two-way
cluster-robust standard errors for all four, as `DoubleMLClusterData` does.

Likewise `sample_weight=` (survey /
probability weights) is supported for **all four** models
(`plr`, `irm`, `pliv`, `iivm`), with weighted nuisance fits and a
weighted-moment sandwich variance.

## Companion tooling around the shared core

Beyond the four estimator classes that mirror DoubleML one-to-one,
`sp.dml` results plug into StatsPAI-side tooling:

- **`sp.dml_sensitivity(result)`** — omitted-variable-bias bounds and
  robustness values (`RV_q`, `RV_{q,α}`) for PLR / IRM estimates,
  following Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis
  [@chernozhukov2022long], with a `sensemakr`-style interface
  [@cinelli2020making] built on the DML residuals. The bounds equal
  `DoubleML.sensitivity_analysis` for PLR and for IRM (ATE and ATTE
  scores), with clusters too. Each bound carries a standard error
  (`se_low`, `se_high`) and the range an interval (`ci_low`, `ci_high`).
  `DoubleML` 0.11.3 reports the same two standard errors with the bounds
  exchanged, so its interval and `RVa` differ from StatsPAI's in the third
  decimal; `tests/reference_parity/test_dml_sensitivity_bound_scores.py`
  checks the assignment by finite differences.
- **A classifier as nuisance learner** — under PLR a classifier for a 0/1
  treatment or outcome contributes `predict_proba`, as in DoubleML. PLIV
  accepts one for a 0/1 treatment or instrument, which DoubleML does not.
- **`model_info['anderson_rubin']`** on PLIV fits — a confidence set that
  stays valid under a weak instrument, solved exactly from the
  cross-fitted score.
- **`sp.best_linear_projection(result, A=...)`** on IRM fits — the best
  linear predictor of the conditional effect, DoubleML's `cate()` /
  `gate()`.
- **`sp.dml_diagnostics(result)`** — a four-panel report (propensity /
  residual overlap, orthogonal-score density, post-residualisation
  covariate balance, orthogonality test) with a publication-ready
  `.plot()`.
- **`sp.dml_panel(...)`** — long-panel DML with unit (and optional
  time) fixed effects and unit-clustered SEs, after Clarke & Polselli
  [@clarke2025double].
- **`sp.dml_model_averaging(...)`** — short-stacking / stacking over
  candidate nuisance learners, after Ahrens, Hansen, Schaffer & Wiemann
  [@ahrens2025model].
- **Short stacking inside `sp.dml`** — for `model="plr"`,
  `ml_g="stack", ml_m="stack"` (or a list of learners for either) fits
  the same short-stacked nuisances and keeps every PLR option: the
  IV-type score, one- and two-way clusters, survey designs, weights and
  repeated cross-fitting. `result.model_info["stacking"]` reports the
  weights. This is the PLR default since 1.45.
- **Unified result object** — every `sp.dml` call returns a
  `CausalResult`, so `.summary()`, `.to_latex()`, `.cite()` and the
  agent-side audit chain (`sp.audit`) work the same as for every
  other StatsPAI estimator.

## Extending `sp.dml` with a custom score

DoubleML's object-oriented design lets users plug in a custom callable
score. StatsPAI's analogue is subclassing `_DoubleMLBase`: set the model
metadata as class attributes and implement `_fit_one_rep`, which returns
`(theta, se)` for one cross-fitting repetition. The base class handles
data validation, learner resolution, repeated-cross-fit (median)
aggregation, and the `CausalResult` wrapping — so a new orthogonal score
is ~20 lines:

```python
import numpy as np
from sklearn.model_selection import KFold
from statspai.dml._base import _DoubleMLBase

class MyPLR(_DoubleMLBase):
    """Partially-linear DML with a custom Neyman-orthogonal score."""
    _MODEL_TAG = "MYPLR"
    _ESTIMAND = "ATE"

    def _fit_one_rep(self, Y, D, X, Z, n, rng_seed,
                     sample_weight=None, fold_indices=None):
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=rng_seed)
        y_res, d_res = np.zeros(n), np.zeros(n)
        for tr, te in kf.split(X):
            g = self._fit_weighted(self.ml_g, X[tr], Y[tr], None)
            m = self._fit_weighted(self.ml_m, X[tr], D[tr], None)
            y_res[te] = Y[te] - g.predict(X[te])
            d_res[te] = D[te] - m.predict(X[te])
        theta = float(np.sum(d_res * y_res) / np.sum(d_res**2))
        psi = (y_res - theta * d_res) * d_res
        J = -np.mean(d_res**2)
        se = float(np.sqrt(np.mean(psi**2) / (J**2 * n)))
        return theta, se

est = MyPLR(df, y="y", treat="d", covariates=cols,
            ml_g="linear", ml_m="linear", n_folds=5)
result = est.fit()          # -> a standard CausalResult
```

The four shipped models (`plr` / `irm` / `pliv` / `iivm`) are exactly
such subclasses; reading `src/statspai/dml/plr.py` is the recommended
template.

## Roadmap

Items where `doubleml-for-py` is broader and StatsPAI alignment is
tracked but not yet shipped:

- **Multiplier-bootstrap simultaneous inference** across several
  treatments (DoubleML's `bootstrap()` + joint `confint`). Today, run
  `sp.dml` per treatment and combine with `sp.romano_wolf` /
  `sp.adjust_pvalues`.
- **Multiway cluster-robust cross-fitting** (Chiang, Kato, Ma & Sasaki,
  *JBES* 40(3), 2022 [@chiang2022multiway]). Cross-sectional `sp.dml` reports the
  heteroskedastic sandwich SE; unit-clustered panel DML is available via
  `sp.dml_panel`.
- **Nested-CV learner tuning** (DoubleML's `.tune()`). Today, pass a
  pre-tuned scikit-learn `Pipeline` / `GridSearchCV` estimator.
- ~~**Rigorous-lasso (`hdm`) nuisance learner**~~ — **done**: `sp.rlasso`
  ports `hdm` to machine precision and `ml_g='rlasso'` / `ml_m='rlasso'`
  are validated nuisance aliases (see *Rigorous / plug-in lasso* above
  and [`docs/guides/rigorous_lasso_hdm.md`](rigorous_lasso_hdm.md)).
- **Automatic debiased ML / Riesz representers** (Chernozhukov, Newey &
  Singh) — a forward direction shared with the DoubleML ecosystem.

## Running the parity tests yourself

```bash
pip install -e ".[dev,parity]"   # the parity extra adds doubleml-for-py
                                  # (not a runtime dependency of StatsPAI);
                                  # pins were last verified against
                                  # doubleml-for-py 0.11.3.

# Python-side parity (sp.dml vs doubleml-for-py): 7 pins — 4 core models
# plus the score/IPW options (PLR IV-type, IRM ATTE, normalize_ipw). The
# partialling-out models match to machine precision; AIPW / IV-type paths
# match within the documented fold-construction tolerance.
# Without the parity extra this test skips cleanly instead of failing.
pytest tests/external_parity/test_dml_python_parity.py -v

# R-side parity (requires R + DoubleML + mlr3 installed locally)
pytest tests/reference_parity/test_dml_parity.py -v
```

The R-side fixture (`dml_R.json`) was generated once on R 4.5.2 with
`DoubleML` 1.0.2 + `mlr3learners` 0.14.0 + `cv_glmnet`; rerun
`_generate_dml.R` only when the DGP itself changes.

## References

- **Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E.,
  Hansen, C., Newey, W. & Robins, J. (2018).** Double/debiased
  machine learning for treatment and structural parameters. *The
  Econometrics Journal*, 21(1), C1–C68. [@chernozhukov2018double]
- **Bach, P., Chernozhukov, V., Kurz, M.S. & Spindler, M. (2022).**
  DoubleML — An Object-Oriented Implementation of Double Machine
  Learning in Python. *Journal of Machine Learning Research*,
  23(53), 1–6. [@bach2022doubleml]
- **Bach, P., Kurz, M.S., Chernozhukov, V., Spindler, M. & Klaassen,
  S. (2024).** DoubleML — An Object-Oriented Implementation of
  Double Machine Learning in R. *Journal of Statistical Software*,
  108(3), 1–56. DOI: [`10.18637/jss.v108.i03`](https://doi.org/10.18637/jss.v108.i03). [@bach2024doubleml]
