# Choosing an IV estimator

**Learn the method.** [Chapter 20](https://brycewang-stanford.github.io/statspai-book/chapters/20-instrumental-variables.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

## 0. TL;DR flowchart

```
How strong is your instrument?
  Strong (F > 10)    -> 2SLS (sp.ivreg)
  Weak   (F < 10)    -> LIML / Fuller (more robust to weak instruments)
  Very weak          -> Anderson-Rubin / weak-IV CIs (sp.anderson_rubin_ci)

Do you have MANY instruments?
  Few (1-3)           -> 2SLS / LIML
  Many                -> JIVE / Post-Lasso IV (sp.iv method='ujive'|'post_lasso')

Do you have concerns about INSTRUMENT EXOGENEITY?
  Tight exogeneity    -> 2SLS
  Plausibly exogenous -> sp.iv method='ltz' (Conley-Hansen-Rossi)
  Untestable          -> sp.partial_identification (bounds analysis)
```

> **For an integrated post-2022 reporting bundle in a single call** —
> 2SLS + bootstrap SEs + Olea–Pflueger effective F + LMMP tF
> critical value + Anderson–Rubin / CLR / K confidence sets +
> Kleibergen–Paap rk + Conley–Hansen–Rossi LTZ sensitivity +
> the Blandhol-et-al. *TSLS-as-LATE* caveat — use `sp.iv.iv_diag(...)`.
> See §11 below.

## 1. The default: 2SLS with robust SE

```python
r = sp.ivreg('y ~ x1 + x2 + (d ~ z1 + z2)', data=df, robust='hc1')
```

Always report:
- First-stage F (rule of thumb: > 10; ideal > 30)
- Endogeneity test (Hausman / Durbin-Wu-Hausman)
- Overidentification (Sargan-Hansen J) if multiple instruments

```python
r.diagnostics  # contains First-stage F, Hausman p, Sargan J p
```

## 2. Weak instruments

If first-stage F < 10:

| Method                        | Call                                          |
|-------------------------------|-----------------------------------------------|
| LIML (less biased than 2SLS) | `sp.liml(df, y, x_endog=[...], z=[...])`      |
| Fuller (finite-sample adj.)   | `sp.liml(..., fuller=1)`                      |
| Anderson-Rubin test           | `sp.anderson_rubin_test(r)`                   |
| Weak-IV robust CI             | `sp.anderson_rubin_ci(y, endog, instruments)` |
| tF critical values (Lee 2022), 5% and 1% | `sp.tF_critical_value(first_stage_F=F, alpha=0.05)` |
| Effective F (Montiel-Pflueger)| `sp.effective_f_test(r)`                      |

`sp.ivreg` and `sp.iv` attach the rank statistics to every fit:
`result.diagnostics["KP rk LM"]`, `["KP rk Wald F"]` (`ivreg2`'s
`idstat` and `rkf`) and, with one endogenous regressor,
`["Olea-Pflueger effective F"]` (`weakivtest`). They follow the variance
of the fit (i.i.d., robust or clustered).

**Do not report the 2SLS point estimate if F < 10 without flagging
weak-IV.** Use the Anderson-Rubin CI, which is robust to any
first-stage strength.

**Clustered data and several endogenous regressors.** `sp.weakrobust`
reproduces Stata `weakiv` (AR, K, J, K-J and CLR in its LM form) when
given `cluster=`, `test_vcov='robust'` or a list of endogenous regressors:

```python
sp.weakrobust(df, y="y", endog="d", instruments=["z1", "z2", "z3"],
              exog=["x"], cluster="state")          # cluster-robust AR/K/CLR + sets
sp.weakrobust(df, y="y", endog=["d1", "d2"], instruments=["z1", "z2", "z3"],
              h0=[0, 0], subset=["d1"], project=["d1"])
```

With several regressors the tests are joint; `subset=` (subset AR, the
others concentrated out by LIML) and `project=` (projection of the joint
AR set) give intervals for one coefficient, i.i.d. errors only as in
Stata. `sp.anderson_rubin_test(..., endog=[...])` is the joint AR F test
(`ivreg2`'s `e(arf)` at `h0 = 0`).

## 3. Many instruments

With more than 5-10 instruments relative to sample size, 2SLS has
many-weak-instrument bias. Use:

```python
r = sp.iv(method='post_lasso', y='y', endog='d',
          instruments=['z1', 'z2', 'z50'], data=df)   # BCH rigorous penalty
# Or a jackknife variant: 'jive1' | 'ujive' | 'ijive' | 'rjive'
r = sp.iv('y ~ (d ~ z1 + z2)', data=df, method='ujive')
```

## 4. Plausibly exogenous instruments

If the exclusion restriction is not dead-certain, use Conley-Hansen-Rossi:

```python
r = sp.iv(method='ltz', y='y', endog='d', instruments='z',
          gamma_mean=0.0, gamma_var=0.01, data=df)
# Shows the sensitivity of the causal conclusion to
# a direct Z -> Y channel of size gamma.  For the union-of-CIs variant
# over an explicit grid, use method='uci' with gamma_grid=...
```

## 5. Marginal treatment effects (MTE)

If you want **more than the LATE** — e.g., ATE, ATT, PRTE — estimate
the MTE curve:

```python
r = sp.iv(method='mte', y='y', treatment='d', instruments='z',
          exog=['x1', 'x2'], data=df)
r.plot()        # MTE curve over unobserved heterogeneity
r.summary()     # ATE, ATT, LATE all derived from the MTE
```

Or the Mogstad-Santos-Torgovitsky linear program:

```python
r = sp.iv(method='ivmte_bounds', y='y', treatment='d', instruments='z',
          data=df, target='ate')
```

## 6. Fuzzy / discrete treatments

For a binary endogenous variable with a binary instrument, the Wald
ratio is the LATE for compliers:

```python
# Manually:
wald = ((df.loc[df.z==1, 'y'].mean() - df.loc[df.z==0, 'y'].mean()) /
        (df.loc[df.z==1, 'd'].mean() - df.loc[df.z==0, 'd'].mean()))
# Equivalent to:
sp.ivreg('y ~ (d ~ z)', data=df).params['d']
```

Validate the LATE interpretation:
```python
sp.kitagawa_test(df, y='y', treatment='d', instrument='z')  # Kitagawa (2015) test
```

## 6b. Binary, censored and count outcomes

2SLS on a binary, censored or count outcome estimates a linear
approximation. When the model itself matters (predicted probabilities,
effects on a censored mean, a multiplicative effect on a count), three
estimators keep the nonlinear outcome equation and instrument a
continuous endogenous regressor.

| Outcome | Function | Stata |
| --- | --- | --- |
| Binary | `sp.ivprobit` | `ivprobit` |
| Censored | `sp.ivtobit` | `ivtobit` |
| Count / non-negative | `sp.ivpoisson` | `ivpoisson gmm` |

```python
res = sp.ivprobit(df, y="works", x=["age", "kids"],
                  endog="other_income", instruments=["husband_educ"])
res.model_info["exogeneity_pvalue"]     # Wald test of exogeneity

sp.ivtobit(df, y="hours", x=["age", "kids"], endog="wage",
           instruments=["experience"], ll=0)

sp.ivpoisson(df, y="trips", x=["income"], endog="cost",
             instruments=["distance"], errors="multiplicative")
```

Three things to know before reading the output.

- `sp.ivprobit(method="twostep")` is Newey's minimum chi-squared
  estimator. It normalises the variance of the error given the first
  stage to one, while maximum likelihood normalises the unconditional
  variance. The two coefficient vectors differ by `1 / sqrt(1 - rho^2)`
  and are not comparable in magnitude.
- These models assume a continuous endogenous regressor with a linear,
  normal first stage. For a binary endogenous regressor use
  `sp.biprobit`.
- `sp.ivpoisson` defaults to additive errors, as Stata does. If the
  endogeneity comes from an omitted variable inside the exponential, that
  moment condition is not valid and `errors="multiplicative"` is the one
  to use (Mullahy 1997).

The probit and the tobit are consistent only under a normal,
homoskedastic latent error. `sp.cmtest(fit, "normality")` and
`sp.cmtest(fit, "heterosc")` test both on a fit from `sp.probit` or
`sp.tobit`.

## 7. Shift-share / Bartik IV

```python
r = sp.bartik(df, y='y_growth', endog='emp_growth',
              shares=industry_shares_t0,   # n_regions x n_industries frame
              shocks=industry_shocks)      # Series indexed by industry
```

With proper inference via Adao-Kolesar-Morales (2019) shift-share SE:
```python
r_se = sp.shift_share_se(r)
```

## 7b. Panel IV with high-dimensional fixed effects

`absorb=` partials the fixed effects out of the outcome, the controls, the
endogenous regressor *and* the instrument before estimating — `ivreghdfe`,
not a wall of dummies. It works for every `method`, and takes one-way or
multiway clustering:

```python
r = sp.iv("y ~ (d ~ z) + x", data=df,
          absorb=["county", "ym"], cluster="county")
r = sp.iv("y ~ (d ~ z) + x", data=df,
          absorb=["county", "ym"], cluster=["county", "ym"])
```

Clustering on a dimension you also absorb is the normal case, and the
degrees-of-freedom rule is not obvious: a fixed effect nested inside a
clustering dimension is redundant and costs nothing, which is why
`reghdfe`, `fixest` and `ivreg2` all drop it. `r.model_info` reports
`fe_nested_in_cluster` and `fe_dof_charged` so the arithmetic is visible.

Spatial and serial dependence go on top of the fitted result:

```python
sp.conley(r, df, lat="lat", lon="lon", dist_cutoff=200,
          time="ym", lag_cutoff=12, unit="county")
```

Full walk-through: [Policy-intensity panels: HDFE-IV end to end](policy_index_hdfe_iv.md).

## 7c. Testing the exclusion restriction

Exclusion is untestable in the estimation sample but testable in a subsample
where the instrument has no first stage — if `z` still moves `y` there, it is
moving it through some channel other than `d`:

```python
sp.zero_first_stage(df, y="y", endog="d", instrument="z",
                    zfs="is_desert", absorb=["county", "ym"], cluster="county")
```

The result reports the premise (is the first stage really zero there?), the
direct effect with an interval, the implied bias in the IV estimate, and the
van Kippersluis-Rietveld corrected estimate. Where no such subsample exists,
`sp.iv(method="plausibly_exog_ltz", ...)` puts a prior on the direct effect
instead.

## 8. Reading the output

```python
r = sp.ivreg('y ~ x + (d ~ z)', data=df)
r.params          # Series with coefficients
r.std_errors      # Series with SEs
r.diagnostics     # {'First-stage F (d)': 45.2, 'Hausman p': 0.03, ...}
r.tidy()          # Long-format table including intercept + endogenous + exog
r.glance()        # nobs, method, log_likelihood, first-stage F if computed
r.predict(new_df) # Out-of-sample prediction
```

## 9. Non-parametric IV (v1.2)

For a **continuous treatment** where the linear `D ~ Z` first stage is
too restrictive, v1.2 ships two non-parametric alternatives:

| Goal                                                    | Call                                                             |
|---------------------------------------------------------|------------------------------------------------------------------|
| Structural function `h*(d)` + **uniform** bootstrap CI  | `sp.kernel_iv(df, y, treat, instrument, n_boot=200)`             |
| LATE on the **maximal complier class** (continuous Z)   | `sp.continuous_iv_late(df, y, treat, instrument, n_quantiles=5)` |
| Triangular model: several endogenous regressors, partial effects, exogeneity test | `sp.npiv_cf(df, y, endog, instruments, exog=...)` |
| Sieve 2SLS under `E[u given z] = 0` only                | `sp.iv.npiv(y, d, z, data=df)`                                   |

`sp.kernel_iv` and `sp.npiv_cf` take several instruments and exogenous
regressors (`exog=`). See
[Kernel and semiparametric regression](kernel_and_semiparametric_regression.md)
for when the control function and the sieve estimators differ.

- `sp.kernel_iv` (Lob et al. 2025, arXiv:2511.21603) delivers a uniform
  confidence band over the whole `D`-grid, not just pointwise.
- `sp.continuous_iv_late` (Zeng et al. 2025, arXiv:2504.03063) identifies
  the LATE on the subpopulation most responsive to the instrument —
  the natural generalisation of Angrist-Imbens LATE beyond binary `Z`.

See [v1.2 frontier estimators](v1_2_frontier.md) for a detailed walkthrough.

## 10. Sanity checks across estimators (`sp.iv.iv_compare`)

Compare 2SLS to bias-corrected k-class and JIVE estimators in one call:

```python
table = sp.iv.iv_compare(
    "wage ~ (educ ~ nearc4 + nearc2) + exper + south",
    data=df,
    methods=("2sls", "liml", "fuller", "jive", "ujive"),
)
print(table)
sp.iv.plot.plot_iv_forest(table, reference=ols_estimate)
```

Wide divergence between LIML and 2SLS (especially with many instruments)
is a flag for many-weak-IV bias.

## 11. Modern reporting bundle (`sp.iv.iv_diag`)

The single highest-leverage IV addition in StatsPAI v1.14 is
`sp.iv.iv_diag` — a Python port of R `ivDiag`
[@lal2024much] that consolidates the post-2022
reporting standard into one call:

```python
r = sp.iv.iv_diag(
    df, y="wage", endog="educ",
    instruments=["nearc4", "nearc2"],
    exog=["exper", "south"],
    n_boot=1000,
    boot_methods=("pairs", "wild"),
    include_clr_ci=True,
    include_k_ci=True,
    ltz_gamma_sd=0.05,        # CHR (2012) plausibly-exogenous prior
    cluster="state",          # cluster-bootstrap + cluster-robust SE
    random_state=42,
)

print(r.summary())            # formatted text panel
r.to_frame()                  # tidy DataFrame, one row per CI method
r.plot("diagnostic")          # 2x2 panel: first-stage / AR / forest / leverage
r.plot("forest")              # forest plot of all CI methods
r.plot("weak_iv")             # AR / CLR / K / tF overlay
r.to_latex(caption="IV bundle", label="tab:iv")
r.to_excel("iv_bundle.xlsx")
r.to_word("iv_bundle.docx")
```

Without `cluster=`, the Anderson–Rubin, CLR and K tests of the bundle assume
homoskedastic errors by default, even though the standard error is robust.
Pass `test_vcov="vcov"` to make them use the variance named in `vcov`:

```python
r = sp.iv.iv_diag(df, y="wage", endog="educ", instruments=["nearc4", "nearc2"],
                  exog=["exper", "south"], include_clr_ci=True, n_boot=0,
                  test_vcov="vcov")   # HC1, like the standard error
r.test_vcov                           # which variance each statistic used
```

The robust Anderson–Rubin test is the one of R `ivDiag` and of Stata `regress,
vce(robust)` with `testparm`; the robust CLR and K sets are those of Stata
`weakiv, robust` (`vcov="HC0"`) and `robust small` (`vcov="HC1"`). The summary
and the last column of `to_frame()` name the variance behind every row.

What you get back:

| Block          | Statistic                                                   | Reference                                                                                |
| -------------- | ----------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Strength       | First-stage F, Olea–Pflueger effective F, KP rk LM/F        | [@olea2013robust; @kleibergen2006generalized]                                            |
| Inference      | 2SLS analytic SE, pairs / wild bootstrap                    | [@young2022consistency; @cameron2008bootstrap]                                           |
| Weak-IV-robust | AR set, optional CLR / K, tF-corrected CI                   | [@anderson1949estimation; @moreira2003conditional; @kleibergen2002pivotal; @lee2022valid]|
| Sensitivity    | Conley–Hansen–Rossi LTZ CI                                  | [@conley2012plausibly]                                                                   |
| Caveats        | TSLS-as-LATE warning when exog is present + endog is binary | [@blandhol2025tsls; @sloczynski2024should]                                               |
| Comparator     | OLS for OLS-vs-IV gap (informative, not causal)             | [@young2022consistency]                                                                  |

Why bundle? The post-2022 picture (Keane & Neal 2024
[@keane2024practical]; Lal et al. 2024 [@lal2024much]; Young 2022
[@young2022consistency]) is unanimous: a single F is not enough.
A modern IV report needs the **F + AR + tF + bootstrap + LTZ + (when
applicable) MTE caveat** stack. `iv_diag` produces all of that, and
`r.to_frame()` is already in publication-table shape.

## 12. Sanity checks

Every IV paper should include these:

```python
r = sp.ivreg('y ~ (d ~ z)', data=df)

# 1. First-stage strength
assert r.diagnostics['First-stage F (d)'] > 10

# 2. Reduced-form visualisation — does Z predict Y at all?
sp.regress('y ~ z', data=df).tidy()  # sign should match expected IV direction

# 3. Overidentification (if multiple Zs)
# The Sargan / Hansen J p-value must be > 0.05 (fail to reject exogeneity)

# 4. Compare OLS to IV — large divergence can indicate selection
ols = sp.regress('y ~ d', data=df)
iv = sp.ivreg('y ~ (d ~ z)', data=df)
print(f"OLS: {ols.params['d']:.3f}  IV: {iv.params['d']:.3f}")
```

<!-- AGENT-BLOCK-START: iv -->

## For Agents

**Pre-conditions**
- formula includes the (endog ~ instruments) parenthesised block
- at least as many instruments as endogenous regressors (order condition)
- instruments are not themselves endogenous in the outcome equation

**Identifying assumptions**
- Relevance: instruments predict the endogenous regressor (first-stage F ≥ 10 rule of thumb)
- Exclusion: instruments affect outcome only through the endogenous regressor
- Monotonicity (for LATE interpretation under heterogeneous effects)

**Failure modes → recovery**

| Symptom | Exception | Remedy | Try next |
| --- | --- | --- | --- |
| First-stage F < 10 (Stock-Yogo 5% bias) | `AssumptionWarning` | Use weak-IV-robust inference (Anderson-Rubin) or LIML. | `sp.anderson_rubin_ci` |
| Over-identification test rejects (sp.estat 'overid') | `AssumptionViolation` | At least one instrument is invalid; drop instruments or switch to just-identified LIML. | `sp.iv` |
| Hausman endogeneity test fails to reject | `AssumptionWarning` | OLS may be consistent and more efficient; report both. | `sp.regress` |
| Many instruments (≥ 10) cause many-IV bias | `NumericalInstability` | Use LIML or JIVE which are robust to many weak instruments. | `sp.iv` |

**Alternatives (ranked)**
- `sp.deepiv`
- `sp.bartik`
- `sp.proximal`
- `sp.regress`

**Typical minimum N**: 100

<!-- AGENT-BLOCK-END -->
