# Bridging theorems — when two methods target the same estimand

> **Six pairs of estimators that aim at the same quantity under different
> assumptions.** Running both and comparing them is a check on the
> assumptions.

`sp.bridge` runs simple linear versions of each pair. They were written for
the comparison and are not the estimators of the papers cited below, which
supplied the idea.

A bridging theorem takes two popular causal-inference methods and shows
that — when their identifying assumptions hold — they target the *same*
estimand. Empirically they should give numerically close point
estimates.  Disagreement is then a signal that at least one of the two
assumptions fails in your data.

This is the spiritual descendant of the classic "OLS = IV under no
endogeneity" sanity check, but lifted to the 2020s frontier of DiD,
synthetic controls, welfare maximisation, covariate balancing, and
proximal/surrogate long-term effects.

`sp.bridge(kind=..., **kwargs)` is the unified dispatcher. It runs both
paths, computes an agreement test on the difference, and returns a
precision-weighted average of the two. **The average is not doubly
robust.** If only one path is right, the average inherits the error of the
other in proportion to its weight.

---

## The six bridges

| `kind`          | Theorem                                           | Reference                                                       |
|-----------------|---------------------------------------------------|-----------------------------------------------------------------|
| `did_sc`        | DiD ≡ Synthetic Control                           | Sun, Xie & Zhang, arXiv:2503.11375 (2025)                       |
| `ewm_cate`      | EWM ≡ CATE-max policy                             | Kato, arXiv:2510.26723 (2025)                                   |
| `cb_ipw`        | Covariate Balancing ≡ IPW ≡ DR                    | Słoczyński, Uysal & Wooldridge, arXiv:2310.18563 (2023)         |
| `kink_rdd`      | Bunching ≡ Kink RDD first-order expansion         | Lu, Wang & Xie, arXiv:2404.09117 (2024)                         |
| `dr_calib`      | Doubly-robust ≡ outcome + Riesz joint calibration | van der Laan, Luedtke & Carone, arXiv:2411.02771 (2024)         |
| `surrogate_pci` | Long-term Surrogate Index ≡ PCI                   | Imbens, Kallus, Mao & Wang, JRSS-B 87(2) 2025; arXiv:2202.07234 |

Each bridge is importable at top level as `sp.bridge(kind="..." ...)` or
via the per-module function in `statspai.bridge.*`.

---

## How to read a `BridgeResult`

```python
>>> r = sp.bridge(kind="cb_ipw", data=df, y="y", treat="d",
...               covariates=["x1", "x2", "x3"])
>>> r.summary()
```

The key fields:

- `estimate_a`, `estimate_b` — the two path point estimates.
- `se_a`, `se_b` — their standard errors.
- `ci_a`, `ci_b`, `ci_diff`, `ci_dr` — normal intervals at `1 - alpha`.
- `diff`, `diff_se`, `diff_p` — difference and formal test
  `H0: estimate_a - estimate_b = 0`.
- `estimate_dr`, `se_dr` — precision-weighted average of the two paths.
  The name is historical. Its standard error treats the paths as
  independent, although they use the same rows.
- `agreement` — whether `diff_p > alpha`. Every bridge takes `alpha`
  (default 0.05).
- `path_a_name` / `path_b_name` — human-readable method names.
- `reference` — the citation for this bridge.

If a path cannot be computed, the call fails and says why. It never reports
one path twice. `cb_ipw` is the exception: it warns and leaves the failed path
as `NaN`, with no agreement test.

**Rule of thumb**: if `diff_p < 0.05`, at least one identifying
assumption is doubtful. Inspect the detail dict (`r.detail`) before
trusting either path. A large `diff_p` is weak evidence. The test can miss
a real difference when the standard errors are large, and both paths can be
wrong together. Report the path whose assumptions you can defend.

---

## 1. DiD and synthetic control

The result: whenever (a) the classical DiD parallel-trends assumption
*or* (b) unit-level synthetic-control weights identify the ATT, then
*both* methods recover the same quantity. The intuition is that the
DiD-weighted counterfactual is one specific convex combination of
control units (equal weights), and SC is another; any convex
combination is admissible.

```python
r = sp.bridge(
    kind="did_sc", data=df,
    y="gdp", unit="state", time="year",
    treated_unit="CA", treatment_time=1989,
)
print(f"DiD path   : {r.estimate_a:.3f} ± {r.se_a:.3f}")
print(f"SC path    : {r.estimate_b:.3f} ± {r.se_b:.3f}")
print(f"Agreement p: {r.diff_p:.3f}")
print(f"Average    : {r.estimate_dr:.3f}")
```

Both standard errors come from placebos. Each control unit in turn takes the
place of the treated one, and the spread of the resulting estimates is the
standard error. At least three control units are needed.

**When to use**: You have one treated unit
adopted at a known time, and you want to hedge between
"pre-trends look parallel" and "my donor pool supports a good match."
For several treated units run `sp.sdid` twice, with `method="did"` and
`method="sc"`, and pass the list as `treated_unit`.

**What disagreement tells you**: At least one of (parallel trends,
donor-pool matching) is violated. Inspect the SC weights (`r.detail`)
and the DiD residuals for a pre-trends placebo.

---

## 2. EWM and CATE — after Kato (2025)

Empirical Welfare Maximisation (the Kitagawa-Tetenov IPW welfare)
and policy optimisation via CATE-plug-in identify the same optimal
policy value under overlap + correct outcome/propensity modelling.

```python
r = sp.bridge(
    kind="ewm_cate", data=df,
    y="y", treat="d",
    covariates=["x1", "x2", "x3"],
)
```

**When to use**: You want to learn a treatment-assignment rule, not
just an ATE. Running both paths tells you whether your nuisance
models are internally consistent.

---

## 3. Covariate balancing and IPW — after Słoczyński, Uysal & Wooldridge (2023)

Under appropriate constraint choices, covariate balancing weights,
straight inverse-propensity weights, and augmented-IPW (doubly-robust)
all deliver the *same* point estimate of the ATE. What differs is
finite-sample efficiency and sensitivity to model misspecification.

```python
r = sp.bridge(
    kind="cb_ipw", data=df,
    y="y", treat="d",
    covariates=["x1", "x2", "x3"],
)
```

**Empirical check**: On a 400-obs synthetic DGP with true ATE = 1.5,
`cb_ipw` recovers 1.51 / 1.46 on the two paths with average 1.48 — the
two estimators agree within one SE.

---

## 4. Bunching and kink RD — after Lu, Wang & Xie (2024)

Saez (2010) showed that observed bunching at a kink point identifies
the behavioural elasticity. Lu-Wang-Xie prove that under standard
smoothness conditions the Saez bunching estimator is numerically equal
to the first-order expansion of a Kink-RDD slope-change estimator.
Running both tells you whether the identifying first-order conditions
are binding in your data.

```python
r = sp.bridge(
    kind="kink_rdd", data=df,
    y="hours_worked", running="taxable_income", cutoff=60_000,
    polynomial=2,
)
```

The slopes are local linear fits with a triangular kernel on each side and
HC1 standard errors.

**Disagreement interpretation**: Large gap between `estimate_a` (kink
slope change) and `estimate_b` (bunching mass) means either the kink
is sharper than a first-order expansion captures (need higher-order
correction) or the bunching density is distorted by optimisation
frictions (anti-bunching, notches, etc.).

---

## 5. AIPW and calibrated AIPW — after van der Laan, Luedtke & Carone (2024)

AIPW is consistent when either the outcome regression or the propensity score
is right, but the usual confidence interval needs both to converge fast
enough. Van der Laan, Luedtke and Carone show that calibrating cross-fitted
nuisances by isotonic regression keeps the interval valid when only one of
them does.

```python
r = sp.bridge(
    kind="dr_calib", data=df,
    y="y", treat="d",
    covariates=["x1", "x2", "x3"],
)
```

The bridge compares plain AIPW with AIPW after an isotonic step. The
nuisances are a linear and a logistic regression without cross-fitting, so
this is a diagnostic and not their estimator. A gap between the paths says
that the propensity or the outcome fit is miscalibrated.

---

## 6. Surrogate index and two-arm regression — after Imbens, Kallus, Mao & Wang (2025)

Surrogate indices (Athey-Chetty-Imbens-Kang, NBER WP 26463, 2019) use
short-term measurements as proxies for long-term outcomes. Imbens, Kallus,
Mao and Wang use short-term outcomes as proxies for a persistent unobserved
confounder when experimental and observational data are combined.

```python
r = sp.bridge(
    kind="surrogate_pci", data=df,
    long_term="revenue_24mo", short_term=["dau_90d", "retention_90d"],
    treat="feature_flag", covariates=["pre_dau", "pre_purch"],
)
```

Path A fits the long-term outcome on the surrogates and covariates among the
controls and predicts for the treated. Path B fits the same regression in
each arm. Neither path solves a confounding bridge function, so neither
corrects for an unobserved confounder. `sp.proximal_surrogate_index` does
that with a linear bridge.

---

## When to reach for bridges

1. **Before a PhD/prof audience**, to hedge across identification
   frameworks — "we report path A; path B, under different assumptions,
   agrees."
2. **In a policy report**, to show the answer is robust to methodology
   choice.
3. **In internal A/B-testing tools**, to catch nuisance-model
   misspecification via cross-path disagreement.
4. **In replication studies**, to stress-test a prior paper's single
   path against an alternative.

Every bridge is wired into `sp.list_functions()`, so LLM agents can
discover them by searching e.g. "doubly robust", "synthetic control",
or "surrogate" — the tags in each spec make the cross-references
explicit.

```python
sp.search_functions("bridge")   # all six + the dispatcher
sp.describe_function("bridge")  # curated JSON schema
```

---

*This guide corresponds to v1.3+ of StatsPAI; the bridge module
`statspai.bridge` is stable and will not see breaking API changes in
1.x.*
