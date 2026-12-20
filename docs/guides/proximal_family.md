# Proximal causal inference — the full family

> **When you cannot observe the confounder**, Proximal Causal Inference (PCI) uses
> two *proxies* of the unobserved confounder to identify the ATE.  StatsPAI
> ships the base estimator, doubly robust estimators that add a treatment
> bridge, and variants for invalid proxies, for feedback between treatment
> and outcome, for shift policies, for a pair of negative controls and for
> short→long-term extrapolation.

This guide walks through the whole PCI family with a single running example
and tells you which variant to reach for in which situation.  Every function
below lives at top level: `sp.proximal`,
`sp.proximal_regression`, `sp.fortified_pci`, `sp.bidirectional_pci`, `sp.pci_mtp`, `sp.double_negative_control`,
`sp.proximal_surrogate_index`, `sp.select_pci_proxies`.

---

## The setup

You have outcome `Y`, treatment `D`, observed covariates `X`, and an
**unobserved** confounder `U`.  Back-door adjustment on `X` does not
identify the ATE because `U → D` and `U → Y` after conditioning on `X`.

Proximal identification (Miao-Geng-Tchetgen, 2018; Tchetgen et al., 2024)
works if you can find two proxies of `U`:

- **`Z`** (treatment-inducing confounding proxy) — depends on `U`, possibly
  on `D`; conditional on `(U, D, X)`, `Z` is independent of `Y`.
- **`W`** (outcome-inducing confounding proxy) — depends on `U`, possibly
  on `Y`; conditional on `(U, X)`, `W` is independent of `D`.

Plus: a *completeness* condition linking `(D, Z)` to `W` (roughly, `W`
carries enough information about `U` to predict it nonparametrically given
`(D, X)`).

Choosing proxies is the hard part — see `sp.select_pci_proxies` below.

---

## Canonical estimator: `sp.proximal`

Two-stage-least-squares on the outcome bridge.  Good default when bridges
are plausibly linear and you have one `Z` and one `W`.

```python
r = sp.proximal(
    data=df, y="Y", treat="D",
    proxy_z=["Z"], proxy_w=["W"],
    covariates=["X1", "X2"],
    bridge="linear",     # the only bridge implemented
    n_boot=500,
)
r.summary()
```

Reference: Miao, Geng, Tchetgen Tchetgen (2018), *Biometrika* 105(4); Cui,
Pu, Shi, Miao, Tchetgen Tchetgen (2024), *JASA* 119(546).

---

## Doubly robust: `sp.proximal_regression` (Cui et al., 2024)

`sp.proximal` is right when its outcome bridge `h(W, D, X)` is right. This
function adds a treatment bridge `q(Z, D, X)`, the proximal counterpart of an
inverse propensity weight, and is consistent when **either** bridge is right
[@cui2024semiparametric].

```python
r = sp.proximal_regression(
    data=df, y="Y", treat="D",      # D is 0/1
    z_proxy="Z", w_proxy="W",       # or two lists of the same length
    covariates=["X1", "X2"],
    by_arm="none",                  # separate slopes per arm, see below
)
r.summary()
r.detail["por"], r.detail["pipw"]   # outcome bridge only, treatment bridge only
```

The outcome bridge is linear. The treatment bridge is one plus an exponential
of a linear index. The standard error is the sandwich of all estimating
equations, so it includes the estimation of both bridges.

By default both bridges have common slopes in the two arms, as in the paper.
Set `by_arm="outcome"` when the effect varies with the confounder or with `X`,
and `"both"` when the treatment bridge may differ too. With the default
bridges the doubly robust estimate equals the one with the treatment bridge
alone. This is an algebraic identity.

A simulation with a true effect of 2 and 1,000 samples of 2,000 rows. OLS that
takes the proxies as controls has a bias of 0.37.

| Case | Outcome bridge only | Treatment bridge only | Doubly robust |
|---|---|---|---|
| Both bridges right | 0.00 | -0.01 | -0.01 |
| Outcome bridge wrong | 0.49 | 0.00 | 0.00 |
| Treatment bridge wrong (`by_arm="outcome"`) | -0.01 | 0.21 | -0.01 |

Entries are biases. The doubly robust intervals covered 94%, 92% and 95% of
the time.

---

## Some proxies may be invalid: `sp.fortified_pci` (Yu et al., 2025)

You have several candidate treatment proxies and suspect that some affect the
outcome directly. State how many are valid, not which ones
[@yu2025fortified].

```python
r = sp.fortified_pci(
    data=df, y="Y", treat="D",
    proxy_z=["Z1", "Z2", "Z3"],
    proxy_w=["W"],                  # all of these must be valid
    covariates=["X"],
    gamma=1,                        # at least one of Z1, Z2, Z3 is valid
)
r.detail                            # fPMR, fPOR, fPIPW
```

The estimator is consistent when one of two bridges is right, given that at
least `gamma` proxies are valid. `gamma` equal to the number of proxies trusts
them all, and is `sp.proximal_regression` when there are as many `W` as `Z`.
Smaller values learn only from how the proxies shift with the treatment, so
check `r.model_info["first_stage_F"]`.

**When the intervals are too short.** If the outcome bridge is wrong, the
estimate rests on the weights of the treatment bridge. These have long tails
when the proxies nearly determine the treatment. In the simulation design of
the paper, changed so that the outcome bridge is wrong, the 95% interval
covers about 90% of the time, with 3,000 rows and with 12,000. The bias is a
fifth of a standard deviation. With half the confounding in the treatment the
bias is nil and the coverage is 94%. The same applies to
`sp.proximal_regression`. Compare the effective sample sizes it reports with
the size of each arm.

---

## Treatment and outcome affect each other: `sp.bidirectional_pci` (Min et al., 2025)

Two continuous variables may each cause the other, and an unmeasured variable
affects both. With one proxy that acts on the first variable directly and one
that acts on the second, both effects can be estimated [@min2025regression].

```python
r = sp.bidirectional_pci(
    data=df, y="Y", treat="D",
    proxy_z=["Z"],                  # acts on D, and on Y only through D
    proxy_w=["W"],                  # acts on Y, and on D only through Y
    covariates=["V"],
)
r.detail                            # treat -> y and y -> treat
```

Identification needs a nonlinear relation between the proxies given the
covariates. With jointly normal variables nothing is identified. The function
reports a first-stage F for each direction and warns below 10. `r_w` and
`r_z` let the proxies have direct effects, as a sensitivity analysis.

Without feedback use `sp.proximal` or `sp.proximal_regression`. They need no
nonlinearity.

!!! warning "Changed in 1.61.0"
    These three functions carried the names of the papers and computed
    something else. `sp.fortified_pci` averaged `sp.proximal` with OLS,
    `sp.bidirectional_pci` averaged it with inverse propensity weighting, and
    both kept half of the confounding bias. `sp.proximal_regression` weighted
    by a propensity score and was not doubly robust. Estimates from earlier
    versions should be recomputed.

---

## PCI for modified treatment policies — `sp.pci_mtp` (Olivas-Martinez, Gilbert & Rotnitzky, 2025)

Suppose you do not want the ATE under a static "`D=1` vs `D=0`" contrast;
you want the effect of *shifting* the treatment distribution by some
amount `δ` — e.g., "raise the dose by 10% for everyone."  PCI-MTP
identifies that **modified treatment policy** effect under the same two-
proxy structure as base PCI.

```python
r = sp.pci_mtp(
    data=df, y="Y", treat="dose",
    proxy_z=["Z"], proxy_w=["W"],
    delta=0.10,                     # ← shift treatment by +10%
    covariates=["X1", "X2"],
)
```

**Why it matters**: in dose-response or continuous-treatment settings, the
"contrast between fixed levels" estimand is often uninteresting.  MTP
answers the policy-relevant question "what happens if we nudge treatment
a bit?" under unobserved confounding.

Citation: Olivas-Martinez, Gilbert & Rotnitzky (2025), arXiv:2512.12038.

---

## Double negative controls — `sp.double_negative_control`

A simpler PCI special case used in epidemiology: one *negative control
exposure* (NCE, a treatment-like variable we know cannot affect `Y`) plus
one *negative control outcome* (NCO, an outcome-like variable we know
cannot be affected by `D`).  These together identify the treatment effect
under additive structural assumptions.

```python
r = sp.double_negative_control(
    data=df, y="Y", treat="D",
    nce="prior_dental_visits",       # placebo treatment
    nco="baseline_weight",           # placebo outcome
    covariates=["age", "sex"],
)
```

**Use case**: lower-tech than full PCI — good for initial analyses when
you have only one of each type of proxy.  References:
`sp.negative_control_outcome` and `sp.negative_control_exposure` for the
single-control versions.

---

## Long-term surrogate + PCI — `sp.proximal_surrogate_index` (Imbens-Kallus-Mao-Wang, 2025)

You ran a randomised experiment for 3 months but care about the 2-year
outcome.  The classical solution (Athey-Chetty-Imbens-Kang, NBER WP 26463,
2019 surrogate index) needs the surrogates to fully mediate the long-term
effect — a strong assumption.  Imbens, Kallus, Mao & Wang show that
combining the surrogate index with a PCI
layer on the **observational** data lets you drop the full-mediation
requirement: short-term surrogates play the role of `W`, observational
proxies play the role of `Z`, and the two together identify the long-term
ATE.

```python
r = sp.proximal_surrogate_index(
    experimental=df_exp,           # short-term RCT
    observational=df_obs,          # long-follow-up observational cohort
    treatment="feature_flag",
    surrogates=["dau_90d", "retention_90d"],   # → W
    proxies=["pre_dau", "pre_purchase"],        # → Z
    long_term_outcome="revenue_24mo",
    covariates=["country", "cohort"],
)
```

The `surrogate_pci` comparison in `sp.bridge` is a different calculation. It
fits two linear surrogate regressions and solves no bridge function. See
[Bridging theorems](bridging_theorems.md).

Citation: Imbens, Kallus, Mao & Wang (2025). "Long-term Causal Inference
Under Persistent Confounding via Data Combination." *Journal of the Royal
Statistical Society Series B* 87(2), 362-388. arXiv:2202.07234.

---

## Picking the proxies: `sp.select_pci_proxies`

When you have a list of *candidate* proxy variables, this helper scores
each on two PCI-relevant axes:

1. **`Z` score** — how strongly is the candidate predicted by `D` after
   partialling out `X`?  (Want this high for a good `Z`.)
2. **`W` score** — how strongly does the candidate predict `Y` after
   partialling out `D, X`?  (Want this high for a good `W`.)

It returns a ranked table of candidates so you can choose the top-scorers
for each role.

```python
ranks = sp.select_pci_proxies(
    data=df, y="Y", treat="D",
    candidates=["V1", "V2", "V3", "V4", "V5"],
    covariates=["X1", "X2"],
    top_k=2,
)
print(ranks.z_table)   # best Z candidates
print(ranks.w_table)   # best W candidates
```

---

## When to use which — decision guide

```
Got exactly one Z and one W, bridges look roughly linear
  → sp.proximal (default)

Binary treatment, unsure about the outcome bridge
  → sp.proximal_regression (right if either bridge is)

Several candidate treatment proxies, some may be invalid
  → sp.fortified_pci(gamma=number you trust)

Treatment and outcome may affect each other (both continuous)
  → sp.bidirectional_pci

Continuous treatment / want "shift policy" effect
  → sp.pci_mtp(delta=...)

Only have a negative control exposure + negative control outcome
  → sp.double_negative_control

Want long-term effect from short-term experiment
  → sp.proximal_surrogate_index

Have a pile of candidate proxies, not sure which to use
  → sp.select_pci_proxies first, then the above
```

---

## Diagnostics every PCI analysis should report

1. **Bridge completeness**: can `Z` predict `W`? (If not, identification
   fails.)  Run
   `sp.regress("W ~ Z + D + X", data=df)` and check the F-stat.
2. **Proxy independence**: `Z ⊥ Y | D, U, X`.  You cannot test this
   directly (because `U` is unobserved), but you can test the weaker
   `Z ⊥ Y | D, X` and interpret a non-zero coefficient as suggestive of
   `U`-mediated dependence.
3. **Bridge stability**: compare `detail["por"]` and `detail["pipw"]` of
   `sp.proximal_regression`, and rerun with `by_arm="outcome"`. The two rest
   on different bridges, so a gap that is large for their standard errors
   suggests that one of them is misspecified.
4. **Sensitivity via `sp.bridge(kind="cb_ipw", ...)`** on the `(D, X)` pair —
   if the back-door-on-`X`-only estimate equals the PCI estimate, your
   unobserved confounder might not be doing much work in this sample.

---

*This guide is current for StatsPAI ≥ 1.5.0.  All functions are stable
and registered in `sp.list_functions()`.*

<!-- AGENT-BLOCK-START: proximal -->

## For Agents

**Pre-conditions**
- at least one treatment-side proxy Z (independent of outcome given U, X)
- at least one outcome-side proxy W (independent of treatment given U, X)
- proxy_z and proxy_w measure the same unmeasured confounder U from different angles
- n ≥ 1000 — 2SLS on proxies is noisy

**Identifying assumptions**
- Existence of an outcome bridge function h(w, a, x) that recovers E[Y(a) | U, X]
- Z and W are conditionally independent given U and (A, X)
- Z ⊥ Y | U, A, X (exclusion on Z)
- W ⊥ A | U, X (exclusion on W)
- Z is relevant for W given A, X (bridge first stage)

**Failure modes → recovery**

| Symptom | Exception | Remedy | Try next |
| --- | --- | --- | --- |
| First-stage (Z → W) too weak | `statspai.AssumptionWarning` | Try richer Z or more proxies; without first-stage strength the bridge is underidentified. | `sp.iv` |
| Proxies collapse to nearly-constant | `statspai.DataInsufficient` | Proxy variation insufficient — redesign measurement or fall back to sensitivity (sp.sensemakr). | `sp.sensemakr` |
| Estimate highly sensitive to bridge specification | `statspai.AssumptionWarning` | Report multiple bridge families; compare with sp.negative_control_outcome / _exposure. | `sp.negative_control_outcome` |

**Alternatives (ranked)**
- `sp.negative_control_outcome`
- `sp.negative_control_exposure`
- `sp.double_negative_control`
- `sp.iv`
- `sp.sensemakr`

**Typical minimum N**: 1000

<!-- AGENT-BLOCK-END -->
