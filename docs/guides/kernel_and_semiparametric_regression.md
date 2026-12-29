# Kernel, semiparametric and shape-constrained regression

This guide covers the regressions in which some or all of the functional form is
left open, the tests that tell you whether you need them, and their versions for
endogenous regressors and panel data. The kernel estimators behind them
(`sp.npregress`, `sp.npdensity`, `sp.npcdensity`) are described in their own help
pages.

```python
import numpy as np
import pandas as pd
import statspai as sp

rng = np.random.default_rng(1)
n = 300
df = pd.DataFrame(
    {
        "educ": rng.normal(size=n),
        "female": rng.integers(0, 2, n).astype(float),
        "exper": rng.uniform(0, 3, n),
    }
)
df["lwage"] = (
    0.5 * df.educ
    - 0.3 * df.female
    + np.sin(1.5 * df.exper)
    + 0.3 * rng.normal(size=n)
)
```

## Do you need one? Test the parametric model first

```python
t = sp.npspec_test(
    df, "lwage ~ educ + female + exper", x=["educ", "female", "exper"],
    unordered=["female"], bandwidth="rot", n_boot=199,
)
t.pvalue      # small: the linear model misses something

h = sp.nphet_test(df, "lwage", ["educ", "exper"], bandwidth="rot", n_boot=199)
h.pvalue      # homoskedasticity
```

| Question | Function | R / Stata |
| --- | --- | --- |
| Is this parametric or semiparametric model adequate? | `sp.npspec_test` | `np::npcmstest` |
| Does this regressor matter, in any form? | `sp.npsig_test` | `np::npsigtest` |
| Are the errors homoskedastic? | `sp.nphet_test` | |
| Do two samples have the same density? | `sp.npdeneq_test` | `np::npdeneqtest` |
| Does the density belong to a family? | `sp.npdens_test` | |
| Are two variables independent? | `sp.npindep_test` | `np::npdeptest` |
| Is the density symmetric? | `sp.npsym_test` | `np::npsymtest` |
| How many modes does it have? | `sp.silverman_test` | `multimode::modetest` |

All p-values come from a bootstrap or a permutation. The normal approximation is
reported next to it (`pvalue_asymptotic`) and is poor: with 80 observations the
Li-Wang test rejected a true model 1% of the time at a nominal 5%, against 7%
with the bootstrap.

## Which semiparametric model?

| Model | Function | Use it when |
| --- | --- | --- |
| `y = x'b + g(z)` | `sp.semipar` | one or two controls have an unknown form and `b` is the target |
| `E[y given x] = G(x'b)` | `sp.single_index` | the link is unknown; `method="klein-spady"` for a binary outcome |
| `y = f1(x1) + ... + fq(xq)` | `sp.npadditive` | several smooth effects without interactions |
| `y = a(z) + x'b(z)` | `sp.smooth_coef` | the effect of `x` changes smoothly with `z` |

```python
m = sp.semipar(df, "lwage", ["educ", "female"], "exper")
m.params                # the true values are 0.5 and -0.3
m.curve().head()        # g(exper) with pointwise limits

# The fitted model can be the null hypothesis of the specification test
sp.npspec_test(
    df, m, x=["educ", "female", "exper"], unordered=["female"],
    bandwidth="rot", n_boot=99,
).pvalue
```

`sp.semipar(..., bandwidth="stata")` reproduces the SSC command `semipar`.
`sp.single_index` at the bandwidth of the SSC command `sls` gives its estimates.

`sp.single_index(..., method="klein-spady")` maximises a likelihood with many
local maxima. The default takes the best of a few local searches;
`search="global"` looks for the highest maximum. In samples of a few hundred
rows the highest one is often at a very small bandwidth, where the estimates
follow the noise and the standard errors are far too short: with three
regressors and 150 rows the 95% intervals covered 47% after the global search
and 70% after the default one. The function warns when the bandwidth is below
half the rule of thumb and names the wider bandwidth to compare with.

Intervals of kernel estimates are centred on the smoothed curve and ignore its
bias. With a cross-validated bandwidth their coverage is a little below nominal.
Use a smaller bandwidth than the cross-validated one when the interval itself is
the object of interest.

## Shape constraints

```python
df["cost"] = np.sqrt(df.exper) + 0.2 * rng.normal(size=n)
s = sp.npshape(df, "cost", "exper", ["increasing", "concave"], bandwidth=0.25,
               n_boot=99)
s.n_violated       # constraints broken by the unconstrained estimate
s.pvalue           # test of the constraints

sp.isotonic(df, "cost", "exper").steps.head()   # monotone step function
```

`sp.npshape` moves the weights of the observations as little as possible until
the constraints hold. `sp.isotonic` is the classical monotone fit, without
smoothing.

## Endogenous regressors

Two sets of assumptions lead to two estimators, and they can disagree.

* `sp.iv.npiv` only uses `E[u | z] = 0`. It is a sieve two-stage least squares
  regression. The problem is ill-posed: use few terms.
* `sp.npiv_cf` assumes a triangular model, `d = m(z, x) + v` with
  `E[u | z, x, v] = E[u | v]`. It adds a smooth function of the first-stage
  residual as a control, and tests exogeneity. `sp.kernel_iv` uses the same
  assumption for one endogenous regressor and returns a uniform band.

```python
z, v = rng.normal(size=(2, 500))
iv = pd.DataFrame({"d": z + v, "z": z, "w": rng.normal(size=500)})
iv["y"] = np.sin(iv.d) + 0.5 * iv.w + 0.8 * v + 0.2 * rng.normal(size=500)

r = sp.npiv_cf(iv, "y", "d", "z", exog="w")
r.exogeneity["pvalue"]          # d is endogenous
k = sp.kernel_iv(iv, "y", "d", "z", exog="w", n_boot=200)
k.exog_coefficients             # the true coefficient is 0.5
```

## Panel data

```python
i = np.repeat(np.arange(60), 4)
a = rng.normal(size=60)[i]
p = pd.DataFrame({"i": i, "x": 0.7 * a + rng.normal(size=240)})
p["y"] = np.sin(p.x) + a + 0.3 * rng.normal(size=240)

fe = sp.nppanel(p, "y", "x", id="i", method="fe", bandwidth=0.5)
fe.tidy()
fe.hausman(n_boot=99).pvalue      # random against fixed effects
```

`method="re"` (Lin and Carroll) and `"wang"` assume that the effects are
unrelated to the regressors. `"fe"` (Henderson, Carroll and Li) and `"profile"`
do not. Memory grows with the square of the number of rows.

## References

Full references are in `paper.bib` under the keys `li1998simple`,
`racine1997consistent`, `robinson1988root`, `ichimura1993semiparametric`,
`klein1993efficient`, `li2002semiparametric`, `du2013nonparametric`,
`newey1999nonparametric`, `su2008local`, `lin2000nonparametric` and
`henderson2008nonparametric`.
