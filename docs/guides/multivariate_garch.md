# Multivariate volatility models

`sp.mgarch` fits the conditional covariance matrices `H_t` of several return
series. One call covers the models of Stata's `mgarch`, of R's `rmgarch` and
of Tsay's `MTS`; the result has the same methods whichever model was used.

```python
import statspai as sp

res = sp.mgarch(returns, y=["us", "uk", "jp"], model="dcc")
res.summary()
res.correlation_path("us", "uk")          # one correlation over time
res.forecast(horizon=10)                  # H_{T+1} .. H_{T+10}
res.value_at_risk([0.4, 0.3, 0.3], alpha=0.01)
res.diagnostic_tests(lags=10)             # what is left in the residuals
```

## Which model

| `model=` | What moves | Stata | R |
| --- | --- | --- | --- |
| `"ccc"` | variances; correlations constant | `mgarch ccc` | |
| `"dcc"` | variances and correlations, two correlation parameters | `mgarch dcc` | `rmgarch::dccfit` |
| `"vcc"` | the same, driven by a local correlation | `mgarch vcc` | `MTS::dccFit(type = "TseTsui")` |
| `"dvech"` | each element of `H_t` by its own GARCH equation | `mgarch dvech` | |
| `"bekk"` | shocks and variances spill over between series | | `mgarchBEKK` |
| `"ewma"` | RiskMetrics, one decay parameter | | `MTS::EWMAvol` |
| `"cholesky"` | regressions on the earlier series | | `MTS::MCholV` |
| `"gogarch"` | independent factors, constant loadings | | `rmgarch::gogarchfit` |
| `"copula"` | GARCH margins, time-varying copula | | `rmgarch::cgarchfit`, `MTS::mtCopula` |

With many series use `model="dcc", estimation="two_step"`: the univariate
models are fitted one at a time and only two parameters are left for the
correlations. For volatility spillovers between two or three series use
`"bekk"`; `A[us,uk]` is the effect of a US shock on the UK.

## Standard errors

- One-step models report the inverse observed information, as Stata does.
  `vce="robust"` is the sandwich for returns that are not normal, and
  `ssc="stata"` adds Stata's `T / (T - 1)`.
- Two-step models stack the equations of both steps, so the uncertainty of the
  univariate fits is carried into the correlation parameters. In simulations
  (two series, `a = 0.06`, `b = 0.90`) 95% intervals for `a` and `b` covered the
  truth in 87% to 89% of the samples with 1,500 dates and in 92% with 6,000;
  intervals for the variance parameters were close to 95% in both. Read `a` and
  `b` from short samples with that in mind.
- An estimate on the edge of the parameter space (`a = 0`, a singular BEKK
  constant) gets no standard error, and a warning names it.

## Matching other software

- Stata: the defaults. `lambda1` is `a`, `lambda2` is `b`. Stata's multi-step
  `predict, dynamic()` replaces future squared shocks by their sample average;
  `res.forecast` gives conditional expectations. The two agree one step ahead.
- rmgarch: `estimation="two_step", presample="rugarch"`. The standard errors
  that rmgarch prints can differ by up to 10%, because its Hessian uses one
  coarse difference step.

## Volatility impulse responses

For the models that are linear in past cross products (`"bekk"`, `"dvech"`,
`"ewma"`, `"gogarch"`) the response of `H_t` to a shock has a closed form:

```python
bekk = sp.mgarch(returns, y=["us", "uk"], model="bekk")
bekk.volatility_irf([2.0, 0.0], horizon=20)          # a given shock
bekk.volatility_irf(date="2008-10-10", horizon=20)   # the shock of one date
```

## Common volatility

`sp.common_volatility` orders linear combinations of the series by how strongly
their variance moves. A combination whose component shows no ARCH effects is a
portfolio with constant risk.

## Options of the univariate model

`sp.garch` takes the same kind of options for one series:

```python
sp.garch("ret", data=df, variance_exog="vix")            # Stata arch, het(vix)
sp.garch("ret", data=df, variance_exog="vix",
         variance_form="additive", presample="rugarch")  # rugarch external.regressors
sp.garch("ret", data=df, p=0, q=3, presample="conditional",
         linear_constraints=["alpha[2] = 2/3 * alpha[1]",
                             "alpha[3] = 1/3 * alpha[1]"])
sp.garch("ret", data=df, dist="t_scale")                 # t with nu <= 2 allowed
sp.garch("ret", data=df, model="egarch")
```

In an EGARCH model the variance depends on `|z|`, whose slope jumps at zero. A
numerical second derivative that steps across the jump can make the standard
error of the mean several times too small or too large. `sp.garch` checks for
this and then holds the signs of the shocks fixed (`hessian="auto"`, the
default); `hessian="numeric"` is the plain numerical matrix, as in Stata.
