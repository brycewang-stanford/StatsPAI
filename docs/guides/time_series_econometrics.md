# Time series econometrics: from the correlogram to the Kalman filter

This guide follows the order of a graduate time-series course (the chapter
numbers are those of Neusser, *Time Series Econometrics*, Springer 2016)
and names the `sp` call for each step. Every function here has a reference
check against R or Stata on committed data; the table at the end says
which.

```python
import numpy as np
import pandas as pd
import statspai as sp
```

## One series

### Autocorrelation and the long-run variance (chapters 4 and 5)

```python
sp.corrgram(df, "growth", lags=12)        # ACF, PACF, Ljung-Box Q
sp.ljungbox(df["growth"], lags=[4, 8])    # portmanteau test alone
sp.lrvar(df, "growth")                    # sum of all autocovariances
```

The variance of a sample mean of an autocorrelated series is the long-run
variance divided by `T`, not the variance divided by `T`. `sp.lrvar` returns
both, with the kernel and the bandwidth it used. The default is the
Bartlett kernel with Andrews' data-driven bandwidth.
`kernel="qs", prewhite=1` is the choice of the `sandwich` package in R.

```python
fit = sp.arima(df["growth"], order=(1, 0, 3))
fit.summary()
fit.forecast(8)
sp.arima(df["growth"], auto=True, stepwise=False)   # search over orders
```

Likelihoods of mixed ARMA models have several maxima. When two orders give
nearly the same fit, prefer the smaller one, and do not read much into the
coefficients of a model whose AR and MA roots nearly cancel.

```python
sp.arima(df["growth"], order=(1, 0, 1), method="css")        # R arima(method="CSS")
sp.arima(df["growth"], order=(1, 0, 1), method="condition")  # Stata arima, condition
fit.predict(dynamic=100)       # Stata predict, dynamic(); also t0=, structural=
sp.arfima(df["growth"], ar=1)  # Stata arfima; method="whittle" for Whittle
sp.gph(df, "growth")           # log-periodogram estimate of d (fracdiff::fdGPH)
sp.ar_yw(df, "growth")         # R ar.yw
sp.ucm(df["lgdp"], model="lltrend", seasonal=4)   # Stata ucm
```

The default fit is exact maximum likelihood; `method="css"` conditions on
the first observations instead and gives a different likelihood. After
differencing, `predict(dynamic=)` reports the MSE of the level, where
Stata reports that of the differenced series.

### The frequency domain and filters (chapter 6)

```python
spec = sp.periodogram(df, "growth", method="smoothed", spans=[5, 5])
spec.table.head()          # freq, cycle_length, spectrum, lower, upper
spec.plot()
sp.periodogram(df, "growth", method="ar")           # AR spectral estimate
sp.cumulative_periodogram_test(df, "resid")         # Bartlett's white-noise test
sp.periodogram(df, "growth", method="smoothed", spans=4, kernel="daniell")
cs = sp.cross_spectrum(df, x="growth", y="infl", spans=[3, 3])  # coherence, phase
```

The raw periodogram (`method="raw"`) is not a consistent estimate of the
spectral density at any single frequency. Smooth it, or fit the AR
spectrum.

```python
hp = sp.tsfilter(df, "lgdp", method="hp", smooth=1600)
bk = sp.tsfilter(df, "lgdp", method="bk", low=6, high=32, K=12)
hp.trend, hp.cycle
hp.gain(np.linspace(0, np.pi, 200))    # what the filter does to each frequency
```

`method=` also takes `"cf"` (Christiano-Fitzgerald), `"bw"` (Butterworth)
and `"hamilton"` (the regression of `y[t + h]` on `p` lags).
`sp.tsfilter(df, "lgdp", one_sided=True)` is the real-time HP trend, which
uses data up to each date only and is the one to use when the cycle feeds
a forecast or a policy rule. Three
cautions. The HP filter applied to data that are not seasonally adjusted
leaves the seasonal component in the cycle. The HP filter is two-sided, so
the last few cycle values are revised when new data arrive. And any of
these filters will produce a smooth "cycle" from a random walk; the gain
function shows which frequencies it lets through, not whether the data
have power there.

### Trends, unit roots and breaks (chapter 7)

```python
sp.unitroot(df, "lgdp", test="adf", trend="ct")     # also "pp", "kpss", "dfgls"
sp.unitroot(df, "lgdp", test="dfgls", lags="maic")  # Stata dfgls lag choice; "sic", "seqt"
sp.keenan_test(df["growth"]); sp.tsay_test(df["growth"])   # linearity (R TSA)
sp.zivot_andrews(df, "lgdp", model="both", lags=2)  # one break, date unknown
bn = sp.beveridge_nelson("lgdp", data=df)            # AR(p) by OLS
sp.beveridge_nelson("lgdp", data=df, order=(1, 1))  # ARMA by exact ML
bn.trend, bn.cycle, bn.long_run_multiplier
```

A break in the level or the slope of a trend looks like a unit root to a
test that does not allow for it. `sp.zivot_andrews` picks the break date
least favourable to the unit root and uses critical values that account
for the search. A rejection supports "stationary around a trend that
breaks once"; it does not date the break with any stated precision.

The Beveridge-Nelson trend is the long-horizon forecast of the series. Its
cycle depends on the AR order of the differenced series, sometimes a lot;
look at two or three orders before interpreting it.

### Volatility (chapter 8)

```python
sp.estat(ols_fit, "archlm", lags=5)                 # ARCH LM test
fit = sp.garch("ret", data=df, p=1, q=1, ar=1, dist="t")
fit.summary()
fit.forecast(10)           # conditional variance path
fit.value_at_risk(0.01)    # 1% quantile of the next observation
```

`p` counts lagged variances and `q` lagged squared innovations. `ar=`
adds autoregressive terms to the mean and `dist="t"` estimates the degrees
of freedom of a Student t innovation.

```python
sp.garch("ret", data=df, model="gjr")       # threshold GARCH
sp.garch("ret", data=df, model="egarch")    # exponential GARCH
```

`in_mean=True` puts the conditional variance in the mean (a risk premium)
and works with every model; `in_mean="sd"` uses the standard deviation
and `in_mean_lags=[0, 1]` adds a lag.

Both asymmetric models let bad news move the variance by more than good news. In the
threshold model `gamma > 0` is that leverage effect; in EGARCH it is
`theta < 0`. Stata's `tarch` coefficient has the opposite sign of `gamma`
because Stata attaches it to positive shocks. A coefficient estimated at zero is
on the boundary of the parameter space, where the usual standard errors do
not apply; the fit warns, and the lower-order model is the one to report.

```python
sp.garch("ret", data=df, ar=1, ma=1)                     # Stata arch, ar(1) ma(1)
sp.garch("ret", data=df, model="igarch")                 # alpha + beta = 1
sp.garch("ret", data=df, model="igarch", mean=False,
         fixed={"omega": 0})                             # RiskMetrics (Tsay's RMfit)
sp.garch("ret", data=df, model="aparch", dist="skewt")   # rugarch apARCH, sstd
sp.acd(durations, order=(1, 1), dist="weibull")          # conditional durations
```

`model="tgarch"` is Zakoian's threshold model on the standard deviation
and `"ngarch"` Engle and Ng's; both are checked against fGarch, APARCH
against rugarch. Stata's own `arch, aparch` is not a reference: its
reported likelihood does not equal the sum over its predicted variances.

For the distribution of returns itself, `statspai.risk` has
`sp.value_at_risk(x, alpha=0.05, method="historical")` (also `"normal"`,
`"t"`, `"sstd"`, `"ged"`, `"gpd"` ...), `sp.fit_distribution`,
`sp.sample_quantile(x, probs, type=)` (R's nine types; type 2 is Stata
`_pctile`), `sp.hill`, `sp.gpd_fit`, `sp.gev_fit` and
`sp.extremal_index`. The full guide to these is
[Risk, dependence and portfolios](risk_and_portfolio.md). Several return
series with time-varying correlations are fitted by `sp.mgarch`, see
[Multivariate volatility models](multivariate_garch.md).

### Nonlinear autoregressions and count series

Test linearity before fitting a regime model. Each test has the model it
points to:

```python
sp.tsay_test(y, order=2)                  # quadratic terms in the lags
sp.tar_test(y, order=2, delay=1)          # linear AR against a threshold AR
sp.star_test(y, order=2, delay=1)         # against a smooth transition
sp.tvecm_test(df, ["r_short", "r_long"])  # linear against threshold adjustment
```

Then fit the model the test supports:

```python
sp.tar(y, p1=2, p2=2, delay=1)            # two-regime TAR (TSA::tar)
sp.star(y, order=2, model="lstar")        # logistic or exponential transition
sp.stvar(df, ["y", "p"], lags=2, threshold_var="y")   # smooth-transition VAR
sp.tvecm(df, ["r_short", "r_long"], lags=1, n_thresholds=1)
sp.nnar(y, lags=3, size=2)                # one hidden layer, as forecast::nnetar
```

The threshold searches try every observed value, so they never stop at a
worse minimum than a coarse grid. For a smooth transition the search also
tries the step limit, because with a few hundred observations least squares
often ends there even when the true process is smooth; the warning then
gives the best smooth fit and its `start=`.

Counts that depend on their own past have two families. `sp.glarma(y,
exog, ar=1, ma=1, family="poisson")` puts ARMA terms of the scaled
residuals in the linear predictor (R `glarma`; also negative binomial and
binomial). `sp.acm(y, order=(1, 1))` lets the conditional mean follow a
GARCH-like recursion (R `NTS::ACMx`).

### Interventions, seasonal unit roots, hidden states and long memory

An intervention or another input series enters an ARIMA model through a
transfer function. The same exact likelihood serves outlier search and the
bootstrap:

```python
fit = sp.arimax(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12),
                exog=step)                # step: a 0/1 Series; TSA::arimax
sp.arima_outliers(fit)                    # additive and innovation outliers
sp.arima_bootstrap(fit, n_boot=999, seed=1)
sp.arma_subsets(y, ar_lags=12, ma_lags=12)   # ARMA with gaps in the lags
```

Seasonal data can have unit roots at the seasonal frequencies as well as
at zero. `sp.hegy_test(y, period=4)` tests each frequency, with p-values
simulated for the sample size, deterministic terms and lags at hand.
`sp.schmidt_phillips_test(y, degree=1)` tests a unit root around a
polynomial trend.

`sp.hmm(y, n_states=2)` fits a hidden Markov model with normal or Poisson
observations. It starts from every vertex of the initial distribution,
because the EM algorithm cannot leave one. For long memory,
`sp.rescaled_range_test(y)` is Lo's modified R/S test and
`sp.arfima_simulate(n, d=0.3)` draws an ARFIMA series exactly. In the
frequency domain, `sp.lagged_regression(y, x)` estimates a distributed
lag from the cross-spectrum and `sp.extract_signal(y, band=(0, 0.05))`
keeps the chosen frequencies.

## Several series

### Cross-correlation (chapter 11)

```python
cc = sp.xcorr("gdp", "sentiment", data=df, lags=8, prewhiten="ar")
cc.table      # lag, xcorr, band, outside
cc.haugh      # portmanteau test of no relation at any lead or lag
```

At lag `h` the table holds the correlation of `gdp[t + h]` with
`sentiment[t]`, so a large value at a positive lag says that sentiment
moves first. Without `prewhiten=`, the autocorrelation of each series
leaks into every lag and the table cannot be read.

### VAR, structural VAR and their bands (chapters 12 to 15)

```python
sp.varsoc(df, maxlag=8)                 # lag order
fit = sp.var(df, lags=2)
fit.granger_table(); fit.stability(); fit.lm_test(4)
fit.forecast(8)

out = sp.irf(fit, periods=20, ci="asymptotic")        # delta method
out = sp.irf(fit, periods=20, ci="bootstrap", reps=1000, seed=1)
out["irf"]["x -> y"], out["lower"]["x -> y"], out["upper"]["x -> y"]
fit.fevd(20, ci="asymptotic")        # variance shares with standard errors
```

The default fit follows Stata's `var`: residual variance over `T` and a
normal reference for the coefficients. `sp.var(df, lags=2, se_df="r")` is
the small-sample convention of R's `vars` and of Stata's `var, small`
(variance over `T - m`, t reference); the summary says which one is in use.
The forecast intervals follow the same choice. They take the coefficients
as known unless asked otherwise:

```python
fit.forecast(8, param_uncertainty=True)   # Stata fcast compute
sp.var(df, lags=2, se_df="r").forecast(8) # vars::predict
fit.normality_test()                      # Stata varnorm, vars::normality.test
fit.tidy()                                # every coefficient, one row each
sp.var(df, lags=2, constraints=["[y1]L.y2 = 0"])   # Stata var, constraints()
```

With constraints the fit is iterated SURE (`isure=False` is Stata's
`noisure`), and the bootstrap and asymptotic bands, Granger tables, the
lag-exclusion and LM tests refuse.

Orthogonalised responses depend on the order of the variables. The
bootstrap regenerates the series from resampled residuals and re-estimates
the VAR. The default band is bias-corrected (`boot="kilian"`): the
bootstrap replicates of a VAR are biased towards less persistence, and
with a root near one in a short sample the plain percentile band covers
far less often than it claims. `boot="efron"` is that plain band, the
one Stata and R's `vars` report; it warns when the largest estimated
root exceeds 0.9.

```python
nan = np.nan
bq = sp.svar(fit, long_run=[[nan, 0], [nan, nan]])    # Blanchard-Quah
bq.irf(40, cumulative=True, ci="bootstrap", reps=500, seed=1)
ab = sp.svar(fit, A=A_pattern, B=B_pattern)           # short-run AB model
sg = sp.svar(fit, sign={"demand": {"y": "+", "p": "+"}})
```

Bands of an AB or long-run model repeat the identification on every
bootstrap sample. Sign restrictions give a set of models, not one; their
`irf()` already reports the spread of that set, which is not a confidence
band.

An external instrument identifies one shock without restricting the
others, and every point-identified model decomposes the data history:

```python
px = sp.svar(fit, proxy=df["news"], proxy_target="i")   # proxy SVAR
px.proxy_diagnostics["robust_f"]          # proxy strength; warns below 10
px.irf(20, ci="bootstrap", reps=500, seed=1)   # moving block bootstrap of (u, proxy) pairs
px.fevd(20)                               # share of the full forecast-error variance
ab.historical_decomposition()             # actual = baseline + shock contributions
```

Forecasts can start inside the sample, and the parameters of each equation
can be checked for constancy:

```python
fit.forecast(8, dynamic="2019Q1")         # Stata fcast compute, dynamic()
fit.predict("stdp")                       # standard error of the linear prediction
fit.fluctuation_test("ols-cusum")         # R vars::stability, any type
sp.varsoc(df, ["y", "p"], maxlag=4, exog=["oil"], exog_lags=4)   # VARX(p, s)
```

### Vector moving averages (VARMA)

A short VARMA can replace a long VAR. Its orders are not read off one
criterion, and with both parts present the model may not be identified, so
choose the orders first:

```python
sp.eccm(df, ["y", "p"]).order             # two-way table of Tiao and Tsay
k = sp.kronecker_index(df, ["y", "p"]).index   # echelon form, always identified
fit = sp.varma(df, ["y", "p"], kronecker=k)
fit = sp.varma(df, ["y", "p"], p=1, q=1, method="exact")   # Stata sspace
fit.forecast(8); fit.psi_weights(12); fit.mq(12)
```

The moving-average matrices carry a plus sign, as in Stata. R's `MTS`
reports them with a minus sign. Use `method="exact"` when a moving-average
root is close to one, and `missing="ml"` for gaps in the data.

### Local projections: IV, state-dependent and panel

```python
sp.local_projections(df, outcome="y", shock="g", instruments=["news"],
                     lags=4, endog_order=["y", "g"], horizons=16)    # lpirfs::lp_lin_iv
sp.local_projections(df, outcome="y", shock="g", lags=4, state="gap",
                     gamma=3, hp_lambda=1600, horizons=16)          # lpirfs::lp_nl_iv
sp.local_projections(panel, outcome="y", shock="x", id="country",
                     time="year", lags=2, horizons=8)               # lpirfs::lp_lin_panel
sp.local_projections(df, outcome="y", shock="g", lags=2,
                     endog_order=["y"], common_sample=True,
                     vce="ols", dfk=False, horizons=7)              # Stata lpirf, exog(g)
sp.granger_causality(data=panel, caused="y", causing="x", lags=1,
                     id="country", time="year")                     # Dumitrescu-Hurlin
```

Any of `lags`, `instruments`, `vce`, `trend`, `common_sample` or `dfk`
selects the explicit design: lags of the `endog_order` variables replace
`auto_lag`, and the Newey-West lag at horizon `h` is `h + 1` (the `lpirfs`
rule) unless `nw_lags` is given. IV projections report the first-stage F
of every horizon and warn below 10. State-dependent projections return
the responses in the two regimes of the weight `F` and a per-horizon test
of their equality. Panel projections cluster by unit by default; `lpirfs`
reports homoskedastic errors unless asked, `vce="ols"` reproduces them.

### Cointegration (chapter 16)

```python
rank = sp.johansen(df, lags=1, trend="c")             # trace test
vec = sp.vec(df, lags=1, rank=2)
sp.johansen_lrtest(df, rank=2, beta_known=[1, 0, -1, 0])   # c - y stationary?
sp.johansen_lrtest(df, rank=2, beta=H)                     # beta = H phi
sp.johansen_lrtest(df, rank=2, loading=np.eye(4)[:, :3])   # weak exogeneity
```

`lags` counts lagged differences: Stata's `vecrank, lags(2)` and
`ca.jo(K = 2)` are `lags=1` here. `vec.irf()` and `vec.forecast()` scale
shocks with the maximum-likelihood residual covariance. Stata's `irf
create` and `fcast compute` after `vec` use the covariance divided by
`T - d`, `d` the coefficients per equation; `sigma_df="unbiased"` gives
those numbers. `sp.vec(..., beta_constraints=, alpha_constraints=)`
restricts the cointegrating vectors and the loadings, as Stata `vec,
bconstraints() aconstraints()`, and `.restriction_test` is the LR test.
`sp.phillips_ouliaris(df, trend="c", test="Pu")` is the residual-based
test of no cointegration (`urca::ca.po`; `"Zalpha"` is
`tseries::po.test`). Its Pz uses the detrended series, so it differs from
urca's unless the input is demeaned. The rank tests have non-standard
distributions. Once the rank is fixed, hypotheses about the cointegrating
vectors and the loadings are ordinary chi-squared tests, and they are
where the economics usually sits.

For a single relation, `sp.cointreg` gives the cointegrating vector with
standard errors that can be read as usual:

```python
fit = sp.cointreg(df, "consumption", ["income"], method="fmols")
fit = sp.cointreg(df, "consumption", ["income"], method="dols", leads="bic")
```

`"fmols"`, `"ccr"` and `"dols"` all correct least squares for the
correlation between the equilibrium error and the innovations of the
regressors. Test for cointegration first. The estimators assume it.

Zeros in the impact and in the long-run effects identify permanent and
transitory shocks behind a fitted VECM. A column of zeros in `long_run`
makes the shock transitory:

```python
vecm = sp.vec(df, ["y", "c", "i"], lags=1, rank=1)
nan = float("nan")
s = sp.svec(vecm, short_run=[[nan, 0, nan], [nan] * 3, [nan] * 3],
            long_run=[[nan, nan, 0]] * 3)          # R vars::SVEC
s.irf(20); s.fevd(20); s.overid
```

When a series jumps to another level at some date, `sp.johansen` tends to
miss the cointegration. `sp.coint_level_shift` estimates the date and
removes the shift before the trace test.

### State space models and the Kalman filter (chapter 17)

Write the model as `X[t] = F X[t-1] + V[t]`, `Y[t] = A + G X[t] + W[t]`
with `Var(V) = Q` and `Var(W) = R`.

```python
res = sp.kalman_filter(y, F=F, G=G, Q=Q, R=R)     # known matrices
res.states("smoothed"); res.forecast(8)

def build(theta):                                  # unknown parameters
    return {"F": theta[0], "G": 1.0,
            "Q": np.exp(theta[1]), "R": np.exp(theta[2])}

fit = sp.statespace(y, build, start=[0.5, 0.0, 0.0])
fit.table; fit.filter.states("smoothed")
```

With constant matrices the covariances settle whatever the data.
`sp.kalman_steady_state(F, G, Q, R)` gives the limit and its gain, and
`sp.kalman_filter(..., init="steady_state")` starts there. `sp.dare` solves
the Riccati equation behind both.

Missing values in `y` are allowed anywhere, which is what makes mixed
frequencies easy: a quarterly state observed through an annual series is
an observation equation that is missing three quarters out of four.
Any matrix may vary over time (give it a leading time axis). For a
regression with slowly moving coefficients `sp.dlm` is shorter.
`init="exact"` starts non-stationary states from an exactly diffuse
prior; the default for them is a large finite variance.

### Regimes (chapter 18)

```python
ms = sp.mswitch("growth", data=df, states=2, model="ar", ar=1)   # Hamilton
ms.summary()
ms.transition, ms.durations
ms.smoothed          # probability of each regime at each date
sp.mswitch("growth", data=df, states=2, switch_variance=True)   # dr model
```

`model="ar"` is Hamilton's model, in which the series adjusts gradually
to a new regime mean. `model="dr"` lets the mean jump at once and treats
lags of the series as ordinary regressors. The likelihood has several
maxima, so several starting values are tried and the result says how many
distinct maxima they reached.

```python
test = sp.mswitch_lrtest("growth", data=df, model="ar", ar=1, reps=199, seed=1)
test.pvalue, test.critical_values, test.diagnostics
```

A likelihood-ratio test of one regime against two does not have a
chi-squared distribution, because the transition probabilities are not
identified under the null. `sp.mswitch_lrtest` simulates the null
distribution from the fitted one-regime model instead. It takes minutes,
not seconds; `n_jobs=` spreads the replicates over processes.

A threshold AR is `sp.threshold` on lag columns
(`sp.threshold("y ~ l1 + l2", df, "l1", trim=0.15)` equals
`tsDyn::setar(m=2, thDelay=0)`). `sp.tvar(df, lags=1, threshold_var="y")`
is the two-regime threshold VAR of `tsDyn::TVAR`, with
`.linearity_test(reps=, seed=)` for the bootstrap sup-LR test.

### Mixed frequencies, panels of series, forecast comparison

```python
sp.midas(df_q, "gdp", x=["ip_1", "ip_2", "ip_3"], weights="nealmon")   # R midasr
sp.panel_var(panel, ["y", "x"], id="country", time="year", lags=1)  # panelvar::pvargmm
sp.gw_test(e1, e2, instruments="lag")       # Giacomini-White, one-step forecasts
sp.fluctuation_test(e1, e2, window=40)      # Giacomini-Rossi
```

`sp.mfvar(monthly, quarterly)` puts the months of a quarter side by side
in one VAR, so causality runs in both directions and
`fit.mixed_granger("ip", "gdp")` tests it. `sp.gvar(panel, variables,
weights, id=, time=)` links one small VAR per country through weighted
averages of the others. `sp.asymptotic_pca` extracts common factors from a
panel with more series than periods.

`sp.midas_lags` builds the high-frequency lag columns. `sp.panel_var`
needs a balanced panel; its two-step fit reports Windmeijer SEs and
Hansen's J.

### Coefficients that move (chapter 18)

```python
tv = sp.tvp_var(df, variables=["dy", "dp", "r"], lags=2)   # Kalman, ML variances
tv.coefficients().head()      # date, equation, term, coef, se, band
tv.stability()                # largest root of the VAR frozen at each date
tv.irf(at=["1975Q1", "2005Q1"], periods=12)
sp.tvp_var(df, lags=2, method="forgetting", lam=0.99, kappa=0.96)
```

```python
sv = sp.tvp_var_sv(df, variables=["dp", "dy", "r"], lags=2, seed=1)
sv.volatility()                       # standard deviation of each shock over time
sv.irf(at=["1975Q1", "2005Q1"], periods=12, shock_size="unit")
sv.diagnostics()
```

`sp.tvp_var_sv` also lets the shock variances drift, by Gibbs sampling.
Use it when the question is whether responses changed or only the size
of the shocks did: a model with constant variances has to explain a
quieter period with different coefficients. Its default prior on
coefficient drift is tight; check the sensitivity to `k_Q`.

Every coefficient follows a random walk. `method="kalman"` estimates how
fast each one moves; a variance estimated at zero means that coefficient
is constant. `method="forgetting"` discounts old data at a fixed rate and
estimates nothing. The two can disagree about whether a response changed
over time. Report both before claiming that it did.

## What each function is checked against

| Function | Reference |
| --- | --- |
| `sp.corrgram`, `sp.ljungbox` | Stata `corrgram`, R `Box.test` |
| `sp.lrvar` | R `sandwich` |
| `sp.arima` | R `forecast`, Stata `arima` |
| `sp.periodogram` | R `spec.pgram`, `spec.ar`; Stata `pergram` |
| `sp.cross_spectrum` | R `spec.pgram` |
| `sp.arfima`, `sp.gph`, `sp.ar_yw`, `sp.ucm` | Stata `arfima`, `ucm`; R `fracdiff`, `longmemo`, `ar.yw` |
| `sp.dwtest` | R `lmtest::dwtest`, `CompQuadForm::imhof` |
| `sp.tar`, `sp.tar_test`, `sp.tsay_test` | R `TSA::tar`, `tlrt`, `Tsay.test`; NTS `F.test` |
| `sp.star`, `sp.star_test` | Stata `nl`, `regress`; R `tsDyn::lstar` |
| `sp.stvar` | Stata `nlsur, ifgnls`; R `sstvars` (likelihood at our estimates) |
| `sp.tvecm`, `sp.tvecm_test` | R `tsDyn::TVECM`, `TVECM.HStest`, `TVECM.SeoTest` |
| `sp.nnar` | R `nnet` |
| `sp.glarma`, `sp.acm` | R `glarma`, `NTS::ACMx` |
| `sp.arimax`, `sp.arima_outliers`, `sp.arma_subsets` | R `TSA::arimax`, `detectAO`, `detectIO`, `armasubsets` |
| `sp.arima_bootstrap` | R `TSA::arima.boot` (pure AR) and direct simulation |
| `sp.hegy_test`, `sp.schmidt_phillips_test` | R `uroot::hegy.test` statistics, `urca::ur.sp`; the published tables |
| `sp.hmm` | R `depmixS4`, `HiddenMarkov` |
| `sp.rescaled_range_test`, `sp.arfima_simulate` | Stata `lomodrs`; R `fracdiff.sim`, `fdSperio` |
| `sp.lagged_regression`, `sp.extract_signal` | R `astsa::LagReg`, `SigExtract` with the options that copy them |
| `sp.cumulative_periodogram_test` | Stata `wntestb` |
| `sp.tsfilter` | Stata `tsfilter`, statsmodels |
| `sp.unitroot` | statsmodels, Stata |
| `sp.zivot_andrews` | R `urca::ur.za`, Stata `zandrews` |
| `sp.beveridge_nelson` | its definition (no package found) |
| `sp.garch` | Stata `arch`, R `rugarch`, `fGarch`; Tsay's `Igarch` / `RMfit` |
| `sp.acd` | Tsay's `acd.r`, R `ACDm` |
| `sp.keenan_test`, `sp.tsay_test` | R `TSA` |
| `sp.phillips_ouliaris` | R `urca::ca.po`, `tseries::po.test` |
| `statspai.risk` | Stata `mlexp`; R fGarch densities, `quantile`, `evir`, `evd`; tightly converged R fits |
| `sp.xcorr` | R `ccf`, Stata `xcorr` |
| `sp.var`, `sp.irf`, `sp.svar` | Stata `var`, `irf`, `svar`; R `vars` |
| `sp.svar(proxy=)` | the 2SLS identity on the residuals; recovery of the true impact column |
| `SVARResult.historical_decomposition` | R `svars::hd`; the shock-free path from the initial values |
| `sp.local_projections` (IV, state, panel) | R `lpirfs` `lp_lin_iv`, `lp_nl_iv`, `lp_nl`, `lp_lin_panel`; Stata `lpirf` |
| `sp.granger_causality(id=, time=)` | R `plm::pgrangertest`, Stata `xtgcause` |
| `sp.johansen`, `sp.vec`, `sp.johansen_lrtest` | Stata `vecrank`, `vec`; R `urca` |
| `sp.var(constraints=)`, `sp.vec(..._constraints=)` | Stata `var, constraints()`, `svar, varconst()`, `vec` |
| `sp.varma` | Stata `sspace` (exact), R `MTS`, statsmodels (missing values) |
| `sp.eccm`, `sp.kronecker_index`, `sp.scm_order`, `sp.varma_impute`, `sp.reg_var_errors` | R `MTS` |
| `sp.asymptotic_pca`, `sp.constrained_factor` | R `MTS` |
| `sp.svec` | R `vars::SVEC` |
| `sp.coint_level_shift` | invariance and simulated size; the date of R `urca::cajolst`, not its statistic |
| `sp.mfvar`, `sp.gvar` | the regressions and formulas written out (no package compared) |
| `sp.midas`, `sp.tvar`, `sp.panel_var` | R `midasr`, `tsDyn`, `panelvar` |
| `sp.gw_test`, `sp.fluctuation_test` | Stata (the n R² statistic); the DM test when the window is the sample |
| `sp.kalman_filter`, `sp.statespace` | R `KFAS`, statsmodels |
| `sp.dare`, `sp.kalman_steady_state` | closed form of the local level model; the limit of the filter |
| `sp.cointreg` | Stata `cointreg` (st0272), `newey`; R `cointReg` |
| `sp.cusum_test(method="recursive-estimates")` | R `strucchange::efp`, `sctest` |
| `sp.mswitch` | Stata `mswitch`, statsmodels |
| `sp.mswitch_lrtest` | rejection rates in simulations (no reference implementation) |
| `sp.tvp_var` | `sp.dlm` and R `KFAS` (Kalman); discounted least squares (forgetting) |
| `sp.tvp_var_sv` | exact checks of each Gibbs block and a joint-distribution test; R `bvarsv` with matched priors, equivalence over 20 seeds |

The bootstrap bands are random and have no cross-language reference; they
are checked by coverage in simulations.
