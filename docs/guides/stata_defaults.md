# Reproducing Stata defaults

Most "StatsPAI gives a different number" reports on replication packages
come from a Stata default rather than an estimator. This page lists the
defaults that decide `N`, the sample, or a threshold, and the StatsPAI
argument that corresponds to each. Every row is checked against Stata 18
by a test in `tests/reference_parity/`.

## Commands and options

| Stata | StatsPAI | Notes |
| --- | --- | --- |
| `ppmlhdfe y x, absorb(id ind#year) vce(cluster city#year)` | `sp.ppmlhdfe("y ~ x", data=df, absorb="id + ind#year", cluster="city#year")` | `^` (fixest) and `#` (Stata) both build interacted groups. |
| `ppmlhdfe` singleton and separation drops | default (`drop_singletons=True`, `separation=True`) | `model_info['n_singletons']` + `['n_separated']` equal Stata's `e(num_singletons)`. `drop_singletons=False` matches R `fixest::fepois`. |
| `ppmlhdfe` "(omitted)" regressors | automatic | Regressors absorbed by the fixed effects are listed in `model_info['omitted']`. |
| Hand-built stack + `ppmlhdfe y tp x, absorb(id#cohort year#cohort ...)` | `sp.stacked_did(df, y=..., group=..., time=..., first_treat=..., family="poisson", spec="pooled", absorb="...", control_group="notyettreated_rows")` | Later-treated units serve as controls only before their own treatment. `spec="event_study"` gives the event-time coefficients. |
| `reghdfe ..., vce(cluster c)`: `e(r2)`, `e(r2_a)`, `e(r2_within)`, `e(df_a)`, `e(df_a_nested)` | `sp.hdfe_ols(...).r2`, `.r2_a`, `.r2_within`, `.df_a`, `.df_a_nested` | `r2_a` charges effects nested in the cluster, as `reghdfe` does. |
| `winsor2 v, cuts(1 99)` | `sp.winsor(df, ["v"], cuts=(1, 99))` | Stata `_pctile` percentiles by default; `method="sas"` names the same rule as SAS `PCTLDEF=5` (WRDS macro), `method="linear"` for numpy's. |
| `winsor2 v if year>=2007, by(g)` | `sp.winsor(df, ["v"], subset="year >= 2007", by="g")` | Outside `subset`, new columns are missing and `replace=True` leaves values unchanged. |
| `logit y x i.g` ("predicts failure perfectly") | `sp.logit("y ~ x + C(g)", data=df)` | Default `perfect_prediction="drop"`; `"keep"` keeps the rows. Same for `probit` / `cloglog`. |
| `psmatch2 d x, outcome(y) neighbor(1) ties ate common` | `sp.psmatch2(df, treat="d", covariates=["x"], outcome="y", common_support="minmax", ties=True, ate=True)` | PSM-DID on `_weight != .` uses `m.matched_data["_weight"].notna()`. ATU / ATE are in `m.result.model_info`. |
| `xtreg y d x i.ind#i.year, fe vce(cluster c)` then `psacalc` with `rmax(1.3*e(r2_a))` | `sp.oster_bounds(df, y="y", treat="d", controls=["x"], absorb="id", absorb_controls="ind#year", cluster="c", r_max="1.3*r2_a")` | Exact Oster solution. `moments=` gives the exact solution from summary statistics. |
| `csdid2 y, ivar(id) time(t) gvar(g)` on an unbalanced panel | `sp.callaway_santanna(..., allow_unbalanced_panel=True)` | The default (`False`) keeps only units observed in both periods of a comparison and gives a different point estimate. |
| `csdid` 2.0.0 or R `did::att_gt` on an unbalanced panel, at their defaults (`bal(full)`, `allow_unbalanced_panel = FALSE`) | `sp.callaway_santanna(..., balance="full")` | Both drop every unit not observed in all periods before estimating. StatsPAI's default is `balance="pair"`, the rule of `csdid` 1.8x (`bal(pair)` in 2.0.0). |
| `csdid y, time(t) gvar(g) cluster(c) agg(group)` without `ivar()` (rows as repeated cross-sections) | `sp.callaway_santanna(..., panel=False, clustervars="c")` then `sp.aggte(r, type="group", agg_weights="csdid", share_variance=False)` | Any row-level cluster, e.g. `city#year`. Equal to `csdid` v1, including its estimated cell-count weights. |
| `csdid` or `csdid2` with no never-treated units | `control_group="notyettreated"`, or `parity="stata"` / `"csdid2"` | Both commands switch to not-yet-treated controls. StatsPAI does so only under `parity=`, with a warning. |

## Textbook commands (Wooldridge, Mixtape)

Checked against Stata 18 MP on the books' original `.dta` files in
`tests/test_textbook_parity_nov28.py` (runs when `STATSPAI_WOOLDRIDGE_DIR` /
`STATSPAI_MIXTAPE_DIR` point at the files).

| Stata | StatsPAI | Notes |
| --- | --- | --- |
| `newey y x, lag(2)` | `sp.regress("y ~ x", df, robust="newey", hac_lags=2)` | `robust="hac"` alone omits the `N/(N-K)` factor (R `NeweyWest(adjust = FALSE)`, statsmodels); `"newey"` is `"hac"` plus `hac_small=True`. |
| `estat ovtest` | `sp.estat(r, "reset", version="stata")` (or `powers=4`) | The default `powers=3` is Wooldridge's and R `lmtest::resettest`'s. Stata builds the powers in single precision, so the F agrees to about 1e-6. |
| `estat hettest` | `sp.estat(r, "hettest", version="stata")` (or `variables="fitted", version="normal"`) | The default is Koenker's N R² on all regressors, Stata's `estat hettest, rhs iid`. |
| `ivregress 2sls y (x = z) w` | `sp.ivreg("y ~ (x ~ z) + w", df, small=False)` (or `sp.iv(..., small=False)`) | The default is `ivregress ..., small` (t and F, `N - K`). |
| `xtreg ..., fe` / `xtreg ..., re` / `hausman fe re` | `fe.hausman_test(efficient=re)` or `sp.hausman(fe, re)` | Without `efficient=`, `hausman_test()` refits RE on the FE regressors; with time-invariant regressors in your RE model that is a different model. |
| `xtreg ..., re theta`: `e(sigma_u)`, `e(sigma_e)`, `e(rho)`, `e(theta)` | `re.model_info["sigma_u"]`, `["sigma_e"]`, `["rho"]`, `["theta"]` | `theta` is a scalar on a balanced panel, else its min / median / max. |
| `regress D.y D.x` after `xtset` | `sp.panel(df, "y ~ x", entity=..., time=..., method="fd", constant=True)` | The default is `regress D.y D.x, nocons`. The intercept is `const`. |
| `heckman ..., twostep`: `e(N)`, `e(N_selected)` | `res.n_obs`, `res.model_info["n_selected"]` | Both methods report the full sample as `n_obs` (two-step reported the selected rows through 1.46.7). |
| `test x1 x2` with a term omitted as collinear ("constraint dropped") | `sp.test(r, "x1 x2", omitted="skip")` | The default refuses the test. `out["omitted_dropped"]` lists the dropped restrictions. `sp.stata("test ...")` translates with `omitted="skip"`. |
| `regress y x [aweight=w]` with some `w == 0` | `sp.regress("y ~ x", df, weights="w")` | Zero-weight rows leave the sample with a note (`data_info["n_zero_weight_dropped"]`), as in Stata and R `fixest`. Negative weights are refused. `sp.rdrobust` keeps them, as R `rdrobust` does. |
| `jive y (x = z1-z8) w1-w6, robust` with collinear dummies | `sp.jive(df, y=..., x_endog=[...], x_exog=[...], z=[...], robust="robust")` | Collinear exogenous regressors and instruments are omitted in Stata's order and listed in `model_info["omitted"]`. Same for `sp.liml`. |
| `synth ..., mspeperiod(1985(1)1993)` | `sp.synth(..., mspe_period=list(range(1985, 1994)))` | The window the outcome MSPE (and the regression-based `V`) is computed over. The default is the pre-treatment periods. The in-space placebos keep the treated unit in each donor pool, as the ADH loop does. |
| A `%td` date as a regressor | Convert first: `df["d"] = (df["d"] - pd.Timestamp("1960-01-01")).dt.days` | A `datetime64` column in a formula is refused: patsy would make one dummy per date. Read with `pd.read_stata(..., convert_dates=False)` to keep Stata's day count. `C(date)` still asks for date dummies. |
| `regress` with collinear columns: which one is "(omitted)" | `sp.regress(..., collinear="stata")` | The default omits the later member of an exactly collinear set. Stata keeps the columns with the largest sum of squares left and also omits near-collinear ones (less than 1e-9 of the variation left), so with near collinearity the estimates differ between the two rules. Exact ties (the last two of a set of dummies) are settled by rounding in Stata; here the earlier one is omitted. |
| `synth` builds the synthetic path from weights rounded to three decimals, `e(RMSPE)` from unrounded ones | Unrounded throughout | Round `model_info["weights"]` yourself to print Stata's synthetic series. |
| `predict uh, residuals` | `df.loc[r.sample_index, "uh"] = r.residuals()` or `df["uh"] = r.residuals(as_series=True)` | `residuals()` returns the array for the estimation sample, so after listwise deletion it is shorter than the frame; `as_series=True` carries the row labels. Stata also fills rows outside `e(sample)` that have every variable; add `if e(sample)` there for the same rows. |
| `areg y x, absorb(id) robust` / `reghdfe ..., vce(robust)` | `sp.feols("y ~ x \| id", df, vcov="hetero")` or `sp.panel(..., method="hdfe", robust=True)` | HC1. `sp.panel(..., method="fe", robust="robust")` clusters on the entity instead, as `xtreg, fe vce(robust)` does. |
| `reghdfe y x x2, a(id)` with `x2` collinear | `sp.feols("y ~ x + x2 \| id", df)` | The later column is dropped with a warning and listed in `model_info["omitted"]`. `sp.fast.feols` refuses the fit. |
| `ksmirnov y, by(g) exact` | `sp.ksmirnov(df, "y", by="g", exact=True)` | `pvalue` is then the exact one; the large-sample one is `estimates["p_asymptotic"]`. |
| `bacondecomp`: the by-type table | `b["by_type"]` (also `b["summary"]`) | `b.summary()` is the printed text of the whole result. |
| `xtreg y x, fe`: `_cons`; `areg`: `e(r2_a)` | `r.model_info["constant"]`, `r.model_info["r2_adj_lsdv"]` | `params` holds the slopes. The constant is `ybar - xbar'b`; its standard error is stored for classical and entity-clustered fits. |
| `xtset id` (no time variable) | `sp.panel(df, "y ~ x", entity="id", method="fe")` | `time=` is optional for `fe`, `re`, `be` and `pooled`. |
| `test [eq1]x = [eq2]x`, `nlcom` after `sureg` / `reg3` | `sp.test(r, "eq1:x = eq2:x")`, `sp.nlcom(r, "_b[eq1:x]/_b[eq2:x]")` | The joint covariance is `r.vcov`. Stata's `[eq1]x` and `[eq1]_cons` are accepted as written; the constant is labelled `eq1:Intercept`. |
| `streg x, dist(weibull) nohr` | `sp.survreg(df, duration=..., event=..., x=[...], metric="ph")` | The default is the AFT form (`streg, time`). `ln_p` is `-log(sigma)`. |
| `pctile p = x, nq(20)` / `_pctile x, p(55)` | `sp.sumstats(df, vars=["x"], stats=["p55"], percentile_method="stata", output="numeric")` | Any `p<number>`; also `sp.stata("_pctile x, p(5(5)95)", data=df)`. |
| `cem ..., tr(d)`: `cem_weights` | `sp.match(..., method="cem").model_info["matched_data"]["cem_weights"]` | `_weight` in the same frame is the ATT weighting (controls sum to the matched treated). |
| `teffects ipw` standard errors | `sp.ipw(..., se_method="sandwich")` | The default is the bootstrap. Neither is the SE of `regress y d [pw = w]` on precomputed weights, which treats the weights as known. |
| `i.treat#c.x` in a standardisation model | `sp.g_computation(df, y=, treat="d", covariates=[..., "d:x"])` | `I(x**2)` and `x:z` also work in `covariates=`. |
| `regtable` of models with different N (lags) | `sp.regtable(..., consistency_check=False)` | Turns off the sample-size note. |

## Textbook commands, second batch (2026-12)

Checked against Stata 18 by the tests in `tests/test_book_dec05_*.py`.

| Stata | StatsPAI | Notes |
| --- | --- | --- |
| `ddml estimate, robust` (partial linear model) | `sp.dml(..., model="plr", store_oof=True)`, then regress `y_resid` on `d_resid` from `get_residuals()` with an intercept and HC1 | `sp.dml` itself fits the final stage without an intercept and reports HC0, DoubleML's convention, so its SE is smaller by about `sqrt(n/(n-2))`. |
| `rolling ..., window(20)` with a missing value | `sp.rolling(..., window=20)` | `window` counts complete rows; Stata counts periods, so its windows next to a gap hold fewer observations. |
| `xtabond2 ..., gmm() iv() h(2) twostep` with year dummies (system GMM) | `sp.xtabond(..., method="system", time_dummies=True)` | Keeps the dummy of the first level-equation period, as `xtabond2`. `xtdpdsys` drops it: `time_dummy_rule="xtdpd"`, the default of `sp.xtdpdsys`. |
| `xtreg ..., be`: `e(N)`, `e(N_g)` | `r.model_info["n_rows"]`, `r.model_info["n_groups"]` | StatsPAI's `nobs` for `method="be"` is the number of groups. |
| `xtgee ..., vce(robust)` | `sp.gee(..., ssc="stata")` | Multiplies the robust covariance by G/(G-1). The default `ssc="r"` is geepack's. |
| `xtset id t` then `xtgee ..., corr(unstructured)` or `corr(ar 1)` on panels that start late or skip periods | `sp.gee(..., id="id", time="t", corstr="unstructured")` | Rows are placed by `t`. With `corr(ar #)` both leave out the panels that have a gap. `gaps="position"` is Stata's `force`; `gaps="lag"` keeps the panels and uses the actual distance in time. |
| `factor ..., ml` in a Heywood case | `sp.factor(..., method="ml", lower=1e-6)` | The default bound on a uniqueness is 0.005, as in R `factanal`. Stata lets it go to about zero. |
| `rdrandinf`, `rdwinselect`: the randomization p-value | `pvalue="doubled"` | Twice the smaller one-sided p-value, the rule of Stata's `permute` since the Stata 16 update of 28 April 2020. The default `"abs"` is R `rdlocrand`'s. |
| `ivregress gmm y w (x = z1 z2), wmatrix(hac bartlett 2)` | `sp.iv(..., method="gmm", wmatrix="hac", hac_lags=2, small=False)` | The kernel argument is `j / (hac_lags + 1)`. Without `small=False` the result is `ivregress ..., small`. |
| `sureg ..., dfk small` / `reg3 ..., dfk small` | `sp.sureg(..., dfk=True, small=True)` / `sp.three_sls(..., dfk=True, small=True)` | `dfk=True` alone gives R systemfit's default estimates. |
| `reg3 ..., ireg3` | `sp.three_sls(..., method="iterative")` | Iterated 3SLS; `iterate(#)` is `maxiter=`. The default is the two-step estimate, as in Stata. |
| `reg3 ..., constraints(1 2)` | `sp.three_sls(..., constraints=["[y1]p = [y2]p"])` | With `method="2sls"` pass `dfk=True, small=True` for the numbers of `reg3, 2sls`. |
| `gmm (a: ...) (b: ...), instruments(a: ...) instruments(b: ...) winitial(unadjusted, independent)` | `sp.gmm_system({"a": ("y1", ["x1"], ["p"], ["z1", "z2"]), ...}, data=df)` | Linear equations. Stata's `vce(unadjusted)` without `wmatrix()` also switches the weight; here that is `wmatrix="unadjusted"`. |
| `cointreg y x, est(fmols) nodivn` | `sp.cointreg(df, "y", ["x"])` | Its `dlead(p) dlag(q)` are `lags=p, leads=q` here. `df_adjust=True` without `nodivn`. |
| `alpha i1-i4, asis` with missing values | `sp.cronbach_alpha(..., missing="pairwise")` | The default here is `casewise`. |
| `spearman x y` (Stata 18) | `sp.spearman(..., pvalue="beta")` | The default here is the t approximation, `r(p)` of Stata 17. |
| `suest m w` after `regress ... if g==0`, `regress ... if g==1` | `sp.suest(df, [f, f], subset=["g == 0", "g == 1"])` | The samples may overlap. |
| `oaxaca y x, by(g)`: `group_1`, `group_2`, `difference` with standard errors | `sp.oaxaca(..., vce="analytic", means="stochastic").group_means` | Stata's default is classical group regressions (`vce(analytic)`); StatsPAI's default is HC1, `oaxaca, vce(robust)`. `means="fixed"` is `oaxaca, fixed`. |
| `jwdid y, ivar(i) tvar(t) gvar(g)` then `estat simple` / `estat group` | `sp.etwfe(df, y="y", group="i", time="t", first_treat="g", fe="unit")` | `jwdid` absorbs unit effects and leaves them out of the cluster factor's `K`. The default `fe` (R `etwfe`'s cohort dummies) gives the same estimates and SEs 0.06% larger on `mpdta`. |
| `predict p, ystar(0,2.5)` / `e()` / `pr()` after `tobit`, `intreg` | `r.predict(new, what="ystar(0,2.5)", se=True)` | Standard errors are those of `predictnl`. |
| `mlexp ..., vce(opg)` for a nonlinear regression | `sp.nls(..., vce="opg")` | |
| `rlasso y x*, robust` (Lasso coefficients) | `sp.rlasso(X, y, post=False, control={"iteration": "lassopack", "lassopsi": False})` | Without `lassopsi=False`, `post=False` gives `rlasso, robust lassopsi`. lassopack's `tolzero(1e-4)` is the default under the lassopack iteration. |
| `poisson y x, vce(opg)` / `nbreg ..., vce(opg)` | `sp.poisson(..., robust="opg")` / `sp.nbreg(..., robust="opg")` | No `cluster=` or `weights=`. |
| `mixed y x \|\| id:, vce(robust)` | `sp.mixed(..., method="ml", vce="robust")` | ML and two levels only; `cluster=` for `vce(cluster c)`. |
| `csdid y [iw=w], ivar(id) time(t) gvar(g)` with weights that change over time | `sp.callaway_santanna(..., weights="w", weights_period="earlier", parity="stata")` | Also on an unbalanced panel or with missing weights. |
| `synth ..., customV(1 2 1 1 3 3 3)` | `sp.synth(..., custom_v=[1, 2, 1, 1, 3, 3, 3])` | Predictors are scaled by their standard deviation first, as Stata does. |
| `teffects nnmatch ..., generate()` | `r.model_info["matches"]` after `sp.match(method="nnmatch")` | One row per matched pair, with the weight one over the size of the matched set. |
| `teffects aipw` | `sp.aipw(..., cross_fit=False, trim=0, se_method="sandwich")` | The defaults cross-fit and use the influence-function SE. |
| `dfuller y, drift lags(2)` / `pperron y, noconstant` | `sp.unitroot(..., test="adf", trend="drift", lags=2)` / `sp.unitroot(..., test="pp", trend="n")` | `regress` output of `dfuller` is `result.regression`. |
| `margins, eyex(x)` / `at(age=(20 30 60))` | `sp.margins(r, variables=["x"], slope="eyex")` / `sp.margins(r, at={"age": [20, 30, 60]})` | Factor variables are refused with elasticities, as in Stata. |
| `pwcompare g, mcompare(tukey) effects` | `sp.pwcompare(r, df, "g", adjust="tukey")` | Tukey-Kramer with unequal group sizes. |
| `tabi 10 3 \ 2 15, exact` | `sp.fisher_test([[10, 3], [2, 15]])` or `sp.tab(..., exact=True)` | |
| `power twoproportions .05 .1, power(.9)` | `sp.power_two_proportions(p1=.05, p2=.1, power_target=.9, rounding="groups")` | The default `rounding="total"` rounds the total, not each arm (1163 against Stata's 1164). |
| `swilk x` on data with ties | `sp.swilk(..., ties="average")` | The default `ties="order"` is `swilk, noties` and R. |
| `lpoly y x, kernel(rectangle)` / `kernel(epan)` | `kernel="uniform"` / `kernel="epan"` | StatsPAI's `"epanechnikov"` is Stata's `epan2`. Stata's rule-of-thumb bandwidth is not reproduced; pass `bandwidth=`. |
| `csdid`, `estat event`: `Pre_avg` | `sp.aggte(r, type="dynamic").model_info["pre_average"]` | Estimate, SE, z, p-value and interval. |
| `did_multiplegt_dyn` on a panel with holes | `sp.did_multiplegt_dyn(..., parity="stata")` | Drops groups whose switch period has no control and that are back at their first treatment afterwards. |
| `did_multiplegt_stat` (default: doubly robust) | `sp.did_multiplegt_stat(..., exact_match=False, order=1)` | The default here is `exact_match`. Stata's doubly robust AS is the paper's times the share of switchers. |
| `fect`, `tol()` | `sp.fect(..., parity="stata")` | Stata's iterations and stopping rule. |
| `drdid ..., cluster(c)` | `sp.drdid(..., cluster="c")` | All estimators, panel and repeated cross-sections. |
| `allsynth ..., bcorrect(...)` | `sp.synth(..., bias_correct="ols")` | `bias_placebo="donors"` for Stata's placebo gaps. |
| `twostepweakiv 2sls y w (x = z1-z4)` | `sp.twostep_weakiv(df, "y", "x", ["z1", "z2", "z3", "z4"], "w")` | Critical values by quadrature, not by simulation. |
| `mtefe y x (d = z)` | `sp.local_iv(df, "y", "d", "z", "x", parity="stata")` | The default standard errors also carry the first stage. |
| `ivqte y (d), continuous(x)` / `ivqte y (d = z), aai continuous(x)` | `sp.qte(..., controls=["x"], parity="stata")` / `sp.dist_iv(..., method="aai")` | The `aai` standard errors differ on purpose; see the docstring. |
| `binscatter y x` | `sp.binscatter(..., ties="stata")` | The default interpolates the cut points; a bin can differ by one observation. |
| `binsreg y x, randcut(1)` | `sp.binscatter(..., method="binsreg", ties="stata")` | Stata rounds the bin edges to 16 digits, which moves observations that are edges. |
| `rdrobust y x` (version 11.1.3) | `sp.rdrobust(...)`; for 11.1.1 add `rdrobust_version="4.1.1"` | `.estimate` is the bias-corrected estimate; Stata's first row is `model_info["conventional"]`. |
| `npregress kernel y x1 x2 i.g` | `sp.npregress(df, "y", ["x1", "x2", "g"], unordered="g", kernel="epan", discrete_terms="linear", gradient_bandwidth="cv")` | The defaults here are those of R `np`. Stata stops its bandwidth search early; pass `e(meanbwidth)` and `e(derivbwidth)` as `bandwidth=` and `gradient_bandwidth=` for its estimates. |
| `semipar y x1 x2, nonpar(z)` (SSC) | `sp.semipar(df, "y", ["x1", "x2"], "z", bandwidth="stata")` | Default variance, `robust` and `cluster()` agree to 1e-10. The default bandwidth here is cross-validated. |
| `sls y x1 x2` (SSC) | `sp.single_index(df, "y", ["x1", "x2"], bandwidth=h)` | At the bandwidth `h` that `sls` chose, untrimmed, the coefficients agree to 1e-8. `sls` reports a Hessian variance, a different quantity. |
| `makespline bspline x, knotslist(2 6 12)` | `sp.mkspline(df, "x", knots=[2, 6, 12], bspline=True)` | Seven columns that add up to one, so omit one beside a constant. `nknots=3` is `knots(3)`. |
| `orthpoly x, generate(p1-p4) degree(4) poly(P)` | `sp.orthpoly(df, "x", 4)` | `.attrs["poly"]` is `P`. `orthog` is `sp.orthog`. |

| `glm ..., family(gamma)`, `estat ic` | `sp.estat(r, "ic", version="stata")` | Stata takes the gamma and inverse Gaussian likelihoods at dispersion 1. `r.diagnostics["AIC"]` uses the estimated dispersion, as R. |
| `biprobit y1 y2 = x`: equation names | `sp.biprobit(..., equation_names="outcome")` | The default labels are `eq1:x`, `eq2:x`. `rho` is `tanh` of `/athrho`. |
| `sureg`: `[demand]_cons` | `r.params["demand:Intercept"]`, or `r.tidy(stata_names=True)` | The table then has the term `demand:_cons`. |
| `corrgram`, `margins`, `margins, at()`: column names | `sp.corrgram(..., tidy=True)`, `sp.margins(..., tidy=True)`, `sp.margins_at(..., tidy=True)` | `estimate`, `std_error`, `statistic`, `p_value`, ... as in `result.tidy()`. The defaults are Stata's headings. |
| `predict yhat` after rows were dropped | `df["yhat"] = r.predict(as_series=True)` | Dropped rows get NaN, as with `residuals(as_series=True)`. |
| `cmxtmixlogit y x, random(z) intmethod(halton) intpoints(50) intburn(15)` | `sp.mixlogit(..., n_draws=50, halton_burn=15, halton_shift=False, robust=False)` | Stata's default sequence is Hammersley, which is not offered; the two agree within simulation error. |
| `stcox ..., vce(robust)` / `stcrreg` | `sp.cox(..., robust="robust", ssc="stata")` / `sp.finegray(..., small_sample=True)` | The defaults are those of R `survival` and `cmprsk`, without `N/(N-1)`. |
| `xtpoisson y x, fe` | `sp.fepois("y ~ x \| id", df, vcov="iid", ssc=sp.ssc("xtpoisson"))` | The default carries `fixest`'s `(n-1)/(n-K)`. |

## Coefficient order and ancillary parameters (2026-12-08)

**Term order.** Formulas read by patsy (`sp.regress` and the estimators
built on it) expand categorical terms before numeric ones: patsy orders
terms by the numeric factors they contain. So `y ~ C(educ) + male +
lnexper` lists the `C(educ)[T.*]` dummies before `male`, while Stata
`regress y i.educ male lnexper`, R `lm` and `sp.feols` keep the written
order. Select coefficients by name, not by position.

**Ancillary parameters.** Some estimators report a variance or
correlation parameter on a different scale from Stata. Convert as
follows; standard errors of the transformed parameter follow by the
delta method.

| Estimator | StatsPAI parameter | Stata | Conversion |
| --- | --- | --- | --- |
| `sp.biprobit` | `rho` | `/athrho` | rho = tanh(athrho) |
| `sp.tobit` | `sigma` | `/var(e.y)` (Stata 18) | var = sigma² |
| `sp.truncreg` | `ln_sigma` | `/sigma` | sigma = exp(ln_sigma) |
| `sp.survreg(dist="weibull")` | `log(sigma)` (R `survreg` scale, AFT metric) | `streg, dist(weibull)` `/ln_p` | ln_p = −log(sigma); without `time` Stata reports the PH metric, whose coefficients are the AFT ones times −1/sigma |

## Known remaining differences

- **Propensity scores from `logit`.** StatsPAI and Stata agree to about
  1e-7, which is Stata's convergence tolerance. Nearest-neighbour matching
  on 10^5 scores can switch a few hundred matches at that scale. Given the
  same score, `sp.psmatch2` reproduces `psmatch2` exactly.
- **`xtreg, fe`'s `e(r2_a)` with thousands of dummies.** StatsPAI counts the
  control dummies at their exact rank given the panel effect. On one
  replication, Stata's figure implied three more regressors than that rank.
  Pass Stata's number as `r_max=` when a table must be reproduced digit for
  digit.
- **`csdid2`'s standard errors on repeated cross-sections.** `csdid2`
  (without `ivar()`) gives the same point estimates as `csdid` and StatsPAI,
  but smaller SEs. Its influence function for control rows is scaled by the
  share of the whole 2×2 subsample instead of the control cell's share.
  StatsPAI follows `csdid` v1 and R `DRDID`, which agree with each other.
  On one replication this moved a z statistic from 3.171 (`csdid2`) to
  3.113 (`csdid`, StatsPAI).
- **`window()` in `estat event` and `estat pretrend` after `csdid` and
  `csdid2`.** After `csdid, long2` negative event times in `window()` are
  counted one period later than in the labels of the output:
  `estat event, window(-3 2)` lists Tm4 to Tp2, and
  `estat pretrend, window(-2 -2)` tests the cells at -3. When there is no
  pre-treatment cell to test, `csdid2` shows the chi2 of the previous test
  again, which can be that of another model. `sp.estat(result, ..., window=)`
  counts as the labels do, warns about `long2`, and raises when there is
  nothing to test. Both are reported with a fix
  ([#31](https://github.com/friosavila/stpackages/pull/31),
  [#32](https://github.com/friosavila/stpackages/pull/32)). With very few units the
  cells can be linearly dependent; both commands then count every cell as a
  degree of freedom, and StatsPAI counts the rank and warns.
