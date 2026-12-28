"""Failure modes read from each function's own ``raise`` statements.

DO NOT EDIT BY HAND. Regenerate with::

    python scripts/gen_source_failure_modes.py

Each entry quotes a typed ``StatsPAIError`` the function raises together
with the ``recovery_hint`` written next to it. The registry uses an entry
only when the function has no hand-written or inherited failure mode.
"""

from __future__ import annotations

from typing import Dict, List

SOURCE_FAILURE_MODES: Dict[str, List[Dict[str, str]]] = {
    "abc": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Start where simulate() gives summaries with a nonsingular "
            "covariance.",
            "symptom": "inits: the synthetic likelihood is not finite at the "
            "starting value.",
        }
    ],
    "acd": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop them before fitting.",
            "symptom": "acd: the durations contain missing or infinite values.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop zero durations or aggregate simultaneous events "
            "(Tsay adjusts them before fitting).",
            "symptom": "acd: every duration must be positive; <int(np.sum(dur <= "
            "0))> are zero or negative.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "ACD(1,1) is order=(1, 1).",
            "symptom": "acd: order=<order> needs r >= 1 lagged durations and s "
            ">= 0.",
        },
    ],
    "akm": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'kss', 'homoskedastic', 'plugin' or 'none'.",
            "symptom": "akm: variance=<variance> is not one of <_VARIANCES>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'largest', 'leave_one_out' or 'all'.",
            "symptom": "akm: connected=<connected> is not one of <_CONNECTED>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'auto', 'exact' or 'jla'.",
            "symptom": "akm: leverage=<leverage> is not one of <_LEVERAGE>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop connected= (the default selects the leave-one-out "
            "set) or use variance='plugin'.",
            "symptom": "akm: variance=<variance> needs "
            "connected='leave_one_out'; on the <connected> set some "
            "observations have leverage 1 (a worker seen once, a "
            "firm's only link) and no leave-one-out residual.",
        },
    ],
    "ar_yw": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use ic='aic' (R ar) or ic='bic' (astsa spec.ic BIC).",
            "symptom": "sp.ar_yw: ic=<ic> is not 'aic' or 'bic'.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a longer series.",
            "symptom": "sp.ar_yw: <n> observation(s); an autoregression needs "
            "at least 3.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower order_max or use a longer series.",
            "symptom": "sp.ar_yw: order_max=<top> needs more than <top + 1> "
            "observations; the series has <n>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the series.",
            "symptom": "sp.ar_yw: the series has no variation.",
        },
    ],
    "ardl": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'c', 'ct' or 'n'.",
            "symptom": "ardl: unknown trend <trend>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Name each regressor once and leave the outcome out of " "x=.",
            "symptom": "ardl: x=<xs> repeats a column or lists the outcome <y>. "
            "The lags of the outcome enter through lags=, not x=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass one row per period; for a panel, fit each unit "
            "separately.",
            "symptom": "ardl: the time index has repeated values.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the columns.",
            "symptom": "ardl: no row has all of the series observed.",
        },
    ],
    "arfima": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'mle' is Stata's arfima; 'whittle' the "
            "frequency-domain approximation.",
            "symptom": "sp.arfima: method=<method> is not 'mle' or " "'whittle'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'c' estimates a constant, 'n' none.",
            "symptom": "sp.arfima: trend=<trend> is not 'c' or 'n'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='mle', or regress first and pass the " "residuals.",
            "symptom": "sp.arfima: method='whittle' does not take " "regressors.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use at least 20 observations and twice the parameters.",
            "symptom": "sp.arfima: <n> observations for <n_par> parameters; "
            "long memory is not identified in so short a series.",
        },
    ],
    "arma_acf": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.arma_roots(ar) shows the roots; a stationary "
            "model needs every AR root outside the unit circle.",
            "symptom": "arma_acf: the AR polynomial has a root of modulus "
            "<modulus>, on or inside the unit circle; the "
            "process is not stationary and has no "
            "autocorrelation function.",
        }
    ],
    "arma_spectrum": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "The innovation variance, e.g. sigma2=1.",
            "symptom": "arma_spectrum: sigma2=<sigma2> is not a " "positive number.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use the default of 500.",
            "symptom": "arma_spectrum: n_freq=<n_freq> is not an "
            "integer of at least 2.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Observations per unit of time; 1 keeps "
            "everything per observation.",
            "symptom": "arma_spectrum: frequency=<frequency> is not a "
            "positive number.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'cycles' (astsa, TSA) or 'radians' " "(textbook).",
            "symptom": "arma_spectrum: scale=<scale> is not 'cycles' " "or 'radians'.",
        },
    ],
    "as_svrepdesign": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'JK1', 'JKn', 'BRR' or 'Fay'; for "
            "bootstrap weights pass them to "
            "sp.svrepdesign(type='bootstrap').",
            "symptom": "as_svrepdesign: type=<type> is not built " "here.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Build the design with sp.svydesign(...) first.",
            "symptom": "as_svrepdesign: design must be a SurveyDesign "
            "from sp.svydesign.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Convert the uncalibrated design.",
            "symptom": "as_svrepdesign: a calibrated design cannot be "
            "converted (the calibration would have to be "
            "repeated on every replicate).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use type='JKn'.",
            "symptom": "as_svrepdesign: JK1 is for unstratified "
            "designs; this one has <H> strata.",
        },
    ],
    "assign_placebo_dates": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='empirical' (independent " "draws).",
            "symptom": "assign_placebo_dates: method must be "
            "'empirical' or 'proportional'; got "
            "<method>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the period column as time=.",
            "symptom": "assign_placebo_dates: require_observed " "needs time=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='empirical' with " "require_observed=True.",
            "symptom": "assign_placebo_dates: require_observed "
            "restricts each unit to its own set of "
            "dates, which a proportional allocation "
            "cannot respect.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Check the column names.",
            "symptom": "assign_placebo_dates: columns not " "found: <missing>.",
        },
    ],
    "bagged_forecast": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass a positive number of periods.",
            "symptom": "bagged_forecast: horizon must be at least " "1.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "E.g. forecaster='ets'.",
            "symptom": "bagged_forecast: forecaster must be a method "
            "name or a function.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Bind them in the function itself.",
            "symptom": "bagged_forecast: unexpected arguments "
            "<sorted(kwargs)> with a callable "
            "forecaster.",
        },
    ],
    "bal_tab": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Leave treat_type out, or code the treatment as a " "number.",
            "symptom": "bal_tab: treat_type='continuous' needs a numeric "
            "treatment; <treat> holds <t.dtype> values.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Check the weights (a matched sample needs at least "
            "one matched unit in every group; missing weights "
            "should be 0 for unmatched rows, not for all rows).",
            "symptom": "bal_tab: the weights of treatment group(s) <empty> "
            "sum to zero, so the group has no weighted mean.",
        },
    ],
    "balance_table": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use test='ttest' or 'ranksum'.",
            "symptom": "balance_table: unknown test <test>.",
        }
    ],
    "balance_vs_randomization": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the treat column.",
            "symptom": "balance_vs_randomization: need at "
            "least two treated and two control "
            "individuals.",
        }
    ],
    "bart_causal": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use cut_grid='auto'.",
            "symptom": "bart_causal: cut_grid must be 'auto', "
            "'quantile', 'uniform' or 'range'; got "
            "<cut_grid>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='bcf' or 'bart'.",
            "symptom": "bart_causal: method must be 'bcf' or 'bart'; got " "<method>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use estimand='ATE'.",
            "symptom": "bart_causal: estimand must be 'ATE', 'ATT' or "
            "'ATC'; got <estimand>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use the defaults (draws=1000, burnin=1000, " "chains=4).",
            "symptom": "bart_causal: draws >= 10, burnin >= 0, thin >= "
            "1, chains >= 1.",
        },
    ],
    "bayes_arima": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use init='stationary' for the exact likelihood.",
            "symptom": "sp.bayes_arima: init=<init> is not 'stationary' "
            "or 'conditional'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass data=<DataFrame>, or pass y as an array.",
            "symptom": "y=<y> names a column, but data= was not given.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "For instance lambda p: -0.5 * p['ar.L1'] ** 2.",
            "symptom": "sp.bayes_arima: log_prior must be a function of " "a dict.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Put every prior into log_prior.",
            "symptom": "sp.bayes_arima: log_prior replaces mean_prior "
            "and sigma2_prior.",
        },
    ],
    "bayes_custom": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass logpost=lambda theta, data: ...",
            "symptom": "sp.bayes_custom: logpost must be a callable "
            "returning the log posterior density.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass sampler= as well.",
            "symptom": "sp.bayes_custom: grad= is for sampler='nuts' or "
            "'hmc' and grid= for sampler='griddy'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass starting values with a finite log " "posterior.",
            "symptom": "sp.bayes_custom: the log posterior at init= is "
            "<lp0>; start the chain inside the support.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.bayes_custom(..., proposal_cov=[0.1, 0.1])",
            "symptom": "sp.bayes_custom: the Laplace covariance at the "
            "posterior mode is not available (<exc>). Pass "
            "proposal_cov= (for example a diagonal of "
            "plausible posterior variances).",
        },
    ],
    "bayes_shrink": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop g_prior=, or pass prior='pointmass'.",
            "symptom": "sp.bayes_shrink: g_prior is a positive number "
            "and belongs to prior='pointmass'.",
        }
    ],
    "bds": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop them; the test needs consecutive observations.",
            "symptom": "bds: the series has missing values.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": 'sp.bds(df, "resid")',
            "symptom": "bds: y= names the column to test.",
        },
    ],
    "best_subset": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Screen first with sp.lasso_select or sp.stepwise.",
            "symptom": "best_subset: <p> candidates; the exact search is "
            "limited to <_MAX_CANDIDATES>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Omit max_vars to search every size.",
            "symptom": "best_subset: max_vars=<max_vars> must be at " "least 1.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop them from x.",
            "symptom": "best_subset: candidate(s) <bad> are constant or "
            "collinear with the forced regressors.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop the redundant column(s) from x.",
            "symptom": "best_subset: the candidates are perfectly " "collinear.",
        },
    ],
    "beveridge_nelson": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use ic='bic' or ic='aic'.",
            "symptom": "sp.beveridge_nelson: ic=<ic> is not 'aic' " "or 'bic'.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a longer series.",
            "symptom": "sp.beveridge_nelson: <level.size> " "observations are too few.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Add arma=True, or pass an integer max_order.",
            "symptom": "sp.beveridge_nelson: max_order=(P, Q) is "
            "the grid of the ARMA search.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower max_order or use a longer series.",
            "symptom": "sp.beveridge_nelson: max_order=<pmax> with " "<n> differences.",
        },
    ],
    "binscatter": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass method='binsreg' for the CCFF (2024) " "binscatter.",
            "symptom": "binscatter: method must be 'classic' or "
            "'binsreg', not <method>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass ties='stata' for the bins of Stata.",
            "symptom": "binscatter: ties must be None or 'stata', not " "<ties>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop ties= or quantiles=False.",
            "symptom": "binscatter: ties='stata' is about quantile bins, "
            "but quantiles=False asks for bins of equal width",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Add the fixed effects to controls as indicator "
            "columns, or use method='classic'.",
            "symptom": "binscatter(method='binsreg') does not absorb " "fixed effects",
        },
    ],
    "blp_instruments": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop those rows, or fill in the identifiers.",
            "symptom": "blp_instruments: missing values in the "
            "grouping column(s) <unlabelled> (column: "
            "number of rows).",
        }
    ],
    "bootstrap_series": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass a positive number of series.",
            "symptom": "bootstrap_series: n_boot must be at least " "1.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "At least two seasonal cycles (or 8 points) " "are needed.",
            "symptom": "bootstrap_series: <n> observations are too " "few.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Leave block_size=None for the default.",
            "symptom": "bootstrap_series: block_size=<block> must "
            "be between 1 and <n>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use boxcox='auto'.",
            "symptom": "bootstrap_series: boxcox=<boxcox> is not a "
            "number, 'auto' or None.",
        },
    ],
    "boxcox_ar": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'mle' is TSA's default; 'yule-walker' is faster.",
            "symptom": "sp.boxcox_ar: method=<method> is not 'mle' or "
            "'yule-walker'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "e.g. level=0.95.",
            "symptom": "sp.boxcox_ar: level=<level> is not between 0 and " "1.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Add a constant to make the series positive, or "
            "analyse it untransformed.",
            "symptom": "sp.boxcox_ar: the Box-Cox transformation needs a "
            "positive series; <int(np.sum(x <= 0.0))> values "
            "are zero or negative.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a longer series.",
            "symptom": "sp.boxcox_ar: <n> observations.",
        },
    ],
    "boxcox_lambda": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Shift the series or model it untransformed.",
            "symptom": "boxcox_lambda: Guerrero's method needs a "
            "strictly positive series.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Provide a longer series.",
            "symptom": "boxcox_lambda: <n> observations give fewer "
            "than two cycles of length <m>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use lower < upper, e.g. lower=-1, upper=2.",
            "symptom": "boxcox_lambda: lower=<lower> and upper=<upper> "
            "do not bracket an interval to search.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "No transformation is needed for such a series.",
            "symptom": "boxcox_lambda: the series does not vary within "
            "its cycles (it is constant), so there is no "
            "spread to stabilise.",
        },
    ],
    "c_statistic": [
        {
            "exception": "statspai.IdentificationFailure",
            "remedy": "Test fewer instruments at a time.",
            "symptom": "<what>: without <tested> the equation has "
            "<len(keep)> instruments for <X.shape[1]> "
            "regressors and is not identified.",
        }
    ],
    "cate_gain_curve": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Give the Series the index of data, or pass "
            "cate.to_numpy() if the values are already in "
            "row order.",
            "symptom": "cate_gain_curve: the index of the cate "
            "Series does not match the index of data, so "
            "the predictions cannot be paired with rows.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Code the column as numbers: 0/1 for a two-arm "
            "treatment, or the dose.",
            "symptom": "cate_gain_curve: the <role> column <col> is "
            "not numeric (dtype <data[col].dtype>).",
        },
    ],
    "cate_pretrend_test": [
        {
            "alternative": "sp.did_forest",
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Fit sp.causal_forest(..., id=, time=, "
            "fe='twoway'); for staggered designs "
            "sp.did_forest() reports its own pre-trend "
            "test.",
            "symptom": "<context> needs a causal forest with "
            "fixed effects (fe=...).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use time_effects='common'.",
            "symptom": "<context>: time_effects must be 'common' " "or 'by_group'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use a design in which units stay treated " "once treated.",
            "symptom": "<context> needs an absorbing (staggered) "
            "treatment so that leads relative to the "
            "adoption period are defined.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use n_groups >= 2 or pass two or more " "labels.",
            "symptom": "<context>: need at least two groups.",
        },
    ],
    "causal_discovery": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Choose one of: notears, pc, fci, ges, " "lingam.",
            "symptom": "Unknown causal_discovery method <method>. "
            "Expected one of: <sorted(valid)>.",
        }
    ],
    "centrography": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'crimestat' or 'none'.",
            "symptom": "centrography: unknown ellipse_correction "
            "<ellipse_correction>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass one weight per point.",
            "symptom": "centrography: weights must be n finite "
            "non-negative numbers with a positive sum.",
        },
    ],
    "check_zeroinflation": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Refit without weights=.",
            "symptom": "check_zeroinflation: the fit used "
            "weights; the zero counts are defined for "
            "unweighted observations.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Fit the model with sp.poisson, sp.nbreg " "or sp.glm.",
            "symptom": "check_zeroinflation: the fit does not "
            "store its outcome (data_info['y']).",
        },
    ],
    "choo_siow": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "alpha=0.05 gives 95% intervals.",
            "symptom": "choo_siow: alpha must be in (0, 1), got <alpha>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Need at least one man type and one woman type.",
            "symptom": "choo_siow: no couples table.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Merge sparse types, or drop the type from the " "market.",
            "symptom": "choo_siow: some types have no singles (men "
            "<zero_single_m>, women <zero_single_w>); their "
            "surplus is +inf in the data, so the model is not "
            "estimable for them.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "The surplus is identified from couples relative to " "singles.",
            "symptom": "choo_siow: no couples in the data.",
        },
    ],
    "chow_test": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop or fill them first; dropping rows silently "
            "would move the break date.",
            "symptom": "chow_test: missing values in y or x.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "A regressor that is constant inside a regime cannot "
            "have its own coefficient there; leave it out of "
            "break_vars.",
            "symptom": "chow_test: the regressors are collinear within a " "regime.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Every observation needs a date to be placed in a " "regime.",
            "symptom": "chow_test: missing values in the time column " "<time>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Move the break, or let fewer coefficients change.",
            "symptom": "chow_test: a regime of <b - a> observations cannot "
            "identify <q> coefficients.",
        },
    ],
    "ci": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.ci(df, 'y', stat='means')",
            "symptom": "ci: stat=<stat> is not one of 'means', 'variances', 'sd', "
            "'proportions'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "method applies to stat='proportions'.",
            "symptom": "ci: method=<method> is not one of "
            "<list(_PROPORTION_METHODS)>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the variable.",
            "symptom": "ci: <name> has too few observations.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Recode the variable first.",
            "symptom": "ci: <name> must be coded 0 / 1 for a proportion.",
        },
    ],
    "cips": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower lags or drop the short units.",
            "symptom": "<fn>: the CADF regression could not be run for "
            "<len(failed)> unit(s) (too few periods for lags=<lags> "
            "and type=<type>, or collinear regressors; first: "
            "<failed[:5]>).",
        }
    ],
    "clark_west": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "h is the forecast horizon of the errors.",
            "symptom": "clark_west: h must be a positive integer, got " "<h>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Leave it out for h - 1.",
            "symptom": "clark_west: hac_lags must be a non-negative "
            "integer, got <hac_lags>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "alpha=0.05 is the usual level.",
            "symptom": "clark_west: alpha must lie strictly between 0 and "
            "1, got <alpha>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Align the two error series on their dates first.",
            "symptom": "clark_west: e1 has <a.shape[0]> errors and e2 has "
            "<b.shape[0]>; the two forecasts must cover the "
            "same periods.",
        },
    ],
    "classical_decompose": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use model='additive'.",
            "symptom": "classical_decompose: model=<model> is "
            "not 'additive' or 'multiplicative'.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "At least two full cycles and period >= 2 " "are needed.",
            "symptom": "classical_decompose: <n> observations "
            "are fewer than two cycles of period "
            "<m>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use model='additive'.",
            "symptom": "classical_decompose: a multiplicative "
            "decomposition needs a strictly positive "
            "series.",
        },
    ],
    "cnsreg": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='cls' (constrained least squares) or 'emd' "
            "(efficient minimum distance).",
            "symptom": "sp.cnsreg: method=<method> is not 'cls' or 'emd'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use vce='robust', or cluster='<column>'.",
            "symptom": "sp.cnsreg: vce=<vce> is not 'ols', 'robust', 'hc2' or "
            "'hc3'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass constraints='x1 + x2 = 1', or use sp.regress.",
            "symptom": "sp.cnsreg: no constraint given.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Remove constraints.",
            "symptom": "sp.cnsreg: <q> independent constraints on <k> "
            "coefficients leave nothing to estimate.",
        },
    ],
    "conformal_regression": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop or fill them before predicting.",
            "symptom": "conformal_regression: newdata has rows "
            "with missing regressors.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "folds=10 is usual.",
            "symptom": "conformal_regression: folds must be a "
            "whole number from 2 to <available>, the "
            "number of rows; got <folds>.",
        },
    ],
    "corr2data": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the number of rows, e.g. n=1000.",
            "symptom": "sp.corr2data: n must be an integer, got <n>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "cov= already fixes the standard deviations.",
            "symptom": "sp.corr2data: pass corr= or cov=, not both.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop sds=, or pass corr= with sds=.",
            "symptom": "sp.corr2data: sds= cannot be combined with cov=; "
            "the covariance matrix holds the variances.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Check the entries above and below the diagonal.",
            "symptom": "sp.corr2data: the matrix must be finite and " "symmetric.",
        },
    ],
    "corrgram": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass p + q of the fitted ARMA model, or 0.",
            "symptom": "sp.corrgram: model_df=<model_df> is negative.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a longer series or fewer lags.",
            "symptom": "sp.corrgram: lags=<lags> with <n> observations.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use pac='regression' (the default).",
            "symptom": "sp.corrgram: pac=<pac> is not 'regression' or " "'yw'.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Autocorrelations need variation.",
            "symptom": "sp.corrgram: the series is constant.",
        },
    ],
    "cronbach_alpha": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass a list of two or more item columns.",
            "symptom": "cronbach_alpha: a scale needs at least two " "items.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "missing='pairwise' is the default of Stata's " "alpha.",
            "symptom": "cronbach_alpha: missing must be 'casewise' or "
            "'pairwise'; got <missing>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop constant items from the scale.",
            "symptom": "cronbach_alpha: item(s) <flat> do not vary.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Score the item as a number first.",
            "symptom": "cronbach_alpha: item <c> is not numeric.",
        },
    ],
    "cross_spectrum": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Align the two series first.",
            "symptom": "sp.cross_spectrum: the series have <xa.size> "
            "and <ya.size> observations; they must cover "
            "the same periods.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "A cross-spectrum needs at least four " "observations.",
            "symptom": "sp.cross_spectrum: <n> observations.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. spans=9 or spans=(5, 5).",
            "symptom": "sp.cross_spectrum: spans=<spans> must be " "positive integers.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass spans of at least 3.",
            "symptom": "sp.cross_spectrum: without smoothing the "
            "squared coherence is 1 at every frequency.",
        },
    ],
    "ctree": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop those rows first.",
            "symptom": "ctree: the outcome '<y>' has missing values.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "A tree needs data to test on.",
            "symptom": "ctree: fewer than two observations.",
        },
    ],
    "cumby_huizinga": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'estimator' for the 2SLS influence function, "
            "'efficient' to reproduce Stata's actest.",
            "symptom": "<what>: d_weight=<d_weight> is not "
            "'estimator' or 'efficient'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass vce='robust' (heteroskedasticity) or " "vce='iid'.",
            "symptom": "<what>: the test is for a single time series "
            "and is not defined for a cluster-robust "
            "covariance.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower q or s.",
            "symptom": "<what>: <T> observations cannot identify "
            "autocorrelations up to lag <q + s>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "q >= 0 is the MA order under H0, s >= 1 the "
            "number of lags tested.",
            "symptom": "<what>: <name> must be an integer; got " "<value>.",
        },
    ],
    "cumulative_periodogram_test": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. alpha=0.05.",
            "symptom": "sp.<who>: alpha=<alpha> is not " "between 0 and 1.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'frequency' is Stata's wntestb, "
            "'ordinate' R's bartlettB.test.",
            "symptom": "sp.<who>: line=<line> is not " "'frequency' or 'ordinate'.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "The test needs at least four " "observations.",
            "symptom": "sp.<who>: <n> observations.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "There is no variance to " "decompose.",
            "symptom": "sp.<who>: the series is " "constant.",
        },
    ],
    "cuped": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='cuped' (default), 'cupac' or 'lin'.",
            "symptom": "method must be one of <list(_METHODS)>; got <method>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Without covariates use sp.difference_in_means.",
            "symptom": "cuped: no covariates given.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Encode categorical covariates as indicators first.",
            "symptom": "cuped: covariates must be numeric; got <non_numeric>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use fewer covariates.",
            "symptom": "cuped: <len(frame)> complete rows for "
            "<len(covariates)> covariates.",
        },
    ],
    "cv_error": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass an sp.regress formula.",
            "symptom": "sp.cv_error: formula must be a string 'y ~ x', got "
            "<formula>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the estimation data.",
            "symptom": "sp.cv_error: data must be a pandas DataFrame.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the missing values of the model variables.",
            "symptom": "sp.cv_error: <n> complete rows; cross-validation "
            "needs three.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop those rows or use k-fold cross-validation.",
            "symptom": "sp.cv_error: <int((h >= 1 - 1e-10).sum())> rows "
            "have leverage 1, so their leave-one-out prediction "
            "is undefined (a factor level or a parameter fitted "
            "by one row).",
        },
    ],
    "ddc": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "use 'nfxp', 'ccp' or 'npl'",
            "symptom": "method=<method> is not supported",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "use 'partial' (Rust's stage 2) or 'full' (stage 3)",
            "symptom": "stage=<stage> is not supported",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "use method='nfxp' with stage='full'",
            "symptom": "stage='full' maximises the full likelihood by nested "
            "fixed point",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "use 'hessian', 'opg' or 'sandwich'",
            "symptom": "vce=<vce> is not supported",
        },
    ],
    "dgp_ddc": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "e.g. increment_probs=(0.35, 0.60, 0.05)",
            "symptom": "increment_probs must be non-negative and sum to one",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "pass a discount factor below one",
            "symptom": "sp.dgp_ddc: beta must be in [0, 1)",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "increase the panel dimensions",
            "symptom": "need n_units >= 1, n_periods >= 1 and n_states >= " "2",
        },
    ],
    "did_multiplegt_stat": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass estimator='was' or estimator=('as', " "'was').",
            "symptom": "did_multiplegt_stat: estimator must be "
            "'as', 'was' or both; got <estimator>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass exact_match=False, or drop " "estimation_method=.",
            "symptom": "did_multiplegt_stat: "
            "estimation_method='ra' belongs to "
            "exact_match=False; with exact matching "
            "there is no regression.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Recode the treatment as a number.",
            "symptom": "did_multiplegt_stat: treatment column "
            "<treat> must be numeric.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Aggregate to one row per unit and period " "first.",
            "symptom": "did_multiplegt_stat: the data hold more "
            "than one row for some unit and period.",
        },
    ],
    "discrim": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use variance='unbiased' or variance='ml'.",
            "symptom": "sp.discrim: unknown variance <variance>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "x=['x1', 'x2'].",
            "symptom": "sp.discrim: give at least one predictor in x.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Name the group variable.",
            "symptom": "sp.discrim: y=<y> is not a column of the data.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the group variable.",
            "symptom": "sp.discrim: <y> has <n_groups> group(s); "
            "discrimination needs two.",
        },
    ],
    "disparity_decompose": [
        {
            "alternative": "sp.disparity_decompose",
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='pocr', 'smi' or " "'fixed_level'.",
            "symptom": "Unknown method <method>.",
        },
        {
            "alternative": "sp.disparity_decompose",
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop target_level, or pass " "method='fixed_level'.",
            "symptom": "target_level applies to "
            "method='fixed_level' only, not "
            "<method>.",
        },
        {
            "alternative": "sp.disparity_decompose",
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='pocr' or 'smi' with " "intermediates.",
            "symptom": "intermediates apply to method='pocr' and " "'smi' only.",
        },
        {
            "alternative": "sp.disparity_decompose",
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Recode the group indicator to 0/1.",
            "symptom": "group <group> must be coded 0 "
            "(reference) and 1 (comparison).",
        },
    ],
    "dispersiontest": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'greater' (overdispersion), 'less' or " "'two.sided'.",
            "symptom": "dispersiontest: alternative=<alternative> is "
            "not one of <_ALTERNATIVES>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use trafo=None, 1 or 2.",
            "symptom": "dispersiontest: trafo=<trafo> is not None, a "
            "number or a callable.",
        },
    ],
    "diversity_index": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the species and grouping columns for " "NaNs.",
            "symptom": "No records remain after dropping rows with "
            "missing group or species values.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass long-format records with species= "
            "instead, or reshape to a site-by-species "
            "matrix.",
            "symptom": "Matrix input must be 1-D (one site) or 2-D "
            "(sites x species).",
        },
    ],
    "dm_test": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'greater' says method 2 is the more accurate one.",
            "symptom": "dm_test: alternative=<alternative> is not "
            "'two-sided', 'less' or 'greater'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'bartlett' when 'acf' gives a negative variance.",
            "symptom": "dm_test: varestimator=<varestimator> is not 'acf' or "
            "'bartlett'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "h is the forecast horizon of the errors.",
            "symptom": "dm_test: h must be a positive integer, got <h>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "power=2 for squared errors, 1 for absolute errors.",
            "symptom": "dm_test: power must be positive, got <power>.",
        },
    ],
    "doctor": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. timeout=5.0.",
            "symptom": "doctor: timeout must be a positive number of seconds, "
            "got <timeout>",
        }
    ],
    "dwtest": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Refit without weights to run this test.",
            "symptom": "dwtest: not available after a weighted fit; the null "
            "distribution is that of unweighted least-squares "
            "residuals.",
        }
    ],
    "eacf": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Row 0 alone is the sample ACF: use sp.corrgram.",
            "symptom": "sp.eacf: ar_max must be at least 1.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower ar_max / ma_max or use a longer series.",
            "symptom": "sp.eacf: <n> observations for ar_max=<nar>, ma_max=<nma "
            "- 1>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Autocorrelations need variation.",
            "symptom": "sp.eacf: the series is constant.",
        },
        {
            "exception": "statspai.NumericalInstability",
            "remedy": "Lower ar_max or ma_max.",
            "symptom": "sp.eacf: the iterated regressions produced non-finite "
            "values.",
        },
    ],
    "ecdf": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Encode it as a number first.",
            "symptom": "ecdf: the variable is not numeric.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Set them to missing or drop them.",
            "symptom": "ecdf: the variable holds infinite values.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the data.",
            "symptom": "ecdf: no non-missing observations.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.ecdf(df, 'income')",
            "symptom": "ecdf: name the column with x= when data is a " "DataFrame.",
        },
    ],
    "efc_welfare": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use demand='linear' (the paper's baseline).",
            "symptom": "demand must be 'linear', 'probit' or "
            "'quadratic', got <demand>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use se_method='delta' or 'bootstrap'.",
            "symptom": "se_method must be 'delta' or 'bootstrap', got " "<se_method>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. alpha=0.05.",
            "symptom": "sp.efc_welfare: alpha must be in (0, 1); got " "<alpha>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Cost must be observed for everyone with coverage " "== 1.",
            "symptom": "<cost> is missing for some covered " "observations",
        },
    ],
    "eivreg": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the data as a DataFrame.",
            "symptom": "sp.eivreg: data must be a pandas DataFrame.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use weights_as='analytic' ([aw=]) or 'frequency' "
            "([fw=]); for a sampling-weight variance bootstrap the "
            "estimator.",
            "symptom": "sp.eivreg: weights_as=<weights_as> is not 'analytic' "
            "or 'frequency'. Stata's eivreg has no sampling-weight "
            "variance.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use alpha=0.05 for 95% intervals.",
            "symptom": "sp.eivreg: alpha=<alpha> is not in (0, 1).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop '- 1' / '0 +' from the formula.",
            "symptom": "sp.eivreg: the model has no intercept. The correction "
            "measures the error variance around the mean, which "
            "needs one.",
        },
    ],
    "esize": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the grouping column for near-empty groups.",
            "symptom": "esize: each group needs at least two observations.",
        }
    ],
    "estat": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'hettest' with a list to test chosen regressors.",
            "symptom": "sp.estat white: variables= takes 'rhs' or 'fitted'; "
            "White's test uses every regressor.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "rhs= applies to 'reset' (ovtest) and 'hettest'; leave "
            "it out for this test.",
            "symptom": "sp.estat <test>: rhs=True is not an option of this " "test.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass one of them: rhs=True is variables='rhs'.",
            "symptom": "sp.estat hettest: rhs=True and variables= both choose "
            "what the error variance may depend on.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass powers= without version=.",
            "symptom": "sp.estat reset: version='stata' is powers=4; got "
            "powers=<powers>.",
        },
    ],
    "evidence_without_injustice": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass a function accepting a "
            "DataFrame and returning "
            "predictions.",
            "symptom": "predictor must be callable.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass a function accepting (data, " "protected_value).",
            "symptom": "scm_intervention must be " "callable.",
        },
        {
            "exception": "statspai.ConvergenceFailure",
            "remedy": "Check that predictor and "
            "scm_intervention work on bootstrap "
            "resamples, or increase n_boot.",
            "symptom": "EWI bootstrap only produced "
            "<n_ok>/<n_boot> valid "
            "replicates.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Provide at least two "
            "protected-attribute levels or "
            "explicit alternative_values.",
            "symptom": "Protected attribute <protected> "
            "has only one level; EWI test is "
            "undefined.",
        },
    ],
    "expected_instrument": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the unit-level data as a DataFrame.",
            "symptom": "sp.expected_instrument: data must be a "
            "pandas DataFrame; got "
            "<type(data).__name__>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass a function building the instrument " "from shocks.",
            "symptom": "instrument_fn must be callable as "
            "instrument_fn(data, shocks).",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Pass a non-empty DataFrame.",
            "symptom": "data has no rows.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use keep_draws=False for large n * " "n_draws.",
            "symptom": "keep_draws must be True, False or " "'auto'.",
        },
    ],
    "extremal_index": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'intervals', 'runs' or 'blocks'.",
            "symptom": "extremal_index: method=<method> is not " "supported.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower the threshold.",
            "symptom": "extremal_index: <n_exc> exceedance(s) of the "
            "threshold; at least 2 are needed.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "run_length is the number of non-exceedances "
            "that end a cluster.",
            "symptom": "extremal_index: run_length=<run_length> must "
            "be a positive integer.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "E.g. block=21 for months of trading days.",
            "symptom": "extremal_index: method='blocks' needs block= "
            "(a positive integer).",
        },
    ],
    "factor": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "order='r' sorts ML factors by explained variance "
            "(factanal); order='stata' by diag(L' Psi^-1 L) "
            "(Stata).",
            "symptom": "sp.factor: order=<order> is not 'r' or 'stata'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'pf', 'ipf', 'pcf' or 'ml'.",
            "symptom": "sp.factor: method=<method> is not one of <', "
            "'.join(_METHODS)>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Ask for fewer factors than variables.",
            "symptom": "sp.factor: n_factors=<n_factors> is not between 1 and " "<p>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass n_factors=; compare fits with lr_factors, aic and " "bic.",
            "symptom": "sp.factor: method='ml' needs n_factors.",
        },
    ],
    "fisher_test": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "alternative='two-sided' is Stata's Fisher's " "exact.",
            "symptom": "fisher_test: alternative must be 'two-sided', "
            "'less' or 'greater', got <alternative>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "alpha=0.05 gives a 95% interval.",
            "symptom": "fisher_test: alpha must be in (0, 1), got " "<alpha>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use alternative='two-sided'.",
            "symptom": "fisher_test: a one-sided alternative needs a 2 x "
            "2 table; this one is <obs.shape[0]> x "
            "<obs.shape[1]>.",
        },
    ],
    "fit_distribution": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'lmom' is for dist='gld' and 'gld_rs'.",
            "symptom": "fit_distribution: method=<method> must be " "'ml' or 'lmom'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "It applies to 'gld' and 'gld_rs'; use " "method='ml'.",
            "symptom": "fit_distribution: method='lmom' is not "
            "available for dist=<dist>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Provide a longer sample.",
            "symptom": "fit_distribution: <data.size> observations "
            "cannot identify the <n_params> parameters "
            "of dist=<dist>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the input series.",
            "symptom": "fit_distribution: the sample is constant, "
            "so no scale can be fitted.",
        },
    ],
    "fitstat": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use it after sp.logit / probit / ologit / oprobit / "
            "mlogit / poisson / nbreg / zip_model / zinb / hurdle "
            "/ tobit.",
            "symptom": "fitstat: this result stores no model and "
            "intercept-only log-likelihoods.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Refit with the current estimator.",
            "symptom": "fitstat: the result does not record its number of "
            "observations.",
        },
    ],
    "fluctuation_test": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "alpha=0.05 or 0.10 are the usual levels.",
            "symptom": "fluctuation_test: alpha must lie strictly "
            "between 0 and 1, got <alpha>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Giacomini and Rossi tabulate windows of 10% "
            "to 90% of the out-of-sample period.",
            "symptom": "fluctuation_test: window must be an integer "
            "in [2, <P>], got <window>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Leave it out for floor(P ** (1/3)).",
            "symptom": "fluctuation_test: hac_lags must be an "
            "integer in [0, <P - 1>], got <hac_lags>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "demean=True (the default) centres the loss "
            "differential before its long-run variance is "
            "estimated.",
            "symptom": "fluctuation_test: demean must be True or "
            "False, got <demean>.",
        },
    ],
    "forest_support": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use k=10.",
            "symptom": "forest_support(): k must be a positive " "integer.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use quantile=0.95, alpha=0.05.",
            "symptom": "forest_support(): quantile and alpha must lie " "in (0, 1).",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower k.",
            "symptom": "forest_support(): fewer reference rows than " "k.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower k.",
            "symptom": "forest_support(): the reference rows come "
            "from k or fewer units.",
        },
    ],
    "fourier_terms": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the number of periods.",
            "symptom": "fourier_terms: at least one row is needed.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "12 for monthly data, 52.18 for weekly data.",
            "symptom": "fourier_terms: period=<period> must be above " "1.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "More harmonics than half the period are " "collinear.",
            "symptom": "fourier_terms: K=<K> must be between 1 and "
            "period/2 = <per / 2>.",
        },
    ],
    "fracpoly": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass scale=True, or shift the variable.",
            "symptom": "fracpoly: <variable> has nonpositive values; "
            "fractional polynomials need x > 0 (Stata: "
            "'incorrectly scaled').",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Rename them before the call.",
            "symptom": "fracpoly: data already has columns <clash> (Stata: "
            "'already exist').",
        },
    ],
    "full_match": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Call sp.full_match(df, y, treat, covariates).",
            "symptom": "full_match: treat= and covariates= are required.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use alpha=0.05 for a 95% interval.",
            "symptom": "full_match: alpha must lie strictly between 0 and "
            "1, got <alpha>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use estimand='ATT'.",
            "symptom": "full_match: estimand must be ATT, ATC or ATE, got "
            "<estimand>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'propensity', 'logit', 'mahalanobis' or " "'euclidean'.",
            "symptom": "full_match: unknown distance <distance>.",
        },
    ],
    "fuzzy_did": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. estimators=('did', 'tc').",
            "symptom": "fuzzy_did: estimators must be among "
            "<list(_ORDER)>; got <list(estimators)>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use se_method='bootstrap' (fuzzydid's default).",
            "symptom": "fuzzy_did: se_method must be 'bootstrap', "
            "'analytic' or 'none'; got <se_method>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'exact' (default) or 'stata' to reproduce " "fuzzydid.",
            "symptom": "fuzzy_did: cic_quantile must be 'exact' or "
            "'stata'; got <cic_quantile>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'fuzzydid' (Stata) or 'Rfuzzydid' (R).",
            "symptom": "fuzzy_did: pooling must be 'fuzzydid' or "
            "'Rfuzzydid'; got <pooling>.",
        },
    ],
    "gev_fit": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='ml' for the r largest values per block.",
            "symptom": "gev_fit: r=<r> must be a positive integer, and 1 "
            "with method='pwm'.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use shorter blocks or a longer series.",
            "symptom": "gev_fit: <maxima.size> maxima cannot identify the "
            "three GEV parameters.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Give block=, or a table with one row per block.",
            "symptom": "gev_fit: r=<keep> needs several values per block.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "E.g. block=21 for monthly maxima of daily data.",
            "symptom": "gev_fit: block=<block> must be a positive integer.",
        },
    ],
    "gformula_survival": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass another name as time_var= and use it " "in the formula.",
            "symptom": "<fn>: time_var=<time_var> is already a "
            "column of the data; the period index is "
            "generated.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop or impute them first; the "
            "standardisation averages over every row.",
            "symptom": "<fn>: <int(bad)> rows have missing "
            "duration, event, treatment, weight or id "
            "values.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Round follow-up up to whole periods (e.g. " "months).",
            "symptom": "<fn>: duration must be a positive whole " "number of periods.",
        },
        {
            "exception": "statspai.IdentificationFailure",
            "remedy": "Drop redundant terms from the formula.",
            "symptom": "<fn>: the hazard model's regressors are " "collinear.",
        },
    ],
    "glmnet": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "For counts use sp.gamma_lasso(family='poisson').",
            "symptom": "glmnet: family must be 'gaussian', 'binomial' or "
            "'multinomial', got <family>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use rule='min'.",
            "symptom": "glmnet: rule must be 'min', '1se', 'aic', 'aicc' or "
            "'bic', got <rule>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Recode the outcome.",
            "symptom": "glmnet: a binomial outcome must be coded 0/1.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass x=[...].",
            "symptom": "glmnet: x (the predictor names) is required with a "
            "DataFrame.",
        },
    ],
    "gpd_fit": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "E.g. threshold=0.01, or nextremes=100.",
            "symptom": "gpd_fit: give exactly one of threshold= and " "nextremes=.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower the threshold.",
            "symptom": "gpd_fit: only <excess.size> observation(s) lie "
            "beyond the threshold; at least 3 are needed to fit "
            "two parameters.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Choose a number of exceedances smaller than n.",
            "symptom": "gpd_fit: nextremes=<nextremes> must lie in [3, <n - " "1>].",
        },
    ],
    "gph": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a longer series or another bandwidth.",
            "symptom": "sp.gph: <k> frequencies from <n> observations; between 3 "
            "and <(n - 1) // 2> are needed.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the series.",
            "symptom": "sp.gph: the series is constant.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use other frequencies (bandwidth=) or check the series.",
            "symptom": "sp.gph: a periodogram ordinate is zero, so its logarithm "
            "is not defined.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "m = n ** bandwidth frequencies; 0.5 is R's default.",
            "symptom": "sp.gph: bandwidth=<bandwidth> is not between 0 and 1.",
        },
    ],
    "gqtest": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'greater' tests a variance rising with order_by.",
            "symptom": "gqtest: alternative must be one of <_ALTERNATIVES>, "
            "got <alternative>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Refit without weights to run this test.",
            "symptom": "gqtest: not available after a weighted fit.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use point= nearer 0.5 or a smaller fraction=.",
            "symptom": "gqtest: inadmissible break point, or too many central "
            "observations left out: each segment needs more "
            "observations than the <k> coefficients.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the model and the break point.",
            "symptom": "gqtest: the first segment is fitted exactly (zero "
            "residual sum of squares), so the ratio is not "
            "defined.",
        },
    ],
    "guard": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass 'warn', 'strict' or 'off'.",
            "symptom": "sp.guard: mode must be one of <_MODES>; got <mode>.",
        }
    ],
    "gw_test": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "alpha=0.05 is the usual level.",
            "symptom": "gw_test: alpha must lie strictly between 0 and 1, "
            "got <alpha>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "More forecast periods are needed.",
            "symptom": "gw_test: <n> periods for <q> instruments.",
        },
        {
            "exception": "statspai.NumericalInstability",
            "remedy": "Drop a redundant instrument.",
            "symptom": "gw_test: the instruments times the loss differential "
            "are collinear, so the second-moment matrix cannot be "
            "inverted.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "One row of h_t per forecast period.",
            "symptom": "gw_test: the instruments have <H.shape[0]> rows for "
            "<d.size> loss differentials, or missing values.",
        },
    ],
    "hausman": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Choose one; sigmamore is the usual choice.",
            "symptom": "sp.hausman: sigmamore and sigmaless cannot both be " "set.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Fit both models on the same regressors.",
            "symptom": "sp.hausman: the two results share no coefficient.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use results of sp.regress, sp.iv or sp.panel.",
            "symptom": "sp.hausman: sigmamore / sigmaless need the "
            "disturbance variance of both models, which a result "
            "does not store.",
        },
    ],
    "hclust": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the missing values of the variables.",
            "symptom": "sp.hclust: <len(frame)> complete rows; clustering "
            "needs two.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use metric='sqeuclidean' with ward.D, centroid and "
            "median linkage.",
            "symptom": "sp.hclust: the <method> update produced undefined "
            "heights on <metric> distances.",
        },
    ],
    "hetprobit": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "The outcome needs both zeros and ones.",
            "symptom": "hetprobit: the outcome does not vary.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Name a variable that varies, or fit sp.probit.",
            "symptom": "hetprobit: every het= variable is constant or " "collinear.",
        },
    ],
    "hetregress": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='ml' (default) or method='twostep'.",
            "symptom": "hetregress: method=<method> is not 'ml' or " "'twostep'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='ml' for robust or cluster standard " "errors.",
            "symptom": "hetregress: method='twostep' has the conventional "
            "covariance only (as Stata's twostep).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='ml'.",
            "symptom": "hetregress: an OLS residual is exactly zero, so "
            "ln(e^2) is not defined for the variance "
            "equation.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop the redundant variable.",
            "symptom": "hetregress: the <what>= variables are collinear "
            "(with each other or the constant).",
        },
    ],
    "hierarchy": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": 'E.g. spec=[["country"], ["country", "state"]].',
            "symptom": "hierarchy: spec must be a non-empty list of "
            "non-empty key lists.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Fill or drop them before aggregating.",
            "symptom": "hierarchy: <int(work[value].isna().sum())> missing "
            "values in <value>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Add the key that distinguishes them to the last "
            "entry of spec, or aggregate first.",
            "symptom": "hierarchy: <int(dup.sum())> duplicated (series, "
            "period) rows at the bottom level <bottom_keys>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Fill the gaps (e.g. with zeros for counts) first.",
            "symptom": "hierarchy: the bottom level is unbalanced (<n_bad> "
            "missing series-period cells).",
        },
    ],
    "hill": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'standard' uses X(k+1) as the reference, 'evir' X(k).",
            "symptom": "hill: convention=<convention> must be 'standard' or " "'evir'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "E.g. k=100, or k=range(15, 200) for a Hill plot.",
            "symptom": "hill: k must be an integer number of order statistics.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Choose fewer order statistics.",
            "symptom": "hill: k must lie in [<lo>, <n - 1 + offset>] for n=<n> "
            "under convention=<convention>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use fewer order statistics (smaller k), or shift the "
            "series so that the tail is positive.",
            "symptom": "hill: the reference order statistic for k=<kk> is "
            "<ref>; the Hill estimator needs positive values.",
        },
    ],
    "hill_climb": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop the constant column(s).",
            "symptom": "hill_climb: column(s) <flat> are constant, so the "
            "Gaussian score of a node with zero variance is "
            "not defined.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass data_type='discrete' to treat every column as "
            "categorical, or encode / drop the categorical ones "
            "and pass data_type='gaussian'.",
            "symptom": "hill_climb: the columns mix categorical and "
            "numeric types (categorical: <[c for c, f in "
            "zip(cols, flags) if f]>).",
        },
    ],
    "histogram": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop them, or pass missing='drop'.",
            "symptom": "histogram: <name> has <n_dropped> missing values.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop or recode the infinite values.",
            "symptom": "histogram: <name> has an infinite value.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.histogram(df, 'x')",
            "symptom": "histogram: name the column when data is a " "DataFrame.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the series alone: sp.histogram(x).",
            "symptom": "histogram: column= applies only when data is a " "DataFrame.",
        },
    ],
    "huber_location": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the input.",
            "symptom": "huber_location: no non-missing values.",
        }
    ],
    "hypotheses": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop joint=, or drop equivalence=.",
            "symptom": "hypotheses: equivalence= is a test of one "
            "estimate at a time; it cannot be combined with "
            "joint=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Keep vcov=True in the call that made the table.",
            "symptom": "hypotheses: a joint test needs standard errors, "
            "which this table does not have.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": 'E.g. sp.hypotheses(fit, "x1 = 0") or '
            "sp.hypotheses(fit, joint=['x1', 'x2']).",
            "symptom": "hypotheses: pass a hypothesis (or joint=True / "
            "joint=[names]).",
        },
    ],
    "icc": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Refit with a random intercept only.",
            "symptom": "icc() is defined for random-intercept models only; with "
            "random slopes on <x_random> the intraclass correlation "
            "depends on the covariate values.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use a Gaussian (sp.mixed) or logit (sp.melogit, "
            "sp.meologit) random-intercept model.",
            "symptom": "icc() is not defined for a <family> GLMM: there is no "
            "residual variance on the linear-predictor scale (Stata's "
            "estat icc is likewise unavailable after mepoisson / "
            "menbreg / meglm gamma).",
        },
    ],
    "impactplot": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Plot the result returned by sp.causal_impact().",
            "symptom": "No detail table. Use causal_impact() result.",
        }
    ],
    "influence_measures": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "The fit needs more than k + 1 " "observations.",
            "symptom": "sp.influence_measures: too few "
            "observations to leave one out.",
        }
    ],
    "interactive": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use ui='none' to edit through actions= or the "
            "editor's methods without any interface.",
            "symptom": "ui must be 'auto', 'jupyter', 'window' or " "'none', got <ui>",
        }
    ],
    "ipolate": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Choose a new name; Stata's generate() does not "
            "overwrite either.",
            "symptom": "sp.ipolate: generate=<generate> is already a column "
            "of the data.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Interpolation needs numbers on both axes; convert a "
            "date to a number of periods (df[t].dt.year, or a "
            "Period's ordinal) first.",
            "symptom": "sp.ipolate: <label>=<name> is not numeric (dtype "
            "<col.dtype>).",
        },
    ],
    "iv_redundancy": [
        {
            "exception": "statspai.IdentificationFailure",
            "remedy": "Drop the collinear instruments from the list.",
            "symptom": "<what>: <tested> are collinear given the other " "instruments.",
        }
    ],
    "ivmte_bounds": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use the default 51, or more for basis_degree >= " "3.",
            "symptom": "sp.ivmte_bounds: shape_grid=<shape_grid> must "
            "be a whole number of at least 2, so that both "
            "ends of [0, 1] are on the grid.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass criterion_tol=1e-4 (R ivmte's default) or "
            "leave it at None for the residual-slack rule.",
            "symptom": "sp.ivmte_bounds: criterion_tol=<criterion_tol> "
            "must be a finite number that is not negative.",
        },
    ],
    "jackknife": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. lambda d: sp.regress('y ~ x', data=d).",
            "symptom": "sp.jackknife: statistic must be a function of a " "DataFrame.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check that the statistic runs on a sample with one "
            "row removed.",
            "symptom": "sp.jackknife: fewer than three replications " "succeeded.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop those rows first.",
            "symptom": "sp.jackknife: the cluster variable has missing " "values.",
        },
    ],
    "jarque_bera": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Encode it as a number first.",
            "symptom": "jarque_bera: <name> is not numeric.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop them, or pass missing='drop'.",
            "symptom": "jarque_bera: <name> has <n_dropped> missing " "values.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop or recode the infinite values.",
            "symptom": "jarque_bera: <name> has an infinite value.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the variable.",
            "symptom": "jarque_bera: <name> needs at least 3 "
            "observations that are not all equal.",
        },
    ],
    "johansen_lrtest": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Test one hypothesis per call.",
            "symptom": "johansen_lrtest: give exactly one of beta=, "
            "beta_known=, loading=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Give the matrix H in beta=.",
            "symptom": "johansen_lrtest: restricted_vectors= goes " "with beta=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Choose the rank with sp.johansen first.",
            "symptom": "johansen_lrtest: rank must be between 1 and "
            "<K - 1>, got <rank>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use fewer lags or a longer sample.",
            "symptom": "johansen_lrtest: <Y.shape[0]> observations "
            "are too few for <lags> lagged difference(s) "
            "of <K> series.",
        },
    ],
    "jwdid": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass method='ppmlhdfe' for count outcomes.",
            "symptom": "jwdid(method=<method>) is not supported; use one of "
            "None, 'regress', 'ppmlhdfe', 'poisson', 'logit'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "predict='xb' reports the ATT in log points.",
            "symptom": "jwdid(predict=<predict>) is not supported; use None, "
            "'mu' or 'xb'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop predict=, or pass method='ppmlhdfe'.",
            "symptom": "jwdid(predict=<predict>) needs a nonlinear method(); "
            "the linear model has a single scale.",
        },
    ],
    "kmeans": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the number of groups, e.g. k=3.",
            "symptom": "sp.kmeans: k=<k> must be a positive whole number.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use fewer groups or more observations.",
            "symptom": "sp.kmeans: <n> complete rows for k=<k> groups.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop n_init or use start='krandom'.",
            "symptom": "sp.kmeans: n_init > 1 needs random starts "
            "(start='krandom').",
        },
    ],
    "ksmirnov": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.ksmirnov(df, 'y', cdf='normal', cdf_params=(0, " "1))",
            "symptom": "ksmirnov: pass by= for the two-sample test or cdf= "
            "for the one-sample test.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop cdf_params=.",
            "symptom": "ksmirnov: cdf_params= goes with cdf=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop one of the two arguments.",
            "symptom": "ksmirnov: give by= (two samples) or cdf= (one "
            "sample), not both.",
        },
    ],
    "ktau": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the columns.",
            "symptom": "ktau: one of the variables does not vary.",
        }
    ],
    "kwallis": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the variable.",
            "symptom": "kwallis: every value is the same.",
        }
    ],
    "leave_out_mean": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the column(s) that define the peer " "groups.",
            "symptom": "leave_out_mean: group= needs at least one " "column.",
        },
        {
            "exception": "statspai.ColumnNotFound",
            "remedy": "Pass existing column names.",
            "symptom": "leave_out_mean: column(s) <missing> not in " "data.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop or fix the negative weights.",
            "symptom": "leave_out_mean: weights must be " "non-negative.",
        },
    ],
    "ljungbox": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the number of estimated ARMA parameters.",
            "symptom": "ljungbox: model_df cannot be negative.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "E.g. lags=10.",
            "symptom": "ljungbox: lags must be positive.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower lags=.",
            "symptom": "ljungbox: <top> lags need more than <n> " "observations.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "There is no autocorrelation to test.",
            "symptom": "ljungbox: the series is constant.",
        },
    ],
    "logit_gof": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Call sp.logit_gof(result) without groups=.",
            "symptom": "sp.logit_gof: the Hosmer-Lemeshow test is not "
            "available after a weighted fit; the Pearson test "
            "(groups=None) is.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "groups=10 is the usual choice.",
            "symptom": "sp.logit_gof: the Hosmer-Lemeshow test needs at "
            "least 3 groups.",
        },
    ],
    "loneway": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "alpha=0.05 gives a 95% interval.",
            "symptom": "loneway: alpha must lie strictly between 0 and 1, "
            "got <alpha>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Each group needs more than one observation overall.",
            "symptom": "loneway: at least two groups and one within-group "
            "degree of freedom are needed.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check that the outcome is not constant.",
            "symptom": "loneway: <y> takes a single value, so there is no "
            "variation to split between and within groups.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop exact=True for the asymptotic interval.",
            "symptom": "loneway: the exact interval is defined for groups of "
            "equal size.",
        },
    ],
    "lowess": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the variables as columns of a DataFrame.",
            "symptom": "sp.lowess: data must be a pandas DataFrame.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use convention='stata' or convention='r'.",
            "symptom": "sp.lowess: unknown convention <convention>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the share of the sample used in each local fit.",
            "symptom": "sp.lowess: bwidth=<bwidth> must lie in (0, 1].",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Set them to missing or drop those rows.",
            "symptom": "sp.lowess: y or x holds infinite values.",
        },
    ],
    "lprobust": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'mse-dpi', or pass h= directly.",
            "symptom": "lprobust: bwselect must be one of <_BWSELECT>; got "
            "<method>.",
        }
    ],
    "lrvar": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "The long-run variance needs variation.",
            "symptom": "sp.lrvar: a series is constant.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'bartlett', 'parzen', 'qs', 'tukey-hanning' or "
            "'truncated'.",
            "symptom": "sp.lrvar: kernel=<kernel> is not known.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 0 (none) or 1.",
            "symptom": "sp.lrvar: prewhite=<prewhite> is negative.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop adjust=True or set demean=True.",
            "symptom": "sp.lrvar: adjust=True corrects for the estimated mean "
            "and needs demean=True.",
        },
    ],
    "ltmle_msm": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use more data.",
            "symptom": "ltmle_msm: <n> rows are too few.",
        }
    ],
    "mad_sd": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "axis=0 gives one value per column, axis=1 one per row.",
            "symptom": "sp.mad_sd: axis must be 0, 1 or None for a DataFrame; "
            "got <axis>.",
        }
    ],
    "malmquist": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'dea' takes inputs and outputs in levels.",
            "symptom": "malmquist: method must be 'sfa' or 'dea'; got " "<method>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass method='dea', or leave them out.",
            "symptom": "malmquist: rts= and orientation= apply to "
            "method='dea' only.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='dea' for several outputs.",
            "symptom": "malmquist: method='sfa' takes one output column.",
        },
    ],
    "march_test": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower lags or use a longer series.",
            "symptom": "march_test: too few observations remain for the "
            "robust test.",
        }
    ],
    "match_analyses": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the table the analyses take.",
            "symptom": "data must be a DataFrame",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass one of the names in analyses.",
            "symptom": "reference <reference> is not one of the " "analyses",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'nothing', 'sign' or 'scale'.",
            "symptom": "up_to=<up_to> is not supported",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Agreement on the full data alone can be a " "coincidence.",
            "symptom": "n_subsets must be a positive integer",
        },
    ],
    "match_distance": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Call data.reset_index(drop=True) first.",
            "symptom": "match_distance: the index of data has "
            "duplicate labels, so the rows and columns of "
            "the matrix could not name the units.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "For instance terms=[{'type': 'mahalanobis', "
            "'on': ['x1', 'x2']}].",
            "symptom": "match_distance: give at least one term.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the matrix to the matcher directly.",
            "symptom": "match_distance: terms must be dicts; a matrix "
            "is already a distance.",
        },
    ],
    "meta_regression": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'REML', 'DL', 'ML', 'PM' or 'fixed'.",
            "symptom": "<who>: method must be one of "
            "<list(_core.TAU2_METHODS)>, got <method>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='REML', 'DL', 'ML' or 'PM' with " "hksj=True.",
            "symptom": "<who>: the Knapp-Hartung adjustment "
            "(hksj=True) belongs to the random-effects "
            "model.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use sp.meta_analysis for the model without " "moderators.",
            "symptom": "<who>: no moderators were passed.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use fewer moderators or more studies (k > p).",
            "symptom": "<who>: <k> studies cannot identify <p> "
            "coefficients and a residual variance.",
        },
    ],
    "mhbounds": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. gamma=[1.25, 1.5, 2].",
            "symptom": "mhbounds: every gamma must be a finite number >= " "1.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the strata and the support / weight filters.",
            "symptom": "mhbounds: no stratum holds treated and control "
            "units with both outcome values, so the "
            "Mantel-Haenszel test is undefined.",
        },
    ],
    "midas": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Build the lag columns with sp.midas_lags.",
            "symptom": "midas: data must be a pandas DataFrame.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "x=['x_1', 'x_2', ...], most recent first.",
            "symptom": "midas: x is the list of lag columns, not one column " "name.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "n_theta=2 is the usual exponential Almon.",
            "symptom": "midas: n_theta must be a positive integer, got " "<n_theta>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Check the names in y, x and exog.",
            "symptom": "midas: column(s) <missing> are not in the data.",
        },
    ],
    "midas_lags": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "m=3 for monthly data in quarters.",
            "symptom": "midas_lags: m and lags must be positive integers, "
            "got m=<m>, lags=<lags>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Pass the full high-frequency series.",
            "symptom": "midas_lags: n_low=<n_low> periods need <n_low * "
            "m> values, got <v.size>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Trim the series to whole low-frequency periods or "
            "pass n_low.",
            "symptom": "midas_lags: <v.size> high-frequency values are "
            "not a multiple of m=<m>.",
        },
    ],
    "mkspline": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "order=3 gives cubic B-splines.",
            "symptom": "mkspline: bspline=True does not combine with cubic= "
            "or marginal=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "order=3 (cubic) is the default.",
            "symptom": "mkspline: order must be 1, 2 or 3; got <order>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Stata's default is 0.01.",
            "symptom": "mkspline: bsepsilon must be nonnegative; got " "<bsepsilon>.",
        },
    ],
    "mle": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'auto', 'complex' or 'numeric'.",
            "symptom": "mle: derivatives=<derivatives> is not one of "
            "<_DERIVATIVES>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass loglik=lambda theta, data: ...",
            "symptom": "mle: loglik must be a callable returning the "
            "per-observation log-likelihood.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'oim', 'opg', 'robust' or 'cluster'.",
            "symptom": "mle: vce=<vce> is not supported.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass cluster=<column name or labels>.",
            "symptom": "mle: vce='cluster' needs cluster=.",
        },
    ],
    "mmhc": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use sp.hill_climb(required=...) to impose it without the "
            "restriction.",
            "symptom": "mmhc: the required arc (<a>, <b>) joins two variables "
            "the tests found separable.",
        }
    ],
    "mmpc": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass data_type='discrete' or 'gaussian'.",
            "symptom": "mmpc: the columns mix categorical and numeric types "
            "(categorical: <[c for c, f in zip(cols, flags) if "
            "f]>).",
        }
    ],
    "mmqreg": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass x='col' or a list of columns.",
            "symptom": "mmqreg: give at least one regressor.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. quantile=0.25 (not 25).",
            "symptom": "mmqreg: quantile=<quantile> is not strictly between 0 "
            "and 1.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'gls', 'robust', 'cluster' or 'cluster <var>'.",
            "symptom": "mmqreg: vce=<vce>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass vce='cluster', cluster='<column>'.",
            "symptom": "mmqreg: vce='cluster' and cluster= go together.",
        },
    ],
    "model_average": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'jma', 'mma', 'aic' or 'bic'.",
            "symptom": "sp.model_average: method=<method> is not one "
            "of <', '.join(_METHODS)>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass a list of formulas with the same outcome.",
            "symptom": "sp.model_average: at least two candidate "
            "formulas are needed.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop names= to use m1, m2, ...",
            "symptom": "sp.model_average: names= must give one "
            "distinct label per formula.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Averaging compares fits of one outcome.",
            "symptom": "sp.model_average: the formulas have different "
            "outcomes (<outcomes>).",
        },
    ],
    "moulton": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use icc='moulton' or icc='anova'.",
            "symptom": "sp.moulton: icc=<icc> is not one of <list(_ICC)>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a grouping column with several groups.",
            "symptom": "sp.moulton: cluster='<cluster>' has <n_groups> "
            "group; the intraclass correlation needs at least "
            "two.",
        },
    ],
    "mq": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "variant='mts' is R MTS::mq, 'ljung_box' Stata wntstmvq.",
            "symptom": "mq: variant must be 'mts' or 'ljung_box', got " "<variant>.",
        }
    ],
    "msprt": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "tau is the prior standard deviation of the effect in "
            "outcome units, e.g. the effect size you hope to detect.",
            "symptom": "tau must be a positive number; got <tau>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "E.g. alpha=0.05.",
            "symptom": "alpha must be in (0, 1); got <alpha>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop sigma= to use the running sample variances.",
            "symptom": "sigma must be a positive number; got <sigma>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Compare two arms at a time.",
            "symptom": "sp.msprt: <treat> must take exactly two values; found "
            "<len(levels)>.",
        },
    ],
    "mte": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use propensity_model='logit', 'probit' or 'linear'.",
            "symptom": "propensity_model=<propensity_model> is not supported.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use integration='exact' or 'grid'.",
            "symptom": "integration=<integration> is not supported.",
        },
    ],
    "ndiffs": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 0.10, 0.05, 0.025 or 0.01.",
            "symptom": "ndiffs: alpha=<alpha> has no tabulated KPSS critical " "value.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use max_d=2.",
            "symptom": "ndiffs: max_d cannot be negative.",
        },
    ],
    "nlcom": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "alpha is 1 minus the confidence level, e.g. 0.05.",
            "symptom": "nlcom: alpha must be in (0, 1), got <alpha>.",
        }
    ],
    "noether_test": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "The sign test has nothing to count.",
            "symptom": "noether_test: every pair difference is zero.",
        }
    ],
    "noisy_covariates": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'ATE' for a 0/1 treatment, 'LATE' with "
            "an instrument, or 'partially_linear' for a "
            "continuous treatment.",
            "symptom": "estimand must be one of <_ESTIMANDS>; got " "<estimand>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. alpha=0.05.",
            "symptom": "sp.noisy_covariates: alpha must be in (0, " "1).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use n_folds=2 as in the paper.",
            "symptom": "n_folds must be an integer >= 2; got " "<n_folds>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the noisy covariate columns in " "covariates=.",
            "symptom": "at least one covariate is required.",
        },
    ],
    "nsdiffs": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the seasonal period, or use sp.ndiffs.",
            "symptom": "nsdiffs: non-seasonal data (period=1) have no "
            "seasonal difference.",
        }
    ],
    "oneway": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'bonferroni', 'sidak', 'scheffe' or 'tukey'.",
            "symptom": "oneway: unknown compare <compare>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Each group needs more than one observation overall.",
            "symptom": "oneway: no within-group degrees of freedom.",
        },
    ],
    "pagan_hall": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Pass indicators observed on the whole estimation " "sample.",
            "symptom": "<what>: the indicator variables contain missing "
            "or infinite values.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass indicators that vary.",
            "symptom": "<what>: no indicator variable varies over the " "sample.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Align the indicators with the estimation sample.",
            "symptom": "<what>: indicators has <Psi.shape[0]> rows; the "
            "estimation sample has <n>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'ivlev' (ivhettest's default) or pass the "
            "indicator variables.",
            "symptom": "<what>: indicators=<indicators> is not one of "
            "<list(_INDICATOR_SETS)>, a list of columns or an "
            "array.",
        },
    ],
    "panel_match": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass covariates=[...] or use refinement='none'.",
            "symptom": "refinement=<refinement> needs covariates",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use se_method='bootstrap' with qoi='ate'.",
            "symptom": "the ATE has only the bootstrap standard error",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Shorten lag, set match_missing=True, drop "
            "exact_match / restrict_control_period, or use "
            "fewer leads.",
            "symptom": "no treated observation has a matched set",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop placebo_test or shorten lag.",
            "symptom": "no matched set observes the outcome over the "
            "whole history window",
        },
    ],
    "panel_var": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'fe' (same as 'ols') is within-transformed OLS.",
            "symptom": "panel_var: method must be 'gmm' or 'fe', got " "<method>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Leave vce= out, or pass method='fe'.",
            "symptom": "panel_var: the GMM standard errors are robust "
            "(Windmeijer-corrected for two steps); vce=<vce> is "
            "an option of method='fe'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'fod' keeps more observations in unbalanced " "designs.",
            "symptom": "panel_var: transformation must be 'fod' or 'fd', "
            "got <transformation>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'twostep' reports Windmeijer-corrected errors.",
            "symptom": "panel_var: steps must be 'onestep' or 'twostep', "
            "got <steps>.",
        },
    ],
    "path_analysis": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass group=<column>, or write a single " "modifier.",
            "symptom": "path_analysis: a c(...) modifier gives one "
            "value per group and needs group=.",
        }
    ],
    "pca": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the number of components to keep, e.g. 2.",
            "symptom": "sp.pca: n_components must be a whole number, got "
            "<n_components>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Ask for at most as many components as variables.",
            "symptom": "sp.pca: n_components=<n_components> is not between 1 and "
            "<p>.",
        },
    ],
    "pcorr": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass at least one variable to correlate y with.",
            "symptom": "sp.pcorr: x= names no variable.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Leave y out of x.",
            "symptom": "sp.pcorr: <y> is both y and one of x.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Name each variable once.",
            "symptom": "sp.pcorr: x= repeats a variable: <xs>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Encode the variables as numbers first.",
            "symptom": "sp.pcorr: <not_numeric> are not numeric.",
        },
    ],
    "periodogram": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Choose one of the four estimators.",
            "symptom": "sp.periodogram: method=<method> is not 'raw', "
            "'smoothed', 'lagwindow' or 'ar'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "ic chooses the order of method='ar'.",
            "symptom": "sp.periodogram: ic=<ic> is not 'aic' or 'bic'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop ic=, or drop order= to let the criterion " "choose.",
            "symptom": "sp.periodogram: ic=<ic> chooses the "
            "autoregressive order; it applies only to "
            "method='ar' without order=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='lagwindow', or drop window_lags=.",
            "symptom": "sp.periodogram: window_lags= applies only to "
            "method='lagwindow'.",
        },
    ],
    "pggls": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass model='pooling', 'within' or 'fd'.",
            "symptom": "sp.pggls: model=<model> is not one of " "<list(_MODELS)>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Leave it at 'auto'.",
            "symptom": "sp.pggls: omega=<omega> is not 'auto', 'pairwise' or " "'ml'.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the id column.",
            "symptom": "sp.pggls needs two or more units.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use more periods or units.",
            "symptom": "sp.pggls(model=<model>): <n> rows for <k> " "coefficients.",
        },
    ],
    "phillips_ouliaris": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop those rows (the test needs a " "contiguous sample).",
            "symptom": "phillips_ouliaris: the series have missing "
            "or infinite values.",
        }
    ],
    "pls": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "x=['x1', 'x2'].",
            "symptom": "sp.pls: give at least one predictor in x.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the missing values.",
            "symptom": "sp.pls: <n> complete rows; PLS needs at least three.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "At most min(n - 1, number of predictors) components.",
            "symptom": "sp.pls: n_components=<n_components> must be a whole "
            "number in 1..<a_max>.",
        },
    ],
    "pooled_price_ratio": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. upto_quantile=0.8.",
            "symptom": "sp.pooled_price_ratio: upto_quantile must " "be in (0, 1]",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. alpha=0.05.",
            "symptom": "sp.pooled_price_ratio: alpha must be in "
            "(0, 1); got <alpha>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Pass the risk distribution of a market " "segment.",
            "symptom": "need at least two probabilities",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass predicted loss probabilities, not an " "index.",
            "symptom": "probabilities must lie in [0, 1]",
        },
    ],
    "positive_correlation_test": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='biprobit' or " "method='residuals'.",
            "symptom": "method must be 'biprobit' or " "'residuals', got <method>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. alpha=0.05.",
            "symptom": "sp.positive_correlation_test: "
            "alpha must be in (0, 1); got "
            "<alpha>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='residuals' for weighted " "data.",
            "symptom": "weights are supported only with " "method='residuals'",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use fewer covariates or more data.",
            "symptom": "only <n> complete observations",
        },
    ],
    "power_onecorrelation": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'two-sided', 'greater' or 'less'.",
            "symptom": "power_onecorrelation: unknown " "alternative <alternative>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass direction='upper' (ra > r0) or " "'lower'.",
            "symptom": "power_onecorrelation: direction must be "
            "'upper' or 'lower', got <direction>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. alpha=0.05.",
            "symptom": "alpha must lie in (0, 1), got <alpha>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass power=0.8 with n= or effect_size=.",
            "symptom": "power_onecorrelation: give two of n, "
            "effect_size and power (power strictly "
            "between 0 and 1).",
        },
    ],
    "power_ttest": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'two-sample', 'one-sample' or 'paired'.",
            "symptom": "power_ttest: unknown type <type>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'two-sided', 'greater' or 'less'.",
            "symptom": "power_ttest: unknown alternative <alternative>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "e.g. sp.power_ttest(delta=0.5, power=0.8)",
            "symptom": "power_ttest: give exactly two of n, delta and "
            "power; the third is computed (<given> given).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "A test has power alpha when the effect is zero.",
            "symptom": "power_ttest: power must lie between alpha " "(<alpha>) and 1.",
        },
    ],
    "prais": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='prais' (Prais-Winsten) or 'corc'.",
            "symptom": "sp.prais: method=<method> is not 'prais' or 'corc'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use rhotype='regress' (the default).",
            "symptom": "sp.prais: rhotype=<rhotype> is not one of <', "
            "'.join(_RHOTYPES)>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use vce='ols' or vce='robust'.",
            "symptom": "sp.prais: vce=<vce> is not 'ols', 'robust', 'hc2' or " "'hc3'.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop or fill the incomplete periods so that the rows "
            "are consecutive.",
            "symptom": "sp.prais: <len(data) - n> row(s) have a missing value "
            "in the model variables, which leaves a gap in the "
            "series.",
        },
    ],
    "private_info_bound": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use model='probit'.",
            "symptom": "model must be 'probit' or 'linear', got " "<model>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use e.g. alpha=0.05.",
            "symptom": "alpha must be in (0, 1), got <alpha>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use n_boot=0 for no bootstrap or e.g. " "1000.",
            "symptom": "n_boot must be >= 0, got <n_boot>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Include the interactions in your basis " "columns.",
            "symptom": "interact= applies to the built-in basis " "only",
        },
    ],
    "prtest": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Check the variable.",
            "symptom": "prtest: the standard error under the null is zero "
            "(every observation is the same), so the statistic is "
            "not defined.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.prtest(n=50, proportion=0.52, p=0.4)",
            "symptom": "prtest: y / by / other name columns of data; pass "
            "data, or the summary statistics n= and proportion=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.prtest(n=50, proportion=0.52, p=0.4)",
            "symptom": "prtest: give data and y, or both n= and proportion=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass scalars for one sample, pairs for two.",
            "symptom": "prtest: n and proportion must describe the same one "
            "or two samples.",
        },
    ],
    "ps_blocks": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use t_max=1.96.",
            "symptom": "ps_blocks: t_max must be non-negative.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use the defaults of 3 treated and 3 controls.",
            "symptom": "ps_blocks: each block needs at least one treated "
            "unit and one control (n_min_treated, n_min_control "
            ">= 1, n_min >= 2).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Recode the treatment to a 0/1 indicator.",
            "symptom": "ps_blocks: treat must be coded 0/1.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower n_min_treated / n_min_control.",
            "symptom": "ps_blocks: fewer treated units or controls than "
            "one block needs.",
        },
    ],
    "ps_select": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "For instance candidates=['age', 'education'].",
            "symptom": "ps_select: give basic= or candidates=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "List each covariate once, in basic or in " "candidates.",
            "symptom": "ps_select: a covariate is listed twice "
            "(<sorted(overlap) or 'within one list'>).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use the defaults c_lin=1, c_qua=2.71.",
            "symptom": "ps_select: c_lin and c_qua must be non-negative.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Recode the treatment to a 0/1 indicator.",
            "symptom": "ps_select: treat must be coded 0/1.",
        },
    ],
    "pscore": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the DataFrame holding the treatment and " "covariates.",
            "symptom": "pscore: data must be a pandas DataFrame.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass either weights= or pscore=.",
            "symptom": "pscore: weights= weights the treatment model, which "
            "is not fitted when pscore= gives the score.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the covariates of the treatment model.",
            "symptom": "pscore: at least one covariate is needed.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use ps_model='logit' or ps_model='probit'.",
            "symptom": "pscore: ps_model must be 'logit' or 'probit', got "
            "<ps_model>.",
        },
    ],
    "quadrat_test": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "The book uses the default 3 x 3 grid.",
            "symptom": "quadrat_test: nx and ny must be positive "
            "integers with at least two cells, got nx=<nx>, "
            "ny=<ny>.",
        }
    ],
    "random_sample": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "They are alternative ways to set the sample " "size.",
            "symptom": "random_sample: give only one of n, prob, "
            "strata_n, strata_prob.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass strata=<column>, or use n / prob.",
            "symptom": "random_sample: strata_n / strata_prob need " "strata=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the data frame of units.",
            "symptom": "random_sample: strata= / cluster= need a data " "frame, not N.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass a DataFrame or an int N.",
            "symptom": "random_sample: data must be a DataFrame or the "
            "number of units.",
        },
    ],
    "ranksum": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the variable.",
            "symptom": "ranksum: every value is the same, so the ranks carry "
            "no information.",
        }
    ],
    "rd2d_plot": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass a DataFrame containing y, x1, x2, and " "treatment.",
            "symptom": "sp.rd2d_plot: `data` must be a pandas DataFrame; "
            "got <type(data).__name__>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass boundary=lambda x1: f(x1), or leave " "boundary=None.",
            "symptom": "sp.rd2d_plot: boundary must be callable or None",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use plot_type='scatter', 'heatmap', or " "'boundary_effects'.",
            "symptom": "plot_type must be 'scatter', 'heatmap', or "
            "'boundary_effects', got '<plot_type>'",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Re-estimate with rd2d(..., eval_points=...) or " "n_eval > 1.",
            "symptom": "plot_type='boundary_effects' requires a result "
            "from rd2d() with boundary eval points "
            "(approach='location' or 'distance').",
        },
    ],
    "recentered_iv": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the data as a DataFrame.",
            "symptom": "data must be a pandas DataFrame",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='recenter' or method='control'.",
            "symptom": "method must be 'recenter' or 'control', got " "<method>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use vce='robust', or pass cluster= for " "clustering.",
            "symptom": "vce must be one of <sorted(_VCE_TO_ROBUST) + "
            "['conley']>, got <vce>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use alpha=0.05 for 95% intervals.",
            "symptom": "alpha must be in (0, 1), got <alpha>",
        },
    ],
    "recommend": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass id= and time= (the unit and period columns).",
            "symptom": "recommend: the data look like a panel but more "
            "than one (unit, time) pair fits: <layouts>. "
            "Recommending without knowing which would treat a "
            "panel as a cross-section.",
        }
    ],
    "refresh_legend": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass one index per legend entry (None to skip "
            "an entry), or omit `sources` to match entries "
            "to artists by label.",
            "symptom": "refresh_legend: <len(sources)> sources for "
            "<len(entries)> legend entries",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Indices refer to "
            "ax.get_legend_handles_labels()[0]; use None "
            "for entries drawn from proxy artists.",
            "symptom": "refresh_legend: source <src> for entry <k> is "
            "not an index into the <len(handles)> labelled "
            "artists",
        },
    ],
    "replay_correction": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the p-value on the full data.",
            "symptom": "pvalue must lie in [0, 1], got <pvalue>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 0.05 for a 5 percent test.",
            "symptom": "alpha must lie in (0, 0.5), got <alpha>",
        },
    ],
    "reset_spec_counter": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the outcome's column name, or None to "
            "reset every outcome.",
            "symptom": "reset_spec_counter(y=<outcome>): the "
            "outcome must be a column name (str) or "
            "None.",
        }
    ],
    "ridge": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Add at least one regressor to the formula.",
            "symptom": "ridge: the model has no regressors to penalise.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check for missing values in the outcome and regressors.",
            "symptom": "ridge: <n> complete observation(s); at least 2 are " "needed.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop the constant column(s).",
            "symptom": "ridge: regressor(s) <bad> do not vary.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use strictly positive penalties.",
            "symptom": "ridge: lambda = 0 is least squares, which is not "
            "unique with at least as many regressors as "
            "observations.",
        },
    ],
    "ripley": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'G', 'F', 'K' or 'L'.",
            "symptom": "ripley: unknown function <function>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass function='L'.",
            "symptom": "ripley: linearized=True applies to the L function " "only.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass n_simulations=999.",
            "symptom": "ripley: n_simulations must be a non-negative integer, "
            "got <n_simulations>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass n_empty=1000.",
            "symptom": "ripley: n_empty must be a positive integer, got " "<n_empty>.",
        },
    ],
    "risk_class_selection": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the variables insurers price on.",
            "symptom": "covariates must name at least one " "variable",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. upto_quantile=0.8.",
            "symptom": "sp.risk_class_selection: upto_quantile " "must be in (0, 1]",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. alpha=0.05.",
            "symptom": "sp.risk_class_selection: alpha must be "
            "in (0, 1); got <alpha>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. n_draws=10.",
            "symptom": "n_draws must be at least 1",
        },
    ],
    "rmst": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the column names.",
            "symptom": "rmst: columns not found: <missing>",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Check the weight column.",
            "symptom": "rmst: weights must be finite and non-negative.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use se_method='ij' or 'greenwood'.",
            "symptom": "rmst: se_method='xie_liu' is a variance of the curve, "
            "not of its area.",
        },
    ],
    "robvar": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop or merge the small group.",
            "symptom": "robvar: a group has fewer than two observations.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check that the outcome is not constant.",
            "symptom": "robvar: <y> takes a single value within every group, "
            "so there are no deviations whose spread could be "
            "compared.",
        },
    ],
    "rolling": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'nonrobust' or 'hc1'.",
            "symptom": "rolling: vce must be one of <_VCE>, got <vce>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop the redundant term from the formula.",
            "symptom": "rolling: the regressors are collinear in the full " "sample.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a shorter window.",
            "symptom": "rolling: window=<window> exceeds the <n> usable "
            "observations.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a shorter window.",
            "symptom": "rolling: window=<window> periods is longer than the " "series.",
        },
    ],
    "rolling_var": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'historical', 'normal', 'ewma' or 'fit'.",
            "symptom": "rolling_var: method=<method> is not supported.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop es_rule= or use method='historical'.",
            "symptom": "rolling_var: es_rule=<es_rule> applies to "
            "method='historical' only.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop zero_mean= or use method='normal'.",
            "symptom": "rolling_var: zero_mean=True applies to "
            "method='normal' only (the EWMA method always has "
            "mean zero).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use an integer 1-9 (7 is R's default).",
            "symptom": "rolling_var: type=<type> is not one of R's "
            "quantile types 1-9.",
        },
    ],
    "rosenbaum_stratified": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass score='aligned_rank', or drop " "align=.",
            "symptom": "rosenbaum_stratified: align= only "
            "applies to score='aligned_rank'.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Coarsen the strata.",
            "symptom": "rosenbaum_stratified: no stratum "
            "contains both a treated individual and "
            "a control.",
        },
    ],
    "rreg": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass data=<DataFrame>.",
            "symptom": "rreg: data= is required.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass y= and x=, or formula='y ~ x1 + x2'.",
            "symptom": "rreg: the outcome and the regressors are needed.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use tol=0.01.",
            "symptom": "rreg: tol=<tol> must be positive.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use more data or fewer regressors.",
            "symptom": "rreg: <n_all> observation(s) for <p> coefficients.",
        },
    ],
    "runtest": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use ties='below' (Stata default) or 'drop'.",
            "symptom": "runtest: unknown ties rule <ties>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a longer series.",
            "symptom": "runtest: <N> observation(s) left; at least two are " "needed.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Choose a threshold inside the range of the data.",
            "symptom": "runtest: <n0> observation(s) at or below and <n1> "
            "above the threshold <cut>; the number of runs has no "
            "variance.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'median', 'mean' or a finite number.",
            "symptom": "runtest: threshold must be finite, got " "<threshold>.",
        },
    ],
    "sample_quantile": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use an integer 1-9 (7 is R's default).",
            "symptom": "sample_quantile: type=<type> is not one of "
            "R's quantile types 1-9.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass probabilities, e.g. 0.05, not " "percentages.",
            "symptom": "sample_quantile: probs must lie in [0, 1].",
        },
    ],
    "scdata": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Aggregate or drop the repeated unit-period rows first.",
            "symptom": "Duplicate (unit, time) rows in data.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a later treatment_time or a longer panel.",
            "symptom": "sp.scdata: Need at least 2 pre-treatment periods; got " "<T0>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "treatment_time must not be after the last period.",
            "symptom": "sp.scdata: Need at least 1 post-treatment period; got " "<T1>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Impute or drop the periods where the treated unit's "
            "outcome is missing.",
            "symptom": "The treated unit has missing outcome values.",
        },
    ],
    "sdtest": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop sd0=, or drop by= / other=.",
            "symptom": "sdtest: sd0= is the null of a one-sample test; two "
            "samples are tested against a ratio of one.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Check that the variable is not constant.",
            "symptom": "sdtest: <label> has no variation, so the test is not "
            "defined.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.sdtest(df, 'y', sd0=5); for two samples pass by= or "
            "other=.",
            "symptom": "sdtest: a one-sample test needs sd0=, the positive "
            "standard deviation under the null.",
        },
    ],
    "seasonal_dummies": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "E.g. sp.seasonal_dummies(len(y), 4).",
            "symptom": "seasonal_dummies: period must be at least 2 "
            "and n at least 1.",
        }
    ],
    "semiparametric_bayes": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop or recode the rows with infinite " "values.",
            "symptom": "The outcome or a regressor has infinite " "values.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop the non-positive durations or use " "model='student_t'.",
            "symptom": "model='weibull' needs a positive " "outcome (a duration).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop the redundant regressors.",
            "symptom": "sp.semiparametric_bayes: The regressors " "are collinear.",
        },
    ],
    "set_frame_output": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.set_frame_output('polars') or "
            "sp.set_frame_output('pandas').",
            "symptom": "set_frame_output: <kind> is not a frame "
            "type; use 'pandas' or 'polars'.",
        }
    ],
    "sharpened_qvalues": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass a flat list or 1-D array of p-values.",
            "symptom": "pvalues must be one-dimensional; got shape " "<p.shape>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use missing='count' (as sp.adjust_pvalues) "
            "or missing='drop' (as Anderson's do-file).",
            "symptom": "missing must be 'count' or 'drop'; got " "<missing>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Check that the input holds p-values, not "
            "test statistics or log p-values.",
            "symptom": "p-values must lie in [0, 1].",
        },
    ],
    "shrinkage": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop them; a constant cannot be standardised.",
            "symptom": "shrinkage: predictors <constant> do not vary.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use cv_tol=1e-6 (the default) or 1e-4 for speed.",
            "symptom": "shrinkage: cv_tol must be positive; got <cv_tol>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use shuffle=True, fewer folds, or drop predictors "
            "that vary in a few rows only.",
            "symptom": "shrinkage: a predictor is constant within a "
            "training fold, so it cannot be standardised "
            "there.",
        },
    ],
    "signrank": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'rank' is Stata's rule, 'drop' R's.",
            "symptom": "signrank: zeros=<zeros> is not 'rank' or 'drop'.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the columns.",
            "symptom": "signrank: fewer than two pairs.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the columns.",
            "symptom": "signrank: every difference is zero.",
        },
    ],
    "silence": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use the name in warning.diagnostics['test'] (or "
            "'test' in result.violations()). Other warnings are "
            "filtered with warnings.filterwarnings.",
            "symptom": "silence: <unknown or names> is not a diagnostic that "
            "can be silenced. Known: <sorted(DIAGNOSTICS)>.",
        }
    ],
    "simex": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the data as a DataFrame.",
            "symptom": "sp.simex: data must be a pandas DataFrame.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use family='gaussian', 'logit', 'probit' or 'poisson'.",
            "symptom": "sp.simex: family=<family> is not one of " "<list(_FAMILIES)>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use vce='ols' (model-based) or 'robust' (sandwich).",
            "symptom": "sp.simex: vce=<vce> is not 'ols' or 'robust'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use variance='jackknife' (default) or 'asymptotic'.",
            "symptom": "sp.simex: variance=<variance> is not 'jackknife' or "
            "'asymptotic'.",
        },
    ],
    "simple_forecast": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'naive', 'snaive', 'drift' or 'mean'.",
            "symptom": "simple_forecast: method=<method> is not a " "benchmark method.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Provide a longer series.",
            "symptom": "simple_forecast: the mean method needs at "
            "least 2 observations.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Provide a longer series.",
            "symptom": "simple_forecast: the naive method needs at "
            "least 2 observations.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Provide a longer series.",
            "symptom": "simple_forecast: the drift method needs at "
            "least 3 observations.",
        },
    ],
    "sktest": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the variable.",
            "symptom": "sktest: <name> needs at least 8 observations that are "
            "not all equal.",
        }
    ],
    "smm": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Wrap the model simulator in a function of (theta, rng).",
            "symptom": "smm: `simulate` must be callable as simulate(theta, " "rng).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "n_sim is S, the number of simulated data sets.",
            "symptom": "smm: n_sim must be a positive integer, got <n_sim>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use n_sim >= 1 (10 or more is typical).",
            "symptom": "smm: n_sim must be >= 1, got <S>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'L-BFGS-B' for smooth simulators; 'Nelder-Mead' when the "
            "objective is rough.",
            "symptom": "smm: optimizer must be one of <_VALID_OPTIMIZERS>, got "
            "<optimizer>.",
        },
    ],
    "snaft": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Model the censoring with inverse-probability weights, "
            "or restrict to a sample with complete follow-up.",
            "symptom": "<fn>: <int(np.sum((d == 0) & (T < K)))> rows are "
            "censored before the horizon; artificial censoring "
            "handles only administrative censoring at the "
            "horizon.",
        }
    ],
    "spatial_gini": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Build it with sp.queen_weights, sp.knn_weights " "or sp.W.",
            "symptom": "spatial_gini: w must be a statspai W object, "
            "got <type(w).__name__>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass one value per unit, in the order of w.",
            "symptom": "spatial_gini: y has <n> values but w has <w.n> " "units.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop or impute the unit before building w.",
            "symptom": "spatial_gini: y has a missing or infinite " "value.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use a non-negative measure such as income " "levels.",
            "symptom": "spatial_gini: the Gini coefficient needs "
            "non-negative values; y has a negative one.",
        },
    ],
    "spatial_treatment": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use e.g. alpha=0.05.",
            "symptom": "sp.spatial_treatment: alpha must be in (0, " "1).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='ipw' (additive effects), "
            "'nearest' (only the nearest realised "
            "location matters) or 'dml'.",
            "symptom": "method must be 'ipw', 'nearest' or 'dml', " "got <method>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass method='dml', or drop the covariates.",
            "symptom": "covariates= and location_covariates= are "
            "used by method='dml' only.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use learner='ols' or learner='post_lasso'.",
            "symptom": "learner must be 'ols' or 'post_lasso', got " "<learner>.",
        },
    ],
    "spearman": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "pvalue='beta' is the default p-value of Stata 18.",
            "symptom": "spearman: pvalue must be 't' or 'beta'; got " "<pvalue>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use pvalue='t'.",
            "symptom": "spearman: pvalue='beta' needs at least four " "complete pairs.",
        },
    ],
    "srm_test": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use a small level such as alpha=0.001.",
            "symptom": "srm_test: alpha must lie strictly between 0 and 1, "
            "got <alpha>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the assignment column. If one designed arm "
            "received no units, name it in expected={arm: share, "
            "...} so that it is counted with zero.",
            "symptom": "srm_test: found <len(all_arms)> arm; a sample ratio "
            "needs at least two.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Pass data with at least one assigned unit.",
            "symptom": "srm_test: there are no units to count.",
        },
    ],
    "stl": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Non-seasonal data have no seasonal component to remove.",
            "symptom": "stl: the seasonal period must be at least 2.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "At least two full cycles are needed.",
            "symptom": "stl: <n> observations are fewer than two cycles of "
            "period <m>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Give one window per period, or a single one.",
            "symptom": "stl: <len(windows)> seasonal windows for <len(periods)> "
            "periods.",
        },
    ],
    "stochvol": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "in_mean=True adds the variance exp(h_t) to the mean.",
            "symptom": "sp.stochvol: in_mean must be True or False; got " "<in_mean>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass data=<DataFrame>, or pass y as an array.",
            "symptom": "y=<y> names a column, but data= was not given.",
        },
    ],
    "stteffects": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'ra', 'wra', 'ipw' or 'ipwra'.",
            "symptom": "stteffects: method must be one of "
            "<list(METHODS)>; got <method>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use estimand='ATE' or 'ATET'.",
            "symptom": "stteffects: estimand must be 'ATE' or 'ATET'; got "
            "<estimand>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use treat_model='logit'.",
            "symptom": "stteffects: treat_model must be 'logit' or "
            "'probit'; got <treat_model>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop censor_covariates=, or use method='wra' / " "'ipwra'.",
            "symptom": "stteffects: method='ra' handles censoring through "
            "the outcome likelihood and takes no censoring "
            "model.",
        },
    ],
    "summary_index": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the data as a DataFrame with one row per " "unit.",
            "symptom": "sp.summary_index: data must be a pandas "
            "DataFrame; got <type(data).__name__>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Name at least one component column.",
            "symptom": "outcomes is empty.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Name each component once.",
            "symptom": "outcomes contains duplicates.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use method='klk' (equal weights) or "
            "method='anderson' (inverse-covariance weights, "
            "as swindex).",
            "symptom": "method must be 'klk' or 'anderson'; got " "<method>.",
        },
    ],
    "sumstats": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'linear' or 'stata'.",
            "symptom": "sumstats: unknown percentile_method " "<percentile_method>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Analytic weights must be zero or positive.",
            "symptom": "sumstats: negative weights.",
        },
    ],
    "support_points": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Ask for fewer points, or use "
            "sp.split_data(method='twinning') to pick "
            "representative rows of discrete data.",
            "symptom": "support_points: the iteration broke down "
            "because several points fell on the same "
            "location. The sample has too few distinct "
            "values for <n> points.",
        }
    ],
    "svar": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "fit = sp.var(df, variables=[...], lags=p); sp.svar(fit, " "...)",
            "symptom": "svar: the first argument is a VAR fitted by sp.var.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "alpha is 1 minus the coverage of the bands.",
            "symptom": "svar: alpha must be in (0, 1), got <alpha>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "A recursive identification is B=np.tril(np.full((K, K), "
            "np.nan)).",
            "symptom": "svar: give exactly one kind of restriction: A= / B= "
            "(short-run), long_run=, sign= or proxy=.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a longer sample or fewer variables.",
            "symptom": "svar: too few observations for the residual " "covariance.",
        },
    ],
    "swilk": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'average' is Stata's default swilk, 'order' its noties "
            "option and R's shapiro.test.",
            "symptom": "swilk: ties must be 'order' or 'average', got <ties>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Set them to missing (they are then dropped) or remove "
            "those rows.",
            "symptom": "swilk: <name> holds infinite values, for which the "
            "statistic is not defined.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "For a larger sample use sp.sktest.",
            "symptom": "swilk: <name> has <n> usable observations; the test "
            "covers 4 to 5,000 observations that are not all "
            "equal.",
        },
    ],
    "switchback": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Analyse a stretch of consecutive complete periods.",
            "symptom": "switchback: the outcome and the assignment must "
            "be observed in every period; a missing period "
            "changes the windows around it.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the design that generated the assignment: "
            "design= takes a boolean column marking the periods "
            "where the coin was flipped.",
            "symptom": "switchback: the assignment changes at period(s) "
            "<(off_design[:5] + 1).tolist()>, which are not "
            "randomization points of the stated design.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass a bound that the outcome cannot exceed.",
            "symptom": "switchback: outcome_bound=<outcome_bound> is "
            "below the largest observed |<y>| (<largest>); it "
            "must bound every outcome under every "
            "assignment.",
        },
    ],
    "tighten_blocks": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use ratio=1, or drop subset_cost.",
            "symptom": "<caller>: subset_cost needs ratio=1.",
        },
        {
            "alternative": "sp.two_criteria_match",
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Build the blocks first, for example with "
            "sp.two_criteria_match.",
            "symptom": "<caller>: every block must hold exactly one "
            "treated individual and at least one control.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower ratio.",
            "symptom": "<caller>: some blocks have fewer than <ratio> " "controls.",
        },
    ],
    "tnbreg": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "dispersion='mean' is NB2, dispersion='constant' is " "NB1.",
            "symptom": "tnbreg: dispersion=<dispersion> is not 'mean' or "
            "'constant'.",
        }
    ],
    "trim_and_fill": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.trim_and_fill(effects, se)",
            "symptom": "<who>: pass the standard errors of the studies " "as se=.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use estimator='L0' (the default) or 'R0'.",
            "symptom": "<who>: estimator must be 'L0', 'R0' or 'Q0', "
            "got <estimator>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Leave side=None to let the asymmetry choose it.",
            "symptom": "<who>: side must be 'left', 'right' or None, " "got <side>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'DL', 'REML', 'ML', 'PM' or 'fixed'.",
            "symptom": "<who>: method must be one of "
            "<list(_core.TAU2_METHODS)>, got <method>.",
        },
    ],
    "ts_features": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use scale=True.",
            "symptom": "ts_features: scale must be True or False.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "At least 12 observations are needed.",
            "symptom": "ts_features: <values.shape[0]> "
            "observations<label> are too few.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "A constant series has no features to compute.",
            "symptom": "ts_features: the series<label> is constant.",
        },
    ],
    "tsay_test": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "1.645 keeps the lags significant at 10%.",
            "symptom": "tsay_test: min_abs_t=<min_abs_t> must be zero or " "positive.",
        }
    ],
    "tscv": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass positive integers.",
            "symptom": "tscv: horizon and step must be at least 1.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Lower initial= (or window=) or use a longer series.",
            "symptom": "tscv: the first training window (<first> observations) "
            "leaves nothing to forecast in a series of <n>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use window=None for an expanding window.",
            "symptom": "tscv: window must be at least 2.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "E.g. forecaster='ets' or lambda train, h: ...",
            "symptom": "tscv: forecaster must be a method name or a function.",
        },
    ],
    "tsfilter": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'hp', 'bk', 'cf', 'bw' or 'hamilton'.",
            "symptom": "sp.tsfilter: method=<method> is not one of " "<_METHODS>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Check the column.",
            "symptom": "sp.tsfilter: the series has no observed value.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Fill the gap or filter the longest complete stretch.",
            "symptom": "sp.tsfilter: the series has missing or infinite "
            "values between observed ones; the filters need "
            "consecutive periods.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "method='hamilton' is one-sided by construction.",
            "symptom": "sp.tsfilter: one_sided=True is defined for "
            "method='hp', not <method>.",
        },
    ],
    "tssmooth": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "forecast=0 (none) or the number of periods.",
            "symptom": "tssmooth: forecast must be a non-negative integer, "
            "got <forecast>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop forecast=.",
            "symptom": "tssmooth: method=<key> smooths; it does not " "forecast.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Leave them all out to choose them by least squares.",
            "symptom": "tssmooth: method=<key> takes <', '.join(names)>; "
            "give all of them or none (got <', "
            "'.join(supplied)>).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.tssmooth(df, 'sales', method='hwinters')",
            "symptom": "tssmooth: pass y=<column> when data is a " "DataFrame.",
        },
    ],
    "tune_causal_forest": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop them from parameters= or from the " "keywords.",
            "symptom": "tune_causal_forest: <clash> are both "
            "tuned and fixed by keyword.",
        }
    ],
    "tvar": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass the series as columns of a DataFrame.",
            "symptom": "tvar: data must be a pandas DataFrame.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Choose the order with sp.varsoc on the linear VAR.",
            "symptom": "tvar: lags must be a positive integer, got <lags>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'c' gives each regime its own constant.",
            "symptom": "tvar: trend must be 'c' or 'n', got <trend>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "0.15 is the usual trimming.",
            "symptom": "tvar: trim must lie in (0, 0.5), got <trim>.",
        },
    ],
    "two_stage_interference": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use weighting='group' or 'individual'.",
            "symptom": "two_stage_interference: " "weighting=<weighting>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass e.g. alpha=0.05.",
            "symptom": "two_stage_interference: alpha=<alpha> " "is not in (0, 1).",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "The cross-saturation effects need "
            "groups at two or more saturations; "
            "with one, use "
            "sp.difference_in_means(cluster=).",
            "symptom": "two_stage_interference: only one " "saturation in the data.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Pool or drop the saturation levels " "with a single group.",
            "symptom": "two_stage_interference: fewer than "
            "two groups at saturation(s) "
            "<thin.index.tolist()>; the "
            "group-level variance needs two.",
        },
    ],
    "two_step_bootstrap": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass functions, e.g. step1=lambda d: "
            "d.assign(...), step2=lambda d: "
            "sp.regress('y ~ x', data=d).",
            "symptom": "two_step_bootstrap: step1 and step2 must "
            "be callables (DataFrame -> DataFrame and "
            "DataFrame -> result).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "7 interpolates, 2 is the rule of Stata " "bootstrap.",
            "symptom": "two_step_bootstrap: "
            "quantile_type=<quantile_type> is not 7 or "
            "2.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use a few hundred replications or more.",
            "symptom": "two_step_bootstrap: n_boot=<n_boot>; at "
            "least 10 replications are needed for a "
            "standard error.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass cluster= or drop idcluster=.",
            "symptom": "two_step_bootstrap: idcluster= requires " "cluster=.",
        },
    ],
    "ucm": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Stata's model() names: 'llevel' local level, 'lltrend' "
            "local linear trend, 'strend' smooth trend, ...",
            "symptom": "sp.ucm: model=<model> is not one of <sorted(_MODELS)>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'oim' is Stata's default.",
            "symptom": "sp.ucm: vce=<vce> is not 'oim' or 'opg'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "4 for quarterly, 12 for monthly data.",
            "symptom": "sp.ucm: seasonal=<seasonal> must be an integer period of "
            "at least 2.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use a longer series or a simpler model.",
            "symptom": "sp.ucm: <n> observations are too few for this model.",
        },
    ],
    "unitroot": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use test='adf', 'dfgls', 'pp', 'kpss' or 'ers'.",
            "symptom": "unitroot: unknown test <test>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use 'c' (constant), 'ct' (constant and trend), 'n' "
            "(none) or 'drift' (ADF with a t-distribution "
            "p-value).",
            "symptom": "unitroot: unknown trend <trend>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use test='adf' with trend='drift', or trend='c'.",
            "symptom": "unitroot: trend='drift' is the ADF test of Stata's "
            "dfuller, drift; it is not defined for test=<test>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use test='adf', trend='n', or trend='c'.",
            "symptom": "unitroot: DF-GLS removes a constant or a trend by "
            "GLS; there is no trend='n' version.",
        },
    ],
    "value_at_risk": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop es_rule= or use method='historical'.",
            "symptom": "value_at_risk: es_rule=<es_rule> applies to "
            "method='historical' only.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop zero_mean= or use method='normal'.",
            "symptom": "value_at_risk: zero_mean=True applies to "
            "method='normal' only.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop extrapolate= or use method='gpd'.",
            "symptom": "value_at_risk: extrapolate=True applies to "
            "method='gpd' only.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Provide more observations.",
            "symptom": "value_at_risk: <data.size> observation(s) "
            "leave no degrees of freedom for ddof=<ddof>.",
        },
    ],
    "var_autocov": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Each Phi_i and Sigma must be K x K.",
            "symptom": "var_autocov: phi of shape <P.shape> and sigma of "
            "shape <S.shape> do not conform.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Check the coefficients; a VAR in levels of I(1) "
            "series has no autocovariances.",
            "symptom": "var_autocov: the VAR is not stationary (largest "
            "companion modulus <rho>); its autocovariances do "
            "not exist.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Pass [Phi_1, ..., Phi_p] or a K x Kp array.",
            "symptom": "var_autocov: phi of shape <P.shape> is not K x "
            "Kp with K=<k>.",
        },
    ],
    "var_backtest": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use var_scale='return' or 'loss'.",
            "symptom": "var_backtest: var_scale=<var_scale> is not " "supported.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "For a loss series pass alpha > 0.5 with " "var_scale='return'.",
            "symptom": "var_backtest: var_scale='loss' states the VaR "
            "of a long position as a positive loss and needs "
            "the lower tail (alpha < 0.5).",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Backtest a longer series.",
            "symptom": "var_backtest: the independence test needs at "
            "least two periods.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop es= or backtest a longer series.",
            "symptom": "var_backtest: no VaR violation, so the "
            "normalised ES is undefined.",
        },
    ],
    "varsoc": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Name the endogenous series.",
            "symptom": "sp.varsoc: no variables given.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use trend='c'.",
            "symptom": "sp.varsoc: trend=<trend> is not 'c', 'ct' or 'n'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Check the names passed to exog=.",
            "symptom": "sp.varsoc: exog=<exog_names> must name columns that "
            "are not among the endogenous variables.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use maxlag=4.",
            "symptom": "sp.varsoc: maxlag must be a positive integer, got " "<maxlag>.",
        },
    ],
    "vec": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use trend='c' for an unrestricted constant.",
            "symptom": "sp.vec: trend=<trend> is not one of 'c', 'rc', 'n', "
            "'rt', 'ct' (or Stata's constant / rconstant / none / "
            "rtrend / trend).",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Name the series of the system.",
            "symptom": "sp.vec needs at least two series.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "rank = K means the levels are stationary (fit sp.var); "
            "rank = 0 means no cointegration (fit a VAR in "
            "differences).",
            "symptom": "sp.vec: lags=<lags>, rank=<rank> with <k> series; need "
            "lags >= 0 and 1 <= rank <= <k - 1>.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use fewer lags or a longer sample.",
            "symptom": "sp.vec: <n> observations are too few for <lags> lagged "
            "difference(s) of <k> series.",
        },
    ],
    "weighted_rank_power": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Collect more blocks.",
            "symptom": "weighted_rank_power: the jackknife needs "
            "at least three blocks.",
        }
    ],
    "westfall_young": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop robust=False to use CR1 by cluster, or "
            "drop cluster= for the classical t.",
            "symptom": "sp.westfall_young: robust=False (classical "
            "OLS standard errors) cannot be combined with "
            "cluster=.",
        }
    ],
    "xcorr": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use prewhiten='ar' to filter each series with its own "
            "autoregression.",
            "symptom": "sp.xcorr: prewhiten=<prewhiten> is not None, 'ar' or " "'x'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use ar_method='ols'.",
            "symptom": "sp.xcorr: ar_method=<ar_method> is not 'ols' or 'yw'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use ic='aic' or ic='bic'.",
            "symptom": "sp.xcorr: ic=<ic> is not 'aic' or 'bic'.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use alpha=0.05 for a 95% band.",
            "symptom": "sp.xcorr: alpha=<alpha> is not between 0 and 1.",
        },
    ],
    "xtevent": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Fit them separately.",
            "symptom": "xtevent: trend= and proxy= are not combined here.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop engine='reghdfe' / absorb= for the proxy " "estimator.",
            "symptom": "xtevent: proxy= is fitted as Stata xtivreg, fe "
            "(engine='areg').",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "The policy must vary within units over and above the "
            "common period shocks; check the policy column.",
            "symptom": "xtevent: the policy <policy> is collinear with the "
            "unit and period effects (and controls); its effect "
            "is not identified.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "E.g. proxy_iv=1, proxy_iv=[1, 2] or proxy_iv=['x2'].",
            "symptom": "xtevent: proxy_iv must be 'select', a lead (int), a "
            "variable name, or a list of them (got "
            "<type(proxy_iv).__name__>).",
        },
    ],
    "xtevent_smpath": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Raise maxorder (at most 10) or lower level.",
            "symptom": "No polynomial of order up to <maxorder> lies "
            "in the <100 * level>% Wald region of the "
            "event-time coefficients.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Stata's default is maxorder(10).",
            "symptom": "maxorder must be between 1 and 10.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use level=0.95 for a 95% Wald region.",
            "symptom": "level must lie strictly between 0 and 1.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Omit it to use every post-event coefficient.",
            "symptom": "postwindow must be a positive integer.",
        },
    ],
    "xtmg": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop that unit or the term that is constant in it.",
            "symptom": "<fn>: the regressors of unit <design.unit_labels[i]> "
            "are collinear, so its coefficients are not "
            "identified.",
        }
    ],
    "xtoverid": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "False gives the statistic of R plm::phtest.",
            "symptom": "sp.xtoverid: small_sample must be True or False, "
            "got <small_sample>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "The test compares within and between variation.",
            "symptom": "sp.xtoverid: no regressor varies within panels.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Cluster on a finer level (the default is the panel "
            "identifier), or test fewer regressors.",
            "symptom": "sp.xtoverid: <G> cluster(s) cannot test "
            "<len(varying)> restriction(s): the cluster-robust "
            "covariance has rank at most <G - 1>, so the "
            "statistic would divide by zero.",
        },
    ],
    "xtpoisson": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Use offset=log(exposure) or exposure= alone.",
            "symptom": "sp.xtpoisson: pass offset= or exposure=, not " "both.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Drop collinear regressors.",
            "symptom": "sp.xtpoisson: the regressors are collinear (with "
            "the constant).",
        },
    ],
    "xtrc": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Remove the term from the formula.",
            "symptom": "<fn>: no unit can estimate <bad>; the term is collinear "
            "in every unit.",
        }
    ],
    "xtserial": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Convert dates to a period index first.",
            "symptom": "sp.xtserial: time=<time> must count periods " "(integers).",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "The test needs at least three consecutive periods " "per panel.",
            "symptom": "sp.xtserial: too few consecutive observations to "
            "difference.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "The first-difference regression needs at least one "
            "time-varying regressor.",
            "symptom": "sp.xtserial: no regressor changes within panels.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "The test cannot be computed on this panel.",
            "symptom": "sp.xtserial: no panel has three consecutive " "periods.",
        },
    ],
    "xtsum": [
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Drop the variable.",
            "symptom": "sp.xtsum: <name> has no observed value.",
        }
    ],
    "xttest0": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.panel(df, 'y ~ x', entity=..., time=..., " "method='re').",
            "symptom": "xttest0 needs a panel fit of sp.panel " "(method='re').",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Refit with method='re'.",
            "symptom": "xttest0 runs after a random-effects fit (Stata: "
            "after xtreg, re); this fit is "
            "method=<mi.get('method')>.",
        },
    ],
    "zivot_andrews": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "'intercept' allows a level shift, 'trend' a "
            "change of slope, 'both' the two together.",
            "symptom": "zivot_andrews: model=<model> is not "
            "'intercept', 'trend' or 'both'.",
        },
        {
            "exception": "statspai.DataInsufficient",
            "remedy": "Use fewer lags or a longer series.",
            "symptom": "zivot_andrews: <n> observations are too few "
            "for <k_edge> lags and trim=<trim>.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.zivot_andrews(df, 'gdp').",
            "symptom": "zivot_andrews: with a DataFrame, y must name "
            "one of its columns.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "Fill or drop the gaps; the test needs a "
            "regularly spaced series.",
            "symptom": "zivot_andrews: the series has missing values "
            "inside the sample.",
        },
    ],
    "ztest": [
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sd is the known population standard deviation.",
            "symptom": "ztest: sd must be a positive number, or one per " "sample.",
        },
        {
            "exception": "statspai.MethodIncompatibility",
            "remedy": "sp.ztest(n=10, mean=88, sd=0.7, mu=85).",
            "symptom": "ztest: mean= is required with summary statistics.",
        },
    ],
}
