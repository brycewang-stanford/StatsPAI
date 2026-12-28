"""Calls whose result holds an interval, for functions whose own example has
none.

The example on the card of some functions needs data it does not build, stops
before the inference (``inference="none"``) or gives an interval only through
a method such as ``predict``. ``CALLS[name]`` is source that calls
``sp.<name>`` on the data of ``SETUP``; ``METHODS[name]`` returns the part of
the result that holds the limits. Used by ``tests/_level_scan.py``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

SETUP = """
rng = np.random.default_rng(3)
n = 300
df = pd.DataFrame({k: rng.normal(size=n) for k in ("x", "x1", "x2", "z", "u")})
df["g"], df["s"] = rng.integers(0, 15, n), rng.integers(0, 4, n)
df["d"] = (0.5 * df.z + rng.normal(size=n) > 0).astype(int)
df["e1"] = 0.8 * df.z + 0.5 * df.u + rng.normal(size=n)
df["y"] = 1 + df.x + 0.5 * df.d + 0.4 * df.e1 + df.u + rng.normal(size=n)
df["yb"] = (df.x + 0.3 * df.d + rng.normal(size=n) > 0).astype(int)
df["count"] = rng.poisson(np.exp(0.8 + 0.3 * df.x))
df["t"] = np.round(rng.exponential(np.exp(-0.3 * df.x)), 2) + 0.01
df["ev"] = (rng.random(n) < 0.7).astype(int)
units, T = 40, 8
pn = pd.DataFrame({"id": np.repeat(np.arange(units), T), "t": np.tile(np.arange(T), units)})
pn["first"] = np.repeat(rng.choice([0, 3, 5], units), T)
pn["d"] = ((pn["first"] > 0) & (pn.t >= pn["first"])).astype(int)
pn["x"], pn["k"] = rng.normal(size=len(pn)), rng.normal(size=len(pn))
pn["y"] = np.repeat(rng.normal(size=units), T) + 0.1 * pn.t + pn.x + pn.d + rng.normal(size=len(pn))
ts = pd.DataFrame({"a": np.cumsum(rng.normal(size=160)) * 0.1, "b": rng.normal(size=160)})
"""

CALLS: Dict[str, str] = {
    "abnormal_returns": """
days = pd.bdate_range("2020-01-01", periods=300)
ret = pd.DataFrame({"id": np.repeat(np.arange(8), 300), "date": np.tile(days, 8),
                    "mkt": np.tile(rng.normal(0, 0.01, 300), 8)})
ret["ret"] = ret.mkt + rng.normal(0, 0.01, len(ret))
ev = pd.DataFrame({"id": np.arange(8), "event_date": days[260 + np.arange(8)]})
sp.abnormal_returns(ret, ev, market="mkt", event_window=(-1, 1), estimation_window=(-200, -11))
""",
    "assimilative_causal": """
batches = [df.iloc[i:i + 60] for i in range(0, 300, 60)]
def fit(b):
    r = sp.regress("y ~ d", data=b)
    return r.params["d"], r.std_errors["d"]
sp.assimilative_causal(batches, fit)
""",
    "attributable_risk": "sp.attributable_risk(40, 60, 20, 80)",
    "attrition_bounds": """
df["seen"] = rng.random(n) < np.where(df.d > 0, 0.9, 0.8)
sp.attrition_bounds(df, y="y", treatment="d", observed="seen", method="manski")
""",
    "odds_ratio": "sp.odds_ratio(50, 20, 30, 40)",
    "relative_risk": "sp.relative_risk(50, 950, 10, 990)",
    "risk_difference": "sp.risk_difference(40, 60, 20, 80)",
    "prevalence_ratio": "sp.prevalence_ratio(40, 60, 20, 80)",
    "incidence_rate_ratio": "sp.incidence_rate_ratio(30, 1000.0, 15, 1000.0)",
    "causal_kalman": "sp.causal_kalman([0.4, 0.5, 0.3], [0.1, 0.2, 0.1])",
    "predictions": 'sp.predictions(sp.logit("yb ~ d + x", df), newdata=df.head(5))',
    "augsynth": 'sp.augsynth(sp.dgp_synth(seed=0), "y", "unit", "time", 0, 10)',
    "avg_comparisons": 'sp.avg_comparisons(sp.logit("yb ~ d + x", df), "d", newdata=df)',
    "avg_predictions": 'sp.avg_predictions(sp.logit("yb ~ d + x", df), newdata=df)',
    "avg_slopes": 'sp.avg_slopes(sp.logit("yb ~ d + x", df), "x", newdata=df)',
    "comparisons": 'sp.comparisons(sp.logit("yb ~ d + x", df), "d", newdata=df.head(5))',
    "slopes": 'sp.slopes(sp.logit("yb ~ d + x", df), "x", newdata=df.head(5))',
    "bayes_dml": 'sp.bayes_dml(df, y="y", treatment="d", covariates=["x", "x1"], n_samples=400)',
    "bayes_ivreg": 'sp.bayes_ivreg("y ~ x + (e1 ~ z)", df, draws=600, burnin=200, seed=1)',
    "borusyak_jaravel_spiess": """
sp.borusyak_jaravel_spiess(pn, y="y", group="id", time="t", first_treat="first", horizon=[0, 1])
""",
    "causal_survival": """
sp.causal_survival(df, time="t", event="ev", treat="d", covariates=["x", "x1"],
                   horizon=1.0, n_estimators=50, random_state=0)
""",
    "did_2stage": 'sp.did_2stage(pn, y="y", group="id", time="t", first_treat="first")',
    "did_had": """
h = pd.DataFrame({"id": np.repeat(np.arange(300), 2), "t": np.tile([1, 2], 300)})
h["dose"] = np.where(h.t == 2, np.repeat(rng.uniform(0, 2, 300), 2), 0.0)
h["y"] = h.t + 0.7 * h.dose + rng.normal(size=600)
sp.did_had(h, "y", "id", "t", "dose", bandwidth=0.6)
""",
    "cate_gain_curve": """
sp.cate_gain_curve(df, cate="x", y="y", treat="e1", n_boot=100, seed=1)
""",
    "causal_gap": "sp.causal_gap(1.0, se=0.3, null=[0.0, 0.3])",
    "cohen_kappa": "sp.cohen_kappa(df.s, np.where(df.x > -0.5, df.s, 0))",
    "cohort_anchored_event_study": """
sp.cohort_anchored_event_study(pn, y="y", treat="d", time="t", id="id", leads=2, lags=2, n_boot=20)
""",
    "ddd_heterogeneous": """
pn["e"] = pn.id % 2
sp.ddd_heterogeneous(pn, y="y", unit="id", time="t", cohort="first", subgroup="e", n_boot=20, seed=1)
""",
    "dml": 'sp.dml(df, y="y", treat="e1", covariates=["x", "x1"], n_folds=2)',
    "dose_response": """
sp.dose_response(df.head(150), y="y", treat="e1", covariates=["x"], n_dose_points=4,
                 n_bootstrap=5)
""",
    "instrumental_forest": """
sp.instrumental_forest(df, y="y", treat="e1", instrument="z", covariates=["x", "x1"],
                       n_estimators=50, random_state=0)
""",
    "lcsf": """
lc = pd.DataFrame({"x": rng.normal(size=400), "k": np.arange(400) % 2})
lc["y"] = np.where(lc.k > 0, 1 + 0.4 * lc.x, 4 + 1.2 * lc.x) + rng.normal(0, 0.3, 400)
lc["y"] -= np.abs(rng.normal(0, 0.6, 400))
sp.lcsf(lc, y="y", x=["x"])
""",
    "policy_tree": 'sp.policy_tree(df, y="y", treat="d", covariates=["x", "x1"], max_depth=1)',
    "synthesise_evidence": """
sp.synthesise_evidence(rct_estimate=0.5, rct_se=0.2, rwd_estimate=0.42, rwd_se=0.1,
                       transport_shift=-0.05, transport_shift_se=0.02)
""",
    "yu_elwert_decompose": """
sp.yu_elwert_decompose(df, "y", "d", "yb", ["x", "x1"], n_boot=60, seed=1)
""",
    "conformal_counterfactual": """
sp.conformal_counterfactual(df, y="y", treat="d", covariates=["x", "x1"], random_state=0)
""",
    "dfl_decompose": """
sp.dfl_decompose(df, y="y", group="d", x=["x", "x1"], inference="bootstrap", n_boot=60, seed=1)
""",
    "distributional_te": """
sp.distributional_te(df, y="y", treatment="d", x=["x"], method="ipw",
                     quantiles=[0.25, 0.5, 0.75], n_boot=60, seed=1)
""",
    "fect": """
sp.fect(pn, y="y", treat="d", unit="id", time="t", method="fe", vce="bootstrap",
        n_boot=60, seed=1)
""",
    "dyadic_regression": """
i, j = np.triu_indices(24, 1)
pairs = pd.DataFrame({"i": i, "j": j, "w": df.x[:276], "y": df.y[:276] + df.u[i].to_numpy()})
sp.dyadic_regression(pairs, "y", ["w"], "i", "j")
""",
    "ffl_decompose": """
sp.ffl_decompose(df, y="y", group="d", x=["x", "x1"], inference="bootstrap", n_boot=60, seed=1)
""",
    "functional_form_test": 'sp.functional_form_test(pn, y="y", g="first", t="t", i="id", n_bins=5)',
    "gap_closing": """
sp.gap_closing(df, y="y", group="d", x=["x", "x1"], method="aipw", inference="bootstrap",
               n_boot=60, seed=1)
""",
    "gsynth": """
sp.gsynth(sp.dgp_synth(seed=0), "y", "unit", "time", treat="treated", n_factors=1,
          inference="parametric", n_boot=60, seed=1)
""",
    "hetprobit": 'sp.hetprobit(formula="yb ~ x + d", data=df, het="z")',
    "hetregress": 'sp.hetregress(formula="y ~ x + d", data=df, het=["z"])',
    "irf": 'sp.irf(sp.var(ts, lags=1), periods=5, impulse="a", response="b", ci="asymptotic")',
    "iv_diag": """
sp.iv_diag(df, y="y", endog="e1", instruments="z", exog=["x"], n_boot=60, random_state=0,
           ltz_gamma_sd=0.05)
""",
    "krippendorff_alpha": """
codes = pd.DataFrame({k: np.where(rng.random(60) < 0.7, df.s[:60], rng.integers(0, 4, 60))
                      for k in "abc"})
sp.krippendorff_alpha(codes, bootstrap=True, n_boot=400, seed=1)
""",
    "machado_mata": """
sp.machado_mata(df.head(80), y="y", group="d", x=["x"], tau_grid=[0.25, 0.5],
                n_sim=30, inference="bootstrap", n_boot=12, seed=0)
""",
    "model_averaging_dml": """
from sklearn.linear_model import LassoCV, LinearRegression
sp.model_averaging_dml(df, y="y", treat="e1", covariates=["x", "x1"], n_folds=2,
                       candidates=[(LinearRegression(), LinearRegression(), "ols"),
                                   (LassoCV(), LassoCV(), "lasso")])
""",
    "multi_outcome_synth": """
m = sp.dgp_synth(seed=0)
m["y2"] = m.y + rng.normal(size=len(m))
sp.multi_outcome_synth(m, outcomes=["y", "y2"], unit="unit", time="time",
                       treated_unit=0, treatment_time=10)
""",
    "number_needed_to_treat": "sp.number_needed_to_treat(20, 80, 40, 60)",
    "panel_match": """
sp.panel_match(pn, y="y", treat="d", id="id", time="t", lag=2, lead=[0, 1],
               covariates=["x"], n_boot=60, seed=1)
""",
    "panel_qtet": """
q = pn[(pn["first"] == 5) | (pn["first"] == 0)]
sp.panel_qtet(q, y="y", treat="d", unit="id", time="t", t=5, tmin1=4, tmin2=3, n_boot=40, seed=1)
""",
    "particle_filter": """
sp.particle_filter([0.4, 0.5, 0.3], [0.1, 0.2, 0.1], n_particles=500, random_state=0)
""",
    "private_info_bound": """
df["u"] = 1 / (1 + np.exp(-df.u))
sp.private_info_bound(df, "yb", "u", ["x"], model="linear", n_boot=60, seed=1)
""",
    "qte_hd_panel": """
sp.qte_hd_panel(pn, y="y", treat="d", unit="id", time="t", covariates=["x", "k"],
                quantiles=np.array([0.5]), se="bootstrap", n_boot=20, seed=1)
""",
    "roc_curve": "sp.roc_curve(df.yb, np.round(df.x, 1))",
    "rosenbaum_gamma": """
sp.rosenbaum_gamma(df.y[:60].to_numpy() + 2, df.y[60:120].to_numpy(), estimates=True,
                   gamma_grid=[1.0, 1.5])
""",
    "rreg": 'sp.rreg(formula="y ~ x + d", data=df)',
    "sobol_indices": """
sp.sobol_indices(lambda p: p["a"] ** 2 + p["b"], {"a": (0, 1), "b": (0, 1)}, n=128,
                 n_boot=60, seed=1)
""",
    "staggered_synth": """
sp.staggered_synth(sp.dgp_synth(seed=0), outcome="y", unit="unit", time="time", treatment="treated")
""",
    "test_calibration": """
f = sp.causal_forest("y ~ d | x + x1", data=df, n_estimators=60, random_state=0)
sp.test_calibration(f)
""",
    "tnbreg": 'sp.tnbreg(formula="count ~ x", data=df[df["count"] > 0])',
    "tpoisson": 'sp.tpoisson(formula="count ~ x", data=df[df["count"] > 0])',
    "twowayfeweights": 'sp.twowayfeweights(pn, y="y", group="id", time="t", treat="d")',
    "xtdpdsys": 'sp.xtdpdsys(pn, y="y", x=["x"], id="id", time="t", collapse=True)',
    "xtlsdvc": """
sp.xtlsdvc(pn, y="y", x=["x"], id="id", time="t", initial="ah", bootstrap=20, seed=1)
""",
    "ardl": 'sp.ardl(ts, "a", "b", lags=1, x_lags=1)',
    "blp": """
m = pd.DataFrame({"market": np.repeat(np.arange(25), 4),
                  "product_id": np.tile(np.arange(4), 25), "z1": rng.normal(size=100),
                  "x1": rng.normal(size=100)})
xi = rng.normal(size=100)
m["price"] = 2 + m.z1 + 0.5 * xi + rng.normal(size=100) * 0.3
u = np.exp(1 + m.x1 - m.price + 0.3 * xi)
m["share"] = u / (1 + u.groupby(m.market).transform("sum"))
sp.blp(m, shares="share", prices="price", market_id="market", x_linear=["x1"],
       x_random=[], instruments=["z1"], gmm_steps=1)
""",
    "choo_siow": """
c = pd.DataFrame({"m": np.r_[df.s % 2, [np.nan] * 40], "w": np.r_[[np.nan] * 40, df.s // 2]})
sp.choo_siow(c, man="m", woman="w")
""",
    "gam": 'sp.gam("y ~ s(x) + d", df)',
    "gp_regress": """
c = df.assign(s2=np.sin(2 * df.x) + 0.2 * df.u).head(80)
sp.gp_regress("s2 ~ x", c, seed=1)
""",
    "loess": 'sp.loess(df, y="y", x="x", span=0.6)',
    "smooth_spline": 'sp.smooth_spline(df, y="y", x="x", df=5)',
    "npdensity": 'sp.npdensity(df.head(100), ["x"])',
    "npcdensity": """
sp.npcdensity(df.head(80), y="y", x=["x"], bandwidth=[0.6, 0.6])
""",
    "npadditive": """
sp.npadditive(df.head(150), "y", ["x", "z"], bandwidth=[0.6, 0.6])
""",
    "npshape": """
sp.npshape(df.head(60), "y", "x", ["increasing"], n_boot=40, bandwidth=0.8, seed=1)
""",
    "smooth_coef": 'sp.smooth_coef(df.head(150), "y", "x", "z", bandwidth=0.8)',
    "tvp_var": "sp.tvp_var(ts, lags=1)",
    "tvp_var_sv": "sp.tvp_var_sv(ts, lags=1, draws=60, burnin=20, seed=1)",
    "distributional_did": """
sp.distributional_did(pn, y="y", g="first", t="t", i="id", n_bins=4)
""",
}

METHODS: Dict[str, Callable[[Any], Any]] = {
    "ardl": lambda r: r.forecast(steps=1),
    "choo_siow": lambda r: r.coef_table(),
    "gam": lambda r: r.partial("s(x)"),
    "gp_regress": lambda r: r.predict(),
    "loess": lambda r: r.predict([-0.5, 0.0, 0.5], se=True),
    "smooth_spline": lambda r: r.predict([-0.5, 0.0, 0.5], se=True),
    "npdensity": lambda r: r.predict(se=True),
    "npcdensity": lambda r: r.predict(se=True),
    "npadditive": lambda r: r.curve("x"),
    "npshape": lambda r: r.curve(points=8),
    "smooth_coef": lambda r: r.curve("x"),
    "tvp_var": lambda r: r.coefficients(),
    "tvp_var_sv": lambda r: r.coefficients(),
}
