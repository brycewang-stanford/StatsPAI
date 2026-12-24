"""Configuration-level evidence for survival, multilevel, time-series and
decomposition fits (``statspai/_validation_scope_tsml.py``).

Pins which fitted configurations ``sp.validation_scope`` reports as covered,
and that a configuration no reference ran is not.
"""

import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "reference_parity" / "_fixtures"
SURV, MIX, TS, DEC = (
    pd.read_csv(_FIX / f"scope_{k}_data.csv") for k in ("surv", "mix", "ts", "dec")
)
PANEL = pd.read_csv(_FIX / "ts_causal_panel.csv")


def _cox(**k):
    return sp.cox("time + event ~ x1 + x2", SURV, **k)


def _km(**k):
    return sp.kaplan_meier(SURV, "time", "event", **k)


def _sr(**k):
    return sp.survreg("time + event ~ x1 + x2", SURV, **k)


def _mixed(group="sch", **k):
    return sp.mixed(MIX, "y", ["x", "z"], group, **k)


def _melogit(y="yb", group="sch", **k):
    return sp.melogit(MIX, y, ["x", "z"], group, **k)


def _arima(y="a", order=(1, 0, 1), **k):
    return sp.arima(data=TS, y=y, order=order, **k)


def _var(**k):
    return sp.var(TS, ["y1", "y2", "y3"], **{"lags": 2, **k})


def _lp(**k):
    return sp.local_projections(TS, "y1", "g", horizons=3, **k)


def _oax(**k):
    return sp.oaxaca(DEC, "y", "g", ["educ", "exper", "urban"], **k)


def _rif(y="y", **k):
    return sp.rifreg(f"{y} ~ educ + exper", DEC, **k)


FREQ = dict(weights="fw", weights_as="frequency")
SAMP = dict(weights="pw", weights_as="sampling")
KW_LP = dict(lags=2, endog_order=["y1"], common_sample=True)

#: (function, fit, status, status of the interval output or None)
CASES = [
    ("cox", lambda: _cox(), "covered", "reference"),
    ("cox", lambda: _cox(robust="hc0", strata="st"), "covered", "reference"),
    ("cox", lambda: _cox(cluster="cl", start="entry"), "covered", "reference"),
    ("cox", lambda: _cox(ties="exact", start="entry"), "covered", "reference"),
    (
        "cox",
        lambda: _cox(ties="breslow", robust="hc0", ssc="stata", **FREQ),
        "covered",
        None,
    ),
    ("cox", lambda: _cox(robust="hc0", weights="pw"), "covered", "reference"),
    ("cox", lambda: _cox(cluster="cl", ssc="r", **SAMP), "covered", "reference"),
    # Stata refuses weights with efron and R has no G/(G-1)
    ("cox", lambda: _cox(cluster="cl", **SAMP), "estimate_only", "not_covered"),
    # R has no frequency-weight sandwich
    ("cox", lambda: _cox(robust="hc0", **FREQ), "estimate_only", "not_covered"),
    ("cox", lambda: _cox(tvc="x2", texp="ln(_t)"), "covered", "reference"),
    ("cox", lambda: _cox(tvc="x2", strata="st"), "estimate_only", "not_covered"),
    ("kaplan_meier", lambda: _km(), "covered", "reference"),
    ("kaplan_meier", lambda: _km(group="x2", conf_type="log"), "covered", "reference"),
    ("kaplan_meier", lambda: _km(weights="pw"), "covered", "reference"),
    ("kaplan_meier", lambda: _km(cluster="cl"), "covered", "reference"),
    (
        "kaplan_meier",
        lambda: _km(weights="fw", start="entry"),
        "estimate_only",
        "not_covered",
    ),
    ("survreg", lambda: _sr(), "covered", "reference"),
    ("survreg", lambda: _sr(dist="ggamma", cluster="cl"), "covered", "reference"),
    ("survreg", lambda: _sr(metric="ph", start="entry"), "covered", "reference"),
    ("survreg", lambda: _sr(frailty="gamma"), "covered", "reference"),
    ("survreg", lambda: _sr(ancillary=["x2"]), "covered", "reference"),
    (
        "survreg",
        lambda: _sr(metric="ph", shared="cl"),
        "estimate_only",
        "not_covered",
    ),
    (
        "survreg",
        lambda: _sr(ancillary=["x2"], start="entry"),
        "not_covered",
        "not_covered",
    ),
    ("mixed", lambda: _mixed(), "covered", "reference"),
    ("mixed", lambda: _mixed(["sch", "cls"], method="ml"), "covered", "reference"),
    ("mixed", lambda: _mixed(["rater", "sch"], crossed=True), "covered", "reference"),
    (
        "mixed",
        lambda: _mixed(x_random=["x"], cov_type="diagonal", dfmethod="kroger"),
        "covered",
        "reference",
    ),
    ("mixed", lambda: _mixed(method="ml", vce="robust"), "covered", "reference"),
    # slopes in a nested model
    (
        "mixed",
        lambda: _mixed(["sch", "cls"], x_random=["x"]),
        "not_covered",
        "not_covered",
    ),
    ("mixed", lambda: _mixed(noconstant=True, x_random=["x"]), "not_covered", None),
    ("melogit", lambda: _melogit(), "covered", "reference"),
    ("melogit", lambda: _melogit(nAGQ=15, vce="robust"), "covered", "reference"),
    ("melogit", lambda: _melogit(nAGQ=7), "covered", "reference"),
    ("melogit", lambda: _melogit(nAGQ=7, vce="robust"), "estimate_only", None),
    ("melogit", lambda: _melogit("k", trials="m", nAGQ=15), "covered", "reference"),
    ("melogit", lambda: _melogit("k", trials="m"), "not_covered", "not_covered"),
    ("arima", lambda: _arima(), "covered", "reference"),
    ("arima", lambda: _arima(vce="robust", exog=["w"]), "covered", "reference"),
    (
        "arima",
        lambda: _arima("i", (0, 1, 1), seasonal_order=(0, 1, 1, 4)),
        "covered",
        "reference",
    ),
    ("arima", lambda: _arima("j", (1, 1, 1), trend="c"), "covered", "reference"),
    ("arima", lambda: _arima(method="css", vce="oim"), "covered", "reference"),
    ("arima", lambda: _arima(method="css"), "estimate_only", "not_covered"),
    # seasonal terms without differencing ran with a regressor only
    (
        "arima",
        lambda: _arima(seasonal_order=(1, 0, 0, 4)),
        "not_covered",
        "not_covered",
    ),
    ("arima", lambda: _arima(auto=True, max_p=1, max_q=1), "not_covered", None),
    ("var", lambda: _var(), "covered", "reference"),
    ("var", lambda: _var(trend="ct", se_df="unbiased"), "covered", "reference"),
    ("var", lambda: _var(se_df="r"), "covered", "reference"),
    (
        "var",
        lambda: _var(constraints=["[y1]L.y3 = 0"], isure=False),
        "covered",
        "reference",
    ),
    ("var", lambda: _var(exog=["w"], trend="ct"), "not_covered", "not_covered"),
    ("var", lambda: _var(exog=["w"], exog_lags=1), "not_covered", None),
    ("local_projections", lambda: _lp(), "covered", "reference"),
    (
        "local_projections",
        lambda: _lp(vce="robust", dfk=True, **KW_LP),
        "covered",
        "reference",
    ),
    ("local_projections", lambda: _lp(auto_lag=False), "not_covered", "not_covered"),
    ("local_projections", lambda: _lp(lags=2, vce="robust"), "estimate_only", None),
    (
        "local_projections",
        lambda: sp.local_projections(PANEL, "y", "x", horizons=2, id="id", time="time"),
        "covered",
        None,
    ),
    (
        "local_projections",
        lambda: sp.local_projections(
            PANEL, "y", "x", horizons=2, id="id", time="time", panel_effect="time"
        ),
        "not_covered",
        None,
    ),
    ("oaxaca", lambda: _oax(), "covered", "reference"),
    (
        "oaxaca",
        lambda: _oax(reference="cotton", means="stochastic", vce="analytic"),
        "covered",
        "reference",
    ),
    ("oaxaca", lambda: _oax(reference="pooled"), "estimate_only", "not_covered"),
    ("rifreg", lambda: _rif("wage", statistic="gini"), "covered", None),
    ("rifreg", lambda: _rif(quantile_convention="dineq"), "covered", None),
    ("rifreg", lambda: _rif(), "covered", None),
    ("rifreg", lambda: _rif(statistic="iqr"), "covered", None),
    (
        "rifreg",
        lambda: _rif(quantile_convention="statspai"),
        "disclosure_only",
        None,
    ),
    (
        "rifreg",
        lambda: _rif(statistic="iqr", quantile_convention="rifreg"),
        "not_covered",
        None,
    ),
]


@pytest.mark.parametrize(
    "function, fit, status, interval",
    CASES,
    ids=[f"{i:02d}-{c[0]}" for i, c in enumerate(CASES)],
)
def test_fitted_configuration(function, fit, status, interval):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scope = sp.validation_scope(fit())
    assert scope["function"] == function
    assert scope["unchecked"] == []
    assert None not in scope["configuration"].values()
    assert scope["status"] == status, scope["configuration"]
    if interval is not None:
        assert scope["outputs"]["interval"]["status"] == interval


def test_every_reported_value_is_inside_its_domain():
    from statspai.validation_scope import SCOPES

    for _, fit, _, _ in CASES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scope = sp.validation_scope(fit())
        domains = SCOPES[scope["function"]].domains
        for dim, value in scope["configuration"].items():
            assert value in domains[dim], (scope["function"], dim, value)


def test_formula_and_column_calls_read_the_same():
    a = sp.validation_scope(_mixed(x_random=["x"], cov_type="unstructured"))
    b = sp.validation_scope(sp.mixed(MIX, "y ~ x + z + (1 + x | sch)"))
    assert a["configuration"] == b["configuration"]
    c = sp.validation_scope(sp.mixed(MIX, "y ~ x + z + (1 | rater) + (1 | sch)"))
    assert c["configuration"]["layout"] == "crossed"


def test_residual_structure_is_its_own_cell():
    d = MIX.assign(t=MIX.groupby("sch").cumcount())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.mixed(
            d,
            "y",
            ["x", "z"],
            "sch",
            method="ml",
            residuals="ar1",
            residuals_time="t",
        )
    scope = sp.validation_scope(fit)
    assert scope["configuration"]["residuals"] == "ar1"
    # AR(1) ran with a robust covariance only: the model-based SE is open
    assert scope["status"] == "estimate_only"


def test_a_group_is_fitted_on_its_own_rows():
    """The map's note: a grouped curve is the curve of the subset."""
    for kw in ({}, {"weights": "pw"}, {"cluster": "cl"}, {"start": "entry"}):
        both = _km(group="x2", **kw).survival_table
        for g, part in SURV.groupby("x2"):
            one = sp.kaplan_meier(part, "time", "event", **kw).survival_table
            ours = both[both["group"].astype(str) == str(g)]
            for col in ("survival", "std_err", "ci_lower", "ci_upper"):
                np.testing.assert_array_equal(ours[col], one[col])


def test_var_confidence_limits_use_the_reported_reference_distribution():
    from scipy import stats

    for se_df, dist in (("stata", stats.norm), ("r", stats.t(198 - 7))):
        fit = _var(se_df=se_df)
        ci, half = fit.conf_int(0.10), dist.ppf(0.95) * fit.std_errors
        np.testing.assert_allclose(ci.iloc[:, 0], fit.params - half, rtol=1e-12)
        np.testing.assert_allclose(ci.iloc[:, 1], fit.params + half, rtol=1e-12)
