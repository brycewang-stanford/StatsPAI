"""More difference-in-differences functions against a second program.

R (``side_s1_did2_R.json``, ``_generate_side_s1_did2.R``):

* ``sp.xtevent`` against ``eventstudyr::EventStudy`` (both kernels);
* ``sp.pretrends_test`` against ``fixest::wald`` and ``car::linearHypothesis``;
* ``sp.dml_did`` against ``DoubleML::DoubleMLIRM`` (ATTE score on the
  differenced outcome);
* ``sp.did_multiplegt_stat`` against ``DIDmultiplegtSTAT``.

Stata 18 (``side_s1_did2_Stata.json``, ``_generate_side_s1_did2.do``):

* ``sp.mc_panel`` against ``fect, method(mc)``;
* ``sp.forest_group_effects`` against ``did_imputation, wtr()``;
* ``sp.dml_did`` against ``ddml`` and against its scores written out with
  ``regress`` and ``logit``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import statspai as sp
from statspai.core._sklearn_compat import logistic_regression

from ._side_s1_util import FIX, close, load

R = load("side_s1_did2_R.json")
S = load("side_s1_did2_Stata.json")


# --- xtevent ---------------------------------------------------------------


def _event_time(name):
    """eventstudyr's regressor name to event time."""
    kind, k = ("lead", name.split("lead")[1]) if "lead" in name else ("lag", "0")
    if "lag" in name:
        k = name.split("lag")[1]
    if name == "z_fd":
        return 0
    if name.startswith("z_fd"):
        return -int(k) if kind == "lead" else int(k)
    return -int(k) - 1 if kind == "lead" else int(k)


@pytest.mark.parametrize("kernel", ["fixest", "estimatr"])
@pytest.mark.parametrize("window", ["w2", "w34"])
def test_xtevent_matches_eventstudyr(window, kernel):
    """Both programs count the unit effects in the clustered covariance's
    degrees of freedom, as our default ``engine="areg"`` does."""
    d = pd.read_csv(FIX / "xtevent_continuous.csv")
    ref = R[f"xtevent_{window}_{kernel}"]
    kw = dict(window=2) if window == "w2" else dict(window=(-3, 4), norm=-2)
    r = sp.xtevent(
        d,
        y="y",
        policy="z",
        panel="id",
        time="t",
        covariates=["x"],
        cluster="id",
        **kw,
    )
    assert r.model_info["n_obs"] == ref["N"]
    es = r.model_info["event_study"].set_index("relative_time")
    for name, b, se in zip(ref["names"], ref["b"], ref["se"]):
        row = (
            r.model_info["coef_table"].loc["x"]
            if name == "x"
            else es.loc[_event_time(name)]
        )
        close([row["estimate"], row["se"]], [b, se], rtol=1e-9)


@pytest.mark.parametrize("kernel", ["fixest", "estimatr"])
def test_xtevent_static_matches_eventstudyr(kernel):
    d = pd.read_csv(FIX / "xtevent_continuous.csv")
    ref = R[f"xtevent_static_{kernel}"]
    r = sp.xtevent(
        d,
        y="y",
        policy="z",
        panel="id",
        time="t",
        covariates=["x"],
        static=True,
        cluster="id",
    )
    close([float(r.estimate), float(r.se)], [ref["b"][0], ref["se"][0]], rtol=1e-9)
    assert r.model_info["n_obs"] == ref["N"]


# --- pretrends_test --------------------------------------------------------

_LEADS = {
    "stag": (False, dict(window=(-4, 4)), {}),
    "win32": (False, dict(window=(-4, 4)), dict(window=(-3, -2))),
    "single_x": (True, dict(window=(-3, 5), covariates=["x"]), {}),
    "ref2_w": (False, dict(window=(-4, 4), ref_period=-2, weights="w"), {}),
}


@pytest.mark.parametrize("case", sorted(_LEADS))
def test_pretrends_test_matches_fixest_wald_and_linear_hypothesis(case):
    single, fit_kw, test_kw = _LEADS[case]
    ref = R[f"leads_{case}"]
    d = pd.read_csv(FIX / "event_study_grid.csv")
    d["treat_time"] = d["g"].where(d["g"] > 0, np.nan)
    d = d[d["g"].isin([0, 7])] if single else d
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = sp.event_study(
            d, y="y", treat_time="treat_time", time="time", unit="unit", **fit_kw
        )
    out = sp.pretrends_test(es, **test_kw)
    assert out["stat_label"] == f"F({ref['df1']}, {ref['df2']})"
    assert es.n_obs == ref["N"]
    close([out["statistic"], out["pvalue"]], [ref["F"], ref["p"]], rtol=1e-9)
    wald = sp.pretrends_test(es, type="wald", **test_kw)
    close(
        [wald["statistic"], wald["pvalue"]], [ref["chisq"], ref["chisq_p"]], rtol=1e-9
    )


# --- dml_did ---------------------------------------------------------------

_X = ["x1", "x2", "x3", "x4"]


def _dml(y, time=None, **kw):
    d = pd.read_csv(FIX / "dml_did_doubleml.csv")
    return sp.dml_did(
        d,
        y,
        "d",
        _X,
        time=time,
        ml_g=LinearRegression(),
        ml_m=logistic_regression(C=np.inf, tol=1e-12, max_iter=5000),
        fold_indices="fold",
        **kw,
    )


@pytest.mark.parametrize("normalize", [False, True])
def test_dml_did_matches_doubleml_in_r(normalize):
    """DoubleMLIRM's cross-fitted predictions with the treated share of the
    full sample (the default). The R script applies both shares to its
    predictions; the fold version is its own estimate."""
    own = R["dml"]
    close(R["dml_fold_share"], [own["b"], own["se"]], rtol=1e-12)
    ref = R["dml_full_share_norm" if normalize else "dml_full_share"]
    r = _dml("dy", in_sample_normalization=normalize)
    close([r.estimate, r.se], ref, rtol=1e-7)


@pytest.mark.parametrize("score", ["observational", "experimental"])
@pytest.mark.parametrize("normalize", [True, False])
def test_dml_did_matches_its_score_in_stata(score, normalize):
    tag = "norm" if normalize else "raw"
    kw = dict(score=score, in_sample_normalization=normalize)
    if f"panel_{score}_{tag}_b" in S:
        r = _dml("dy", **kw)
        key = f"panel_{score}_{tag}"
        close([r.estimate, r.se], [S[key + "_b"], S[key + "_se"]], rtol=1e-7)
    r = _dml("y", time="t", **kw)
    key = f"rcs_{score}_{tag}"
    close([r.estimate, r.se], [S[key + "_b"], S[key + "_se"]], rtol=1e-7)


def test_dml_did_with_the_share_by_fold_is_doublemlirm_and_ddml():
    """The packages' own estimates and standard errors."""
    r = _dml("dy", in_sample_normalization=False, treated_share="fold")
    close([r.estimate, r.se], [R["dml"]["b"], R["dml"]["se"]], rtol=1e-7)
    close([r.estimate, r.se], [S["ddml_b"], S["ddml_se"]], rtol=1e-7)


def test_dml_did_share_by_fold_is_refused_elsewhere():
    raw = dict(in_sample_normalization=False, treated_share="fold")
    for y, kw in (
        ("dy", dict(treated_share="fold")),
        ("dy", dict(raw, score="experimental")),
        ("y", dict(raw, time="t")),
        ("dy", dict(treated_share="cell")),
    ):
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="treated_share"):
            _dml(y, **kw)


# --- did_multiplegt_stat ---------------------------------------------------

_STAT = {
    "base": dict(exact_match=False),
    "order2": dict(exact_match=False, order=2),
    "up": dict(exact_match=False, switchers="up"),
    "down": dict(exact_match=False, switchers="down"),
    "noextra": dict(exact_match=False, extrapolate=False),
    "exact": dict(exact_match=True),
}


def _stat(spec, **kw):
    d = pd.read_csv(FIX / "dcdh_stat_dr.csv")
    if spec == "exact":
        d["d"] = d["d"].round()
    return _slopes(d, **_STAT[spec], **kw)


def _slopes(d, **kw):
    """Rows of ``detail`` by (estimator, placebo, period); period 1 is pooled."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        det = sp.did_multiplegt_stat(
            d,
            "y",
            "g",
            "t",
            "d",
            estimator=("as", "was"),
            placebo=1,
            se_scale="sample",
            **kw,
        ).detail
    det["period"] = det["period"].fillna(1).astype(int)
    return det.set_index(["estimator", "placebo", "period"])


def _r_rows(res):
    """The same index; columns estimate, se, lower, upper, switchers, stayers."""
    out = {}
    for placebo, (names, table) in enumerate(
        (("rows", "table"), ("placebo_rows", "placebo"))
    ):
        for label, row in zip(res[names], res[table]):
            name, _, period = label.lower().partition("_")
            if row[0] is not None:
                out[{"aoss": "AS", "waoss": "WAS"}[name], placebo, int(period or 1)] = (
                    row
                )
    return pd.DataFrame(out).T


def _compare(ours, ref, keep):
    ref = ref[[keep(*i) for i in ref.index]]
    got = ours.loc[ref.index]
    close(got[["estimate", "se"]], ref[[0, 1]])
    assert (got[["n_switchers", "n_stayers"]].to_numpy() == ref[[4, 5]]).all(axis=None)


@pytest.mark.parametrize("spec", sorted(_STAT))
def test_did_multiplegt_stat_matches_the_r_package(spec):
    """Estimates, standard errors and counts with ``se_scale="sample"``, the
    AS of the continuous-treatment version with ``estimation_method="ra"``.

    Left out, and shown to be at fault in the R package below: pooled
    standard errors under ``switchers`` / ``noextrapolation`` and the placebo
    standard errors (and their pooling) with exact matching.
    """
    ref = _r_rows(R[f"stat_{spec}"])

    def sound(est, placebo, period):
        if spec == "exact":
            return placebo == 0
        return spec in ("base", "order2") or period > 1

    if spec == "exact":
        _compare(_stat(spec), ref, sound)
        return
    _compare(_stat(spec), ref, lambda *i: i[0] == "WAS" and sound(*i))
    ra = _stat(spec, estimation_method="ra")
    _compare(ra, ref, lambda *i: i[0] == "AS" and sound(*i))
    # pooled estimates are sound everywhere
    pooled = [("AS", 0, 1), ("AS", 1, 1)]
    close(ra.loc[pooled, "estimate"], ref.loc[pooled, 0])


@pytest.mark.parametrize("key, order", [("stat_ra", 1), ("stat_ra2", 2)])
def test_did_multiplegt_stat_regression_adjustment_matches_r(key, order):
    d = pd.read_csv(FIX / "dcdh_stat_dr.csv")
    ours = _slopes(d, exact_match=False, order=order, estimation_method="ra")
    _compare(ours, _r_rows(R[key]), lambda *i: True)


@pytest.mark.parametrize(
    "key, kinds, kw",
    [
        ("fault_up", ("core", "down"), dict(exact_match=False, switchers="up")),
        ("fault_far", ("core", "far"), dict(exact_match=False, extrapolate=False)),
        ("fault_exact", ("disc", "moved"), dict(exact_match=True)),
    ],
)
def test_r_standard_errors_shrink_with_units_it_does_not_use(key, kinds, kw):
    """A fault of DIDmultiplegtSTAT 1.0.0.

    The second panel adds 300 units that take no part in the estimate: they
    lower the treatment (``switchers="up"``), start above every stayer
    (``noextrapolation``) or change treatment inside the placebo window
    (placebo with exact matching). R's estimates and counts do not move, but
    the standard error falls to between a third and three fifths. Where the
    first panel is free of such units R gives our number; ours does not
    move in the second.
    """
    z = pd.read_csv(FIX / "side_s1_stat.csv")
    if not kw["exact_match"]:
        kw = dict(kw, estimation_method="ra")
    placebo = int(key == "fault_exact")
    row = ("AS", placebo, 1)
    ref = [_r_rows(res).loc[row] for res in R[key]]
    n = [z[z["kind"].isin(k)]["g"].nunique() for k in (kinds[:1], kinds)]
    ours = [_slopes(z[z["kind"].isin(k)], **kw).loc[row] for k in (kinds[:1], kinds)]
    for o, r in zip(ours, ref):
        close(o["estimate"], r[0])
        assert (o["n_switchers"], o["n_stayers"]) == (r[4], r[5])
    if key != "fault_far":  # its first panel already has units out of range
        close(ours[0]["se"], ref[0][1])
    # ours: the n / (n - 1) of the variance is all that changes
    dof = np.sqrt(n[1] / (n[1] - 1) / (n[0] / (n[0] - 1)))
    close(ours[1]["se"] / ours[0]["se"], dof)
    # R: the variance is on the scale of the units in use, but divided by
    # the number of units in the file
    drop = ref[1][1] / ref[0][1]
    assert drop < 0.36
    if key == "fault_up":
        close(drop, n[0] / n[1] * dof)


def test_r_placebo_standard_error_by_period_with_exact_matching():
    """Same fault within a period: sd over the units in use, divided by the
    square root of all of them."""
    small, large = (_r_rows(res).loc[("WAS", 1, 3)] for res in R["fault_exact"])
    close(small[0], large[0])
    used, panel = small[4] + small[5], 460
    close(large[1], small[1] * np.sqrt(used / panel))
    z = pd.read_csv(FIX / "side_s1_stat.csv")
    z = z[z["kind"].isin(["disc", "moved"])]
    ours = _slopes(z, exact_match=True).loc[("WAS", 1, 3)]
    close(ours["se"], small[1] * np.sqrt((panel / (panel - 1)) / (used / (used - 1))))


def test_r_pools_exact_placebos_by_the_size_of_the_period():
    """R weights a period by its switchers per unit with a usable placebo in
    the placebo table, by its switchers per unit of the panel in the effect
    table of the same run and in every table without exact matching. Ours,
    and Stata (test_did_multiplegt_stat_parity), use the second everywhere."""
    ours, ref = _stat("exact"), _r_rows(R["stat_exact"])
    d = pd.read_csv(FIX / "dcdh_stat_dr.csv")
    step = d.assign(d=d["d"].round()).pivot(index="g", columns="t", values="d")
    still = (step.diff(axis=1) == 0).sum()  # no change at t: in use at t + 1
    for placebo in (0, 1):
        t = [i for i in ref.index if i[0] == "AS" and i[1] == placebo and i[2] > 1]
        by_panel = np.average(ref.loc[t, 0], weights=ref.loc[t, 4])
        usable = [still[i[2] - 1] if placebo else 250 for i in t]
        by_used = np.average(ref.loc[t, 0], weights=ref.loc[t, 4] / usable)
        head = ("AS", placebo, 1)
        close(ours.loc[head, "estimate"], by_panel)
        close(ref.loc[head, 0], by_used if placebo else by_panel)
    assert abs(by_used / by_panel - 1) > 0.01


def test_did_multiplegt_stat_pooled_se_with_switchers_up_is_the_sampling_sd():
    """Referee for the pooled standard error where R's is left out: over 300
    samples of the ``up`` design ours averages the standard deviation of the
    estimate within 12% (Monte Carlo error 4%); R's would be 0.6 of it."""
    rng = np.random.default_rng(7)
    est, se = [], []
    n, T = 150, 4
    g, t = np.repeat(np.arange(n), T), np.tile(np.arange(T), n)
    for _ in range(300):
        up = rng.uniform(size=(n, 1)) < 0.6
        step = np.where(rng.uniform(size=(n, T - 1)) < 0.4, 1.0, 0.0)
        step = np.where(up, step, -rng.uniform(0.2, 0.6, (n, T - 1)))
        d = np.cumsum(np.column_stack([rng.uniform(4, 6, n), step]), axis=1)
        y = d * rng.normal(1, 0.5, (n, 1)) + rng.normal(size=(n, T))
        f = pd.DataFrame({"g": g, "t": t, "d": d.ravel(), "y": y.ravel()})
        r = sp.did_multiplegt_stat(
            f,
            "y",
            "g",
            "t",
            "d",
            estimator="was",
            exact_match=False,
            switchers="up",
            se_scale="sample",
        )
        est.append(r.estimate)
        se.append(r.se)
    assert np.mean(se) / np.std(est, ddof=1) == pytest.approx(1, abs=0.12)


# --- mc_panel --------------------------------------------------------------


@pytest.mark.parametrize("theta", [8, 20])
def test_mc_panel_matches_fect_in_stata(theta):
    d = pd.read_csv(FIX / "did_synth_mc_panel.csv")
    r = sp.mc_panel(
        d,
        y="y",
        unit="unit",
        time="time",
        treat="d",
        lambda_reg=float(theta),
        fixed_effects="two-way",
        tol=1e-14,
        max_iter=20000,
        n_bootstrap=2,
    )
    att, cells = S[f"mc_{theta}_att"][0]
    close(r.model_info["lambda_fect"], theta / 1000, rtol=1e-12)
    close(r.estimate, att, rtol=1e-6)
    assert d["d"].sum() == cells


# --- forest_group_effects --------------------------------------------------


@pytest.mark.parametrize("covariate", [False, True])
def test_forest_group_effects_match_did_imputation_in_stata(covariate):
    d = pd.read_csv(FIX / "fe_forest_ops.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forest = sp.causal_forest(
            data=d,
            y="y",
            d="d",
            x=["x1", "x2"],
            id="unit",
            time="time",
            fe="twoway",
            n_estimators=40,
            random_state=0,
        )
    kw = dict(covariates=d[["z"]].to_numpy()) if covariate else {}
    by = sp.forest_group_effects(forest, by=d["grp"].to_numpy(), variance="bjs", **kw)
    whole = sp.forest_group_effects(forest, variance="bjs", **kw)
    key = "group_z" if covariate else "group_none"
    b, v = S[key + "_b"][0][:3], S[key + "_v"][0][:3]
    got = [by.loc["hi"], by.loc["lo"], whole.iloc[0]]
    close([g["estimate"] for g in got], b)
    close([g["se"] for g in got], np.sqrt(v))
