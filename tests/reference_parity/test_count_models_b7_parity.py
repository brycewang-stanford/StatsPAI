"""Count models against Stata 18 and the user-written Stata commands.

``sp.count_reg`` (with ``gnbreg``, ``gpoisson``, ``cpoisson``),
``sp.tnbreg(dispersion=)``, ``sp.qcount``, ``sp.bivariate_count`` and
``sp.bipoisson`` on the same bytes as the reference: ``b7_count_data.csv``,
numbers in ``b7_count_models_stata.csv``, both written by the do-files beside
them. Stata maximised with ``tolerance(1e-10) nrtolerance(1e-10)``; every
coefficient and standard error of a univariate model is then within 1e-6
relative (3e-6 of a standard error). What is larger is a numerical derivative
of the reference, shown as such where it occurs.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
F = "x1 + x2"


@lru_cache(maxsize=None)
def _tables():
    d = pd.read_csv(FIX / "b7_count_data.csv")
    d["fw"] = 1 + (np.arange(1, len(d) + 1) % 3)
    ref = pd.read_csv(
        FIX / "b7_count_models_stata.csv", skipinitialspace=True, na_values="."
    )
    return d, {k: g.set_index("name")[["b", "se"]] for k, g in ref.groupby("case")}


def _data():
    return _tables()[0].copy()


def _ref(case):
    return _tables()[1][case]


ANCILLARY = {
    "modulo_5": "heap5",
}


def _label(name, own):
    """Stata's name as one of ``own``: ``y:x1`` -> ``x1``, ``inflate:_cons`` ->
    ``inflate:Intercept``, ``atanhdelta:_cons`` / ``/lnalpha`` -> the bare
    parameter."""
    eq, _, term = name.rpartition(":")
    term = term.lstrip("/").replace("_cons", "Intercept")
    eq, term = ANCILLARY.get(eq, eq), ANCILLARY.get(term, term)
    found = [c for c in (f"{eq}:{term}", term if eq in OUTCOMES else eq) if c in own]
    assert len(found) == 1, (name, list(own))
    return found[0]


OUTCOMES = ("y", "yg", "yz", "yh", "yw", "yzw", "yf", "yzf", "xb", "")


def _compare(fit, case, b_tol=3e-6, se_rtol=1e-6, skip=()):
    """Every coefficient (difference in standard errors), standard error and
    the log-likelihood of ``case``."""
    ref = _ref(case)
    seen = set()
    for name, row in ref.iterrows():
        if np.isnan(row.se):
            continue
        key = _label(name, fit.params.index)
        seen.add(key)
        if key in skip:
            continue
        assert abs(fit.params[key] - row.b) <= b_tol * row.se, name
        assert abs(fit.std_errors[key] / row.se - 1) <= se_rtol, name
    assert seen == set(fit.params.index)
    ll = fit.diagnostics.get("Log-Likelihood", fit.diagnostics.get("log_likelihood"))
    # the same function at the same maximum
    assert abs(ll - ref.b["ll"]) <= 1e-7


CASES = {
    "gpoisson": ("y", dict(dist="gpoisson"), {}),
    "gpoisson_expo_robust": (
        "y",
        dict(dist="gpoisson", exposure="expo", vce="robust"),
        {},
    ),
    "nbregp": ("y", dict(dist="nbp"), {}),
    "pigreg": ("y", dict(dist="pig"), {}),
    "gnbreg": ("yg", dict(lnalpha=["z1"]), {}),
    "gnbreg_robust": ("yg", dict(lnalpha=["z1"], vce="robust"), {}),
    "gnbreg_cluster": ("yg", dict(lnalpha=["z1"], cluster="id"), {}),
    "gnbreg_fw_expo": (
        "yg",
        dict(lnalpha=["z1"], weights="fw", weights_as="frequency", exposure="expo"),
        {},
    ),
    "gnbreg_pw": (
        "yg",
        dict(lnalpha=["z1"], weights="fw", weights_as="sampling"),
        {},
    ),
    "cpoisson_ul": ("y", dict(dist="poisson", censor=(None, 5)), {}),
    "cpoisson_ll": ("y", dict(dist="poisson", censor=(1, None)), {}),
    "censored_both": ("y", dict(dist="poisson", censor=(0, 6)), {}),
    "zigp": ("yz", dict(dist="gpoisson", inflate=["z1"]), {}),
    "zignbreg": ("yz", dict(dist="nb2", inflate=["z1"], lnalpha=["x1"]), {}),
    "zinbregp": ("yz", dict(dist="nbp", inflate=["z1"]), {}),
    "heapr": ("yh", dict(dist="poisson", heap=[5], heap_x=["z1"]), {}),
    "heapr_nb": ("yh", dict(dist="nb2", heap=[5]), {}),
    "heapr_gp": ("yh", dict(dist="gpoisson", heap=[5]), {}),
    "heapcr_uniform": (
        "yh",
        dict(dist="poisson", heap=[5], heap_method="interval_uniform"),
        {},
    ),
    "heapcr_uniform_nb": (
        "yh",
        dict(dist="nb2", heap=[5], heap_method="interval_uniform"),
        {},
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_count_reg_matches_stata(case):
    y, opts, tol = CASES[case]
    _compare(sp.count_reg(f"{y} ~ {F}", data=_data(), **opts), case, **tol)


@pytest.mark.parametrize(
    "case, opts",
    [
        ("nbregf", dict(dist="famoye")),
        ("zinbregf", dict(dist="famoye", inflate=["z1"])),
    ],
)
def test_famoye_matches_nbregf_up_to_its_constant(case, opts):
    # nbregf writes the mean as theta exp(x'b), so its constant is that of
    # the log mean minus ln(theta); everything else is the same number
    y = "yf" if case == "nbregf" else "yzf"
    fit = sp.count_reg(f"{y} ~ {F}", data=_data(), **opts)
    _compare(fit, case, skip=("Intercept",))
    theirs = _ref(case).b[f"{y}:_cons"]
    se = fit.std_errors["Intercept"]
    ours = fit.params["Intercept"] - fit.params["lntheta"]
    assert abs(ours - theirs) <= 1e-6 * se


@pytest.mark.parametrize(
    "case, opts",
    [
        ("nbregw", dict(dist="waring")),
        ("zinbregw", dict(dist="waring", inflate=["z1"])),
    ],
)
def test_waring_matches_nbregw(case, opts):
    y = "yw" if case == "nbregw" else "yzw"
    fit = sp.count_reg(f"{y} ~ {F}", data=_data(), **opts)
    _compare(fit, case, skip=("lnrhom2",))
    ref = _ref(case)
    row = ref.loc[[n for n in ref.index if "lnrhom2" in n][0]]
    b, se = fit.params["lnrhom2"], fit.std_errors["lnrhom2"]
    assert abs(b - row.b) <= 3e-6 * se
    # the standard error nbregw prints beside ln(rho - 2) is that of
    # ln(rho - 1): the delta method turns one into the other
    rho_m2 = np.exp(b)
    assert abs(se * rho_m2 / (1 + rho_m2) / row.se - 1) <= 1e-6


def test_named_entries_are_the_dispatcher():
    d = _data()
    _compare(sp.gnbreg(f"yg ~ {F}", data=d, lnalpha=["z1"]), "gnbreg")
    _compare(sp.gpoisson(f"y ~ {F}", data=d), "gpoisson")
    _compare(sp.gpoisson(f"yz ~ {F}", data=d, inflate=["z1"]), "zigp")
    fit = sp.cpoisson(f"y ~ {F}", data=d, ul=5)
    _compare(fit, "cpoisson_ul")
    assert fit.model_info["n_right_censored"] == _ref("cpoisson_ul").b["N_rc"]


def test_header_statistics():
    d = _data()
    fit = sp.gpoisson(f"y ~ {F}", data=d)
    ref = _ref("gpoisson").b
    assert fit.model_info["lr_chi2"] == pytest.approx(ref["chi2"], rel=1e-8)
    assert fit.model_info["lr_poisson"]["chi2"] == pytest.approx(
        ref["chi2_c"], rel=1e-8
    )
    fit = sp.gnbreg(f"yg ~ {F}", data=d, lnalpha=["z1"])
    ref = _ref("gnbreg").b
    assert fit.model_info["lr_chi2"] == pytest.approx(ref["chi2"], rel=1e-7)
    assert fit.model_info["ll_null"] == pytest.approx(ref["ll_0"], rel=1e-9)


# -- zero truncation ---------------------------------------------------------


@pytest.mark.parametrize("engine", ["tnbreg", "count_reg"])
def test_truncated_negative_binomial(engine):
    d = _data()
    d = d[d.y > 0]
    for disp, dist, case in (
        ("mean", "nb2", "tnbreg_mean"),
        ("constant", "nb1", "tnbreg_constant"),
    ):
        if engine == "tnbreg":
            fit = sp.tnbreg(f"y ~ {F}", data=d, dispersion=disp)
            lr = fit.model_info["lr_alpha"]["chibar2"]
        else:
            fit = sp.count_reg(f"y ~ {F}", data=d, dist=dist, truncate=(0, None))
            lr = fit.model_info["lr_poisson"]["chi2"]
        _compare(fit, case)
        if disp == "constant":
            assert lr == pytest.approx(_ref(case).b["chi2_c"], rel=1e-7)


def test_truncated_nb1_cluster_and_other_limit():
    d = _data()
    d = d[d.y > 0]
    fit = sp.tnbreg(f"y ~ {F}", data=d, dispersion="constant", cluster="id")
    _compare(fit, "tnbreg_constant_cluster")
    fit = sp.tnbreg(f"y ~ {F}", data=d[d.y > 1], dispersion="constant", ll=1)
    # with ll > 0 the Hessian behind Stata's standard errors is a finite
    # difference good to 2.3e-5; ours are those of the Hessian computed with
    # 40 digits (mpmath, central differences with step 1e-9)
    _compare(fit, "tnbreg_constant_ll1", se_rtol=1e-4)
    exact = {
        "Intercept": 0.337694349339,
        "x1": 0.195705129713,
        "x2": 0.289665959477,
        "lndelta": 0.324359417594,
    }
    for name, value in exact.items():
        # the fit stops 1e-8 from the maximum the 40-digit run used
        assert fit.std_errors[name] == pytest.approx(value, rel=2e-8)
    _compare(
        sp.count_reg(f"y ~ {F}", data=d, dist="poisson", truncate=(0, None)),
        "tpoisson",
    )


# -- quantiles of a count ----------------------------------------------------


@pytest.mark.parametrize("q", [25, 50, 75, 90])
def test_qcount_within_simulation_error(q):
    # two independent sets of uniform draws: 200 here, 3000 in Stata. The
    # coefficients differ by simulation noise, whose size the fit reports.
    fit = sp.qcount(f"y ~ {F}", data=_data(), quantile=q / 100, reps=200)
    ref = _ref(f"qcount_{q}").rename(index={"_cons": "Intercept"})
    noise = fit.model_info["jitter_se"]
    for name in ("x1", "x2", "Intercept"):
        bound = 4 * noise[name] * np.sqrt(1 + 200 / 3000)
        assert abs(fit.params[name] - ref.b[name]) <= bound, name
        # the standard errors are averages over draws too; 3% covers the
        # spread between two sets of 200 draws (observed: below 1.6%)
        assert abs(fit.std_errors[name] / ref.se[name] - 1) <= 0.03, name


# -- bivariate counts --------------------------------------------------------

JOINT = {
    "bivcnto1": dict(model="famoye"),
    "bivcnto3": dict(model="famoye", dist1="gpoisson"),
    "bivcnto4": dict(model="shared_frailty"),
    "bivcnto5": dict(model="copula", copula="normal"),
    "bivcnto6": dict(model="copula", copula="frank", dist2="nb2"),
    "bivcnto7": dict(model="copula", copula="clayton", dist2="gpoisson"),
}


def _joint_compare(fit, case, y1, y2, b_tol, se_rtol):
    ref = _ref(case)
    own = list(fit.params.index)
    dep = fit.model_info["dependence"]
    natural = fit.model_info.get("copula") in ("normal", "clayton")
    checked = 0
    for name, row in ref.iterrows():
        if np.isnan(row.se):
            continue
        key = name.replace("_cons", "Intercept")
        if name.startswith("/"):
            stem = name[1:-1]
            if stem in ("lnalpha", "atanhdelta"):
                key = f"{y1 if name.endswith('1') else y2}:{stem}"
            else:
                key = own[-1]
        assert key in own, (name, own)
        if key == own[-1] and natural:
            # bivcnto labels this line atanhtheta / lnthetap1 but the number
            # in it is theta
            b, se = dep["estimate"], dep["std_error"]
        else:
            b, se = fit.params[key], fit.std_errors[key]
        assert abs(b - row.b) <= b_tol * row.se, name
        assert abs(se / row.se - 1) <= se_rtol, name
        checked += 1
    assert checked == len(own)
    assert abs(fit.model_info["ll"] - ref.b["ll"]) <= 1e-7


@pytest.mark.parametrize("case", list(JOINT))
def test_bivariate_models_match_bivcnto(case):
    fit = sp.bivariate_count(f"b1 ~ {F}", f"b2 ~ {F}", data=_data(), **JOINT[case])
    # bivcnto differentiates its likelihood numerically, so its estimates stop
    # where a finite-difference score is zero:
    # test_bivcnto_stops_where_its_numerical_score_vanishes; its standard
    # errors for the Frank copula: test_frank_copula_standard_errors_are_exact
    b_tol, se_tol = (1e-4, 1e-4) if case == "bivcnto6" else (2e-5, 2e-6)
    _joint_compare(fit, case, "b1", "b2", b_tol, se_tol)


@pytest.mark.parametrize("case", ["bivcnto3", "bivcnto4", "bivcnto6"])
def test_bivcnto_stops_where_its_numerical_score_vanishes(case, monkeypatch):
    """One Newton step with the exact score, taken from bivcnto's estimates,
    lands on ours: the score there is not zero, and is zero here."""
    from statspai.regression import bicount
    from statspai.regression._index_ml import index_derivatives

    seen = {}
    original = bicount.fit_index_ml

    def spy(obs, designs, starts, **kw):
        if "obs" not in seen:  # the full model comes before the null one
            seen.update(obs=obs, designs=designs)
        return original(obs, designs, starts, **kw)

    monkeypatch.setattr(bicount, "fit_index_ml", spy)
    fit = sp.bivariate_count(f"b1 ~ {F}", f"b2 ~ {F}", data=_data(), **JOINT[case])
    own = list(fit.params.index)
    ref = _ref(case).b
    theirs = pd.Series(np.nan, index=own)
    for name, value in ref.items():
        key = name.replace("_cons", "Intercept")
        if name[:-1] in ("/lnalpha", "/atanhdelta"):
            key = f"b{name[-1]}:{name[1:-1]}"
        elif name.startswith("/"):
            key = own[-1]
        if key in own:
            theirs[key] = value
    assert theirs.notna().all()

    X = seen["designs"]
    cut = np.cumsum([x.shape[1] for x in X])[:-1]

    def newton(theta):
        etas = [x @ t for x, t in zip(X, np.split(np.asarray(theta, float), cut))]
        _, G, Hi = index_derivatives(seen["obs"], etas, fine=True)
        g = np.concatenate([x.T @ G[:, e] for e, x in enumerate(X)])
        H = np.block(
            [
                [x.T @ (Hi[:, e, f][:, None] * z) for f, z in enumerate(X)]
                for e, x in enumerate(X)
            ]
        )
        step = -np.linalg.solve(H, g)
        return step, float(g @ step)

    step, crit = newton(theirs)
    ours_step, ours_crit = newton(fit.params)
    se = fit.std_errors.to_numpy()
    gap = np.max(np.abs(fit.params - theirs) / se)
    assert np.max(np.abs(theirs + step - fit.params) / se) < 1e-2 * gap
    assert np.max(np.abs(ours_step) / se) < 1e-3 * gap
    assert ours_crit < 1e-4 * crit


def test_frank_copula_standard_errors_are_exact():
    fit = sp.bivariate_count(
        f"b1 ~ {F}", f"b2 ~ {F}", data=_data(), **JOINT["bivcnto6"]
    )
    # inverse Hessian of the likelihood written out again in mpmath with 40
    # digits, central differences with step 1e-9
    exact = {
        "b1:Intercept": 0.0364659221278,
        "b1:x1": 0.0290480993851,
        "b1:x2": 0.0609419115785,
        "b2:Intercept": 0.0393010756781,
        "b2:x1": 0.0289490656806,
        "b2:x2": 0.0610769308933,
        "b2:lnalpha": 1.2248384783,
        "theta": 0.273922509693,
    }
    for name, value in exact.items():
        assert fit.std_errors[name] == pytest.approx(value, rel=2e-8), name


def test_bivariate_nb_at_the_poisson_limit():
    """b1 has no overdispersion: its ln(alpha) runs to minus infinity."""
    data = _data()
    with pytest.warns(UserWarning, match="no overdispersion"):
        fit = sp.bivariate_count(
            f"b1 ~ {F}", f"b2 ~ {F}", data=data, model="famoye", dist1="nb2"
        )
    limit = sp.bivariate_count(
        f"b1 ~ {F}", f"b2 ~ {F}", data=data, model="famoye", dist2="nb2"
    )
    np.testing.assert_allclose(fit.params, limit.params, rtol=1e-10)
    np.testing.assert_allclose(fit.std_errors, limit.std_errors, rtol=1e-10)
    # bivcnto stops at ln(alpha) = -18 (alpha = 1e-8), where lgamma(1/alpha)
    # has lost eight digits: its log-likelihood ends 2e-5 ABOVE the limit and
    # its standard errors are off by up to 3.7%. The estimates still agree.
    ref = _ref("bivcnto2")
    assert ref.b["/lnalpha1"] < -18
    for name in (*[f"b1:{v}" for v in ("x1", "x2")], "b2:x1", "b2:x2"):
        assert abs(fit.params[name] - ref.b[name]) <= 3e-4 * ref.se[name], name
        assert abs(fit.std_errors[name] / ref.se[name] - 1) <= 0.04, name
    assert abs(fit.model_info["ll"] - ref.b["ll"]) <= 5e-5


def test_bivariate_nb_on_overdispersed_counts():
    fit = sp.bivariate_count(
        f"y ~ {F}", f"yg ~ {F}", data=_data(), model="famoye", dist1="nb2"
    )
    _joint_compare(fit, "bivcnto8", "y", "yg", 1e-5, 1e-6)


def test_bipoisson_matches_mybipoisson():
    fit = sp.bipoisson(f"b1 ~ {F}", "b2 ~ x1", data=_data())
    _joint_compare(fit, "mybipoisson", "b1", "b2", 1e-6, 1e-6)
