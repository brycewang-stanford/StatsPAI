"""Post-estimation after the everyday fits, against Stata 18.

``sp.test`` / ``sp.lincom`` / ``sp.nlcom`` / ``sp.margins`` / ``sp.contrast``
are functions of a fit's coefficients, covariance and reference
distribution, so agreement after ``regress`` says nothing about a weighted
probit or a clustered 2SLS. ``_generate_scope_post_Stata.do`` runs every
command after 97 fits (estimator x vce x weights x a plain and a factor /
interaction model) and stores estimate, SE, statistic, p-value, both limits
and the degrees of freedom; every number is compared here, including the
limits at a second level. The data (``_generate_scope_post_data.py``) have
240 rows and 15 clusters, so t(N - K), t(G - 1) and z are told apart.

Tolerance: 1e-6 relative on every number (estimates and SEs of the linear
fits agree to about 1e-12; the maximum-likelihood fits are run to
convergence on both sides). p-values below 1e-12 are compared to 1e-5:
there a 1e-7 gap in the statistic is multiplied by its square.
"""

from __future__ import annotations

import json
import pathlib
import re
import warnings
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
RTOL = 1e-6
COLS = ["b", "se", "stat", "p", "ll", "ul"]
MODELS = {"plain": "x1 + x2", "full": "x1 * C(h) + x2 + C(g)"}


@lru_cache(maxsize=None)
def _data() -> pd.DataFrame:
    return pd.read_csv(_FIX / "scope_post.csv")


@lru_cache(maxsize=None)
def _ref() -> Dict[Tuple[str, str], pd.DataFrame]:
    ref = pd.read_csv(_FIX / "scope_post_Stata.csv", skipinitialspace=True)
    return {key: block for key, block in ref.groupby(["fit", "command"], sort=False)}


FITS: List[str] = list(dict.fromkeys(k[0] for k in _ref()))

_VCE = {
    "ols": {},
    "oim": {},
    "robust": {"vce": "robust"},
    "hc2": {"vce": "hc2"},
    "hc3": {"vce": "hc3"},
    "cluster": {"vce": "cluster cl"},
    "twoway": {"cluster": ["cl", "t"], "cluster_df": "per_term"},
    "cr2": {"vce": "cr2", "cluster": "cl"},
    "expo": {"exposure": "expo"},
    "offset": {"offset": "expo"},
    "aw": {"weights": "w", "weights_as": "analytic"},
    "awrob": {"weights": "w", "weights_as": "analytic", "vce": "robust"},
    "pw": {"weights": "w", "weights_as": "sampling"},
    "pwcl": {"weights": "w", "weights_as": "sampling", "vce": "cluster cl"},
    "fw": {"weights": "fw", "weights_as": "frequency"},
    "fwrob": {"weights": "fw", "weights_as": "frequency", "vce": "robust"},
}
_ML_Y = {"logit": "yb", "probit": "yb", "poisson": "yc", "nbreg": "yc"}


@lru_cache(maxsize=None)
def _fit(name: str) -> Any:
    d, (est, spec, *rest) = _data(), name.split("_")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if est == "reg":
            return sp.regress(f"yl ~ {MODELS[rest[0]]}", d, **_VCE[spec])
        if est in _ML_Y:
            fml = f"{_ML_Y[est]} ~ {MODELS[rest[0]]}"
            return getattr(sp, est)(fml, d, tol=1e-12, **_VCE[spec])
        if est == "binomial":
            fml = f"yb ~ {MODELS[rest[0]]}"
            return sp.glm(fml, d, family="binomial", tol=1e-12, **_VCE[spec])
        if est == "iv":
            fml = f"yiv ~ {MODELS[rest[1]]} + (xe ~ z1 + z2)"
            return sp.iv(fml, data=d, small=rest[0] == "small", **_VCE[spec])
        if est == "xtfe":
            kw = {"cluster": "uid"} if spec == "cluster" else {}
            return sp.panel(d, "yl ~ x1 + x2", entity="uid", time="t", **kw)
        assert est == "hdfe"
        fe = "uid" if rest[0] == "one" else "uid + t"
        vcov = {"ols": "iid", "robust": "hetero", "cluster": {"CRV1": "cl"}}[spec]
        return sp.feols(f"yl ~ x1 + x2 | {fe}", d, vcov=vcov)


def _hyp(fit: str, command: str, **kw: Any) -> Dict[str, Any]:
    r = _fit(fit)
    x2 = "xe" if fit.startswith("iv_") else "x2"
    if command.startswith("test"):
        out = sp.test(
            r,
            {
                "test_equal": f"x1 = {x2}",
                "test_joint": f"x1 {x2}",
                "test_value": "x1 = 0.3",
                "test_lin": f"x1 = 2*{x2}",
                "test_group": f"(x1 = 0.3) ({x2} = -0.1)",
            }[command],
        )
        return {
            "b": out["df1"],
            "stat": out["statistic"],
            "p": out["pvalue"],
            "df": out["df2"],
        }
    if command == "nlcom":
        out = sp.nlcom(r, f"x1 / {x2}")
    else:
        alpha = 0.10 if command == "lincom90" else 0.05
        out = sp.lincom(r, f"x1 - 2*{x2}", alpha=alpha, **kw)
    return {
        "b": out["estimate"],
        "se": out["se"],
        "stat": out["statistic"],
        "p": out["pvalue"],
        "ll": out["ci"][0],
        "ul": out["ci"][1],
        "df": out.get("df"),
    }


_X = {"variables": ["x1", "x2"]}
_MARGINS = {
    "dydx": {},
    "dydx_default": {},
    "dydx90": {"alpha": 0.10},
    "dydx_mem": {"method": "mem"},
    "dydx_at": {"variables": ["x1"], "at": {"x2": 1.5}},
    "dydx_unc": {"vce": "unconditional"},
    "eyex": {"slope": "eyex", **_X},
    "eydx": {"slope": "eydx", **_X},
    "dyex": {"slope": "dyex", **_X},
    "eyex_mem": {"slope": "eyex", "method": "mem", **_X},
    "eydx_g": {"slope": "eydx", "variables": ["g"]},
}
_CONTRAST = {
    "contrast_r": {"method": "r"},
    "contrast_r90": {"method": "r", "alpha": 0.10},
    "contrast_ar": {"method": "ar"},
    "contrast_gw": {"method": "gw"},
}


def _table(fit: str, command: str, **kw: Any) -> pd.DataFrame:
    if command in _CONTRAST:
        out = sp.contrast(_fit(fit), _data(), "g", **_CONTRAST[command])
    else:
        out = sp.margins(_fit(fit), _data(), **_MARGINS[command], **kw)
    out = out.set_index(out.columns[0])
    out.columns = COLS
    return out


def _term(stata: str, command: str) -> str:
    pair = re.match(r"[a-z]*(\d+)vs(\d+)", stata)
    if pair:
        return f"{pair.group(1)} vs {pair.group(2)}"
    if command == "contrast_gw":
        return re.match(r"gw(\d+)", stata).group(1) + " vs grand mean"
    return stata


def _compare(
    fit: str, command: str, **kw: Any
) -> List[Tuple[str, str, float, float, float]]:
    """(term, column, ours, Stata's, relative gap) for every number."""
    ref = _ref()[(fit, command)]
    out = []
    if command in _CONTRAST or command in _MARGINS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            table = _table(fit, command, **kw)
        rows = [(r, table.loc[_term(r["term"], command)]) for _, r in ref.iterrows()]
        assert len(table) == len(rows)
    else:
        rows = [(ref.iloc[0], _hyp(fit, command, **kw))]
    for want, got in rows:
        for col in COLS + ["df"]:
            if col not in got:
                continue
            theirs, ours = float(want[col]), got[col]
            if col == "df":
                same = ours is None if np.isnan(theirs) else ours == theirs
                out.append((want["term"], col, ours, theirs, 0.0 if same else np.inf))
                continue
            gap = abs(ours - theirs) / abs(theirs)
            out.append((want["term"], col, float(ours), theirs, gap))
    return out


def _assert_close(rows, skip=()) -> None:
    for term, col, ours, theirs, gap in rows:
        if col in skip:
            continue
        rtol = 1e-5 if col == "p" and theirs < 1e-12 else RTOL
        assert gap <= rtol, (term, col, ours, theirs, gap)


#: Stata's ``margins`` alone refers these linear fits to N(0, 1), and its
#: ``lincom`` alone refers these variances to t(N - K); see the two tests below.
_LINCOM_NK = ("reg_twoway", "reg_cr2")


def _commands(fit: str) -> List[str]:
    skip = {"dydx_default"}
    if fit.startswith(_LINCOM_NK):
        skip |= {"lincom", "lincom90"}
    return [c for f, c in _ref() if f == fit and c not in skip]


@pytest.mark.parametrize("fit", FITS)
def test_every_number_matches_stata(fit):
    for command in _commands(fit):
        _assert_close(_compare(fit, command))


def test_the_grid_is_the_one_the_evidence_map_describes():
    assert len(FITS) == 97
    assert len(_ref()) > 1300


@pytest.mark.parametrize("fit", [f for f in FITS if (f, "dydx_default") in _ref()])
def test_margins_keeps_the_reference_distribution_of_the_fit(fit):
    """Convention. After ``ivregress, small`` / ``xtreg, fe`` / ``reghdfe``
    Stata's ``margins`` prints z although the coefficient table, ``test`` and
    ``lincom`` use t. ``sp.margins`` keeps the fit's t, which is Stata's
    ``margins, df(`e(df_r)')`` (the ``dydx`` rows above); estimate and SE are
    the same either way."""
    rows = _compare(fit, "dydx_default")
    _assert_close(rows, skip=("p", "ll", "ul"))
    ref = _ref()[(fit, "dydx_default")]
    np.testing.assert_allclose(ref["p"], 2 * stats.norm.sf(ref["stat"].abs()))
    assert max(r[4] for r in rows if r[1] == "p") > 1e-3
    # crit_dist='normal' gives every number Stata prints
    _assert_close(_compare(fit, "dydx_default", crit_dist="normal"))


@pytest.mark.parametrize("fit", [f for f in FITS if f.startswith(_LINCOM_NK)])
def test_lincom_uses_the_degrees_of_freedom_of_test(fit):
    """After ``regress, vce(hc2 clustvar)`` and ``vce(cluster a b)`` Stata's
    ``lincom`` uses t(N - K) while its ``test`` of the same combination uses
    G - 1. ``sp.lincom`` has the p-value of ``test``."""
    _assert_close(_compare(fit, "lincom"), skip=("p", "ll", "ul", "df"))
    theirs = _ref()[(fit, "test_lin")].iloc[0]
    ours = _hyp(fit, "lincom")
    assert ours["p"] == pytest.approx(theirs["p"], rel=RTOL)
    assert ours["df"] == theirs["df"]


@pytest.mark.parametrize("command", ["lincom", "lincom90"])
@pytest.mark.parametrize("fit", [f for f in FITS if f.startswith(_LINCOM_NK)])
def test_lincom_residual_df_is_stata_lincom(fit, command):
    """``crit_dist='residual'`` returns every number of Stata's ``lincom``."""
    if (fit, command) not in _ref():
        pytest.skip("not run in Stata")
    _assert_close(_compare(fit, command, crit_dist="residual"))


def test_lincom_reference_distribution_choices():
    fit = _fit(next(f for f in FITS if f.startswith("reg_cr2")))
    out = sp.lincom(fit, "x1", crit_dist="normal")
    assert out["distribution"] == "z" and out["df"] is None
    assert out["ci"][1] == pytest.approx(
        out["estimate"] + stats.norm.ppf(0.975) * out["se"], rel=1e-12
    )
    with pytest.raises(sp.MethodIncompatibility, match="crit_dist"):
        sp.lincom(fit, "x1", crit_dist="t")


# --------------------------------------------------------------------------
# R: absorbed Poisson / logit, sensemakr, E-values
# --------------------------------------------------------------------------
R = json.loads((_FIX / "scope_post_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("backend", ["auto", "pyfixest"])
@pytest.mark.parametrize("key", sorted(R["fixest"]))
def test_absorbed_glm_uses_the_normal_reference(key, backend):
    """``fixest``: z p-values and limits, ``wald`` an F(q, df). The limits,
    ``sp.lincom`` and ``sp.margins`` used t(df) beside z p-values."""
    ref, (kind, vce), d = R["fixest"][key], key.split("_"), _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "pois":
            vcov = "iid" if vce == "iid" else {"CRV1": "uid"}
            r = sp.fepois("yc ~ x1 + x2 | uid", d, vcov=vcov, backend=backend)
        else:
            vcov = "iid" if vce == "iid" else {"CRV1": "cl"}
            r = sp.feglm(
                "yb ~ x1 + x2 | h", d, family="logit", vcov=vcov, backend=backend
            )
    if backend == "pyfixest":
        # The numbers are pyfixest's, whose IRLS stops earlier in some releases
        # (standard errors 8e-6 from fixest in 0.60). What is ours is the
        # reference distribution of the limits and tests built on them.
        b, se = r.params["x1"], r.std_errors["x1"]
        exact = dict(rtol=1e-10)
        for level, ci in ((0.05, r.conf_int()), (0.10, r.conf_int(0.10))):
            z = stats.norm.isf(level / 2)
            np.testing.assert_allclose(ci.loc["x1"], [b - z * se, b + z * se], **exact)
        np.testing.assert_allclose(r.pvalues["x1"], 2 * stats.norm.sf(abs(b / se)))
        out = sp.lincom(r, "x1 - 2*x2")
        assert out["distribution"] == "z"
        half = stats.norm.isf(0.025) * out["se"]
        np.testing.assert_allclose(
            out["ci"], [out["estimate"] - half, out["estimate"] + half], **exact
        )
        wald = ref["wald"]
        assert sp.test(r, "x1 x2")["df"] == (wald["df1"], wald["df2"])
        return
    # both sides stop their IRLS at a finite tolerance (largest gap 1.1e-7)
    close = dict(rtol=RTOL)
    np.testing.assert_allclose(r.params["x1"], ref["b"], **close)
    np.testing.assert_allclose(r.std_errors["x1"], ref["se"], **close)
    np.testing.assert_allclose(r.pvalues["x1"], ref["p"], **close)
    np.testing.assert_allclose(r.conf_int().loc["x1"], ref["ci95"], **close)
    np.testing.assert_allclose(r.conf_int(0.10).loc["x1"], ref["ci90"], **close)
    out, want = sp.lincom(r, "x1 - 2*x2"), ref["lincom"]
    assert out["distribution"] == "z"
    got = [out["estimate"], out["se"], out["statistic"], out["pvalue"], *out["ci"]]
    np.testing.assert_allclose(got, [want[c] for c in COLS], **close)
    wald, joint = ref["wald"], sp.test(r, "x1 x2")
    np.testing.assert_allclose(joint["statistic"], wald["stat"], **close)
    np.testing.assert_allclose(joint["pvalue"], wald["p"], **close)
    assert joint["df"] == (wald["df1"], wald["df2"])


def test_margins_after_a_pyfixest_poisson_is_on_the_response_scale():
    """The adapter did not record the log link: dy/dx was the coefficient."""
    fits = [sp.fepois("yc ~ x1 + x2", _data(), backend=b) for b in ("auto", "pyfixest")]
    a, b = (sp.margins(r, _data()).set_index("variable")["dy/dx"] for r in fits)
    np.testing.assert_allclose(a, b, rtol=1e-6)
    np.testing.assert_allclose(b["x1"], fits[1].params["x1"] * _data()["yc"].mean())


SENS = {
    "base": ("yl", "x1", ["x2", "h"], ["x2"], {}),
    "alpha10": ("yl", "x1", ["x2", "h"], ["x2"], {"alpha": 0.10, "kd": [1, 2, 3]}),
    "alpha01": ("yl", "x1", ["x2", "h"], ["x2"], {"alpha": 0.01}),
    "ky": ("yl", "x1", ["x2", "h"], ["x2"], {"kd": [1, 2], "ky": [2, 5]}),
    "negative": ("yn", "x1", ["x2", "h"], ["x2"], {"kd": [1, 2]}),
    "insignificant": ("yl", "z1", ["x1", "x2"], ["x1", "x2"], {}),
    "factor": ("yl", "x1", ["x2", "gf"], ["gf"], {"alpha": 0.10, "kd": [1, 2]}),
    "group": (
        "yl",
        "x1",
        ["x2", "h", "z1"],
        {"both": ["x2", "h"]},
        {"alpha": 0.10, "kd": [1, 2]},
    ),
    "collinear": ("yl", "x1", ["x2", "h", "dup"], ["h"], {}),
}


@pytest.mark.parametrize("case", sorted(SENS))
def test_sensemakr_options_match_r(case):
    d = _data().assign(
        gf=lambda x: x["g"].astype(str),
        dup=lambda x: 2 * x["x2"] + 1,
        yn=lambda x: -x.yl,
    )
    y, treat, controls, benchmark, kw = SENS[case]
    r = sp.sensemakr(d, y=y, treat=treat, controls=controls, benchmark=benchmark, **kw)
    ref = R["sensemakr"][case]
    for ours, theirs in {
        "beta_treat": "estimate",
        "se_treat": "se",
        "t_treat": "t_statistic",
        "partial_r2_yd": "r2yd.x",
        "rv_q": "rv_q",
        "rv_qa": "rv_qa",
        "df_resid": "dof",
    }.items():
        want = ref["stats"][theirs]
        assert r[ours] == pytest.approx(want, rel=1e-9, abs=1e-12), ours
    table = r["benchmark_table"]
    assert len(table) == len(ref["bounds"])
    for col in (
        "r2dz_x",
        "r2yz_dx",
        "adjusted_estimate",
        "adjusted_se",
        "adjusted_t",
        "adjusted_lower_CI",
        "adjusted_upper_CI",
    ):
        name = col.replace("r2dz_x", "r2dz.x").replace("r2yz_dx", "r2yz.dx")
        want = [row[name] for row in ref["bounds"]]
        np.testing.assert_allclose(table[col], want, rtol=1e-9)


def _ev(measure, estimate, **kw):
    return {"measure": measure, "estimate": estimate, **kw}


EVALUE = {
    "rr_noci": _ev("RR", 2.5),
    "rr_se": _ev("RR", 1.8, se=0.2),
    "rr_se10": _ev("RR", 1.8, se=0.2, alpha=0.10),
    "rr_se_low": _ev("RR", 0.55, se=0.2),
    "rr_true": _ev("RR", 0.6, ci=(0.4, 0.9), true=0.8),
    "or_se": _ev("OR", 2.4, se=0.25, rare=False),
    "or_se_rare": _ev("OR", 2.4, se=0.25, rare=True),
    "or_low": _ev("OR", 0.5, ci=(0.3, 0.8), rare=False),
    "or_true": _ev("OR", 2.4, ci=(1.6, 3.5), rare=False, true=1.3),
    "or_noci": _ev("OR", 2.4),
    "hr_se": _ev("HR", 1.9, se=0.2, rare=False),
    "hr_se_rare": _ev("HR", 1.9, se=0.2, rare=True),
    "hr_low": _ev("HR", 0.6, ci=(0.4, 0.8)),
    "hr_noci": _ev("HR", 0.6),
    "hr_true": _ev("HR", 1.9, ci=(1.4, 2.6), true=1.2),
    "md_neg": _ev("MD", -0.4, se=0.1),
    "md_noci": _ev("MD", 0.4),
    "md_true": _ev("MD", 0.4, se=0.1, true=0.1),
    "md_cross": _ev("MD", 0.1, se=0.1),
    "ols_delta": _ev("OLS", 0.5, se=0.1, sd=2.0, delta=3.0),
    "ols_neg": _ev("OLS", -0.5, se=0.1, sd=2.0),
    # R's true= is a standardised difference, ours is on the scale of the
    # coefficient: 0.2 there is 0.2 * sd / delta = 0.4 here
    "ols_true": _ev("OLS", 0.5, se=0.1, sd=2.0, true=0.4),
    "ols_noci": _ev("OLS", 0.5, sd=2.0),
}


@pytest.mark.parametrize("case", sorted(EVALUE))
def test_evalue_options_match_r(case):
    """A standard error of a ratio has no R entry point: there the limits
    exp(log(est) +/- z se) are built in the R script and passed on."""
    ref = R["evalue"][case]
    out = sp.evalue(**EVALUE[case])
    assert out["rr_estimate"] == pytest.approx(ref["rr"], rel=1e-12)
    assert out["evalue_estimate"] == pytest.approx(ref["est"], rel=1e-12)
    if ref["ci"] is None:
        assert out["evalue_ci"] is None
    else:
        assert out["evalue_ci"] == pytest.approx(ref["ci"], rel=1e-12)


def test_evalue_cases_are_all_run():
    assert set(EVALUE) == set(R["evalue"]) and set(SENS) == set(R["sensemakr"])


def test_atmeans_keeps_the_offset_at_its_observed_values():
    """Stata averages the prediction over the observed offsets; the offset at
    its mean gave 0.0649 here instead of 0.0498 (``logit yb x1 x2,
    offset(lo)``, ``margins, dydx(x1) atmeans``)."""
    d = _data().assign(lo=lambda x: 2 * x["expo"] - 4)
    fit = sp.glm("yb ~ x1 + x2", d, family="binomial", offset="lo", tol=1e-12)
    got = sp.margins(fit, d, method="mem", variables=["x1"])["dy/dx"][0]
    assert got == pytest.approx(0.049753913525, rel=RTOL)


def test_margins_level_reaches_every_model_family():
    """``alpha=`` was ignored after index models: 95% limits at any level."""
    fit = _fit("reg_ols_plain")
    a, b = sp.margins(fit, _data()), sp.margins(fit, _data(), alpha=0.10)
    ratio = (b["ci_upper"] - b["ci_lower"]) / (a["ci_upper"] - a["ci_lower"])
    want = stats.t.ppf(0.95, 237) / stats.t.ppf(0.975, 237)
    np.testing.assert_allclose(ratio, want, rtol=1e-12)
    grid = sp.margins(fit, _data(), at={"x2": [1, 2]}, alpha=0.10)
    np.testing.assert_allclose(
        grid["ci_upper"][grid["variable"] == "x1"], b["ci_upper"][0], rtol=1e-9
    )


#: Stata 18 ``zip yc x1 x2, inflate(z1) <option>``, ``margins, dydx(x1 x2 z1)
#: atmeans`` and ``margins, dydx(x1) atmeans predict(pr(0))`` on scope_post.csv
ZIP_ATMEANS = {
    "exposure": (
        [0.545848783904, -0.207438911224, -0.019944397885, -0.038232343724],
        [0.165213555430, 0.247982538170, 0.087609190727, 0.012389443283],
    ),
    "offset": (
        [0.582385989270, -0.069931065978, -0.028566937897, -0.046445973219],
        [0.166625773685, 0.249684544376, 0.083556161695, 0.013851029185],
    ),
}


@pytest.mark.parametrize("option", sorted(ZIP_ATMEANS))
def test_count_reg_atmeans_keeps_the_offset_at_its_observed_values(option):
    """The other margins engine had the same error: 0.5225 for x1 here."""
    d, (b, se) = _data(), ZIP_ATMEANS[option]
    fit = sp.count_reg(
        "yc ~ x1 + x2", d, dist="poisson", inflate=["z1"], **{option: "expo"}
    )
    a = sp.margins(fit, d, method="mem")
    p = sp.margins(fit, d, method="mem", predict="pr(0)", variables=["x1"])
    np.testing.assert_allclose([*a["dy/dx"], *p["dy/dx"]], b, rtol=RTOL)
    np.testing.assert_allclose([*a["se"], *p["se"]], se, rtol=RTOL)
    change = sp.mchange(fit, data=d, atmeans=True).table
    slope = change[change["change"] == "Marginal"].set_index("term")
    np.testing.assert_allclose(slope.loc["x1", "estimate"], b[0], rtol=RTOL)


def test_absorbed_negative_binomial_uses_the_normal_reference():
    """R fixest 0.14.0: ``m <- fenegbin(yc ~ x1 + x2 | h, d, vcov = "iid",
    theta.init = 2)``, ``coeftable``, ``confint`` and ``wald``."""
    r = sp.feglm("yc ~ x1 + x2 | h", _data(), family="negbin", vcov="iid")
    got = [r.params["x1"], r.std_errors["x1"], r.pvalues["x1"]]
    want = [0.30599352491291, 0.11778719257348, 0.00938093085516]
    np.testing.assert_allclose(got, want, rtol=RTOL)
    limits = [0.0751348696288, 0.5368521801970]
    np.testing.assert_allclose(r.conf_int().loc["x1"], limits, rtol=RTOL)
    joint = sp.test(r, "x1 x2")
    assert joint["statistic"] == pytest.approx(4.0511064948849, rel=RTOL)
    assert joint["pvalue"] == pytest.approx(0.0186274661428, rel=RTOL)
    assert joint["df"] == (2, 236)
