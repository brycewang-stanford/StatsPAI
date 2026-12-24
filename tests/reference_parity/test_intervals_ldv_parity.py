"""p-values and confidence limits of the likelihood family vs Stata 18 and R.

``sp.logit``, ``probit``, ``poisson``, ``nbreg``, ``glm``, ``tobit``,
``heckman``, ``qreg``, ``betareg`` and ``ppmlhdfe`` against the coefficient
tables of the Stata commands (``_fixtures/_generate_intervals_ldv.do``) and of
R (``_generate_intervals_ldv.R``): estimate, standard error, p-value and the
95% and 90% limits, from every place the result reports them.

The programs agree on the normal for likelihood estimators and on t(N - K)
for quantile regression. They disagree in three places, where our default is
one of them and ``crit_dist='t'`` the other:

===========  =======================  ===============================
function     default (normal)         ``crit_dist='t'``
===========  =======================  ===============================
``tobit``    censReg, AER             Stata: t(N - number of slopes)
``glm``      Stata, every family      R ``summary.glm``: t(N - K)
``heckman``  Stata                    sampleSelection: t(N - parameters)
===========  =======================  ===============================
"""

from __future__ import annotations

import warnings
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

from ._intervals import FIXTURES, check_fit, load, summary_prints

STATA = load("intervals_ldv_Stata.csv")
R = load("intervals_ldv_R.csv")
HOLDOUT = FIXTURES.parents[1] / "stata_translation_holdout" / "holdout_cross.csv"
VCE: Dict[str, Dict[str, Any]] = {
    "oim": {},
    "robust": {"vce": "robust"},
    "cluster": {"cluster": "g"},
}


def _quiet(fn: Any, *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / name)


@pytest.fixture(scope="module")
def cross() -> pd.DataFrame:
    return _csv("vce_grammar_data.csv")


@pytest.fixture(scope="module")
def ldv() -> pd.DataFrame:
    return _csv("ldv_design_data.csv")


@pytest.fixture(scope="module")
def holdout() -> pd.DataFrame:
    d = pd.read_csv(HOLDOUT)
    row = np.arange(1, len(d) + 1)
    return d.assign(pos=d["cnt"] + 0.5, h=row % 13 + 1, r=row % 5 + 1)


def _names(fit: Any, ref: Any, prefix: Dict[str, str] | None = None) -> Dict[str, str]:
    """Reference labels -> ours; constants are ``_cons`` or ``Intercept``."""
    index = [str(i) for i in fit.params.index]
    out = {}
    for term in ref:
        eq, _, name = term.rpartition(":")
        name = {"(Intercept)": "_cons"}.get(name, name)
        head = (prefix or {}).get(eq, "")
        if name == "_cons" and head + "_cons" not in index:
            name = "Intercept"
        out[term] = head + name
    return out


def _check(fit: Any, ref: Any, prefix: Any = None, **kw: Any) -> None:
    check_fit(fit, ref, _names(fit, ref, prefix), **kw)
    # summary() prints the first slope's limits as well
    summary_prints(fit, [ref[t][k] for t in list(ref)[:1] for k in ("lo95", "hi95")])


# --------------------------------------------------------------------------- #
#  logit, probit, poisson, nbreg
# --------------------------------------------------------------------------- #

MODELS = {
    "logit": lambda d, **kw: sp.logit("yb ~ x1 + x2", d, **kw),
    "probit": lambda d, **kw: sp.probit("yp ~ x1 + x2", d, **kw),
    "poisson": lambda d, **kw: sp.poisson("yc ~ x1 + x2", d, **kw),
    "nbreg": lambda d, **kw: sp.nbreg("ynb ~ x1 + x2", d, **kw),
    "nb1": lambda d, **kw: sp.nbreg("ynb ~ x1 + x2", d, dispersion="constant", **kw),
}


@pytest.mark.parametrize("vce", sorted(VCE))
@pytest.mark.parametrize("model", sorted(MODELS))
def test_index_models_match_stata(cross, model, vce):
    fit = _quiet(MODELS[model], cross, **VCE[vce])
    _check(fit, STATA[f"{model}_{vce}"], absent="^/ln")


WEIGHTS: Dict[str, Dict[str, Any]] = {
    "iw": dict(weights="w"),
    "fw": dict(weights="fw"),
    "pw": dict(weights="w", robust="robust"),
    "pw_cluster": dict(weights="w", cluster="g"),
}


@pytest.mark.parametrize("kind", sorted(WEIGHTS))
@pytest.mark.parametrize("model", ["logit", "probit", "poisson"])
def test_weighted_index_models_match_stata(holdout, model, kind):
    lhs = "cnt" if model == "poisson" else "yb"
    fit = _quiet(getattr(sp, model), f"{lhs} ~ x1 + x2", holdout, **WEIGHTS[kind])
    _check(fit, STATA[f"{model}_{kind}"])


def test_poisson_exposure_matches_stata_and_r(holdout):
    fit = _quiet(sp.poisson, "cnt ~ x1 + x2", holdout, exposure="pos")
    _check(fit, STATA["poisson_exposure"])
    d = _csv("ml_sandwich_data.csv")
    for vce, key in (("nonrobust", "classical"), ("hc0", "hc0")):
        fit = _quiet(sp.poisson, "c ~ x1 + x2", d, exposure="expo", robust=vce)
        _check(fit, R[f"poisson_exposure_{key}"])


@pytest.mark.parametrize("vce", ["nonrobust", "hc0", "hc1"])
@pytest.mark.parametrize("weight", ["none", "w"])
@pytest.mark.parametrize("model", ["logit", "poisson"])
def test_index_models_match_lmtest(model, weight, vce):
    lhs = "c" if model == "poisson" else "yb"
    kw = {} if weight == "none" else {"weights": "w"}
    d = _csv("ml_sandwich_data.csv")
    fit = _quiet(getattr(sp, model), f"{lhs} ~ x1 + x2", d, robust=vce, **kw)
    key = "classical" if vce == "nonrobust" else vce
    _check(fit, R[f"{model}_{weight}_{key}"])


# --------------------------------------------------------------------------- #
#  glm
# --------------------------------------------------------------------------- #

GLM = {
    "gaussian_identity": ("yl", "gaussian", "identity"),
    "gaussian_log": ("yl", "gaussian", "log"),
    "binomial_logit": ("yb", "binomial", "logit"),
    "binomial_probit": ("yp", "binomial", "probit"),
    "binomial_cloglog": ("yb", "binomial", "cloglog"),
    "poisson_log": ("yc", "poisson", "log"),
}


@pytest.mark.parametrize("vce", sorted(VCE))
@pytest.mark.parametrize("case", sorted(GLM))
def test_glm_matches_stata(cross, case, vce):
    """Stata's glm is normal for every family, the gaussian included."""
    y, family, link = GLM[case]
    fit = _quiet(
        sp.glm, f"{y} ~ x1 + x2", cross, family=family, link=link, tol=1e-12, **VCE[vce]
    )
    _check(fit, STATA[f"glm_{case}_{vce}"])


@pytest.mark.parametrize("case", ["gamma", "inverse_gaussian"])
def test_glm_estimated_dispersion_stata_normal_r_t(case):
    d = _csv("glm_gamma_dispersion.csv")
    kw = dict(family=case, link="log", tol=1e-13)
    _check(_quiet(sp.glm, "y ~ x1 + x2", d, **kw), STATA[f"glm_{case}_log"])
    fit = _quiet(sp.glm, "y ~ x1 + x2", d, information="expected", crit_dist="t", **kw)
    _check(fit, R[f"glm_{case}_log"])


def test_glm_gaussian_crit_dist_t_is_summary_glm(cross):
    fit = _quiet(sp.glm, "yl ~ x1 + x2", cross, crit_dist="t")
    _check(fit, R["glm_gaussian_identity"])
    assert fit.inference_rule()["df"] == 1197
    clustered = _quiet(sp.glm, "yl ~ x1 + x2", cross, cluster="g", crit_dist="t")
    assert clustered.inference_rule()["df"] == 39
    with pytest.raises(MethodIncompatibility, match="crit_dist"):
        sp.glm("yl ~ x1 + x2", cross, crit_dist="z")


@pytest.mark.parametrize("vce", ["hc0", "hc1", "hc2", "hc3"])
@pytest.mark.parametrize("model", ["logit", "poisson"])
def test_glm_hc_family_matches_lmtest(model, vce):
    lhs, family = ("c", "poisson") if model == "poisson" else ("yb", "binomial")
    d = _csv("ml_sandwich_data.csv")
    fit = _quiet(sp.glm, f"{lhs} ~ x1 + x2", d, family=family, robust=vce, tol=1e-12)
    _check(fit, R[f"{model}_none_{vce}"])


def test_glm_expected_information_matches_lmtest(cross):
    d = _csv("ml_sandwich_data.csv")
    kw = dict(family="binomial", information="expected", tol=1e-13)
    fit = _quiet(sp.glm, "yb ~ x1 + x2", d, link="probit", robust="hc0", **kw)
    _check(fit, R["probit_none_hc0"])
    fit = _quiet(sp.glm, "yb ~ x1 + x2", cross, link="cauchit", **kw)
    _check(fit, R["glm_binomial_cauchit"])


# --------------------------------------------------------------------------- #
#  tobit, heckman
# --------------------------------------------------------------------------- #

LIMITS = {"left": ("y", 0, None), "right": ("y2", None, 1.5), "two": ("y2", 0, 1.5)}
LDV_VCE: Dict[str, Dict[str, Any]] = {
    **VCE,
    "pw": {"weights": "w"},
    "pw_cluster": {"weights": "w", "cluster": "g"},
}


@pytest.mark.parametrize("vce", sorted(LDV_VCE))
@pytest.mark.parametrize("limits", sorted(LIMITS))
def test_tobit_crit_dist_t_matches_stata(ldv, limits, vce):
    """Stata refers tobit to t(N - number of slopes), clustered or not."""
    y, ll, ul = LIMITS[limits]
    fit = _quiet(
        sp.tobit, ldv, y, ["x1", "x2"], ll=ll, ul=ul, crit_dist="t", **LDV_VCE[vce]
    )
    ref = STATA[f"tobit_{limits}_{vce}"]
    assert ref[f"{y}:x1"]["df"] == 1198 == fit.model_info["conventions"]["crit_df"]
    check_fit(fit, ref, _names(fit, ref), absent="^/var")


@pytest.mark.parametrize("pkg", ["censReg", "AER"])
def test_tobit_default_matches_r(ldv, pkg):
    """censReg and AER::tobit print normal tests; survreg stops 4e-7 short of
    the optimum in the intercept's standard error."""
    fit = _quiet(sp.tobit, ldv, "y", ["x1", "x2"], ll=0)
    ref = R[f"tobit_{pkg}"]
    check_fit(fit, ref, _names(fit, ref))
    with pytest.raises(MethodIncompatibility, match="crit_dist"):
        sp.tobit(ldv, "y", ["x1", "x2"], ll=0, crit_dist="residual")
    with pytest.raises(MethodIncompatibility, match="scls"):
        sp.tobit(ldv, "y", ["x1", "x2"], ll=0, method="scls", crit_dist="t")


def _heckman(ldv: pd.DataFrame, **kw: Any) -> Any:
    return _quiet(
        sp.heckman, ldv, y="yh", x=["x1", "x2"], select="s", z=["x1", "x2", "z3"], **kw
    )


@pytest.mark.parametrize("vce", sorted(LDV_VCE))
def test_heckman_ml_matches_stata(ldv, vce):
    fit = _heckman(ldv, method="ml", **LDV_VCE[vce])
    ref = STATA[f"heckman_{vce}"]
    names = _names(fit, ref, {"s": "select:"})
    names.update({"/athrho": "athrho", "/lnsigma": "lnsigma"})
    check_fit(fit, ref, names)


def test_heckman_twostep_matches_stata(ldv):
    fit = _heckman(ldv)
    ref = STATA["heckman_twostep"]
    names = _names(fit, ref, {"s": "select:"})
    names["/mills:lambda"] = "mills:lambda"
    check_fit(fit, ref, names, absent="^s:")
    table = fit.model_info["selection_equation"].set_index("variable")
    for term in ("x1", "x2", "z3", "_cons"):
        ours = "Intercept" if term == "_cons" else term
        assert table.loc[ours, "pvalue"] == pytest.approx(
            ref[f"s:{term}"]["p"], rel=1e-6
        )


@pytest.mark.parametrize("method,key", [("twostep", "heckit"), ("ml", "selection_ml")])
def test_heckman_crit_dist_t_matches_sample_selection(ldv, method, key):
    """sampleSelection refers both estimators to t(N - parameters), 9 here."""
    fit = _heckman(ldv, method=method, crit_dist="t")
    ref = {k: v for k, v in R[key].items() if method == "ml" or k[:2] != "s:"}
    assert {row["df"] for row in ref.values()} == {1191.0}
    assert fit.model_info["conventions"]["crit_df"] == 1191
    names = _names(fit, ref, {"s": "select:"})
    names["invMillsRatio"] = "mills:lambda"
    check_fit(fit, ref, names)


# --------------------------------------------------------------------------- #
#  qreg, betareg, ppmlhdfe
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("vce", ["iid", "robust", "pw"])
@pytest.mark.parametrize("q", [25, 50])
def test_qreg_matches_stata(ldv, q, vce):
    kw = {"weights": "w", "vce": "robust"} if vce == "pw" else {"vce": vce}
    fit = _quiet(sp.qreg, ldv, y="yq", x=["x1", "x2"], quantile=q / 100, **kw)
    ref = STATA[f"qreg_{q}_{vce}"]
    check_fit(fit, ref, _names(fit, ref))


@pytest.mark.parametrize("vce", ["kernel", "cluster"])
def test_qreg_matches_qreg2(vce):
    kw = {"vce": "kernel"} if vce == "kernel" else {"cluster": "g"}
    d = _csv("qreg_cluster_data.csv")
    fit = _quiet(sp.qreg, d, y="y", x=["x1", "x2"], **kw)
    check_fit(fit, STATA[f"qreg2_{vce}"], _names(fit, STATA[f"qreg2_{vce}"]))


@pytest.mark.parametrize("weight", ["none", "w"])
@pytest.mark.parametrize("se", ["nid", "ker"])
def test_qreg_matches_quantreg(ldv, se, weight):
    """summary.rq prints p-values, t(N - K), and no limits for these se=;
    ours are the matching ones."""
    kw = {} if weight == "none" else {"weights": "w"}
    fit = _quiet(sp.qreg, ldv, y="yq", x=["x1", "x2"], vce=se, **kw)
    ref = R[f"rq_{se}_{weight}"]
    assert {row["df"] for row in ref.values()} == {1197.0}
    check_fit(fit, ref, _names(fit, ref))


BETA = {
    "logit_z": ("logit", ["z1"]),
    "probit": ("probit", None),
    "cloglog_z": ("cloglog", ["z1"]),
    "loglog": ("loglog", None),
}


@pytest.mark.parametrize("case", sorted(BETA))
def test_betareg_expected_information_matches_r(case):
    link, z = BETA[case]
    d = _csv("betareg_information.csv")
    fit = _quiet(
        sp.betareg, d, y="y", x=["x1", "x2"], z=z, link=link, information="expected"
    )
    ref = R[f"betareg_{case}"]
    names = dict(zip(ref, fit.params.index))  # same order: mean, then precision
    check_fit(fit, ref, names)


PPML: Dict[str, Dict[str, Any]] = {
    "robust": {},
    "cluster": {"cluster": "g"},
    "pw": {"weights": "w"},
    "pw_cluster": {"weights": "w", "cluster": "g"},
    "multi_robust": {},
    "multi_cluster": {"cluster": "g"},
    "twoway": {"cluster": ["g", "h"]},
    "multi_twoway": {"cluster": ["g", "h"]},
}


@pytest.mark.parametrize("case", sorted(PPML))
def test_ppmlhdfe_matches_stata(holdout, case):
    fe = {"multi_robust": "k + g", "multi_cluster": "k + g", "multi_twoway": "k + r"}
    fe = fe.get(case, "k")
    fit = _quiet(sp.ppmlhdfe, f"cnt ~ x1 + x2 | {fe}", holdout, **PPML[case])
    check_fit(fit, STATA[f"ppml_{case}"], absent="_cons")


def test_ppmlhdfe_matches_fepois(holdout):
    """ssc='fixest' concerns the heteroskedasticity-robust variance; clustered
    fits keep ppmlhdfe's G/(G - 1), and sp.fepois has fixest's."""
    fit = _quiet(sp.ppmlhdfe, "cnt ~ x1 + x2 | k", holdout, ssc="fixest")
    check_fit(fit, R["fepois_hetero"])
    for vcov, key in (("hetero", "hetero"), ({"CRV1": "g"}, "cluster")):
        fit = _quiet(sp.fepois, "cnt ~ x1 + x2 | k", holdout, vcov=vcov)
        check_fit(fit, R[f"fepois_{key}"])


def test_summary_level_follows_the_fit(ldv):
    """alpha= at fit time and conf_int(alpha=) give the same 90% limits."""
    ref = STATA["tobit_left_oim"]["y:x1"]
    fit = _quiet(sp.tobit, ldv, "y", ["x1", "x2"], ll=0, alpha=0.10, crit_dist="t")
    np.testing.assert_allclose(fit.ci, (ref["lo90"], ref["hi90"]), rtol=1e-6)
    summary_prints(fit, [ref["lo90"], ref["hi90"]])
