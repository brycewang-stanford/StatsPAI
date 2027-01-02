"""Regressors close to collinear in the likelihood models, against R.

``close_regressors_R.json`` has ``lm`` and ``glm``;
``close_regressors_ml_R.json`` has ``MASS::glm.nb``, ``ordinal::clm``,
``nnet::multinom``, ``survival::clogit`` and ``quantreg::rq`` on the same
data. Until 2.0.0 the standard error of the cube of a calendar year was wrong
by up to 100% in ``sp.logit`` and by 77% in ``sp.glm``, without a warning.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
DESIGNS = {"x5": "x + x5", "x6": "x + x6", "cubic": "year + year2 + year3"}
#: the name of the last regressor in the R file (fitted in year - 2013; the
#: coefficient of the cube does not depend on the origin)
LAST = {"x5": ("x5", "x5"), "x6": ("x6", "x6"), "cubic": ("year3", "u3")}


@pytest.fixture(scope="module")
def data():
    return pd.concat(
        [
            pd.read_csv(HERE / "close_regressors.csv"),
            pd.read_csv(HERE / "close_regressors_ml.csv"),
        ],
        axis=1,
    )


def _load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


GLM = _load("close_regressors_R.json")
ML = _load("close_regressors_ml_R.json")


def _pick(fit, name):
    if isinstance(getattr(fit, "detail", None), pd.DataFrame):
        row = fit.detail.set_index("variable").loc[name]
        return float(row["coefficient"]), float(row["se"])
    if hasattr(fit, "params"):
        b, se = fit.params, fit.std_errors
    else:
        b, se = fit.coef(), fit.se()
    key = [i for i in b.index if str(i).endswith(name)][-1]
    return float(b[key]), float(se[key])


LINEAR = {
    "hdfe_ols": ("h", "feols", lambda f, d: sp.hdfe_ols(f"y ~ {f} | h", d)),
    "hdfe_ols no effects": ("none", "feols", lambda f, d: sp.hdfe_ols(f"y ~ {f}", d)),
    "fast.feols": ("h", "feols", lambda f, d: sp.fast.feols(f"y ~ {f} | h", d)),
    "fast.fepois": ("none", "fepois", lambda f, d: sp.fast.fepois(f"c ~ {f}", d)),
    "poisson": ("none", "fepois", lambda f, d: sp.poisson(f"c ~ {f}", d)),
    "logit": ("none", "logit", lambda f, d: sp.logit(f"b ~ {f}", d)),
    "glm poisson": (
        "none",
        "fepois",
        lambda f, d: sp.glm(f"c ~ {f}", d, family="poisson"),
    ),
}


@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("name", LINEAR)
def test_lm_and_glm(data, name, design):
    effects, model, fit = LINEAR[name]
    if name == "hdfe_ols no effects" and design == "x6":
        pytest.skip("x6 leaves 1e-12 of its variation, where hdfe_ols omits it")
    ours, theirs = LAST[design]
    ref = GLM[f"{design}_{effects}"][model]
    b, se = _pick(fit(DESIGNS[design], data), ours)
    if name == "fast.fepois":
        # fixest scales the inverse information by (n - 1) / (n - K)
        K = len(DESIGNS[design].split("+")) + 1
        se /= np.sqrt((len(data) - 1) / (len(data) - K))
    assert b == pytest.approx(ref["b"][theirs], rel=1e-8)
    assert se == pytest.approx(ref["se"][theirs], rel=1e-8)


MODELS = {
    "nbreg": lambda f, d: sp.nbreg(f"nb ~ {f}", d, information="expected"),
    "cloglog": lambda f, d: sp.cloglog(f"b ~ {f}", d, information="expected"),
    "probit": lambda f, d: sp.probit(f"b ~ {f}", d, information="expected"),
    "ologit": lambda f, d: sp.ologit(f"o3 ~ {f}", d),
    "oprobit": lambda f, d: sp.oprobit(f"o3 ~ {f}", d),
    "mlogit": lambda f, d: sp.mlogit(f"o3 ~ {f}", d),
    "clogit": lambda f, d: sp.clogit(f"b ~ {f}", d, group="h"),
    "qreg": lambda f, d: sp.qreg(d, f"y ~ {f}", vce="nid"),
}


@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("name", MODELS)
def test_other_models(data, name, design):
    ref = ML[design][name]
    b, se = _pick(MODELS[name](DESIGNS[design], data), LAST[design][0])
    # glm() stops a few 1e-9 short in the coefficient; multinom() is a BFGS
    # fit and agrees to 1.5e-7
    tol = 1e-6 if name == "mlogit" else 1e-7
    assert b == pytest.approx(ref["b"], rel=tol)
    assert se == pytest.approx(ref["se"], rel=tol)


IV = {
    "exog5": ("y ~ x + x5 | h | e ~ m + s", ["x5", "e"]),
    "exog6": ("y ~ x + x6 | h | e ~ m + s", ["x6", "e"]),
    "instr5": ("y ~ x | h | e ~ m + m5", ["e"]),
    "instr6": ("y ~ x | h | e ~ m + m6", ["e"]),
}


@pytest.mark.parametrize("name", IV)
def test_absorbed_iv(data, name):
    """``ivreg::ivreg`` with the effects as dummies."""
    formula, terms = IV[name]
    fit = sp.hdfe_ols(formula, data)
    for term in terms:
        assert fit.params[term] == pytest.approx(GLM[name]["b"][term], rel=1e-8)
        assert fit.std_errors[term] == pytest.approx(GLM[name]["se"][term], rel=1e-8)
