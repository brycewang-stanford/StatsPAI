"""Nearly collinear regressors in ``sp.feols`` / ``fepois`` / ``feglm``.

Without pyfixest the second of two regressors 1e-6 apart was dropped, and so
was the cube of a calendar year; with pyfixest both were kept and had three to
five correct digits. Both are now kept and fitted in coordinates in which they
are not collinear (``fixest/_basis.py``).

The reference is R ``lm`` / ``glm`` / ``ivreg``, which solve by an orthogonal
factorisation. fixest itself keeps or drops ``x6`` depending on the units of
``x`` (``fixest_keeps`` in the fixture).

Data and R script: ``_fixtures/_generate_close_regressors_R.R``.
"""

import json
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import NumericalInstability, StatsPAIWarning
from statspai.fixest import wrapper

HERE = Path(__file__).parent / "_fixtures"
R = json.loads((HERE / "close_regressors_R.json").read_text(encoding="utf-8"))
SETS = {"x5": "x + x5", "x6": "x + x6", "cubic": "year + year2 + year3"}


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(HERE / "close_regressors.csv")
    # v6 = (x6 - x) 1e6 in the doubles of the file, without rounding
    d["over"] = d["c"] * (1 + 3 * (d["s"] > 0.8))  # an overdispersed count
    d["v6"] = [
        float((Fraction(a) - Fraction(b)) * 10**6) for a, b in zip(d["x6"], d["x"])
    ]
    return d


@pytest.fixture(params=[True, False], ids=["pyfixest", "no-pyfixest"])
def installed(request, monkeypatch):
    if request.param:
        pytest.importorskip("pyfixest")
    monkeypatch.setattr(wrapper, "_pyfixest_installed", lambda: request.param)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _fit(kind, rhs, d):
    if kind in ("feols", "weighted"):
        w = {"weights": "w"} if kind == "weighted" else {}
        return _quiet(sp.feols, f"y ~ {rhs}", d, vcov="iid", **w)
    if kind == "fepois":
        return _quiet(sp.fepois, f"c ~ {rhs}", d, vcov="iid", ssc={"k_adj": False})
    return _quiet(sp.feglm, f"b ~ {rhs}", d, vcov="iid", family=kind)


@pytest.mark.parametrize("kind", ["feols", "weighted", "fepois", "logit", "probit"])
@pytest.mark.parametrize("effects", ["none", "h"])
@pytest.mark.parametrize("which", list(SETS))
def test_equals_lm_and_glm(data, installed, which, effects, kind):
    fit = _fit(kind, SETS[which] + (" | h" if effects == "h" else ""), data)
    ref = R[f"{which}_{effects}"][kind]
    assert "omitted" not in fit.model_info
    # of the cubic, only the cube is the same number for year and year - 2013
    pairs = {"year3": "u3"} if which == "cubic" else {"x": "x", f"x{which[1]}": which}
    factor = 1.0
    if kind in ("logit", "probit"):
        # fixest's small-sample factor; glm has none
        k = len(fit.params) + (data["h"].nunique() if effects == "h" else 0)
        factor = np.sqrt((len(data) - 1) / (len(data) - k))
    for ours, theirs in pairs.items():
        assert fit.params[ours] == pytest.approx(ref["b"][theirs], rel=1e-6)
        se = factor * ref["se"][theirs]
        assert fit.std_errors[ours] == pytest.approx(se, rel=1e-6)


@pytest.mark.parametrize("case", ["exog5", "exog6", "instr5", "instr6"])
def test_iv_equals_ivreg(data, installed, case):
    k = case[-1]
    iv = f"x + x{k} | h | e ~ m + s" if "exog" in case else f"x | h | e ~ m + m{k}"
    fit = _quiet(sp.feols, f"y ~ {iv}", data, vcov="iid")
    ref = R[case]
    assert len(fit.params) == len(ref["b"]) - 1
    for name in fit.params.index:
        assert fit.params[name] == pytest.approx(ref["b"][name], rel=1e-6)
        assert fit.std_errors[name] == pytest.approx(ref["se"][name], rel=1e-6)


def _mapped(fit):
    """Coefficients and covariance on (x, x6) from a fit on (x, v6)."""
    names = ["x6" if c == "v6" else c for c in fit.params.index]
    T = np.eye(len(names))
    i, j = names.index("x"), names.index("x6")
    T[j, j], T[i, j] = 1e6, -1e6
    V = T @ np.asarray(fit.data_info["var_cov"]) @ T.T
    b = pd.Series(T @ fit.params.to_numpy(), names)
    return b, pd.Series(np.sqrt(np.diag(V)), names)


VARIANTS = {
    "hetero": (sp.feols, "y ~ x + {} | h", {"vcov": "hetero"}),
    "cluster": (sp.feols, "y ~ x + {} | h", {"vcov": {"CRV1": "h"}}),
    "two-way": (sp.feols, "y ~ x + {} | h + year", {"vcov": {"CRV1": "h + year"}}),
    "no effects": (sp.feols, "y ~ x + {}", {"vcov": {"CRV1": "h"}}),
    "poisson": (sp.fepois, "c ~ x + {} | h + year", {"vcov": {"CRV1": "h"}}),
    "negbin": (sp.feglm, "over ~ x + {}", {"vcov": "hetero", "family": "negbin"}),
    "bias-corrected": (
        sp.feglm,
        "b ~ x + {} | h + year",
        {"vcov": "hetero", "family": "logit", "bias_correction": True},
    ),
    "iv, cluster": (
        sp.feols,
        "y ~ x + {} | h | e ~ m + s",
        {"vcov": {"CRV1": "year"}},
    ),
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_every_path_reports_the_named_regressors(data, name):
    """The same model in x and the exact difference, mapped back to x and x6."""
    fn, fml, kw = VARIANTS[name]
    close = _quiet(fn, fml.format("x6"), data, **kw)
    clean = _quiet(fn, fml.format("v6"), data, **kw)
    assert close.model_info.get("multiway_negative_eigenvalues", 0) == 0
    b, se = _mapped(clean)
    np.testing.assert_allclose(close.params[b.index], b, rtol=1e-7)
    np.testing.assert_allclose(close.std_errors[b.index], se, rtol=1e-6)
    for key in ("residuals", "fitted_values"):
        np.testing.assert_allclose(
            close.data_info[key], clean.data_info[key], atol=1e-6
        )
    assert list(close.params.index) == [
        "x6" if c == "v6" else c for c in clean.params.index
    ]


@pytest.mark.parametrize("effects", ["", " | h"])
def test_what_is_read_from_the_fit_later(data, effects):
    close = _quiet(sp.feols, f"y ~ x + x6{effects}", data, vcov="iid")
    clean = _quiet(sp.feols, f"y ~ x + v6{effects}", data, vcov="iid")
    new = data.iloc[::37]
    np.testing.assert_allclose(close.predict(new), clean.predict(new), atol=1e-8)
    X, y = np.asarray(close.data_info["X"]), np.asarray(close.data_info["y"])
    assert close.data_info["var_names"] == list(close.params.index)
    np.testing.assert_allclose(
        y - X @ close.params.to_numpy(), close.data_info["residuals"], atol=1e-8
    )
    if effects:
        for level, value in clean.fixef()["h"].items():
            assert close.fixef()["h"][level] == pytest.approx(value, abs=1e-8)


@pytest.mark.parametrize("unit", [1e-4, 1.0, 1e5])
def test_the_rule_does_not_depend_on_units(data, unit):
    assert R["fixest_keeps"]["1"] != R["fixest_keeps"]["10"]
    d = data.assign(a=unit * data["x"], a6=unit * data["x6"])
    fit = _quiet(sp.feols, "y ~ a + a6 | h", d, vcov="iid")
    base = _quiet(sp.feols, "y ~ x + x6 | h", data, vcov="iid")
    # unit * x is rounded, which moves x6 - x by 1e-10 of itself
    np.testing.assert_allclose(fit.tvalues, base.tvalues, rtol=1e-6)


def test_kept_with_a_note_and_exact_copies_dropped(data):
    with pytest.warns(StatsPAIWarning, match="close to collinear"):
        fit = sp.feols("y ~ x + x6 | h", data, vcov="iid", backend="native")
    assert fit.model_info["nearly_collinear"] == ["x", "x6"]
    d = data.assign(copy=3.0 * data["x"] - 1.0)
    both = _quiet(sp.feols, "y ~ x + x6 + copy | h", d, vcov="iid")
    assert both.model_info["omitted"] == ["copy"]
    np.testing.assert_allclose(both.params, fit.params, rtol=1e-9)
    with pytest.raises(NumericalInstability, match="copy"):
        sp.feols("y ~ x + copy | h", d, vcov="iid", backend="native")


def test_same_call_in_a_multiple_estimation(data, installed):
    many = _quiet(sp.feols, "y ~ csw(x, x6) | h", data, vcov="iid")
    one = _quiet(sp.feols, "y ~ x + x6 | h", data, vcov="iid")
    np.testing.assert_array_equal(many[1].params, one.params)
    np.testing.assert_array_equal(many[1].std_errors, one.std_errors)
