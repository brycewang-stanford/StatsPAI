"""Arguments that return R's or Stata's standard error exactly.

Where ``sp`` keeps a default that differs from a reference by a documented
convention, an argument gives the reference's own number. Each test runs the
estimator with that argument and compares with the committed output of the
reference package at ``1e-6`` or better.

=======================================  =====================================
Argument                                 Reference
=======================================  =====================================
``regress(convention="clubsandwich")``   ``clubSandwich`` CR2, weighted lm
``regress(convention="stata")``          ``vce(jackknife, cluster(), mse)``
``regress(cluster_df="per_term")``       Stata 18 two-way ``vce(cluster a b)``
``iv(psd_correct=False)``                ``ivreg2, cluster(a b)``
``probit(information="expected")``       ``glm`` probit, ``sandwich`` HC0/HC1
``nbreg(information="expected")``        ``MASS::glm.nb``, ``sandwich``
``etwfe(ssc="stata")``                   ``jwdid, ivar()``
=======================================  =====================================
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._intervals import every_fit, residual, residual_or_normal

#: every fit below also has its p-values and limits checked
_limits = every_fit(
    regress=residual, iv=residual_or_normal, probit=None, nbreg=None, etwfe=None
)

_HERE = pathlib.Path(__file__).parent
_FIX = _HERE / "_fixtures"
_TESTS = _HERE.parent
_VCE_R = json.loads((_FIX / "vce_menu_R.json").read_text(encoding="utf-8"))
_NB_R = json.loads((_FIX / "nbreg_information_R.json").read_text(encoding="utf-8"))

from . import test_ml_sandwich_r_parity as _ml  # noqa: E402
from . import test_regress_vce_weights_stata_parity as _wt  # noqa: E402
from . import test_vce_menu_parity as _menu  # noqa: E402

_VCE_S = json.loads(
    (_menu._OPT / "results" / "92_vce_menu_Stata.json").read_text(encoding="utf-8")
)
_WT_S = json.loads(pathlib.Path(_wt._FIX).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def menu() -> pd.DataFrame:
    return pd.read_csv(_FIX / "vce_menu_data.csv")


@pytest.fixture(scope="module")
def hsb() -> pd.DataFrame:
    return pd.read_csv(_wt._DATA)


# --- regress ---------------------------------------------------------------


def test_weighted_cr2_is_clubsandwich(menu: pd.DataFrame) -> None:
    fit = sp.regress(
        _menu.F,
        menu,
        vce="cr2",
        cluster="g",
        weights="w",
        convention="clubsandwich",
    )
    for name, se in _VCE_R["ols_cr2_w_inverse_var"]["se"].items():
        ours = fit.std_errors[_menu._R_NAME.get(name, name)]
        np.testing.assert_allclose(ours, se, rtol=1e-10)
    assert fit.model_info["convention"] == "clubsandwich"


def test_cluster_jackknife_is_stata(hsb: pd.DataFrame) -> None:
    fit = sp.regress(_wt.FORMULA, hsb, vce="jackknife", cluster="g", convention="stata")
    ref = _WT_S["jackknife_cluster_mse"]
    for ours, theirs in _wt._NAMES:
        # Stata stores the replicates in single precision.
        np.testing.assert_allclose(fit.std_errors[ours], ref["se_" + theirs], rtol=5e-7)


@pytest.mark.parametrize("weights,key", [(None, "twoway"), ("w", "aw_twoway")])
def test_twoway_per_term_is_stata_18(
    hsb: pd.DataFrame, weights: "str | None", key: str
) -> None:
    fit = sp.regress(
        _wt.FORMULA, hsb, cluster=["g", "k"], cluster_df="per_term", weights=weights
    )
    for ours, theirs in _wt._NAMES:
        np.testing.assert_allclose(
            fit.std_errors[ours], _WT_S[key]["se_" + theirs], rtol=1e-10
        )


def test_frequency_weights_keep_the_cluster_options(hsb: pd.DataFrame) -> None:
    """A frequency weight is the expanded sample, whatever the options."""
    data = hsb.assign(f=1 + np.arange(len(hsb)) % 3)
    expanded = data.loc[data.index.repeat(data["f"])].reset_index(drop=True)
    kw = dict(cluster=["g", "k"], cluster_df="per_term")
    a = sp.regress(_wt.FORMULA, data, weights="f", weights_as="frequency", **kw)
    b = sp.regress(_wt.FORMULA, expanded, **kw)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-10)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(vce="hc1", convention="stata"),
        dict(vce="cr2", cluster="g", convention="R"),
    ],
)
def test_convention_is_refused_where_it_means_nothing(
    menu: pd.DataFrame, kwargs: dict
) -> None:
    with pytest.raises(ValueError, match="convention"):
        sp.regress(_menu.F, menu, **kwargs)


# --- iv --------------------------------------------------------------------


@pytest.mark.parametrize("spec", ["over", "just"])
@pytest.mark.parametrize("method", ["2sls", "liml", "fuller"])
def test_raw_twoway_matrix_is_ivreg2(
    menu: pd.DataFrame, spec: str, method: str
) -> None:
    fit = sp.iv(
        _menu.IV[spec], menu, method=method, cluster=["g", "yr"], psd_correct=False
    )
    ref = _VCE_S[f"ivreg2_{spec}_{method}_twoway_small"]
    for name in _menu.TERMS:
        theirs = ref["se_" + ("_cons" if name == "Intercept" else name)]
        np.testing.assert_allclose(fit.std_errors[name], theirs, rtol=1e-10)


def test_negative_raw_variance_is_nan_with_a_warning() -> None:
    data = pd.read_csv(_FIX / "vce_menu_nonpsd_twoway.csv")
    with pytest.warns(RuntimeWarning, match="negative"):
        raw = sp.iv("y ~ (d ~ z) + x", data, cluster=["a", "b"], psd_correct=False)
    projected = sp.iv("y ~ (d ~ z) + x", data, cluster=["a", "b"])
    np.testing.assert_allclose(
        raw.std_errors["x"], _VCE_S["nonpsd_twoway"]["se_x"], rtol=1e-10
    )
    assert np.isnan(raw.std_errors["d"])
    assert np.isfinite(projected.std_errors).all()


# --- probit ----------------------------------------------------------------


@pytest.mark.parametrize("weights", [None, "w"])
@pytest.mark.parametrize("vce", ["hc0", "hc1"])
def test_probit_expected_information_is_r_sandwich(
    weights: "str | None", vce: str
) -> None:
    data = pd.read_csv(_FIX / "ml_sandwich_data.csv")
    fit = sp.probit(
        "yb ~ x1 + x2", data=data, robust=vce, weights=weights, information="expected"
    )
    ref = _ml.R["probit_" + (weights or "none")][vce.upper()]
    np.testing.assert_allclose(fit.std_errors, ref, rtol=1e-7)


def test_probit_expected_information_is_r_glm() -> None:
    data = pd.read_csv(_TESTS / "r_parity" / "data" / "48_probit.csv")
    path = _TESTS / "r_parity" / "results" / "48_probit_R.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    fit = sp.probit("y ~ x1 + x2", data=data, information="expected")
    np.testing.assert_allclose(fit.std_errors, [r["se"] for r in rows[:3]], rtol=1e-6)


# --- nbreg -----------------------------------------------------------------


@pytest.mark.parametrize("weights,key", [(None, "none"), ("w", "w")])
@pytest.mark.parametrize(
    "vce,column", [("nonrobust", "se"), ("hc0", "HC0"), ("hc1", "HC1")]
)
def test_nbreg_expected_information_is_glm_nb(
    weights: "str | None", key: str, vce: str, column: str
) -> None:
    data = pd.read_csv(_TESTS / "r_parity" / "data" / "42_nbreg.csv")
    data["w"] = 1.0 + (np.arange(1, len(data) + 1) % 4)
    fit = sp.nbreg(
        "y ~ x1 + x2", data=data, weights=weights, robust=vce, information="expected"
    )
    ref = _NB_R[key]
    np.testing.assert_allclose(fit.params, ref["coef"], rtol=1e-8)
    np.testing.assert_allclose(
        1 / fit.model_info["dispersion"], ref["theta"], rtol=1e-8
    )
    np.testing.assert_allclose(fit.std_errors, ref[column], rtol=1e-8)


def test_nbreg_conditional_se_uses_the_weights() -> None:
    """The conditional SE reported next to the default fit is ``glm.nb``'s."""
    data = pd.read_csv(_TESTS / "r_parity" / "data" / "42_nbreg.csv")
    data["w"] = 1.0 + (np.arange(1, len(data) + 1) % 4)
    for weights, key in ((None, "none"), ("w", "w")):
        fit = sp.nbreg("y ~ x1 + x2", data=data, weights=weights)
        cond = fit.model_info["se_conditional_on_dispersion"]
        values = np.asarray(list(cond.values()) if isinstance(cond, dict) else cond)
        np.testing.assert_allclose(values, _NB_R[key]["se"], rtol=1e-7)


# --- etwfe -----------------------------------------------------------------


@pytest.mark.parametrize(
    "cgroup,row", [("notyet", "att_etwfe"), ("nevertreated", "att_etwfe_never")]
)
def test_etwfe_ssc_stata_is_jwdid_on_mpdta(cgroup: str, row: str) -> None:
    data = pd.read_csv(_TESTS / "r_parity" / "data" / "17_etwfe.csv")
    path = _TESTS / "stata_parity" / "results" / "17_etwfe_Stata.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    ref = {r["statistic"]: r for r in rows}[row]
    fit = sp.etwfe(
        data,
        y="lemp",
        group="countyreal",
        time="year",
        first_treat="first_treat",
        cluster="countyreal",
        cgroup=cgroup,
        ssc="stata",
    )
    np.testing.assert_allclose(fit.estimate, ref["estimate"], rtol=1e-9)
    np.testing.assert_allclose(fit.se, ref["se"], rtol=1e-9)
