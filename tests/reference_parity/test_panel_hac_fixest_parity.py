"""Driscoll-Kraay and panel Newey-West of ``sp.feols`` against R fixest.

Same bytes (``_fixtures/panel_hac_data.csv``), fixest 0.14.0, values from
``_fixtures/_generate_panel_hac_R.R``: pooled, one- and two-way effects and
2SLS; balanced, unbalanced and with a period missing for everybody; weights;
the ``ssc`` switches.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "panel_hac_data.csv")
REF = json.loads((FIX / "panel_hac_R.json").read_text(encoding="utf-8"))["cases"]
FORMS = {
    "pooled": "y ~ x + x2",
    "unit": "y ~ x + x2 | id",
    "twoway": "y ~ x + x2 | id + t",
    "iv": "y ~ x2 | id | en ~ z + z2",
}
SAMPLES = {"all": DATA, "keep": DATA[DATA.keep == 1], "no5": DATA[DATA.t != 5]}
NAMES = {"(Intercept)": "Intercept", "fit_en": "en"}


def _feols(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.feols(*args, backend="native", **kwargs)


def _label(c):
    parts = [c["kind"], str(c["lag"]), c["form"], c["sample"]]
    parts += ["w"] * c["weighted"] + [str(k) for k in c.get("ssc", {})]
    return "-".join(parts)


@pytest.mark.parametrize("case", REF, ids=_label)
def test_matches_fixest(case):
    ssc = {
        k.replace("K.", "k_").replace("G.", "G_"): v
        for k, v in case.get("ssc", {}).items()
    }
    res = _feols(
        FORMS[case["form"]],
        SAMPLES[case["sample"]],
        vcov=case["kind"],
        vcov_kwargs={"time_id": "t", "panel_id": "id", "lag": case["lag"]},
        weights="w" if case["weighted"] else None,
        ssc=ssc or None,
    )
    assert res.model_info["backend"] == "statspai-native"
    terms = [NAMES.get(t, t) for t in case["term"]]
    # Two-way effects are alternating projections in both programs (fixest
    # stopped at 1e-11): 1e-9. Everything else is closed form.
    tol = 1e-9 if case["form"] == "twoway" else 1e-11
    np.testing.assert_allclose(res.params[terms], case["coef"], rtol=tol)
    np.testing.assert_allclose(res.std_errors[terms], case["se"], rtol=tol)
    np.testing.assert_allclose(res.pvalues[terms], case["p"], rtol=1e-8)
    assert res.data_info["df_inference"] == case["df"]
    if "first_f" in case:
        F = res.diagnostics["First-stage F (en)"]
        assert F == pytest.approx(case["first_f"], rel=1e-10)
        p = res.diagnostics["First-stage F p-value (en)"]
        assert p == pytest.approx(case["first_p"], rel=1e-8)


def test_newey_west_needs_one_row_per_period_and_unit():
    """fixest refuses the same two calls."""
    with pytest.raises(MethodIncompatibility, match="one row per period"):
        _feols(FORMS["unit"], DATA, vcov="NW", vcov_kwargs={"time_id": "t", "lag": 1})
    twice = pd.concat([DATA, DATA.iloc[:3]], ignore_index=True)
    ids = {"time_id": "t", "panel_id": "id", "lag": 1}
    with pytest.raises(MethodIncompatibility, match="one row per period and unit"):
        _feols(FORMS["unit"], twice, vcov="NW", vcov_kwargs=ids)


def test_one_series_gives_the_same_matrix_under_both_names():
    """With one row per period, summing the scores of a period does nothing."""
    one = DATA[DATA.id == 3]
    ids = {"time_id": "t", "lag": 2}
    dk = _feols(FORMS["pooled"], one, vcov="DK", vcov_kwargs=ids)
    nw = _feols(FORMS["pooled"], one, vcov="NW", vcov_kwargs=ids)
    np.testing.assert_allclose(
        dk.data_info["var_cov"], nw.data_info["var_cov"], rtol=1e-12
    )


def test_period_labels_do_not_matter_only_their_order():
    ids = {"time_id": "when", "lag": 2}
    base = _feols(FORMS["unit"], DATA.assign(when=DATA.t), vcov="DK", vcov_kwargs=ids)
    dates = pd.to_datetime("2001-01-01") + pd.to_timedelta(DATA.t * 400, unit="D")
    for when in (DATA.t * 10, dates, DATA.t.astype(str)):
        other = _feols(
            FORMS["unit"], DATA.assign(when=when), vcov="DK", vcov_kwargs=ids
        )
        np.testing.assert_allclose(other.std_errors, base.std_errors, rtol=1e-13)


def test_requests_that_cannot_be_answered_are_typed_errors():
    ids = {"time_id": "t", "panel_id": "id", "lag": 1}
    with pytest.raises(MethodIncompatibility, match="text"):
        _feols(
            FORMS["unit"],
            DATA.assign(t="year " + DATA.t.astype(str)),
            vcov="DK",
            vcov_kwargs=ids,
        )
    with pytest.raises(MethodIncompatibility, match="whole number"):
        _feols(FORMS["unit"], DATA, vcov="DK", vcov_kwargs={**ids, "lag": 1.5})
    with pytest.raises(MethodIncompatibility, match="does not read"):
        _feols(FORMS["unit"], DATA, vcov="DK", vcov_kwargs={**ids, "lags": 2})
    with pytest.raises(DataInsufficient, match="two periods"):
        _feols("y ~ x", DATA[DATA.t == 1], vcov="DK", vcov_kwargs=ids)
    holes = DATA.assign(t=DATA.t.where(DATA.index != 7))
    with pytest.raises(DataInsufficient, match="missing values"):
        _feols(FORMS["unit"], holes, vcov="DK", vcov_kwargs=ids)


def test_redundant_regressors_and_multiple_models_stay_native():
    ids = {"time_id": "t", "panel_id": "id", "lag": 2}
    base = _feols(FORMS["unit"], DATA, vcov="NW", vcov_kwargs=ids)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        extra = DATA.assign(x3=2 * DATA.x)
        fit = sp.feols("y ~ x + x2 + x3 | id", extra, vcov="NW", vcov_kwargs=ids)
        two = sp.feols("y ~ x + x2 | csw0(id)", DATA, vcov="NW", vcov_kwargs=ids)
    assert fit.model_info["backend"] == "statspai-native"
    for other in (fit, two[1]):
        np.testing.assert_allclose(
            other.std_errors[["x", "x2"]], base.std_errors, rtol=1e-12
        )


def test_the_delegate_still_asks_for_the_unit():
    """pyfixest reads ``panel_id`` for Driscoll-Kraay; the native fit needs
    the periods only."""
    ids = {"time_id": "t", "lag": 2}
    with pytest.raises(MethodIncompatibility, match="panel_id"):
        sp.feols(FORMS["unit"], DATA, vcov="DK", vcov_kwargs=ids, backend="pyfixest")
