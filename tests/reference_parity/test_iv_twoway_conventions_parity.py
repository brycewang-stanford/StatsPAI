"""Two-way clustered IV: every program's numbers from both entry points.

The reference distribution is t(min(G1, G2) - 1) without ``crit_dist=``.

=========================================  ===================================
program                                    arguments of sp.iv and sp.ivreg
=========================================  ===================================
Stata ``ivreg2, cluster(a b)``             ``psd_correct=False, small=False``
Stata ``ivreg2, cluster(a b) small``       ``psd_correct=False``
Stata ``ivreghdfe, cluster(a b)``          the same with ``absorb=``
R ``fixest``, ``cluster = ~a + b``         ``psd_correct=True``
=========================================  ===================================

``_generate_iv_twoway_Stata.do`` and ``_generate_iv_twoway_R.R`` record the
standard error, p-value and limits each program prints. The raw matrix of
this design is not positive semi-definite, so ``psd_correct=`` shows.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

_FIX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(_FIX / "iv_twoway_Stata.csv", skipinitialspace=True, na_values=".")
R = json.loads((_FIX / "iv_twoway_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(_FIX / "vce_menu_data.csv")
NONPSD = pd.read_csv(_FIX / "vce_menu_nonpsd_twoway.csv")
F = "y ~ (d ~ z1 + z2) + x1 + x2 + x3"
TWO = ["g", "yr"]
ENTRY = {"iv": sp.iv, "ivreg": sp.ivreg}
NAMES = {"_cons": "Intercept", "(Intercept)": "Intercept"}


def _fit(entry: str, formula: str, data: pd.DataFrame, **kw: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ENTRY[entry](formula, data, **kw)


def _check(fit: Any, term: str, ref: Dict[str, float], rtol: float) -> None:
    term = NAMES.get(term, term)
    ci = np.asarray(fit.conf_int().loc[term], dtype=float)
    p = fit.pvalues[term]
    np.testing.assert_allclose(fit.params[term], ref["b"], rtol=rtol)
    np.testing.assert_allclose(fit.std_errors[term], ref["se"], rtol=rtol)
    np.testing.assert_allclose(p, ref["p"], rtol=100 * rtol)
    np.testing.assert_allclose(ci, [ref["lo"], ref["hi"]], rtol=rtol, atol=1e-12)


def _stata(fit: Any, key: str, rtol: float = 1e-9) -> None:
    rows = STATA[STATA["key"] == key]
    assert len(rows)
    for row in rows.to_dict("records"):
        _check(fit, row["term"], row, rtol)


METHODS = {
    "2sls": {"method": "2sls"},
    "liml": {"method": "liml"},
    "fuller": {"method": "fuller"},
    "fuller4": {"method": "fuller", "fuller_alpha": 4.0},
}


@pytest.mark.parametrize("entry", list(ENTRY))
@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("small", [True, False])
def test_ivreg2(entry: str, method: str, small: bool) -> None:
    kw = {} if small else dict(small=False)
    fit = _fit(entry, F, DATA, cluster=TWO, psd_correct=False, **kw, **METHODS[method])
    _stata(fit, f"ivreg2_{method}_{'small' if small else 'nosmall'}")


@pytest.mark.parametrize("entry", list(ENTRY))
def test_weighted_ivreg2(entry: str) -> None:
    fit = _fit(
        entry, F, DATA, cluster=TWO, psd_correct=False, crit_dist="t", weights="w"
    )
    _stata(fit, "ivreg2_2sls_aw_small")


@pytest.mark.parametrize("entry", list(ENTRY))
@pytest.mark.parametrize("key,fe", [("2sls", "yr"), ("2sls", "h"), ("liml", "h")])
def test_ivreghdfe(entry: str, key: str, fe: str) -> None:
    fit = _fit(
        entry,
        F,
        DATA,
        cluster=TWO,
        psd_correct=False,
        crit_dist="t",
        absorb=fe,
        method=key,
    )
    _stata(fit, f"ivreghdfe_{key}_absorb_{fe}")


@pytest.mark.parametrize("entry", list(ENTRY))
@pytest.mark.parametrize(
    "key,fe", [("plain", None), ("absorb_yr", "yr"), ("absorb_h", "h")]
)
def test_fixest(entry: str, key: str, fe: "str | None") -> None:
    fit = _fit(entry, F, DATA, cluster=TWO, psd_correct=True, crit_dist="t", absorb=fe)
    ref = R[key]
    for i, term in enumerate(ref["term"]):
        _check(fit, term, {k: ref[k][i] for k in ("b", "se", "p", "lo", "hi")}, 1e-9)


@pytest.mark.parametrize("entry", list(ENTRY))
def test_negative_raw_variances(entry: str) -> None:
    f = "y ~ (d ~ z) + x"
    raw = _fit(entry, f, NONPSD, cluster=["a", "b"], psd_correct=False, crit_dist="t")
    for ref in STATA[STATA["key"] == "ivreg2_nonpsd_small"].to_dict("records"):
        term = NAMES.get(ref["term"], ref["term"])
        assert np.isnan(raw.std_errors[term]) == np.isnan(ref["se"])
        if np.isfinite(ref["se"]):
            _check(raw, term, ref, 1e-9)
    fixed = _fit(entry, f, NONPSD, cluster=["a", "b"], psd_correct=True, crit_dist="t")
    ref_r = R["nonpsd"]
    for i, term in enumerate(ref_r["term"]):
        row = {k: ref_r[k][i] for k in ("b", "se", "p", "lo", "hi")}
        _check(fixed, term, row, 1e-9)


def test_the_two_functions_have_one_default() -> None:
    """fixest's matrix. ``sp.ivreg`` reported ivreg2's through 1.63."""
    a = _fit("iv", F, DATA, cluster=TWO)
    b = _fit("ivreg", F, DATA, cluster=TWO)
    c = _fit("ivreg", F, DATA, cluster=TWO, psd_correct=True, crit_dist="t")
    for one, two in ((a, b), (b, c)):
        np.testing.assert_allclose(one.std_errors, two.std_errors, rtol=1e-12)
        np.testing.assert_allclose(one.pvalues, two.pvalues, rtol=1e-12)
        np.testing.assert_allclose(one.conf_int(), two.conf_int(), rtol=1e-12)


@pytest.mark.parametrize(
    "kw",
    [
        dict(cluster=TWO),
        dict(cluster="g", vce="cr2"),
        dict(cluster="g", vce="cr3"),
        dict(vce="conley", conley_lat="lat", conley_lon="lon", conley_cutoff=100),
    ],
)
def test_the_stored_covariance_is_the_reported_one(kw: Dict[str, Any]) -> None:
    """Joint tests read ``var_cov``: through 1.61 it was the first fit's."""
    fit = _fit("ivreg", F, DATA, **kw)
    V = np.asarray(fit.data_info["var_cov"])
    np.testing.assert_allclose(np.sqrt(np.diag(V)), fit.std_errors, rtol=1e-12)


def test_an_adjusted_matrix_is_announced() -> None:
    f = "y ~ (d ~ z) + x"
    for entry in ENTRY.values():
        with pytest.warns(RuntimeWarning, match="set to zero"):
            entry(f, NONPSD, cluster=["a", "b"])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            entry(f, NONPSD, cluster="a")


def test_crit_dist_is_checked() -> None:
    with pytest.raises(MethodIncompatibility, match="crit_dist"):
        sp.iv(F, DATA, crit_dist="z")
    with pytest.raises(MethodIncompatibility, match="small=False"):
        sp.iv(F, DATA, small=False, crit_dist="t")
    with pytest.raises(MethodIncompatibility, match="crit_dist"):
        sp.ivreg(F, DATA, vce="cr2", cluster="g", crit_dist="t")


@pytest.mark.parametrize("small", ["small", ""])
@pytest.mark.parametrize(
    "option,key",
    [("", "2sls"), ("liml", "liml"), ("fuller(1)", "fuller"), ("fuller(4)", "fuller4")],
)
def test_translated_ivreg2_call_is_ivreg2(option: str, key: str, small: str) -> None:
    """The second cluster variable used to be dropped without a word."""
    out = sp.from_stata(
        f"ivreg2 y x1 x2 x3 (d = z1 z2), {option} cluster(g yr) {small}"
    )
    assert out["ok"] and out["complete"], out["notes"]
    assert out["arguments"]["psd_correct"] is False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = eval(out["python_code"], {"sp": sp, "df": DATA})
    _stata(fit, f"ivreg2_{key}_{'small' if small else 'nosmall'}")


def test_ivregress_clusters_on_the_first_name() -> None:
    """Stata 18 runs ``ivregress ..., vce(cluster g yr)`` as cluster(g)."""
    out = sp.from_stata("ivregress 2sls y x1 (d = z1 z2), vce(cluster g yr) small")
    assert out["arguments"]["cluster"] == "g"
    assert any("ignores" in note for note in out["notes"])
