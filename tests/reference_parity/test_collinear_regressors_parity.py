"""Collinear regressors against the Stata and R originals.

``xtregar``, ``xtpcse``, ``xtpoisson``, ``xtrc``, ``xtmg``, ``xttobit_fe`` and
``spatial_iv`` omit a dependent column. Every call here was run in Stata 18
(``_generate_collinear_Stata.do``) or plm 2.6.7 (``_generate_collinear_R.R``)
with the column in it, so the tests cover which column goes as well as the
numbers. An omitted column has ``b = se = 0`` in Stata and ``NA`` in plm.

Two columns of exactly the same size (a dummy and its complement) are told
apart by rounding error in the commands that choose by size (``xtpcse``,
``xtmg``). For those calls (``TIES``) the omitted column may differ from
Stata's, and the test is that the fit is the same.
"""

from __future__ import annotations

import re
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FIX / "collinear_Stata.csv")
R = pd.read_csv(FIX / "collinear_R.csv")


@lru_cache(maxsize=None)
def _panel(sample: str) -> pd.DataFrame:
    d = pd.read_csv(FIX / "collinear_panel.csv")
    d["yc"] = d["y"].clip(lower=0)
    if sample == "unb":
        d = d[d["unb"] == 1].reset_index(drop=True)
    d["k"] = d.groupby("id").cumcount()
    d["yr1"] = d["yr"]
    return d


@lru_cache(maxsize=None)
def _spatial():
    B = pd.read_csv(FIX / "collinear_W.csv", header=None).to_numpy(float)
    d = pd.read_csv(FIX / "collinear_spatial.csv")
    return d.assign(yr1=d["yr"]), {
        "Wr": B / B.sum(axis=1, keepdims=True),
        "Ws": B / np.abs(np.linalg.eigvalsh(B)).max(),
    }


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _run_stata(sample: str, call: str):
    """The sp call for a Stata command line; ``(names, b, se, result)``."""
    cmd, rest = call.split(" ", 1)
    body, _, opts = rest.partition(",")
    if cmd == "spivregress":
        frame, W = _spatial()
        exog, endog, inst = re.match(r"y (.*) \((.*)=(.*)\)", body).groups()
        res = _quiet(
            sp.spatial_iv,
            frame,
            y="y",
            endog=endog.split(),
            exog=exog.split(),
            W=W[sample],
            instruments=inst.split(),
            lag_instruments=True,
            lag_constant=True,
        )
        tab = res.coefficients
        names = tab["variable"].replace({"(Intercept)": "_cons", "rho (WY)": "y"})
        return names.tolist(), tab["coef"].to_numpy(), tab["se"].to_numpy(), res
    df = _panel(sample)
    y, *x = body.split()
    word = opts.split()
    if cmd in ("xtrc", "xtmg", "xtdcce2"):
        kw = dict(formula=f"{y} ~ {' + '.join(x)}", id="id", time="t")
        if cmd == "xtrc":
            res = _quiet(sp.xtrc, df, **kw)
        elif cmd == "xtdcce2":
            res = _quiet(sp.xtmg, df, method="cce_pooled", cce_scaling="unit", **kw)
        else:
            method = "cce" if "cce" in word else "mg"
            res = _quiet(sp.xtmg, df, method=method, trend="trend" in word, **kw)
    elif cmd == "xtregar":
        rhotype = re.search(r"rhotype\((\w+)\)", opts)
        kw = dict(rhotype=rhotype.group(1)) if rhotype else {}
        if "rhof(0)" in opts:
            kw["rhof"] = 0.0
        res = _quiet(sp.xtregar, df, y=y, x=x, id="id", time="t", method=word[0], **kw)
    elif cmd == "xtpoisson":
        kw = {"exposure": "expo"} if "exposure" in opts else {}
        res = _quiet(sp.xtpoisson, df, y, x, "id", **kw)
    else:
        corr = re.search(r"corr\((\w+)\)", opts)
        res = _quiet(
            sp.xtpcse,
            df,
            y=y,
            x=x,
            id="id",
            time="t",
            correlation=corr.group(1) if corr else "independent",
            hetonly="hetonly" in word,
            independent="independent" in word,
            pairwise="pairwise" in word,
            nmk="nmk" in word,
            noconstant="noconstant" in word,
        )
    se = res.std_errors.copy()
    if cmd == "xtregar" and word[0] == "fe":
        se["Intercept"] = res.model_info["cons_se_stata"]  # see its Notes
    names = ["_cons" if n == "Intercept" else str(n) for n in res.params.index]
    return names, res.params.to_numpy(), se.to_numpy(), res


def _stata_term(call: str, term: str) -> str:
    """Stata's temporary names for the CCE means and the trend."""
    term = re.sub(r"^__\w{6}_t$", "trend", term)
    return re.sub(r"^__\w{6}_(\w+)$", r"\1_bar", term)


STATA_ALL = list(STATA.groupby(["sample", "call"], sort=False).groups)
TIES = [
    c for c in STATA_ALL if c[1].startswith(("xtpcse y dm df", "xtpcse y x1 g1 g2 g3"))
]
STATA_CALLS = [c for c in STATA_ALL if c not in TIES]


@pytest.mark.parametrize("sample,call", STATA_CALLS)
def test_matches_stata(sample, call):
    ref = STATA[(STATA["sample"] == sample) & (STATA["call"] == call)]
    names, b, se, res = _run_stata(sample, call)
    kept = ref[(ref["b"] != 0) | (ref["se"] != 0)]
    terms = [_stata_term(call, t) for t in kept["term"]]
    # the columns that are left are the same ones
    assert sorted(names) == sorted(terms)
    if call.startswith("xtmg") and call.endswith("trend"):
        # Stata counts the trend from zero, which moves the constant
        kept, terms = kept[kept["term"] != "_cons"], [t for t in terms if t != "_cons"]
    at = [names.index(t) for t in terms]
    # With the powers of a year Stata's xtpoisson stops 2.5e-8 from the maximum
    # (sp.xtpoisson gives the same twelve digits for raw and centred powers).
    rtol = 1e-7 if call.startswith("xtpoisson") and " u1 " in call else 1e-8
    np.testing.assert_allclose(b[at], kept["b"], rtol=rtol, atol=1e-10)
    np.testing.assert_allclose(se[at], kept["se"], rtol=rtol)
    first = kept.iloc[0]
    if call.startswith("spivregress"):
        assert res.n_obs == first["N"]
        assert len(names) == first["rank"]
        return
    assert res.data_info["nobs"] == first["N"]
    if call.startswith("xtregar"):
        assert res.model_info["rho_ar"] == pytest.approx(first["rho"], rel=1e-10)
        if np.isfinite(first["df_r"]):
            assert res.data_info["df_resid"] == first["df_r"]
    if call.startswith("xtrc"):
        # Stata multiplies N - 1 by the number of columns, omitted ones
        # included, so its degrees of freedom grow with a redundant column
        # while the statistic stays: 57 for "x1 x2", 76 for "x1 dd x2"
        units = res.model_info["n_units"]
        assert first["df_c"] == (units - 1) * len(ref)
        assert res.model_info["df_constancy"] == (units - 1) * len(names)
        np.testing.assert_allclose(
            res.model_info["chi2_constancy"], first["chi2_c"], rtol=1e-8
        )


@pytest.mark.parametrize("sample,call", TIES)
def test_same_fit_when_the_choice_is_a_tie(sample, call):
    ref = STATA[(STATA["sample"] == sample) & (STATA["call"] == call)]
    names, b, se, res = _run_stata(sample, call)
    assert len(names) == ref["rank"].iloc[0]
    assert len(res.model_info["omitted"]) == 1
    d = _panel(sample).assign(_cons=1.0)
    np.testing.assert_allclose(
        d[names] @ b, d[list(ref["term"])].to_numpy() @ ref["b"].to_numpy(), rtol=1e-8
    )
    for x in ("x1", "x2"):  # not part of the dependence
        if x in names:
            row, j = ref[ref["term"] == x].iloc[0], names.index(x)
            assert b[j] == pytest.approx(row["b"], rel=1e-8)
            assert se[j] == pytest.approx(row["se"], rel=1e-8)


# xtregar, fe on a panel with gaps is left out: its transformed constant varies
# within units, so there the estimate does depend on where a year is centred.
POWERS = [
    (s, c)
    for s, c in STATA_CALLS
    if " u1 u2" in c and not (s == "unb" and c.startswith("xtregar") and ", fe" in c)
]


@pytest.mark.parametrize("sample,call", POWERS)
def test_powers_of_a_calendar_year(sample, call):
    """``yr, yr^2, yr^3`` span the space of the centred powers ``u1, u2, u3``.

    Stata has the numbers for the centred ones, where rounding is no issue.
    The coefficients of the other regressors are the same with the raw ones,
    whose cross-product is singular in double precision.
    """
    ref = STATA[(STATA["sample"] == sample) & (STATA["call"] == call)]
    names, b, se, res = _run_stata(sample, re.sub(r"\bu(\d)", r"yr\1", call))
    assert not (res.detail if call.startswith("spiv") else res.model_info)["omitted"]
    same = ref[~ref["term"].isin(["u1", "u2", "u3", "_cons"])]
    assert len(same) >= 1
    at = [names.index(t) for t in same["term"]]
    # a cubic leaves about 1e-9 of the last column, and rounding grows by that
    rtol = 1e-6 if "u3" in call else 1e-7
    np.testing.assert_allclose(b[at], same["b"], rtol=rtol)
    np.testing.assert_allclose(se[at], same["se"], rtol=rtol)


_R_NAMES = {"(Intercept)": "Intercept"}


def _run_r(sample: str, call: str):
    df = _panel(sample)
    fn, *mid, rhs = call.split()
    if fn == "pldv":
        # plm's intercept in differences: one step per successive observation
        res = _quiet(
            sp.xttobit_fe,
            df,
            y="yc",
            x=["k", *rhs.split("+")],
            id="id",
            time="t",
            ll=0.0,
            pairs="adjacent",
        )
        return res, {"Intercept": "k"}
    kw = dict(formula=f"y ~ {rhs}", id="id", time="t")
    if fn == "pvcm":
        return _quiet(sp.xtrc, df, delta="swamy", **kw), {}
    if fn == "pcce":
        return _quiet(sp.xtmg, df, method="cce_pooled", **kw), {}
    method = {"cmg": "cce"}.get(mid[0], mid[0])
    return _quiet(sp.xtmg, df, method=method, trend="trend" in mid, **kw), {}


R_CALLS = list(R.groupby(["sample", "call"], sort=False).groups)


@pytest.mark.parametrize("sample,call", R_CALLS)
def test_matches_plm(sample, call):
    ref = R[(R["sample"] == sample) & (R["call"] == call)].dropna(subset=["b"])
    res, rename = _run_r(sample, call)
    terms = [_R_NAMES.get(t, t.replace(".bar", "_bar")) for t in ref["term"]]
    terms = [rename.get(t, t) for t in terms]
    assert sorted(res.params.index) == sorted(terms)
    # plm::pldv minimises numerically (BFGS)
    rtol = 1e-6 if call.startswith("pldv") else 1e-8
    np.testing.assert_allclose(res.params[terms], ref["b"], rtol=rtol, atol=1e-10)
    if not call.startswith("pldv"):  # its variance is not followed (see Notes)
        np.testing.assert_allclose(res.std_errors[terms], ref["se"], rtol=rtol)
