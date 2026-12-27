"""IV diagnostics with absorbed fixed effects, and weak-IV sets on the line.

* First-stage F and Wu-Hausman F of ``sp.ivreg(absorb=)`` against R fixest
  0.14.0 (``_generate_iv_absorb_diagnostics_R.R``) and against the same model
  with the dummies written out. Through 1.65.1 the absorbed effects were not
  counted, so the statistics were too large (0.7% on these data).
* HC0 / HC2 / HC3 standard errors with ``absorb=`` against the dummies.
* Kleibergen K and CLR sets against ivmodels 0.10.0
  (``_generate_k_clr_sets_ivmodels.py``). Through 1.65.1 a set wider than the
  search grid was cut at the end of the grid.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.regression._iv_absorbed import absorbed_leverage

_FIX = pathlib.Path(__file__).parent / "_fixtures"
_REF = pd.read_csv(_FIX / "iv_absorb_diagnostics_R.csv")
_SETS = json.loads((_FIX / "k_clr_sets_ivmodels.json").read_text(encoding="utf-8"))
_D = "d_tradeusch_pw"
_VCOV = {"iid": {}, "hc1": {"robust": "hc1"}, "cluster": {"cluster": "statefip"}}


@pytest.fixture(scope="module")
def shock():
    a = sp.datasets.china_shock().copy()
    a["div"] = a.filter(like="reg_").to_numpy() @ range(1, 9)
    a["z2"] = a["l_shind_manuf_cbp"] ** 2 + a["d_tradeotch_pw_lag"] ** 2
    return a


def _fit(data, n_z, dummies="", **kw):
    z = " + ".join(["d_tradeotch_pw_lag", "z2"][:n_z])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.ivreg(
            f"d_sh_empl_mfg ~ ({_D} ~ {z}) + l_shind_manuf_cbp{dummies}", data, **kw
        )


@pytest.mark.parametrize(
    "row",
    _REF.to_dict("records"),
    ids=lambda r: "-".join(str(r[k]) for k in ("weighted", "n_z", "fe", "vcov")),
)
def test_first_stage_and_hausman_match_fixest(shock, row):
    kw = dict(_VCOV[row["vcov"]])
    if row["weighted"]:
        kw["weights"] = "timepwt48"
    d = _fit(shock, row["n_z"], absorb=row["fe"].split("+"), **kw).diagnostics
    headline = d[f"First-stage F ({_D})"]
    classical = d.get(f"First-stage F, non-robust ({_D})", headline)
    assert d["Hausman F-stat"] == pytest.approx(row["wh"], rel=1e-9)
    if row["fe"] == "czone+yr" and row["vcov"] == "cluster":
        # czone is nested in the states. fixest then charges one degree of
        # freedom more than ivreghdfe, whose rule the package follows for the
        # standard errors and the KP F: 1441 against 1440 here. It also drops
        # czone from the count of the i.i.d. F; the statistic that assumes
        # i.i.d. errors is the one of its own vcov="iid" fit.
        assert headline * 1440 / 1441 == pytest.approx(row["ivwald1"], rel=1e-6)
        iid = _REF[
            (_REF.weighted == row["weighted"])
            & (_REF.n_z == row["n_z"])
            & (_REF.fe == row["fe"])
            & (_REF.vcov == "iid")
        ]
        assert classical == pytest.approx(float(iid["ivf1"].iloc[0]), rel=1e-9)
    else:
        assert headline == pytest.approx(row["ivwald1"], rel=1e-9)
        assert classical == pytest.approx(row["ivf1"], rel=1e-9)
    if row["n_z"] == 1 and row["vcov"] == "cluster":
        assert headline == pytest.approx(d["KP rk Wald F"], rel=1e-9)


@pytest.mark.parametrize("weights", [None, "timepwt48"])
@pytest.mark.parametrize("vce", ["nonrobust", "hc0", "hc1", "hc2", "hc3", "cluster"])
def test_absorbing_equals_writing_the_dummies(shock, vce, weights):
    kw = {"cluster": "statefip"} if vce == "cluster" else {"robust": vce}
    kw["weights"] = weights
    a = _fit(shock, 2, absorb=["div", "yr"], **kw)
    b = _fit(shock, 2, dummies=" + C(div) + C(yr)", **kw)
    assert a.std_errors[_D] == pytest.approx(b.std_errors[_D], rel=1e-9)
    for key, value in b.diagnostics.items():
        if key != "R-squared" and isinstance(value, (int, float)):
            assert a.diagnostics[key] == pytest.approx(value, rel=1e-7, abs=1e-12), key


@pytest.mark.parametrize("weighted", [False, True])
def test_absorbed_leverage_is_the_diagonal_of_the_projection(weighted):
    rng = np.random.default_rng(3)
    n = 120
    fe = pd.DataFrame({"a": rng.integers(0, 15, n), "b": rng.integers(0, 6, n)})
    fe["c"] = fe["b"] // 2  # nested in b, so redundant
    w = rng.uniform(0.5, 3, n) if weighted else np.ones(n)
    D = pd.get_dummies(fe.astype(str)).to_numpy(float) * np.sqrt(w)[:, None]
    expected = np.diag(D @ np.linalg.pinv(D))
    got = absorbed_leverage(fe, w if weighted else None)
    np.testing.assert_allclose(got, expected, atol=1e-12)


def _design(seed):
    g = np.random.default_rng(seed)
    n, k = 200, 2 + seed % 4
    Z, w, v = g.normal(size=(n, k)), g.normal(size=(n, 1)), g.normal(size=n)
    u = 0.7 * v + g.normal(size=n)
    d = Z @ (np.ones(k) * [0.05, 0.12, 0.25][seed % 3]) + w[:, 0] + v
    y = 0.5 * d + w[:, 0] + u
    W = np.column_stack([np.ones(n), w])
    return [M - W @ np.linalg.lstsq(W, M, rcond=None)[0] for M in (y, d, Z)]


# ivmodels reports one piece of these K sets and leaves out the second, where
# its own lagrange_multiplier_test gives p = 0.91, 0.91 and 0.98.
_MISSED = {5: 2.55, 10: 2.05, 11: 2.5}


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("test", ["k", "clr"])
def test_sets_match_ivmodels(test, seed):
    y, d, Z = _design(seed)
    fn = sp.iv.k_test_ci if test == "k" else sp.iv.conditional_lr_ci
    cs = fn(y, d, Z, add_const=False)
    ours = cs.as_intervals()
    ref = [(float(lo), float(hi)) for lo, hi in _SETS[f"{test}_{seed}"]]
    if test == "k" and seed in _MISSED:
        extra = [p for p in ours if p[0] < _MISSED[seed] < p[1]]
        assert len(extra) == 1
        at = fn(y, d, Z, add_const=False, beta_grid=np.array([_MISSED[seed]]))
        assert at.statistic[0] < 0.02
        ours = [p for p in ours if p not in extra]
    assert len(ours) == len(ref)
    # ivmodels solves its endpoints to about 2e-7
    np.testing.assert_allclose(ours, ref, atol=5e-7)
    assert cs.is_unbounded == bool(np.isinf(cs.lower) or np.isinf(cs.upper))


def test_k_set_of_the_card_example():
    c = sp.datasets.card_1995()
    kw = dict(
        y="lwage",
        endog="educ",
        instruments=["nearc2", "nearc4"],
        exog=["exper", "expersq", "black", "south", "smsa"],
    )
    r = sp.weakrobust(c, **kw)
    assert not r["k_is_unbounded"]
    assert len(r["k_set"]) == 2
    # the test rejects 0 (p = 0.0025), so 0 is outside the set
    assert r["k_pvalue"] < 0.05
    assert not any(lo <= 0 <= hi for lo, hi in r["k_set"])
    # the LM form of the same test differs by its variance estimate only
    lm = sp.weakrobust(c, test_vcov="classic", **kw)
    np.testing.assert_allclose(r["k_set"], lm["k_set"], atol=2e-3)
    assert "K set (the CI above is its hull)" in r.summary()


def test_ar_set_lists_its_two_unbounded_pieces():
    c = sp.datasets.card_1995()
    r = sp.weakrobust(
        c,
        y="lwage",
        endog="educ",
        instruments=["nearc2"],
        exog=["exper", "expersq", "black", "south", "smsa"],
    )
    # one instrument: AR, K and CLR are the same test up to its reference law
    assert r["ar_ci"] == (-np.inf, np.inf)
    (lo1, hi1), (lo2, hi2) = r["ar_set"]
    assert lo1 == -np.inf and hi2 == np.inf
    np.testing.assert_allclose(
        [hi1, lo2], [r["k_set"][0][1], r["k_set"][1][0]], atol=5e-3
    )
    assert hi1 < 0 < lo2
