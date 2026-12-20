"""Partial-identification bounds and diversity indices against R and Stata.

Frozen references (17 significant digits), each read by both sides from
the CSVs of ``_fixtures/_generate_nonpar1_bounds_data.py``:

* ``sp.balke_pearl`` vs R ``bpbounds::bpbounds`` 0.1.8
  (``nonpar1_bounds_R.json``, ``_generate_nonpar1_bounds_R.R``): eight
  binary IV designs given as cell counts, one of them the Vitamin A table.
* ``sp.diversity_index`` vs R ``vegan`` 2.7-8 (same JSON): ``diversity``,
  ``specnumber`` and ``renyi(hill = TRUE)`` on 13 sites.
* ``sp.iv_bounds`` vs Stata ``imperfectiv`` 1.1.0
  (``nonpar1_bounds_Stata.csv``, ``_generate_nonpar1_bounds_Stata.do``).
* ``sp.ml_bounds``: its plain-means Manski bounds vs Stata ``tebounds``
  1.8, worst-case selection model (same CSV). The cross-fitted plug-in
  bounds and the bootstrap band are random and have no reference.
* ``sp.selection_bounds(trimming='leebounds')`` vs Stata ``leebounds`` 1.5
  (``leebounds_stata.json`` and ``leebounds_tight_Stata.json``, the
  fixtures of ``sp.lee_bounds``).

Conventions the numbers depend on
---------------------------------
* ``bpbounds`` takes monotonicity as X(1) >= X(0) and returns no monotone
  bounds when the data contradict it; ``sp.balke_pearl`` reads the
  direction from the first stage. For the design with a negative first
  stage the reference is ``bpbounds`` on the same cells with the
  instrument relabelled.
* ``imperfectiv`` prints the two Nevo-Rosen endpoints in the order the
  stated sign of corr(x, u) implies, even when the "lower" one is the
  larger (``ncorr`` on data whose correlation is positive);
  ``sp.iv_bounds`` returns the interval in increasing order, warns, and
  sets ``model_info['crossed']``. An open side is a missing value in
  Stata and an infinity here.
* ``imperfectiv``'s confidence limits are analytic, those of
  ``sp.iv_bounds`` and ``sp.selection_bounds`` come from a bootstrap: not
  compared.
* The default ``sp.selection_bounds(trimming='quantile')`` is Lee's sample
  rule and differs from ``leebounds`` whenever the trimming quantile falls
  on an observation that ``leebounds`` weights fractionally or drops (see
  ``test_lee_bounds_leebounds_Stata_parity.py``); ``trimming='leebounds'``
  is the reference's rule.
* ``vegan``'s ``simpson`` is 1 - sum p^2 (``gini_simpson`` here;
  ``simpson`` here is the concentration sum p^2).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "nonpar1_bounds_R.json").read_text(encoding="utf-8"))

# Closed forms in a handful of sample moments: both sides agree to the
# last few bits (observed <= 2e-15). 1e-12 allows for another BLAS.
TOL = 1e-12


@pytest.fixture(scope="module")
def stata() -> pd.DataFrame:
    return pd.read_csv(
        FIX / "nonpar1_bounds_Stata.csv",
        na_values=["."],
        skipinitialspace=True,
        float_precision="round_trip",
    )


def _stata_case(stata: pd.DataFrame, family: str, case: str) -> pd.Series:
    rows = stata[(stata["family"] == family) & (stata["case"] == case)]
    assert len(rows), f"no fixture rows for {family}/{case}"
    return rows.set_index("name")["value"]


# --------------------------------------------------------------------------
# Balke-Pearl
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cells() -> pd.DataFrame:
    return pd.read_csv(FIX / "nonpar1_bp_cells.csv")


def _rows(cells: pd.DataFrame, case: str) -> pd.DataFrame:
    part = cells[cells["case"] == case]
    return part.loc[part.index.repeat(part["n"]), ["z", "d", "y"]].reset_index(
        drop=True
    )


_BP_CASES = [k for k in R["bpbounds"] if not k.endswith("_zflip")]


@pytest.mark.parametrize("case", _BP_CASES)
def test_balke_pearl_matches_bpbounds(cells, case):
    ref = R["bpbounds"][case]
    assert ref["inequality"] is True  # the IV inequalities hold in the cells
    res = sp.balke_pearl(_rows(cells, case), y="y", treat="d", instrument="z")
    assert res.n_obs == ref["n"]
    assert res.lower == pytest.approx(ref["lower"], abs=TOL)
    assert res.upper == pytest.approx(ref["upper"], abs=TOL)
    assert res.width == pytest.approx(ref["upper"] - ref["lower"], abs=TOL)
    mono = ref if ref["monoinequality"] else R["bpbounds"][case + "_zflip"]
    assert mono["monoinequality"] is True
    assert res.lower_monotone == pytest.approx(mono["mono_lower"], abs=TOL)
    assert res.upper_monotone == pytest.approx(mono["mono_upper"], abs=TOL)
    assert res.detail["z_hi"] == (1 if ref["monoinequality"] else 0)


def test_balke_pearl_vitamin_a_published_bounds(cells):
    """Balke and Pearl (1997) report -0.1946 <= ACE <= 0.0054 for the
    Vitamin A data."""
    res = sp.balke_pearl(_rows(cells, "vitamin_a"), y="y", treat="d", instrument="z")
    assert round(res.lower, 4) == -0.1946
    assert round(res.upper, 4) == 0.0054


def test_balke_pearl_invariant_to_instrument_labels(cells):
    """The sharp bounds do not depend on which arm of Z is called 1; the
    reference agrees with itself on the relabelled cells."""
    data = _rows(cells, "negative_first_stage")
    a = sp.balke_pearl(data, y="y", treat="d", instrument="z")
    b = sp.balke_pearl(data.assign(z=1 - data["z"]), y="y", treat="d", instrument="z")
    assert (a.lower, a.upper) == pytest.approx((b.lower, b.upper), abs=1e-15)
    flip = R["bpbounds"]["negative_first_stage_zflip"]
    assert b.lower == pytest.approx(flip["lower"], abs=TOL)
    assert b.lower_monotone == pytest.approx(a.lower_monotone, abs=1e-15)


INEQ = json.loads((FIX / "bp_inequality_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", [k for k in INEQ if k != "versions"])
def test_balke_pearl_reports_the_inequalities_bpbounds_reports(case):
    """``bpbounds`` gives no monotone bounds for cells that contradict
    monotonicity, and crossed bounds for cells no valid instrument has."""
    ref = INEQ[case]
    data = _rows(pd.read_csv(FIX / "bp_inequality_cells.csv"), case)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = sp.balke_pearl(data, y="y", treat="d", instrument="z")
    assert res.iv_inequality is ref["inequality"]
    assert res.monotonicity_inequality is ref["monoinequality"]
    assert res.lower == pytest.approx(ref["lower"], abs=TOL)
    assert res.upper == pytest.approx(ref["upper"], abs=TOL)
    said = [str(w.message) for w in caught if w.category is sp.AssumptionWarning]
    if ref["monoinequality"]:
        assert res.lower_monotone == pytest.approx(ref["mono_lower"], abs=TOL)
        assert res.upper_monotone == pytest.approx(ref["mono_upper"], abs=TOL)
        assert said == []
        return
    assert ref["mono_lower"] is None and ref["mono_upper"] is None
    assert np.isnan(res.lower_monotone) and np.isnan(res.upper_monotone)
    assert len(said) == 1
    key = "contradict monotonicity" if ref["inequality"] else "instrumental inequality"
    assert key in said[0]


def test_monotone_bounds_equal_the_unrestricted_ones_where_they_exist():
    """Populations without defiers: monotonicity does not narrow the bounds
    on the ATE, so no valid design separates the two formulas."""
    from statspai.bounds.balke_pearl import _sharp_bounds

    rng = np.random.default_rng(4)
    for share in rng.dirichlet(np.full(12, 0.4), size=300):
        # never-takers, always-takers, compliers, by (Y(0), Y(1))
        P = np.zeros((2, 2, 2))
        for z in (0, 1):
            for k, s in enumerate(share):
                d = (0, 1, z)[k // 4]
                P[z, d, divmod(k % 4, 2)[d]] += s
        lower = P[1, 1, 1] - (1 - P[0, 0, 0])
        upper = (1 - P[1, 1, 0]) - P[0, 0, 1]
        assert _sharp_bounds(P) == pytest.approx((lower, upper), abs=1e-12)


# --------------------------------------------------------------------------
# Diversity indices
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def species() -> pd.DataFrame:
    return pd.read_csv(FIX / "nonpar1_species.csv")


def _ref_vector(name: str) -> np.ndarray:
    return np.array(
        [np.nan if v is None else v for v in R["diversity"][name]], dtype=float
    )


def test_diversity_index_matches_vegan(species):
    out = sp.diversity_index(
        species, species="species", count="count", by="site", index="all"
    )
    assert out.index.tolist() == R["diversity"]["site"]
    for column in (
        "shannon",
        "richness",
        "pielou",
        "gini_simpson",
        "inv_simpson",
        "n_records",
    ):
        np.testing.assert_allclose(
            out[column].to_numpy(dtype=float),
            _ref_vector(column),
            rtol=TOL,
            atol=1e-14,
            equal_nan=True,
            err_msg=column,
        )
    # concentration = 1 - Gini-Simpson
    np.testing.assert_allclose(
        out["simpson"].to_numpy(), 1.0 - _ref_vector("gini_simpson"), atol=1e-14
    )
    # vegan gives NaN evenness for a one-species site (H / log(1) = 0 / 0)
    assert int(out["pielou"].isna().sum()) == 2


@pytest.mark.parametrize("q", [0, 0.5, 1, 2, 3])
def test_diversity_index_hill_numbers_match_vegan_renyi(species, q):
    got = sp.diversity_index(
        species, species="species", count="count", by="site", index="hill", q=q
    )
    np.testing.assert_allclose(got.to_numpy(), _ref_vector(f"hill_{q}"), rtol=TOL)


def test_diversity_index_log_base_and_pooled_and_matrix(species):
    base2 = sp.diversity_index(
        species, species="species", count="count", by="site", index="shannon", base=2
    )
    np.testing.assert_allclose(
        base2.to_numpy(), _ref_vector("shannon_base2"), rtol=TOL, atol=1e-14
    )
    pooled = sp.diversity_index(species, species="species", count="count", index="all")
    ref = R["diversity"]["pooled"]
    for name in ("shannon", "gini_simpson", "inv_simpson", "richness"):
        assert pooled[name] == pytest.approx(ref[name], rel=TOL)
    # the site-by-species matrix route gives the same numbers
    wide = species.pivot(index="site", columns="species", values="count")
    mat = sp.diversity_index(wide.to_numpy(), index="shannon")
    np.testing.assert_allclose(
        mat.to_numpy(), _ref_vector("shannon"), rtol=TOL, atol=1e-14
    )


# --------------------------------------------------------------------------
# Nevo-Rosen imperfect IV
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def iv() -> pd.DataFrame:
    return pd.read_csv(FIX / "nonpar1_iv.csv", float_precision="round_trip")


_IV = {
    # case: (instrument, controls, xu_sign)       imperfectiv ...
    "c1": ("zneg", None, "positive"),  # y (x = zneg)
    "c2": ("zneg", ["w1", "w2"], "positive"),  # y w1 w2 (x = zneg)
    "c3": ("zpos", None, "positive"),  # y (x = zpos): one-sided
    "c4": ("zpos", ["w1", "w2"], "positive"),
    "c5": ("zneg", None, "negative"),  # y (x = zneg), ncorr: crossed
    "c6": ("zpos", ["w1", "w2"], "negative"),  # one-sided, other side
    "c7": ("zneg", ["w1"], "negative"),  # crossed
}


def _iv_bounds(iv: pd.DataFrame, case: str):
    z, controls, sign = _IV[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # crossed bounds, tiny bootstrap
        return sp.iv_bounds(
            iv,
            y="y",
            treatment="x",
            instrument=z,
            controls=controls,
            xu_sign=sign,
            n_boot=3,  # the bootstrap is not compared
        )


@pytest.mark.parametrize("case", sorted(_IV))
def test_iv_bounds_matches_imperfectiv(iv, stata, case):
    ref = _stata_case(stata, "imperfectiv", case)
    res = _iv_bounds(iv, case)
    lower, upper = ref["lower"], ref["upper"]
    crossed = bool(np.isfinite(lower) and np.isfinite(upper) and lower > upper)
    assert res.model_info["crossed"] is crossed
    if crossed:  # Stata prints them in the order the stated sign implies
        lower, upper = upper, lower
    if np.isnan(lower):
        assert res.lower == -np.inf
    else:
        assert res.lower == pytest.approx(lower, rel=TOL)
    if np.isnan(upper):
        assert res.upper == np.inf
    else:
        assert res.upper == pytest.approx(upper, rel=TOL)
    assert res.model_info["closed"] is bool(np.isfinite(lower) and np.isfinite(upper))


@pytest.mark.parametrize("case,ours", [("c8", "c1"), ("c9", "c2")])
def test_iv_bounds_ols_and_iv_match_imperfectiv_noassumption4(iv, stata, case, ours):
    """Without A4 ``imperfectiv`` bounds the slope by the IV and the OLS
    estimates: the two numbers ``model_info`` reports beside the set."""
    ref = _stata_case(stata, "imperfectiv", case)
    mi = _iv_bounds(iv, ours).model_info
    assert mi["beta_iv_z"] == pytest.approx(ref["lower"], rel=TOL)
    assert mi["ols_estimate"] == pytest.approx(ref["upper"], rel=TOL)


def test_iv_bounds_warns_when_the_set_is_empty(iv):
    with pytest.warns(UserWarning, match="exceeds the upper one"):
        res = sp.iv_bounds(
            iv,
            y="y",
            treatment="x",
            instrument="zneg",
            xu_sign="negative",
            n_boot=3,
        )
    assert res.lower < res.upper


# --------------------------------------------------------------------------
# Manski worst-case bounds (the deterministic part of ml_bounds)
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def binary() -> pd.DataFrame:
    return pd.read_csv(FIX / "nonpar1_binary.csv", float_precision="round_trip")


def _subset(binary: pd.DataFrame, case: str) -> pd.DataFrame:
    return {
        "t1": binary,  # tebounds yb, treat(d) erates(0)
        "t2": binary[binary["x2"] == 0],  # if x2 == 0
        "t3": binary[binary["x1"] > 0],  # if x1 > 0
        "t4": binary.iloc[:97],  # in 1/97
    }[case]


@pytest.mark.parametrize("case", ["t1", "t2", "t3", "t4"])
def test_ml_bounds_manski_matches_tebounds(binary, stata, case):
    ref = _stata_case(stata, "tebounds", case)
    res = sp.ml_bounds(
        _subset(binary, case),
        y="yb",
        treat="d",
        covariates=["x1", "x2"],
        y_min=0.0,
        y_max=1.0,
        custom_learner=LinearRegression(),
        n_splits=2,
        n_bootstrap=0,
        random_state=0,
    )
    assert res.n_obs == int(ref["n"])
    assert res.manski_lower == pytest.approx(ref["worst_lower"], abs=TOL)
    assert res.manski_upper == pytest.approx(ref["worst_upper"], abs=TOL)
    # Identities of the plug-in bounds, for any learner and any folds: the
    # width is y_max - y_min, and without a bootstrap the band is the
    # plug-in interval.
    assert res.adaptive_upper - res.adaptive_lower == pytest.approx(1.0, abs=1e-12)
    assert (res.lower, res.upper) == (res.adaptive_lower, res.adaptive_upper)


# --------------------------------------------------------------------------
# Lee bounds under leebounds' trimming rule
# --------------------------------------------------------------------------
LEE = json.loads((FIX / "leebounds_stata.json").read_text(encoding="utf-8"))
LEE_TIGHT = json.loads((FIX / "leebounds_tight_Stata.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def lee_samples() -> pd.DataFrame:
    return pd.read_csv(FIX / "leebounds_samples.csv", float_precision="round_trip")


@pytest.mark.parametrize("k", [str(k) for k in range(1, 9)])
def test_selection_bounds_matches_leebounds(lee_samples, k):
    """``leebounds y d, select(s)`` on eight samples (either arm retained
    more often; two with heavy ties)."""
    data = lee_samples[lee_samples["sample"] == int(k)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.selection_bounds(
            data,
            y="y",
            treatment="d",
            selection="s",
            method="unconditional",
            trimming="leebounds",
            n_boot=3,  # the bootstrap is not compared
        )
    assert res.lower == pytest.approx(LEE[k]["lower"], rel=TOL, abs=TOL)
    assert res.upper == pytest.approx(LEE[k]["upper"], rel=TOL, abs=TOL)
    assert res.model_info["trimming_fraction"] == pytest.approx(
        LEE[k]["trim"], rel=1e-10
    )


@pytest.mark.parametrize("cov", ["x", "x z"])
def test_selection_bounds_conditional_matches_leebounds_tight(cov):
    """``leebounds y d, select(s) tight(x [z])``: 3 and 6 cells."""
    data = pd.read_csv(FIX / "leebounds_tight.csv", float_precision="round_trip")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.selection_bounds(
            data,
            y="y",
            treatment="d",
            selection="s",
            covariates=cov.split(),
            method="conditional",
            trimming="leebounds",
            n_boot=3,
        )
    assert res.lower == pytest.approx(LEE_TIGHT[cov]["lower"], rel=TOL)
    assert res.upper == pytest.approx(LEE_TIGHT[cov]["upper"], rel=TOL)


def test_selection_bounds_default_is_lee_bounds_quantile_rule(lee_samples):
    """The default equals ``sp.lee_bounds`` under Lee's quantile rule."""
    data = lee_samples[lee_samples["sample"] == 3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.selection_bounds(
            data, y="y", treatment="d", selection="s", method="unconditional", n_boot=3
        )
        lee = sp.lee_bounds(
            data, y="y", treat="d", selection="s", n_bootstrap=3
        ).model_info
    assert res.model_info["trimming"] == "quantile"
    assert res.lower == pytest.approx(lee["lower_bound"], rel=1e-14)
    assert res.upper == pytest.approx(lee["upper_bound"], rel=1e-14)


def test_selection_bounds_rejects_unknown_trimming(lee_samples):
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="trimming"):
        sp.selection_bounds(
            lee_samples, y="y", treatment="d", selection="s", trimming="floor"
        )
