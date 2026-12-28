"""``sp.match(method='nnmatch', weights=)`` against the SSC ``nnmatch``.

Reference: Abadie, Drukker, Herr & Imbens' ``nnmatch`` (``nnmatch.ado``
1.3.1) in Stata 18 with probability weights, ``nnmatch y t x1 x2 [pw=w],
tc() m() robust() [population] [biasadj(bias)] [metric(maha)]``, on
``_fixtures/nnmatch_pw_data.csv`` (case 1: continuous covariates; case 2:
integer covariates, so matched sets and the same-arm sets of the robust
variance have many ties). Numbers printed by
``_fixtures/_generate_nnmatch_pw_stata.do``. ``robust(0)`` (no ``robust``)
is ``vce='iid'``; no ``population`` is ``se_type='sample'``; the default
metric of ``nnmatch`` is ``metric='ivariance'``.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"

# (case, estimand, m, vce_nn or 0 for iid, se_type, extra): (b, se)
REF = {
    (1, "ATT", 1, 2, "sample", ""): (1.237886002886, 0.24537570912042),
    (1, "ATT", 1, 0, "sample", ""): (1.237886002886, 0.36270552828281),
    (1, "ATT", 1, 2, "population", ""): (1.237886002886, 0.271686492512072),
    (1, "ATT", 1, 0, "population", ""): (1.237886002886, 0.333220639635857),
    (1, "ATT", 2, 2, "sample", ""): (1.1584204004329, 0.23879680076806),
    (1, "ATT", 2, 0, "sample", ""): (1.1584204004329, 0.415317974784537),
    (1, "ATT", 2, 2, "population", ""): (1.1584204004329, 0.28289378259525),
    (1, "ATT", 2, 0, "population", ""): (1.1584204004329, 0.385124016480426),
    (1, "ATE", 1, 2, "sample", ""): (1.2729146681966, 0.24307747155273),
    (1, "ATE", 1, 0, "sample", ""): (1.2729146681966, 0.355157228375443),
    (1, "ATE", 1, 2, "population", ""): (1.2729146681966, 0.243228818319962),
    (1, "ATE", 1, 0, "population", ""): (1.2729146681966, 0.303397356060221),
    (1, "ATC", 2, 2, "sample", ""): (1.45739568579569, 0.287123273107822),
    (1, "ATC", 2, 0, "sample", ""): (1.45739568579569, 0.412510590600963),
    (1, "ATC", 2, 2, "population", ""): (1.45739568579569, 0.331534479806348),
    (1, "ATC", 2, 0, "population", ""): (1.45739568579569, 0.377995503607521),
    (1, "ATT", 2, 2, "population", "bias"): (1.17938527008726, 0.273580885279319),
    (1, "ATE", 1, 2, "sample", "bias"): (1.19791747315741, 0.24307747155273),
    (1, "ATE", 2, 1, "population", "maha"): (1.30218583859246, 0.24469459737533),
    (2, "ATT", 1, 2, "population", ""): (2.53121125404132, 0.261265890017923),
    (2, "ATE", 3, 3, "population", ""): (2.5798945389641, 0.278576790640498),
    (2, "ATC", 2, 1, "sample", ""): (2.58768254399586, 0.237843558605368),
    (2, "ATT", 4, 0, "sample", ""): (2.59165859820377, 0.35890887316526),
}


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "nnmatch_pw_data.csv")


def _fit(d, estimand, m, h, se_type, extra, weights="w"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.match(
            d,
            "y",
            "t",
            ["x1", "x2"],
            method="nnmatch",
            estimand=estimand,
            n_matches=m,
            metric="mahalanobis" if extra == "maha" else "ivariance",
            vce="robust" if h else "iid",
            vce_nn=max(h, 1),
            se_type=se_type,
            bias_adjust=extra == "bias",
            weights=weights,
        )


@pytest.mark.parametrize("key", sorted(REF), ids=str)
def test_weighted_nnmatch_equals_ado(data, key):
    case, estimand, m, h, se_type, extra = key
    d = data[data["case"] == case].drop(columns="case").reset_index(drop=True)
    res = _fit(d, estimand, m, h, se_type, extra)
    b, se = REF[key]
    # T2 parity: same rows, same estimator; 1e-6 relative is the house gate
    # (observed agreement is ~1e-14).
    assert res.estimate == pytest.approx(b, rel=1e-6)
    assert res.se == pytest.approx(se, rel=1e-6)


@pytest.mark.parametrize("estimand", ["ATT", "ATE", "ATC"])
def test_unit_weights_reproduce_the_unweighted_fit(data, estimand):
    d = data[data["case"] == 2].drop(columns="case").reset_index(drop=True)
    d["one"] = 1.0
    for se_type in ("sample", "population"):
        a = _fit(d, estimand, 2, 2, se_type, "bias", weights="one")
        b = _fit(d, estimand, 2, 2, se_type, "bias", weights=None)
        # identical arithmetic up to summation order
        assert a.estimate == pytest.approx(b.estimate, rel=1e-12)
        assert a.se == pytest.approx(b.se, rel=1e-12)


def test_a_zero_weight_drops_the_unit_and_a_negative_one_is_refused(data):
    d = data[data["case"] == 1].drop(columns="case").reset_index(drop=True)
    d.loc[3, "w"] = 0.0
    got = _fit(d, "ATT", 1, 2, "population", "")
    want = _fit(d.drop(index=3), "ATT", 1, 2, "population", "")
    np.testing.assert_allclose(
        [got.estimate, got.se, got.n_obs],
        [want.estimate, want.se, want.n_obs],
        rtol=1e-12,
    )
    d.loc[3, "w"] = -1.0
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="negative"):
        _fit(d, "ATT", 1, 2, "population", "")


def test_matched_set_shares_are_weight_proportional(data):
    d = data[data["case"] == 2].drop(columns="case").reset_index(drop=True)
    res = _fit(d, "ATT", 4, 2, "population", "")
    tab = res.model_info["matches"]
    # each unit's shares sum to one, and are w_j / sum of the set's w
    np.testing.assert_allclose(tab.groupby("unit")["weight"].sum(), 1.0)
    w = d["w"]
    for unit, g in tab.groupby("unit"):
        np.testing.assert_allclose(
            g["weight"].to_numpy(), w[g["match"]].to_numpy() / w[g["match"]].sum()
        )
        # the set's weight reaches n_matches
        assert w[g["match"]].sum() >= 4
