"""Weak-identification statistics of a weighted IV fit, against Stata 18.

Reference: ``ivreg2 ... [aw=w]`` (idstat, widstat, SW F) and ``weakivtest``
(effective F), both SSC packages, on the data of the ``data`` fixture with
``w`` averaging one. Until 1.51.1 these statistics ignored the weights: the
first case gave 45.18 where Stata gives 87.31.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp

ONE = "y ~ x + (d1 ~ z1)"
TWO = "y ~ x + (d1 ~ z1 + z2)"
MULTI = "y ~ x + (d1 + d2 ~ z1 + z2 + z3)"
CLUSTER = {"cluster": "g"}
ROBUST = {"robust": "hc1"}
KEYS = ("KP rk LM", "KP rk Wald F", "Olea-Pflueger effective F")
RTOL = 1e-8  # Stata prints 12 digits

# formula, options, KP rk LM, KP rk Wald F, effective F
CASES = [
    (ONE, CLUSTER, 10.7979085353, 87.3064188342, 87.3064188342),
    (TWO, CLUSTER, 13.6388515018, 87.0278777174, 44.7044596232),
    (ONE, ROBUST, 17.0852682791, 43.9982422021, 43.9982422021),
    (TWO, ROBUST, 22.4905118725, 34.0862172305, 33.2569648658),
    (ONE, {}, 136.601076593, 175.984100538, 175.984100538),
    (TWO, {}, 171.48882716, 119.258665194, 119.258665194),
]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20261213)
    n = 600
    g = np.repeat(np.arange(40), 15)
    a = rng.normal(size=40)[g]
    b = rng.normal(size=40)[g]
    x = rng.normal(size=n) + 0.5 * a
    z1 = rng.normal(size=n) + 0.6 * b
    z2 = rng.normal(size=n) + 0.4 * a
    z3 = rng.normal(size=n)
    u = rng.normal(size=n) + 0.7 * a
    w = np.exp(rng.normal(size=n) + 0.5 * a)
    w = w / w.mean()
    d1 = (0.5 + 0.2 * np.log(w)) * z1 + 0.3 * z2 + 0.3 * x + 0.6 * u
    d1 = d1 + rng.normal(size=n) * (1 + 0.3 * np.abs(z1))
    d2 = 0.4 * z2 - 0.3 * z3 + 0.2 * x + 0.4 * u + rng.normal(size=n)
    y = 1 + 0.5 * d1 - 0.3 * d2 + 0.4 * x + u + rng.normal(size=n)
    return pd.DataFrame(
        dict(y=y, d1=d1, d2=d2, x=x, z1=z1, z2=z2, z3=z3, w=w, g=g),
    )


@pytest.mark.parametrize("formula, options, lm, wald, effective", CASES)
def test_weighted_rank_statistics_match_stata(
    data, formula, options, lm, wald, effective
):
    diag = sp.ivreg(formula, data=data, weights="w", **options).diagnostics
    got = [diag[key] for key in KEYS]
    np.testing.assert_allclose(got, [lm, wald, effective], rtol=RTOL)


def test_weighted_statistics_with_two_endogenous_regressors(data):
    diag = sp.ivreg(MULTI, data=data, weights="w", **CLUSTER).diagnostics
    assert diag["KP rk LM"] == pytest.approx(14.0687267486, rel=RTOL)
    assert diag["KP rk Wald F"] == pytest.approx(12.5149991044, rel=RTOL)
    assert diag["SW conditional F (d1)"] == pytest.approx(77.0133581327, rel=RTOL)
    assert diag["SW conditional F (d2)"] == pytest.approx(21.3605775691, rel=RTOL)


def test_only_relative_weights_matter(data):
    named = sp.ivreg(TWO, data=data, weights="w", **CLUSTER).diagnostics
    scaled = sp.ivreg(TWO, data=data, weights=data["w"].to_numpy() * 7.0, **CLUSTER)
    plain = sp.ivreg(TWO, data=data, **CLUSTER).diagnostics
    equal = sp.ivreg(TWO, data=data, weights=np.full(len(data), 3.0), **CLUSTER)
    for key in KEYS:
        assert scaled.diagnostics[key] == pytest.approx(named[key], rel=1e-10)
        assert equal.diagnostics[key] == pytest.approx(plain[key], rel=1e-10)


def test_weights_follow_the_rows_kept_after_missing_values(data):
    d = data.copy()
    d.loc[[3, 50, 400], "z1"] = np.nan
    short = d.dropna().reset_index(drop=True)
    a = sp.ivreg(TWO, data=d, weights="w", **CLUSTER).diagnostics
    b = sp.ivreg(TWO, data=short, weights="w", **CLUSTER).diagnostics
    for key in KEYS:
        assert a[key] == pytest.approx(b[key], rel=1e-10)


def test_frequency_weights_equal_the_repeated_rows(data):
    d = data.assign(k=1 + np.arange(len(data)) % 3)
    rows = d.loc[d.index.repeat(d["k"])].reset_index(drop=True)
    fw = sp.ivreg(TWO, data=d, weights="k", weights_as="frequency", **ROBUST)
    rep = sp.ivreg(TWO, data=rows, **ROBUST)
    for key in KEYS:
        assert fw.diagnostics[key] == pytest.approx(rep.diagnostics[key], rel=1e-10)
