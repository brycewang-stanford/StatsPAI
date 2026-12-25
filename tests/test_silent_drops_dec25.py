"""Arguments and rows that used to disappear without a word (2026-12-25)."""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ColumnNotFound, MethodIncompatibility


@pytest.fixture(scope="module")
def staggered():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(240):
        g = (0, 4, 6)[i % 3]
        x = rng.normal() + 0.6 * (g > 0)
        a = rng.normal()
        for t in range(1, 9):
            d = int(g > 0 and t >= g)
            y = a + 0.3 * t * x + 1.0 * d + rng.normal(scale=0.3)
            rows.append((i, t, g, d, x, y))
    return pd.DataFrame(rows, columns=["id", "t", "g", "d", "x", "y"])


def _question(data, **kw):
    base = dict(
        data=data, design="did", time_structure="panel", time="t", id="id", cohort="g"
    )
    base.update(kw)
    return sp.causal_question(base.pop("treatment", "d"), "y", **base)


def test_did_question_uses_the_declared_covariates(staggered):
    got = _question(staggered, covariates=["x"]).estimate()
    want = sp.did(staggered, y="y", treat="g", time="t", id="id", covariates=["x"])
    np.testing.assert_allclose(got.estimate, want.estimate, rtol=1e-12)
    np.testing.assert_allclose(got.se, want.se, rtol=1e-12)
    # Trends depend on x and x differs by group, so only the conditional
    # comparison recovers the true effect of 1.
    plain = _question(staggered).estimate()
    assert abs(got.estimate - 1.0) < 0.1
    assert abs(plain.estimate - 1.0) > 0.3


def test_an_argument_of_estimate_wins_over_the_declaration(staggered):
    got = _question(staggered, covariates=["x"]).estimate(covariates=None)
    want = sp.did(staggered, y="y", treat="g", time="t", id="id")
    np.testing.assert_allclose(got.estimate, want.estimate, rtol=1e-12)


@pytest.mark.parametrize("design", ["did", "event_study"])
def test_a_treatment_column_that_does_not_exist_is_refused(staggered, design):
    with pytest.raises(ColumnNotFound):
        _question(staggered, treatment="tretment", design=design).estimate()


def test_a_missing_covariate_column_is_refused(staggered):
    with pytest.raises(ColumnNotFound):
        _question(staggered, covariates=["no_such"]).estimate()


def test_event_study_question_uses_the_declared_covariates(staggered):
    df = staggered.assign(z=staggered["x"] * staggered["t"])
    df["g"] = df["g"].replace(0, np.nan)
    got = _question(df, design="event_study", covariates=["z"]).estimate()
    want = sp.event_study(
        df, y="y", treat_time="g", time="t", unit="id", covariates=["z"]
    )
    np.testing.assert_allclose(got.estimate, want.estimate, rtol=1e-12)


@pytest.fixture(scope="module")
def rd_data():
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, 1500)
    w = rng.normal(size=1500)
    y = 0.5 * x + 1.0 * (x >= 0) + w + rng.normal(scale=0.3, size=1500)
    return pd.DataFrame({"y": y, "x": x, "w": w, "d": (x >= 0).astype(int)})


def test_rd_question_uses_covariates_and_says_when_the_design_is_sharp(rd_data):
    q = sp.causal_question(
        "treated",
        "y",
        data=rd_data,
        design="regression_discontinuity",
        running_variable="x",
        cutoff=0.0,
        covariates=["w"],
    )
    with pytest.warns(UserWarning, match="sharp RD"):
        got = q.estimate()
    want = sp.rdrobust(rd_data, y="y", x="x", c=0.0, covs=["w"])
    np.testing.assert_allclose(got.estimate, want.estimate, rtol=1e-12)
    np.testing.assert_allclose(got.se, want.se, rtol=1e-12)


def test_randomised_rollout_refuses_covariates(staggered):
    with pytest.raises(MethodIncompatibility, match="covariates"):
        sp.did(
            staggered,
            y="y",
            treat="g",
            time="t",
            id="id",
            covariates=["x"],
            method="staggered_rollout",
        )


@pytest.fixture(scope="module")
def survivors():
    """Survival monotone in treatment; the outcome is 1 higher if treated."""
    rng = np.random.default_rng(11)
    n = 6000
    x = rng.normal(size=n)
    d = rng.integers(0, 2, n)
    u = rng.uniform(size=n)
    p0 = 1 / (1 + np.exp(0.4 - x))
    p1 = 1 / (1 + np.exp(-0.8 - x))
    s = (u < np.where(d == 1, p1, p0)).astype(int)
    y = x + 1.0 * d + rng.normal(size=n)
    full = pd.DataFrame({"y": y, "d": d, "s": s, "x": x})
    cut = full.assign(y=full["y"].where(full["s"] == 1))
    return full, cut, p0.mean()


def test_principal_score_keeps_the_units_without_an_outcome(survivors):
    full, cut, always = survivors
    kw = dict(
        y="y",
        treat="d",
        strata="s",
        covariates=["x"],
        method="principal_score",
        n_boot=30,
        seed=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = sp.principal_strat(full, **kw)
        b = sp.principal_strat(cut, **kw)
    assert b.n_obs == len(cut)
    for k, v in a.strata_proportions.items():
        np.testing.assert_allclose(b.strata_proportions[k], v, rtol=1e-12)
    np.testing.assert_allclose(b.strata_proportions["always-taker"], always, atol=0.03)
    ea = a.effects.set_index("stratum")
    eb = b.effects.set_index("stratum")
    cols = ["estimate", "se", "ci_lower", "ci_upper"]
    row = "Always-taker PCE"
    np.testing.assert_allclose(
        eb.loc[row, cols].astype(float), ea.loc[row, cols].astype(float), rtol=1e-12
    )
    assert abs(eb.loc[row, "estimate"] - 1.0) < 0.1
    # These two need outcomes of units that have none.
    others = ["Complier PCE", "Never-taker PCE"]
    assert eb.loc[others, "estimate"].isna().all()


def test_principal_strat_says_how_many_rows_it_dropped(survivors):
    full, cut, _ = survivors
    kw = dict(y="y", treat="d", strata="s", covariates=["x"], n_boot=0)
    holes = full.copy()
    holes.loc[:9, "y"] = np.nan
    with pytest.warns(UserWarning, match="10 of 6000 rows"):
        res = sp.principal_strat(holes, method="principal_score", **kw)
    assert res.n_obs == 5990
    bad = cut.copy()
    bad.loc[bad.index[bad["s"] == 1][0], "y"] = np.nan
    with pytest.raises(MethodIncompatibility, match="must be observed"):
        sp.principal_strat(bad, method="principal_score", **kw)
