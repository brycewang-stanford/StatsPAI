"""``sp.mediate(inference='robust')`` against Stata 18 ``mediate``.

Data: ``sp.datasets.nsw_dw()`` with ``lre78 = log(re78 + 1)`` as outcome,
``emp75 = 1[re75 > 0]`` as mediator and ``age education black married`` as
covariates -- chosen for the numbers, not for the causal story. Stata read
the same values from a .dta written by pandas::

    mediate (lre78 age education black married) ///
            (emp75 age education black married [, logit | probit]) (treat), all
    mediate (...) (...) (treat), nointeraction
    estat proportion

``_fixtures/_generate_mediate_po_Stata.do`` writes the reference.

Evidence tier. Estimates and standard errors of the four potential-outcome
means and of every effect agree to 1e-8 (observed 3e-10) when Stata holds
the variables as double. ``mediate`` takes numerical derivatives for its
variance, and with the integer covariates or mediator stored as byte (what
``compress`` leaves) the same command on the same values moves its own
standard errors by up to 2e-4: both runs are in the fixture, and
``test_the_old_gap_is_statas_storage_type`` compares them.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

X = ["age", "education", "black", "married"]

# Both sides are closed forms or Newton fits run to rounding.
RTOL = 1e-8

_REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "mediate_po_Stata.json").read_text(
        encoding="utf-8"
    )
)
STATA = _REF["double"]
KWARGS = {
    "linear_interaction": {"interaction": True},
    "logit_interaction": {"interaction": True, "mediator_model": "logit"},
    "probit_interaction": {"interaction": True, "mediator_model": "probit"},
    "linear_no_interaction": {},
}
MEANS = ("Y0M0", "Y1M0", "Y0M1", "Y1M1")


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    d = sp.datasets.nsw_dw().copy()
    d["emp75"] = (d["re75"] > 0).astype(int)
    d["lre78"] = np.log(d["re78"] + 1)
    return d


def _fit(df, covariates=None, **kwargs):
    return sp.mediate(
        df,
        "lre78",
        "treat",
        "emp75",
        X if covariates is None else covariates,
        inference="robust",
        **kwargs,
    )


@pytest.mark.parametrize("label", sorted(STATA))
def test_effects_match_stata(df, label):
    res = _fit(df, **KWARGS[label])
    detail = res.detail.set_index("effect")
    means = res.model_info["po_means"].set_index("effect")
    assert set(detail.index) == set(STATA[label]) - set(MEANS)
    for effect, (est, se) in STATA[label].items():
        row = (means if effect in MEANS else detail).loc[effect]
        assert row["estimate"] == pytest.approx(est, rel=RTOL), effect
        assert row["se"] == pytest.approx(se, rel=RTOL), effect


def test_the_old_gap_is_statas_storage_type():
    """Same values, same command, integers as byte instead of double: the
    estimates stay, Stata's standard errors move by 1e-4."""
    worst = 0.0
    for label, effects in STATA.items():
        for effect, (est, se) in effects.items():
            est_byte, se_byte = _REF["byte"][label][effect]
            assert est_byte == pytest.approx(est, rel=RTOL)
            worst = max(worst, abs(se_byte / se - 1))
    assert 1e-4 < worst < 5e-4


def test_direct_effect_without_interaction_is_the_regression_coefficient(df):
    res = _fit(df)
    nde = res.detail.set_index("effect").loc["NDE"]
    assert nde["se"] == pytest.approx(0.309934700031, rel=1e-9)
    ols = sp.regress("lre78 ~ treat + emp75 + " + " + ".join(X), df, vce="hc0")
    assert nde["estimate"] == pytest.approx(ols.params["treat"], rel=1e-12)
    assert nde["se"] == pytest.approx(ols.std_errors["treat"], rel=1e-9)


def test_decomposition_identities(df):
    res = _fit(df, interaction=True, mediator_model="logit")
    e = res.detail.set_index("effect")["estimate"]
    assert e["NIE"] + e["NDE"] == pytest.approx(e["TE"], rel=1e-12)
    assert e["PNIE"] + e["TNDE"] == pytest.approx(e["TE"], rel=1e-12)
    assert e["Prop. Mediated"] == pytest.approx(e["NIE"] / e["TE"], rel=1e-12)
    assert res.estimate == e["NIE"] and res.estimand == "NIE"

    plain = _fit(df)
    info = plain.model_info
    product = info["outcome_coef"]["emp75"] * info["mediator_coef"]["treat"]
    assert plain.estimate == pytest.approx(product, rel=1e-12)


def test_standard_errors_do_not_depend_on_how_covariates_are_scaled(df):
    # The same model in a different basis.
    shifted = df.assign(
        age=(df["age"] - 30.0) / 7.0, education=df["education"] * 1000.0
    )
    for kwargs in (
        {"interaction": True},
        {"interaction": True, "mediator_model": "logit"},
    ):
        a = _fit(df, **kwargs).detail.set_index("effect")
        b = _fit(shifted, **kwargs).detail.set_index("effect")
        # rtol: only floating-point conditioning separates the two fits.
        np.testing.assert_allclose(a["estimate"], b["estimate"], rtol=1e-8)
        np.testing.assert_allclose(a["se"], b["se"], rtol=1e-7)


def test_recovers_known_effects_with_interaction():
    # Linear model with a treatment-mediator interaction: the effects are
    # NDE = bd + bdm * E[M(0)], NIE = (bm + bdm) * ad, PNIE = bm * ad.
    rng = np.random.default_rng(20261002)
    n = 200_000
    x = rng.normal(size=n)
    d = rng.binomial(1, 0.5, n)
    m = 0.3 + 0.8 * d + 0.5 * x + rng.normal(size=n)
    y = 1.0 + 0.6 * d + 0.7 * m + 0.4 * d * m + 0.2 * x + rng.normal(size=n)
    data = pd.DataFrame({"y": y, "d": d, "m": m, "x": x})
    res = sp.mediate(data, "y", "d", "m", ["x"], inference="robust", interaction=True)
    e = res.detail.set_index("effect")
    truth = {
        "NIE": (0.7 + 0.4) * 0.8,
        "PNIE": 0.7 * 0.8,
        "NDE": 0.6 + 0.4 * 0.3,
        "TNDE": 0.6 + 0.4 * (0.3 + 0.8),
    }
    for name, value in truth.items():
        # Four standard errors: a miss would be a 1-in-16,000 event per row.
        assert abs(e.loc[name, "estimate"] - value) < 4 * e.loc[name, "se"]


def test_robust_coverage_under_heteroskedasticity():
    # Error variance grows with the covariate; the delta method assumes it
    # constant, the stacked-equation sandwich does not.
    rng = np.random.default_rng(7)
    n, reps, truth = 600, 300, 0.7 * 0.8
    hits = 0
    for _ in range(reps):
        x = rng.normal(size=n)
        d = rng.binomial(1, 0.5, n)
        m = 0.8 * d + 0.5 * x + rng.normal(size=n) * (1 + np.abs(x))
        y = 0.6 * d + 0.7 * m + 0.2 * x + rng.normal(size=n) * (1 + np.abs(m))
        data = pd.DataFrame({"y": y, "d": d, "m": m, "x": x})
        res = sp.mediate(data, "y", "d", "m", ["x"], inference="robust")
        hits += res.ci[0] <= truth <= res.ci[1]
    # 300 replications: a 95% interval covers 0.95 +/- 0.025 (two binomial
    # standard errors), so anything below 0.90 is undercoverage.
    assert hits / reps > 0.90


@pytest.mark.parametrize(
    "kwargs",
    [
        {"inference": "delta", "interaction": True},
        {"inference": "delta", "mediator_model": "logit"},
    ],
)
def test_interaction_and_binary_mediator_need_robust(df, kwargs):
    with pytest.raises(MethodIncompatibility, match="inference='robust'"):
        sp.mediate(df, "lre78", "treat", "emp75", X, **kwargs)


def test_bootstrap_runs_the_potential_outcome_estimator(df):
    """Since 2026-10-19 the default inference bootstraps the same estimator
    (it used to refuse): point estimates are the robust ones."""
    kw = dict(mediator_model="logit", interaction=True)
    boot = sp.mediate(df, "lre78", "treat", "emp75", X, n_boot=60, seed=1, **kw)
    rob = sp.mediate(df, "lre78", "treat", "emp75", X, inference="robust", **kw)
    assert boot.model_info["inference"] == "bootstrap"
    np.testing.assert_allclose(
        boot.detail["estimate"].to_numpy(),
        rob.detail["estimate"].to_numpy(),
        rtol=1e-12,
    )


def test_continuous_treatment_is_refused(df):
    with pytest.raises(MethodIncompatibility, match="0/1"):
        sp.mediate(df, "lre78", "age", "emp75", ["education"], inference="robust")


def test_logit_needs_a_binary_mediator(df):
    with pytest.raises(MethodIncompatibility, match="0/1 mediator"):
        sp.mediate(
            df,
            "lre78",
            "treat",
            "re75",
            X,
            inference="robust",
            mediator_model="logit",
        )


def test_collinear_covariates_are_refused(df):
    dup = df.assign(age_copy=df["age"])
    with pytest.raises(MethodIncompatibility, match="rank"):
        _fit(dup, covariates=X + ["age_copy"])


def test_unknown_mediator_model_is_refused(df):
    with pytest.raises(MethodIncompatibility, match="mediator_model"):
        _fit(df, mediator_model="poisson")


def test_categorical_covariate_equals_hand_made_dummies(df):
    # `i.g` in Stata, `C(g)` here: one indicator per level but the lowest.
    banded = df.assign(
        band=np.select([df.age < 22, df.age < 28, df.age < 35], [1, 2, 3], 4)
    )
    dummies = pd.get_dummies(banded["band"], prefix="b", drop_first=True).astype(float)
    wide = pd.concat([banded, dummies], axis=1)
    by_term = sp.mediate(
        banded,
        "lre78",
        "treat",
        "emp75",
        ["education", "C(band)"],
        inference="robust",
        interaction=True,
    )
    by_hand = sp.mediate(
        wide,
        "lre78",
        "treat",
        "emp75",
        ["education", "b_2", "b_3", "b_4"],
        inference="robust",
        interaction=True,
    )
    np.testing.assert_allclose(
        by_term.detail["estimate"], by_hand.detail["estimate"], rtol=1e-12
    )
    np.testing.assert_allclose(by_term.detail["se"], by_hand.detail["se"], rtol=1e-12)
    assert "band[2]" in by_term.model_info["outcome_coef"].index


def test_stata_line_runs_through_sp_stata(df):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.stata(
            "mediate(lre78 age education black married)"
            "(emp75 age education black married, logit)(treat), all",
            df,
        )
    detail = res.detail.set_index("effect")
    reference = STATA["logit_interaction"]
    for effect in detail.index:
        est, se = reference[effect]
        assert detail.loc[effect, "estimate"] == pytest.approx(est, rel=RTOL)
        assert detail.loc[effect, "se"] == pytest.approx(se, rel=RTOL)
