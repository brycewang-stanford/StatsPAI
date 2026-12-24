"""Cross-language parity: ``sp.etregress`` against Stata's ``etregress``.

Fixture: ``_fixtures/_generate_etregress_stata.do`` (Stata 18, official
``etregress``; nothing to install). It generates the data in Stata and
exports it at ``%21.16e``, so both sides read the same bytes.

Evidence structure, which is deliberately in three layers so that a
formula and an optimiser are never confused:

1. **``twostep`` is exact** (~5e-9 on every coefficient *and* every
   standard error). Nothing here is approximate.

2. **The MLE's likelihood, score and observed information are exact.**
   Evaluated at *Stata's own* reported parameter vector, our Hessian
   reproduces Stata's standard errors to ~1e-10
   (``test_oim_at_stata_theta_matches_stata_standard_errors``). That is
   the assertion that pins the formula, and it is independent of any
   optimiser.

3. **The maximum itself agrees** to 1e-8 once Stata is told to converge
   (``nrtolerance(1e-14)`` in the generator). At its default rule Stata
   stopped 2e-5 short of the maximum, with a gradient 300 times ours.

Two regression guards matter as much as the parity itself, because both
defects this file was written to close were *silent*:

* ``method='mle'`` used to run the two-step and label it MLE. The two
  estimators are numerically distinct, so the test asserts they differ.
* ``robust=`` and ``cluster=`` were accepted and never used. The test
  asserts each changes the standard errors.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
KW = dict(
    y="wage",
    x=["experience", "education"],
    treatment="union",
    z=["father_union", "region"],
)


@pytest.fixture(scope="module")
def sjson():
    path = _FIX / "etregress_stata.json"
    if not path.exists():  # pragma: no cover
        pytest.skip("run _generate_etregress_stata.do first")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    path = _FIX / "etregress_data.csv"
    if not path.exists():  # pragma: no cover
        pytest.skip("run _generate_etregress_stata.do first")
    return pd.read_csv(path)


def _fit(data, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.etregress(data, **KW, **kw)


# ── 1. two-step: exact ─────────────────────────────────────────────────────

TWOSTEP_COEFS = [
    ("Intercept", "cons"),
    ("experience", "experience"),
    ("education", "education"),
    ("union", "treat"),
    ("hazard:lambda", "hazard"),
]


@pytest.mark.parametrize("name,key", TWOSTEP_COEFS)
def test_twostep_coefficients_match_stata(sjson, data, name, key):
    res = _fit(data, method="twostep")
    assert float(res.params[name]) == pytest.approx(sjson["twostep"][key], rel=1e-6)


@pytest.mark.parametrize(
    "name,key",
    [
        ("Intercept", "se_cons"),
        ("experience", "se_experience"),
        ("union", "se_treat"),
        ("hazard:lambda", "se_hazard"),
    ],
)
def test_twostep_standard_errors_match_stata(sjson, data, name, key):
    """The corrected covariance, not the OLS one.

    ``sp.etregress`` reported the naive OLS standard errors of the
    hazard-augmented regression, which ignore that the hazard is itself
    estimated. On this design they are ~11% too small — anti-conservative,
    the direction that manufactures significance.
    """
    res = _fit(data, method="twostep")
    assert float(res.std_errors[name]) == pytest.approx(sjson["twostep"][key], rel=1e-6)


def test_twostep_uncorrected_ols_se_would_be_visibly_wrong(sjson, data):
    """Quantifies what the correction is worth, so a silent removal fails."""
    res = _fit(data, method="twostep")
    n = len(data)
    hazard = None
    # Rebuild the naive OLS standard error of the same augmented design.
    W = np.column_stack(
        [
            np.ones(n),
            data[["experience", "education"]].to_numpy(float),
            data["union"].to_numpy(float),
        ]
    )
    from scipy import stats as _st

    from statspai.regression.selection import _probit_coefficients

    Z = np.column_stack([np.ones(n), data[["father_union", "region"]].to_numpy(float)])
    gamma = _probit_coefficients(Z, data["union"].to_numpy(float))
    zg = Z @ gamma
    hazard = np.where(
        data["union"].to_numpy(float) == 1,
        np.exp(_st.norm.logpdf(zg) - _st.norm.logcdf(zg)),
        -np.exp(_st.norm.logpdf(zg) - _st.norm.logcdf(-zg)),
    )
    Wa = np.column_stack([W, hazard])
    beta = np.linalg.lstsq(Wa, data["wage"].to_numpy(float), rcond=None)[0]
    resid = data["wage"].to_numpy(float) - Wa @ beta
    s2 = resid @ resid / (n - Wa.shape[1])
    naive = np.sqrt(np.diag(s2 * np.linalg.inv(Wa.T @ Wa)))[3]
    assert float(res.std_errors["union"]) == pytest.approx(
        sjson["twostep"]["se_treat"], rel=1e-6
    )
    assert (
        abs(naive - sjson["twostep"]["se_treat"]) / sjson["twostep"]["se_treat"] > 0.05
    )


# ── 2. the MLE formula, pinned independently of the optimiser ─────────────


def test_oim_at_stata_theta_matches_stata_standard_errors(sjson, data):
    """Likelihood + score + observed information, evaluated at Stata's theta.

    This is the assertion that pins the *formula*. It cannot be satisfied
    by an estimator that merely lands nearby: the Hessian is differenced
    from the analytic score at a parameter vector StatsPAI never chose.
    """
    from statspai.regression.selection import _etregress_hessian

    ref = sjson["mle"]
    n = len(data)
    yv = data["wage"].to_numpy(float)
    D = data["union"].to_numpy(float)
    W = np.column_stack(
        [np.ones(n), data[["experience", "education"]].to_numpy(float), D]
    )
    Z = np.column_stack([np.ones(n), data[["father_union", "region"]].to_numpy(float)])
    theta = np.array(
        [
            ref["cons"],
            ref["experience"],
            ref["education"],
            ref["treat"],
            ref["sel_cons"],
            ref["sel_father_union"],
            ref["sel_region"],
            ref["athrho"],
            ref["lnsigma"],
        ]
    )
    se = np.sqrt(np.diag(np.linalg.inv(_etregress_hessian(theta, yv, W, Z, D))))
    for idx, key in (
        (0, "se_cons"),
        (1, "se_experience"),
        (2, "se_education"),
        (3, "se_treat"),
    ):
        assert se[idx] == pytest.approx(ref[key], rel=1e-8)
    assert se[5] == pytest.approx(ref["se_sel_father_union"], rel=1e-8)


def test_both_optima_are_stationary(sjson, data):
    """Both optima are stationary points of the likelihood written out here,
    at the same height."""
    from statspai.regression.selection import _etregress_scores

    ref = sjson["mle"]
    n = len(data)
    yv = data["wage"].to_numpy(float)
    D = data["union"].to_numpy(float)
    W = np.column_stack(
        [np.ones(n), data[["experience", "education"]].to_numpy(float), D]
    )
    Z = np.column_stack([np.ones(n), data[["father_union", "region"]].to_numpy(float)])
    theta_stata = np.array(
        [
            ref["cons"],
            ref["experience"],
            ref["education"],
            ref["treat"],
            ref["sel_cons"],
            ref["sel_father_union"],
            ref["sel_region"],
            ref["athrho"],
            ref["lnsigma"],
        ]
    )
    ll_stata, score_stata = _etregress_scores(theta_stata, yv, W, Z, D)
    res = _fit(data, method="mle")
    ours = res.params.to_numpy(float)
    ll_ours, score_ours = _etregress_scores(ours, yv, W, Z, D)

    assert ll_ours >= ll_stata - 1e-12 * abs(ll_stata)
    assert np.max(np.abs(score_ours.sum(0))) < 1e-4
    assert np.max(np.abs(score_stata.sum(0))) < 1e-4
    assert ll_ours == pytest.approx(ref["ll"], rel=1e-10)


@pytest.mark.parametrize(
    "name,key",
    [
        ("Intercept", "cons"),
        ("experience", "experience"),
        ("education", "education"),
        ("union", "treat"),
        ("union:father_union", "sel_father_union"),
        ("union:region", "sel_region"),
    ],
)
def test_mle_coefficients_match_stata(sjson, data, name, key):
    res = _fit(data, method="mle")
    assert float(res.params[name]) == pytest.approx(sjson["mle"][key], rel=1e-6)


@pytest.mark.parametrize(
    "name,key",
    [
        ("Intercept", "se_cons"),
        ("experience", "se_experience"),
        ("union", "se_treat"),
        ("union:father_union", "se_sel_father_union"),
    ],
)
def test_mle_standard_errors_match_stata(sjson, data, name, key):
    res = _fit(data, method="mle")
    assert float(res.std_errors[name]) == pytest.approx(sjson["mle"][key], rel=1e-6)


def test_mle_rho_sigma_lambda_match_stata(sjson, data):
    res = _fit(data, method="mle")
    ref = sjson["mle"]
    assert res.diagnostics["rho"] == pytest.approx(ref["rho"], rel=1e-6)
    assert res.diagnostics["sigma"] == pytest.approx(ref["sigma"], rel=1e-6)
    assert res.diagnostics["lambda"] == pytest.approx(ref["lambda"], rel=1e-6)


# ── 3. robust and cluster: arguments that used to be ignored ──────────────


@pytest.mark.parametrize(
    "name,key",
    [
        ("Intercept", "se_cons"),
        ("experience", "se_experience"),
        ("union", "se_treat"),
        ("union:father_union", "se_sel_father_union"),
    ],
)
def test_mle_robust_standard_errors_match_stata(sjson, data, name, key):
    res = _fit(data, method="mle", robust="robust")
    assert float(res.std_errors[name]) == pytest.approx(
        sjson["mle_robust"][key], rel=1e-6
    )


@pytest.mark.parametrize(
    "name,key",
    [
        ("Intercept", "se_cons"),
        ("experience", "se_experience"),
        ("union", "se_treat"),
        ("union:father_union", "se_sel_father_union"),
    ],
)
def test_mle_cluster_standard_errors_match_stata(sjson, data, name, key):
    res = _fit(data, method="mle", robust="cluster", cluster="clust")
    assert float(res.std_errors[name]) == pytest.approx(
        sjson["mle_cluster"][key], rel=1e-6
    )


# ── 4. regression guards for the two silent defects ──────────────────────


def test_mle_and_twostep_are_different_estimators(data):
    """``method='mle'`` used to be a verbatim copy of the two-step branch.

    On this design the difference in the treatment effect is ~2%; on the
    first fixture it was 10.7%. Either way, byte-identical output from the
    two methods is the signature of the defect.
    """
    mle = _fit(data, method="mle")
    ts = _fit(data, method="twostep")
    assert float(mle.params["union"]) != pytest.approx(
        float(ts.params["union"]), rel=1e-8
    )
    assert float(mle.std_errors["union"]) != pytest.approx(
        float(ts.std_errors["union"]), rel=1e-8
    )


def test_robust_and_cluster_actually_change_the_variance(data):
    """Both arguments were accepted and then never referenced again."""
    plain = _fit(data, method="mle")
    rob = _fit(data, method="mle", robust="robust")
    clu = _fit(data, method="mle", robust="cluster", cluster="clust")
    se_p = float(plain.std_errors["union"])
    assert float(rob.std_errors["union"]) != pytest.approx(se_p, rel=1e-6)
    assert float(clu.std_errors["union"]) != pytest.approx(se_p, rel=1e-6)
    assert float(clu.std_errors["union"]) != pytest.approx(
        float(rob.std_errors["union"]), rel=1e-6
    )


def test_cluster_without_column_is_refused(data):
    with pytest.raises(ValueError, match="requires cluster"):
        _fit(data, method="mle", robust="cluster")


def test_unknown_method_is_refused(data):
    with pytest.raises(ValueError, match="method must be"):
        _fit(data, method="gmm")
