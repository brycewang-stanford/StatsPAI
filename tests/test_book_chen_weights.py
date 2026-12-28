"""Frequency weights are the row-expanded fit (Chen Qiang, chapter 11).

The Titanic table has 24 rows, one per cell of child x female x class x
survive, with a count of passengers in each. Stata's ``[fweight=freq]``
gives the fit on the 2,201 passengers; so must ``weights_as='frequency'``:

* ``sp.logit`` / ``sp.probit`` / ``sp.cloglog`` with a robust variance used
  the sampling-weight meat (1.41 against Stata's 0.277 for ``child``) and
  reported the 24 rows as ``nobs``;
* ``sp.regress`` refused the reading.

The reference in every test is the same estimator on the expanded rows,
which is the definition of a frequency weight. Tolerance 1e-9 relative:
the two fits sum the same terms in a different order (24 weighted rows
against a few hundred repeated ones) and a Newton solve sits in between.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

RTOL = 1e-9
FORMULA = "survive ~ child + female + class1 + class2"


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    """A frequency table shaped like the Titanic one: 24 cells, 0/1 columns."""
    rng = np.random.default_rng(20261203)
    cells = [
        (child, female, klass, survive)
        for child in (0, 1)
        for female in (0, 1)
        for klass in (1, 2, 3)
        for survive in (0, 1)
    ]
    df = pd.DataFrame(cells, columns=["child", "female", "klass", "survive"])
    df["class1"] = (df["klass"] == 1).astype(int)
    df["class2"] = (df["klass"] == 2).astype(int)
    # every cell occupied, more survivors among women and first class
    base = 6 + 10 * (df["survive"] == df["female"]) + 4 * df["class1"] * df["survive"]
    df["freq"] = (base + rng.integers(0, 9, size=len(df))).astype(int)
    df["deck"] = np.arange(len(df)) % 6  # a cluster variable across cells
    # an overdispersed count and a positive outcome, for the GLM families
    more = np.random.default_rng(20261204)
    df["cnt"] = more.negative_binomial(2, 0.3, size=len(df)) + 3 * df["female"]
    df["amount"] = np.exp(0.3 * df["female"] + more.normal(scale=0.4, size=len(df)))
    return df


@pytest.fixture(scope="module")
def expanded(table: pd.DataFrame) -> pd.DataFrame:
    return table.loc[table.index.repeat(table["freq"])].reset_index(drop=True)


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def _assert_same_fit(weighted, reference) -> None:
    np.testing.assert_allclose(
        weighted.params.to_numpy(), reference.params.to_numpy(), rtol=RTOL
    )
    np.testing.assert_allclose(
        weighted.std_errors.to_numpy(), reference.std_errors.to_numpy(), rtol=RTOL
    )
    assert weighted.nobs == reference.nobs
    assert weighted.data_info["df_resid"] == reference.data_info["df_resid"]


VARIANCES = [
    {},
    {"robust": "robust"},
    {"robust": "hc0"},
    {"robust": "hc1"},
    {"cluster": "deck"},
]


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog"])
@pytest.mark.parametrize("variance", VARIANCES, ids=lambda v: str(v) or "classical")
def test_binary_frequency_weights_are_the_expanded_fit(table, expanded, link, variance):
    fit = getattr(sp, link)
    weighted = _quiet(
        fit, FORMULA, data=table, weights="freq", weights_as="frequency", **variance
    )
    reference = _quiet(fit, FORMULA, data=expanded, **variance)
    _assert_same_fit(weighted, reference)
    assert weighted.nobs == int(table["freq"].sum())
    assert weighted.model_info["n_rows"] == len(table)
    # N enters the BIC; the AIC does not depend on it
    for key in ("aic", "bic", "ll"):
        assert weighted.model_info[key] == pytest.approx(
            reference.model_info[key], rel=RTOL
        )
    if "cluster" in variance:
        assert weighted.model_info["n_clusters"] == reference.model_info["n_clusters"]


def test_logit_frequency_robust_is_not_the_sampling_sandwich(table, expanded):
    """The two readings differ by construction: sum w s s' against sum w^2 s s'.

    With every weight equal to ``c`` the sampling-weight sandwich is the
    unweighted one, and the frequency one is that divided by ``c`` (up to
    the N/(N-1) factors), which pins which meat each reading uses.
    """
    c = 4
    flat = expanded.assign(w=c)
    unweighted = _quiet(sp.logit, FORMULA, data=flat, robust="hc0")
    freq = _quiet(
        sp.logit, FORMULA, data=flat, weights="w", weights_as="frequency", robust="hc0"
    )
    samp = _quiet(
        sp.logit, FORMULA, data=flat, weights="w", weights_as="sampling", robust="hc0"
    )
    np.testing.assert_allclose(
        samp.std_errors.to_numpy(), unweighted.std_errors.to_numpy(), rtol=RTOL
    )
    np.testing.assert_allclose(
        freq.std_errors.to_numpy() * np.sqrt(c),
        unweighted.std_errors.to_numpy(),
        rtol=RTOL,
    )
    assert freq.nobs == c * len(flat) and samp.nobs == len(flat)


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_binary_zero_frequency_rows_are_out_of_the_sample(table, expanded, link):
    """A cell nobody is in adds nothing, a cluster made of such cells neither."""
    fit = getattr(sp, link)
    empty = table.iloc[[0, 5]].assign(freq=0, deck=99)
    padded = pd.concat([table, empty], ignore_index=True)
    for variance in ({"robust": "robust"}, {"cluster": "deck"}):
        weighted = _quiet(
            fit,
            FORMULA,
            data=padded,
            weights="freq",
            weights_as="frequency",
            **variance,
        )
        reference = _quiet(fit, FORMULA, data=expanded, **variance)
        _assert_same_fit(weighted, reference)
    assert weighted.model_info["n_clusters"] == 6


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_binary_other_readings_keep_the_row_count(table, link):
    """Only declared whole-number frequencies change N.

    Undeclared and sampling weights keep the rows; so do fractional
    weights declared as 'frequency', which are importance weights (Stata
    ``[iw=]`` reports the row count and the weighted-score sandwich, the
    same numbers as ``robust='robust'`` without a declaration).
    """
    fit = getattr(sp, link)
    n = len(table)
    assert _quiet(fit, FORMULA, data=table, weights="freq").nobs == n
    sampling = _quiet(fit, FORMULA, data=table, weights="freq", weights_as="sampling")
    assert sampling.nobs == n and "n_rows" not in sampling.model_info
    frac = table.assign(w=table["freq"] + 0.5)
    declared = _quiet(
        fit, FORMULA, data=frac, weights="w", weights_as="frequency", robust="robust"
    )
    plain = _quiet(fit, FORMULA, data=frac, weights="w", robust="robust")
    assert declared.nobs == n and "n_rows" not in declared.model_info
    assert (
        declared.std_errors.to_numpy().tolist() == plain.std_errors.to_numpy().tolist()
    )


REGRESS_VARIANCES = VARIANCES + [
    {"robust": "hc2"},
    {"robust": "hc3"},
    {"cluster": ["deck", "klass"]},
]


@pytest.mark.parametrize(
    "variance", REGRESS_VARIANCES, ids=lambda v: str(v) or "classical"
)
def test_regress_frequency_weights_are_the_expanded_fit(table, expanded, variance):
    weighted = _quiet(
        sp.regress,
        FORMULA,
        data=table,
        weights="freq",
        weights_as="frequency",
        **variance,
    )
    reference = _quiet(sp.regress, FORMULA, data=expanded, **variance)
    _assert_same_fit(weighted, reference)
    n_obs = int(table["freq"].sum())
    assert weighted.nobs == n_obs
    assert weighted.data_info["df_resid"] == n_obs - len(weighted.params)
    assert weighted.model_info["n_rows"] == len(table)
    assert weighted.model_info["weights_as"] == "frequency"
    for key in ("R-squared", "Adj. R-squared", "F-statistic", "AIC", "BIC"):
        assert weighted.diagnostics[key] == pytest.approx(
            reference.diagnostics[key], rel=RTOL, nan_ok=True
        )
    # Four slopes and three clusters in the smaller dimension: no overall F,
    # as in Stata (regress, vce(cluster deck klass) prints a missing F)
    lost = isinstance(variance.get("cluster"), list)
    assert np.isnan(weighted.diagnostics["F-statistic"]) == lost


def test_regress_frequency_classical_variance_is_wls_with_sum_w_df(table):
    """Closed form: (X'WX)^-1 * sum(w e^2) / (sum(w) - k)."""
    res = _quiet(
        sp.regress, FORMULA, data=table, weights="freq", weights_as="frequency"
    )
    X = np.column_stack(
        [np.ones(len(table))]
        + [table[c].to_numpy(float) for c in ("child", "female", "class1", "class2")]
    )
    y = table["survive"].to_numpy(float)
    w = table["freq"].to_numpy(float)
    bread = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = bread @ (X.T @ (w * y))
    resid = y - X @ beta
    sigma2 = float(w @ resid**2) / (w.sum() - X.shape[1])
    np.testing.assert_allclose(res.params.to_numpy(), beta, rtol=RTOL)
    np.testing.assert_allclose(
        res.std_errors.to_numpy(), np.sqrt(np.diag(sigma2 * bread)), rtol=RTOL
    )


def test_regress_frequency_accepts_an_array_and_maps_back_to_rows(table, expanded):
    res = _quiet(
        sp.regress,
        FORMULA,
        data=table,
        weights=table["freq"].to_numpy(),
        weights_as="frequency",
        robust="robust",
    )
    reference = _quiet(sp.regress, FORMULA, data=expanded, robust="robust")
    _assert_same_fit(res, reference)
    source = res.data_info["frequency_source_index"]
    assert len(source) == res.nobs == len(res.data_info["residuals"])
    counts = pd.Series(np.asarray(source)).value_counts().sort_index()
    assert counts.to_numpy().tolist() == table["freq"].tolist()


def test_regress_zero_frequency_rows_are_out_of_the_sample(table, expanded):
    empty = table.iloc[[0, 5]].assign(freq=0, survive=[40.0, -40.0])
    padded = pd.concat([table, empty], ignore_index=True)
    weighted = _quiet(
        sp.regress,
        FORMULA,
        data=padded,
        weights="freq",
        weights_as="frequency",
        robust="hc3",
    )
    reference = _quiet(sp.regress, FORMULA, data=expanded, robust="hc3")
    _assert_same_fit(weighted, reference)
    assert weighted.model_info["n_rows"] == len(table)


@pytest.mark.parametrize(
    "bad, exc",
    [
        (lambda f: f + 0.5, MethodIncompatibility),  # fractional
        (lambda f: np.where(np.arange(len(f)) == 3, -1, f), MethodIncompatibility),
        (lambda f: f * 0, DataInsufficient),
    ],
    ids=["fractional", "negative", "all-zero"],
)
def test_regress_refuses_weights_that_are_not_counts(table, bad, exc):
    w = np.asarray(bad(table["freq"].to_numpy(float)), dtype=float)
    with pytest.raises(exc) as err:
        _quiet(sp.regress, FORMULA, data=table, weights=w, weights_as="frequency")
    assert err.value.recovery_hint


@pytest.mark.parametrize("form", ["column", "array"])
def test_regress_drops_a_row_with_a_missing_count(table, form):
    """A row without a count is out of the sample, as under Stata's [fw=]."""
    gap = table.assign(freq=table["freq"].astype(float))
    gap.loc[gap.index[3], "freq"] = np.nan
    w = "freq" if form == "column" else gap["freq"].to_numpy()
    with pytest.warns(UserWarning, match="missing"):
        got = sp.regress(FORMULA, data=gap, weights=w, weights_as="frequency")
    kept = gap.dropna(subset=["freq"])
    want = _quiet(
        sp.regress, FORMULA, data=kept, weights="freq", weights_as="frequency"
    )
    _assert_same_fit(got, want)


@pytest.mark.parametrize(
    "variance",
    [{"robust": "hac"}, {"robust": "newey", "hac_lags": 1}, {"robust": "ewc"}],
    ids=["hac", "newey", "ewc"],
)
def test_regress_frequency_refuses_serial_correlation_variances(table, variance):
    """Copies of a row have no time order."""
    with pytest.raises(MethodIncompatibility, match="HAC or EWC"):
        _quiet(
            sp.regress,
            FORMULA,
            data=table,
            weights="freq",
            weights_as="frequency",
            **variance,
        )


def test_regress_analytic_weights_keep_the_row_count(table):
    """The other readings are untouched: N is the number of rows."""
    for kw in ({}, {"weights_as": "analytic"}, {"weights_as": "sampling"}):
        res = _quiet(sp.regress, FORMULA, data=table, weights="freq", **kw)
        assert res.nobs == len(table)
        assert "n_rows" not in res.model_info


# --- sp.glm / sp.poisson / sp.nbreg: the same contract as the logit family ---

COUNT_RHS = "child + female + class1"
GLM_FITS = {
    "glm-binomial": lambda d, **k: sp.glm(FORMULA, d, family="binomial", **k),
    "glm-binomial-probit": lambda d, **k: sp.glm(
        FORMULA, d, family="binomial", link="probit", **k
    ),
    "glm-poisson": lambda d, **k: sp.glm(
        f"cnt ~ {COUNT_RHS}", d, family="poisson", **k
    ),
    # a family with an estimated dispersion: its scale divides by sum(w) - k
    "glm-gamma": lambda d, **k: sp.glm(
        f"amount ~ {COUNT_RHS}", d, family="gamma", link="log", **k
    ),
    "poisson": lambda d, **k: sp.poisson(f"cnt ~ {COUNT_RHS}", d, **k),
    "nbreg": lambda d, **k: sp.nbreg(f"cnt ~ {COUNT_RHS}", d, **k),
}
# glm fits on a non-canonical link stop at the IRLS tolerance, which leaves
# the two fits ~1e-10 apart; 1e-8 is still far below any reading difference
GLM_RTOL = 1e-8


def _bic(res) -> float:
    return float(res.model_info.get("bic", res.diagnostics.get("BIC")))


def _assert_same_glm_fit(weighted, reference) -> None:
    np.testing.assert_allclose(
        weighted.params.to_numpy(), reference.params.to_numpy(), rtol=GLM_RTOL
    )
    np.testing.assert_allclose(
        weighted.std_errors.to_numpy(), reference.std_errors.to_numpy(), rtol=GLM_RTOL
    )
    assert weighted.nobs == reference.nobs
    assert weighted.data_info["df_resid"] == reference.data_info["df_resid"]
    assert _bic(weighted) == pytest.approx(_bic(reference), rel=GLM_RTOL)


@pytest.mark.parametrize("name", sorted(GLM_FITS))
@pytest.mark.parametrize("variance", VARIANCES, ids=lambda v: str(v) or "classical")
def test_glm_and_count_frequency_weights_are_the_expanded_fit(
    table, expanded, name, variance
):
    fit = GLM_FITS[name]
    weighted = _quiet(fit, table, weights="freq", weights_as="frequency", **variance)
    reference = _quiet(fit, expanded, **variance)
    _assert_same_glm_fit(weighted, reference)
    assert weighted.nobs == int(table["freq"].sum())
    assert weighted.model_info["n_rows"] == len(table)
    if "cluster" in variance:
        assert weighted.model_info.get("n_clusters", 6) == 6


@pytest.mark.parametrize("name", ["glm-binomial", "glm-poisson", "glm-gamma"])
@pytest.mark.parametrize("kind", ["hc2", "hc3"])
def test_glm_frequency_leverage_corrections_use_one_copy(table, expanded, name, kind):
    """HC2 / HC3: the leverage of an observation is that of one copy, h / w."""
    fit = GLM_FITS[name]
    weighted = _quiet(fit, table, weights="freq", weights_as="frequency", robust=kind)
    _assert_same_glm_fit(weighted, _quiet(fit, expanded, robust=kind))


@pytest.mark.parametrize("name", sorted(GLM_FITS))
def test_glm_and_count_zero_frequency_rows_are_out_of_the_sample(table, expanded, name):
    fit = GLM_FITS[name]
    empty = table.iloc[[0, 5]].assign(freq=0, deck=99)
    padded = pd.concat([table, empty], ignore_index=True)
    for variance in ({"robust": "robust"}, {"cluster": "deck"}):
        weighted = _quiet(
            fit, padded, weights="freq", weights_as="frequency", **variance
        )
        _assert_same_glm_fit(weighted, _quiet(fit, expanded, **variance))


@pytest.mark.parametrize("name", sorted(GLM_FITS))
def test_glm_and_count_other_readings_are_unchanged(table, name):
    """Undeclared, sampling and fractional weights keep the row count; a
    fractional 'frequency' declaration gives the undeclared numbers."""
    fit = GLM_FITS[name]
    n = len(table)
    assert _quiet(fit, table, weights="freq").nobs == n
    sampling = _quiet(fit, table, weights="freq", weights_as="sampling")
    assert sampling.nobs == n and "n_rows" not in sampling.model_info
    frac = table.assign(w=table["freq"] + 0.5)
    declared = _quiet(fit, frac, weights="w", weights_as="frequency", robust="robust")
    plain = _quiet(fit, frac, weights="w", robust="robust")
    assert declared.nobs == n and "n_rows" not in declared.model_info
    assert (
        declared.std_errors.to_numpy().tolist() == plain.std_errors.to_numpy().tolist()
    )
    assert _bic(declared) == _bic(plain)


def test_glm_frequency_refuses_a_hac_variance(table):
    with pytest.raises(MethodIncompatibility, match="frequency weights"):
        _quiet(
            sp.glm,
            FORMULA,
            table,
            family="binomial",
            weights="freq",
            weights_as="frequency",
            robust="hac",
        )


@pytest.mark.parametrize(
    "line, tool",
    [
        ("regress survive child female [fweight=freq], vce(robust)", "regress"),
        ("logit survive child female [fw=freq], vce(robust)", "logit"),
        ("probit survive child female [fw=freq]", "probit"),
        ("glm survive child female [fw=freq], family(binomial)", "glm"),
        ("poisson cnt child female [fw=freq], vce(robust)", "poisson"),
    ],
)
def test_stata_fweight_translates_to_the_frequency_reading(table, expanded, line, tool):
    """``[fw=]`` becomes ``weights_as='frequency'`` and runs as the expanded fit."""
    tr = sp.from_stata(line)
    assert tr["ok"] and tr["tool"] == tool
    assert tr["arguments"]["weights"] == "freq"
    assert tr["arguments"]["weights_as"] == "frequency"
    fit = getattr(sp, tool)
    weighted = _quiet(fit, data=table, **tr["arguments"])
    plain = {
        k: v for k, v in tr["arguments"].items() if k not in ("weights", "weights_as")
    }
    _assert_same_glm_fit(weighted, _quiet(fit, data=expanded, **plain))


@pytest.mark.parametrize(
    "line",
    ["glm survive child [fw=freq]", "xtreg survive child [fw=freq], fe"],
    ids=["glm-gaussian", "xtreg"],
)
def test_stata_fweight_without_a_frequency_reading_is_still_refused(line):
    tr = sp.from_stata(line)
    assert tr["ok"] is False and "index.repeat" in tr["error"]
