"""``sp.qte(parity='stata', se='ivqte')`` against Stata ``ivqte, variance``.

Reference: ``_fixtures/_generate_ivqte_variance_Stata.do`` (Stata 18 MP, ivqte
2.1.15). The formula adds the propensity-score term that Firpo (2007)
subtracts, so these standard errors are for comparison only; see the
docstring of ``sp.qte``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.qte._firpo import firpo_ivqte_se, firpo_quantiles, logit_pscore

FIX = Path(__file__).parent / "_fixtures"
TAUS = [0.1, 0.25, 0.5, 0.75, 0.9]


@pytest.fixture(scope="module")
def data():
    df = pd.read_csv(FIX / "ivqte_weights.csv")
    y = df["y"]
    return df.assign(
        raw=y,
        grid=np.floor(y * 256 + 0.5) / 256,
        ties=np.floor(y * 4 + 0.5) / 4,
        tails=np.floor(y**3 * 64 + 0.5) / 64,
    )


@pytest.fixture(scope="module")
def reference():
    return pd.read_csv(FIX / "ivqte_variance_Stata.csv")


def pick(reference, outcome, trim):
    rows = reference["outcome"].eq(outcome) & np.isclose(reference["trim"], trim)
    assert rows.sum() == len(TAUS)
    return reference[rows]


def fit(data, outcome, trim, **kwargs):
    options = dict(parity="stata", se="ivqte", controls=["x", "b"])
    options.update(kwargs)
    return sp.qte(
        data,
        y=outcome,
        treatment="dd",
        quantiles=TAUS,
        method="firpo_qte",
        trim=trim,
        **options,
    )


@pytest.mark.filterwarnings("ignore:sp.qte")
@pytest.mark.parametrize(
    "outcome, trim", [("grid", 0.05), ("grid", 0.1), ("ties", 0.1), ("tails", 0.05)]
)
def test_standard_errors_are_ivqte(data, reference, outcome, trim):
    # the cases where ivqte's rounding does not matter; all 16 are below
    ref = pick(reference, outcome, trim)
    res = fit(data, outcome, trim)
    np.testing.assert_allclose(res.effects, ref["estimate"], rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(res.se, ref["se"], rtol=1e-6)
    half = 1.959963984540054 * ref["se"]
    np.testing.assert_allclose(res.ci_lower, ref["estimate"] - half, rtol=1e-6)
    np.testing.assert_allclose(res.ci_upper, ref["estimate"] + half, rtol=1e-6)


@pytest.mark.filterwarnings("ignore:sp.qte")
@pytest.mark.parametrize("trim", [0, 0.001, 0.05, 0.1])
@pytest.mark.parametrize("outcome", ["grid", "ties", "tails", "raw"])
def test_every_case_with_the_rounding_of_ivqte(data, reference, outcome, trim):
    """ivqte holds the score as a float and rounds the quantile of an arm.

    The first costs 1e-6 where the score is close to one. The second decides
    whether the observation at the quantile counts as below it: moving our
    quantile down by 1e-9 leaves it out. With a float score, every standard
    error of ivqte is one of the four that result.
    """
    ref = pick(reference, outcome, trim)
    p = logit_pscore(data[["x", "b"]].to_numpy(), data["dd"].to_numpy(), trim=None)
    keep = (p >= trim) & (p <= 1 - trim)
    rows, p = data[keep], p[keep]
    y, d = rows[outcome].to_numpy(), rows["dd"].to_numpy()
    q1, q0 = firpo_quantiles(y, d, p, np.array(TAUS), equalize=True)
    np.testing.assert_allclose(q1 - q0, ref["estimate"], rtol=1e-6, atol=1e-12)
    x = rows[["x", "b"]].to_numpy()
    single = p.astype(np.float32).astype(float)
    choices = np.array(
        [
            firpo_ivqte_se(y, d, x, single, np.array(TAUS), q1 - a, q0 - b)
            for a in (0.0, 1e-9)
            for b in (0.0, 1e-9)
        ]
    )
    stata = ref["se"].to_numpy()
    nearest = np.abs(choices / stata - 1.0).argmin(axis=0)
    np.testing.assert_allclose(choices[nearest, range(len(TAUS))], stata, rtol=1e-7)


@pytest.mark.filterwarnings("ignore:sp.qte")
def test_larger_than_the_efficient_standard_error(data):
    stata = fit(data, "grid", 0.05).se
    ours = fit(data, "grid", 0.05, se="analytic").se
    assert np.all(stata > ours)


@pytest.mark.parametrize("change", [{"parity": None}, {"controls": None}])
def test_refused_without_the_ivqte_estimator(data, change):
    with pytest.raises(MethodIncompatibility, match="se='ivqte'"):
        fit(data, "grid", 0.05, **change)


def test_unknown_choice(data):
    with pytest.raises(ValueError, match="'ivqte'"):
        fit(data, "grid", 0.05, se="hac")
