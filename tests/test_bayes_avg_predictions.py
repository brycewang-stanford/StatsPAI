"""``sp.avg_predictions`` and its family after Bayesian regressions.

The numbers are summaries of the fit's own posterior draws, so every check
is an identity with those draws.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    n = 200
    d = pd.DataFrame({"x": rng.normal(size=n), "g": np.repeat(np.arange(20), 10)})
    d["f"] = rng.choice(["a", "b"], size=n)
    effect = 0.6 * rng.normal(size=20)[d.g]
    d["y"] = 1 + 0.5 * d.x + 0.8 * (d.f == "b") + effect + rng.normal(size=n)
    d["b"] = (d.y > 1.4).astype(int)
    return d


@pytest.fixture(scope="module")
def normal(d):
    return sp.bayes_regress("y ~ x + C(f)", data=d, draws=500, burnin=200, seed=1)


@pytest.fixture(scope="module")
def mixed(d):
    return sp.bayes_mixed("y ~ x", data=d, group="g", draws=500, burnin=200, seed=1)


def _summary(draws, level=0.95):
    tail = (1 - level) / 2
    return [
        draws.mean(),
        draws.std(ddof=1),
        *np.quantile(draws, [tail, 1 - tail]),
    ]


COLUMNS = ["estimate", "std_error", "conf_low", "conf_high"]


def test_average_prediction_summarises_the_draws(d, normal, mixed) -> None:
    for fit in (normal, mixed):
        row = sp.avg_predictions(fit, newdata=d).iloc[0]
        ref = _summary(fit.posterior_epred(d).mean(axis=1))
        np.testing.assert_allclose(row[COLUMNS].astype(float), ref, rtol=1e-12)


def test_groups_and_level(d, normal) -> None:
    table = sp.avg_predictions(normal, newdata=d, by="f", conf_level=0.8)
    draws = normal.posterior_epred(d)
    for _, row in table.iterrows():
        ref = _summary(draws[:, (d.f == row["f"]).to_numpy()].mean(axis=1), 0.8)
        np.testing.assert_allclose(row[COLUMNS].astype(float), ref, rtol=1e-12)


def test_linear_contrasts_are_the_coefficients(d, normal, mixed) -> None:
    """In a linear model the posterior of a contrast is a coefficient's."""
    table = sp.avg_comparisons(normal, newdata=d).set_index("term")
    b = normal.draws["x"].to_numpy()
    np.testing.assert_allclose(
        table.loc["x", COLUMNS].astype(float), _summary(b), rtol=1e-9
    )
    name = [c for c in normal.draws.columns if "f" in c and "b" in c][0]
    np.testing.assert_allclose(
        table.loc["f", COLUMNS].astype(float),
        _summary(normal.draws[name].to_numpy()),
        rtol=1e-9,
    )
    slope = sp.margins(mixed, data=d).iloc[0]
    ref = _summary(mixed.draws["x"].to_numpy())
    # 1e-8: a central difference with step 1e-4 sd
    np.testing.assert_allclose(
        slope[["dy/dx", "se", "ci_lower", "ci_upper"]].astype(float), ref, rtol=1e-8
    )


def test_binary_outcome_predicts_probabilities(d) -> None:
    fit = sp.bayes_mixed(
        "b ~ x", data=d, group="g", family="binomial", draws=400, burnin=200, seed=1
    )
    table = sp.predictions(fit, newdata=d.head(7))
    ref = fit.posterior_epred(d.head(7)).mean(axis=0)
    np.testing.assert_allclose(table["estimate"], ref, rtol=1e-12)
    assert table["estimate"].between(0, 1).all()


def test_tests_are_missing_and_options_refused(d, normal) -> None:
    table = sp.avg_predictions(normal, newdata=d)
    assert table["p_value"].isna().all()  # no posterior counterpart
    for call in (
        lambda: sp.avg_predictions(normal, newdata=d, conf_level=1.5),
        lambda: sp.avg_predictions(normal, newdata=d, type="pr(0)"),
        lambda: sp.avg_comparisons(normal, variables="nope", newdata=d),
        lambda: sp.margins(normal, data=d, variables=["f"]),
        lambda: sp.margins_at(normal, data=d, at={"x": 1}),
    ):
        with pytest.raises(MethodIncompatibility) as err:
            call()
        assert err.value.recovery_hint
