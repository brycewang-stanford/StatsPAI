"""Margins after ``sp.zip_model``, ``sp.zinb`` and ``sp.hurdle``.

Reference: Stata 18 ``zip`` / ``zinb`` followed by ``margins,
predict()``, and for the hurdle models the joint likelihood written in
``mlexp`` followed by ``margins, expression()`` (official Stata has no
hurdle command). Data and do-file: ``_fixtures/_generate_ldv_margins_data.py``,
``_fixtures/_generate_twopart_margins_Stata.do``.

Precision of the reference. Stata differentiates the prediction
numerically, so ``dydx()`` of a probability carries an error of up to
about 1e-6 in absolute terms.
``test_probability_slopes_equal_the_closed_form`` shows on which side it
is: StatsPAI reproduces the closed-form derivative to 1e-12 in the cells
where the two programs are furthest apart.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "ldv_margins_counts.csv")


@pytest.fixture(scope="module")
def fits(data):
    inflate = ["z", "x", "C(f)"]
    hurdle = "y ~ x + f + C(g) | z + x + f"
    return {
        "zip": sp.zip_model("y ~ x + C(f) + C(g)", data=data, inflate=inflate),
        "zinb": sp.zinb("y ~ x + C(f) + C(g)", data=data, inflate=inflate),
        "hurdle_p": sp.hurdle(hurdle, data=data),
        "hurdle_nb": sp.hurdle(hurdle, data=data, count_model="negbin"),
    }


def _cells():
    text = (FIX / "twopart_margins_Stata.csv").read_text(encoding="utf-8")
    out = {}
    for line in text.splitlines():
        _, model, predict, what, term, est, se = line.split("|")
        if term.startswith("0b.") or float(se) == 0.0:
            continue  # Stata's base level and variables outside an equation
        out.setdefault((model, predict), []).append((what, term, float(est), float(se)))
    return out


CELLS = _cells()


def test_the_reference_covers_every_statistic() -> None:
    assert {m for m, _ in CELLS} == {"zip", "zinb", "hurdle_p", "hurdle_nb"}
    assert sum(len(v) for v in CELLS.values()) == 84


@pytest.mark.parametrize("model,predict", sorted(CELLS))
def test_margins_match_stata(data, fits, model, predict) -> None:
    fit = fits[model]
    level = sp.margins_at(fit, data=data, at={}, predict=predict).iloc[0]
    wanted = [t.split(".")[-1] for w, t, *_ in CELLS[model, predict] if w == "dydx"]
    slopes = sp.margins(fit, data=data, variables=wanted, predict=predict)
    slopes = slopes.set_index("variable")
    numeric = predict.startswith("pr(")
    for what, term, est, se in CELLS[model, predict]:
        if what == "pred":
            # no differentiation in Stata; each program stops its own
            # likelihood search within about 1e-8 of the maximum
            assert level["margin"] == pytest.approx(est, rel=1e-7)
            assert level["se"] == pytest.approx(se, rel=3e-6)
            continue
        row = slopes.loc[term]
        # see the module docstring for the 2e-6
        assert row["dy/dx"] == pytest.approx(est, rel=1e-7, abs=2e-6 * numeric)
        assert row["se"] == pytest.approx(se, rel=5e-6, abs=1e-6 * numeric)


@pytest.mark.parametrize("model", ["zip", "zinb"])
def test_probability_slopes_equal_the_closed_form(data, fits, model) -> None:
    fit = fits[model]
    info = fit.data_info
    k = info["X_count"].shape[1]
    theta = fit.params.to_numpy()
    m = info["X_zero"].shape[1]
    mu = np.exp(info["X_count"] @ theta[:k])
    pi = special.expit(info["X_zero"] @ theta[k : k + m])
    alpha = np.exp(theta[-1]) if model == "zinb" else 0.0

    def pmf(j):
        if model == "zip":
            return stats.poisson.pmf(j, mu)
        return stats.nbinom.pmf(j, 1 / alpha, 1 / (1 + alpha * mu))

    for label, counts in (("pr(2)", [2]), ("pr(1,3)", [1, 2, 3])):
        total = sum(pmf(j) for j in counts)
        # d pmf / d xb = pmf (j - mu) / (1 + alpha mu), alpha = 0 for Poisson
        slope = sum(pmf(j) * (j - mu) for j in counts) / (1 + alpha * mu)
        exact = np.mean(
            (1 - pi) * slope * fit.params["x"]
            - pi * (1 - pi) * fit.params["inflate:x"] * total
        )
        ours = sp.margins(fit, data=data, variables=["x"], predict=label)
        assert ours["dy/dx"].iloc[0] == pytest.approx(exact, abs=1e-12)


def test_predict_standard_errors_are_those_of_predictions(data, fits) -> None:
    """``result.predict(what='confidence')`` and ``sp.predictions`` are two
    routes to one delta method."""
    fit = fits["zinb"]
    table = sp.predictions(fit, data, type="pr(2)")
    bound = fit.predict(what="confidence", of="pr(2)")
    np.testing.assert_allclose(bound["yhat"], table["estimate"], rtol=1e-12)
    np.testing.assert_allclose(bound["se"], table["std_error"], rtol=1e-9)
