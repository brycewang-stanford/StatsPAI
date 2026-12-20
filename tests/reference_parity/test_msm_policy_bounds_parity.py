"""``sp.sharp_ope_unobserved``: bounds under the marginal sensitivity model.

Three kinds of evidence.

1. R. The normalised box bound against ``bootsens`` (the code of Zhao, Small
   and Bhattacharya) and the quantile-balancing bound against the ``qb()`` of
   Dorn, Guo and Kallus's replication code, for the policies "always take
   action 0 / 1". A stochastic policy over three actions has no packaged
   reference, so the same programs are solved with ``quantreg`` and ``Rglpk``.
   Generators: ``_fixtures/_generate_msm_policy_bounds.{py,R}``.
2. A population in which the sharp bounds have a closed form.
3. Confounding of exactly the size ``gamma``: the true value is then the sharp
   bound itself, so the bound must reach it (valid) and not pass it (tight).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
REF = json.loads((HERE / "msm_policy_bounds_R.json").read_text(encoding="utf-8"))
SPEC = {
    "hajek": dict(method="hajek"),
    "balanced_linear": dict(covariates=["x1", "x2"]),
    "balanced_constant": dict(),
}


def _bounds(df, gamma, **kw):
    res = sp.sharp_ope_unobserved(
        df,
        actions="a",
        rewards="r",
        logging_prob="e",
        target_prob="pi",
        gamma=gamma,
        **kw,
    )
    return res.lower_bound, res.upper_bound


@pytest.fixture(scope="module")
def binary_log():
    d = pd.read_csv(HERE / "msm_policy_bounds_binary.csv")
    out = d.rename(columns={"Y": "r", "Z": "a", "e": "e1"})
    out["e"] = np.where(out["a"] == 1, out["e1"], 1 - out["e1"])
    return out


@pytest.mark.parametrize("spec", sorted(SPEC))
@pytest.mark.parametrize(
    "cell", REF["binary"], ids=lambda c: f"{c['gamma']}-{c['arm']}"
)
def test_single_action_policy_matches_the_authors_code(binary_log, cell, spec):
    df = binary_log.assign(pi=(binary_log["a"] == cell["arm"]).astype(float))
    np.testing.assert_allclose(
        _bounds(df, cell["gamma"], **SPEC[spec]), cell[spec], rtol=1e-6
    )


@pytest.mark.parametrize("spec", sorted(SPEC))
@pytest.mark.parametrize("cell", REF["multi"], ids=lambda c: str(c["gamma"]))
def test_stochastic_policy_matches_the_programs_solved_in_r(cell, spec):
    df = pd.read_csv(HERE / "msm_policy_bounds_multi.csv")
    np.testing.assert_allclose(
        _bounds(df, cell["gamma"], **SPEC[spec]), cell[spec], rtol=1e-6
    )


# --- closed form ---------------------------------------------------------

P_X = {"a": 0.25, "b": 0.5, "c": 0.25}
E1 = {"a": 0.2, "b": 0.5, "c": 0.6}  # recorded probability of action 1
PI1 = {"a": 0.9, "b": 0.3, "c": 0.6}  # target probability of action 1
MEAN = {("a", 0): 0.0, ("a", 1): 2.0, ("b", 0): 1.0, ("b", 1): -1.0}
MEAN.update({("c", 0): -3.0, ("c", 1): 0.5})
SD = {"a": 0.5, "b": 1.0, "c": 2.0}


def _population(m=4000):
    """Every (x, action) cell holds the normal quantiles at its midpoints."""
    parts = []
    for x, share in P_X.items():
        for a in (0, 1):
            e = E1[x] if a else 1 - E1[x]
            pi = PI1[x] if a else 1 - PI1[x]
            k = int(round(m * share * e))
            r = MEAN[x, a] + SD[x] * norm.ppf((np.arange(k) + 0.5) / k)
            parts.append(pd.DataFrame({"x": x, "a": a, "e": e, "pi": pi, "r": r}))
    return pd.concat(parts, ignore_index=True)


def _closed_form(gamma):
    """Mean of mu plus or minus ``(1 - e) (gamma - 1/gamma) sd phi(z_tau)``."""
    phi = norm.pdf(norm.ppf(gamma / (1 + gamma)))
    value = half = 0.0
    for x, share in P_X.items():
        for a in (0, 1):
            e = E1[x] if a else 1 - E1[x]
            pi = PI1[x] if a else 1 - PI1[x]
            value += share * pi * MEAN[x, a]
            half += share * pi * (1 - e) * (gamma - 1 / gamma) * SD[x] * phi
    return value - half, value + half


@pytest.mark.parametrize("gamma", [1.0, 1.5, 3.0])
def test_sharp_bounds_equal_the_closed_form(gamma):
    """With the quantile saturated in x the balanced bound is the sharp one.

    The 4000 rows are quantile midpoints, not draws, so the only error is
    the discretisation of the normal tails.
    """
    got = _bounds(_population(), gamma, covariates=["x"])
    np.testing.assert_allclose(got, _closed_form(gamma), atol=2e-3)


def test_the_three_methods_are_nested_here():
    df = _population()
    sharp, flat, box, ratio = (
        _bounds(df, 2.0, **kw)
        for kw in (
            dict(covariates=["x"]),
            dict(),
            dict(method="hajek"),
            dict(method="ratio_box"),
        )
    )
    for inner, outer in ((sharp, flat), (flat, box), (box, ratio)):
        assert outer[0] < inner[0] - 1e-3 and inner[1] + 1e-3 < outer[1]


# --- confounding at gamma -----------------------------------------------


def _confounded(rng, n, gamma):
    """A log whose unrecorded variable moves the odds by exactly ``gamma``.

    ``P(A = 1) = 1/2`` whatever ``X``. ``Y(1) - X`` is N(0, 1) among the rows
    with ``A = 1``. Among the others its density is multiplied by ``gamma``
    above the ``gamma / (1 + gamma)`` quantile and divided by ``gamma``
    below it, which integrates to one. By Bayes' rule the odds of ``A = 1``
    given ``Y(1)`` are then ``1 / gamma`` or ``gamma``.
    """
    tau = gamma / (1 + gamma)
    x = rng.normal(size=n)
    a = (rng.random(n) < 0.5).astype(int)
    above = rng.random(n) < np.where(a == 1, 1 - tau, gamma * (1 - tau))
    u = rng.random(n)
    y1 = x + norm.ppf(np.where(above, tau + (1 - tau) * u, tau * u))
    r = np.where(a == 1, y1, 0.0)
    return pd.DataFrame({"x": x, "a": a, "e": 0.5, "pi": 1.0 * a, "r": r}), y1


def test_bound_reaches_the_truth_when_confounding_is_at_gamma():
    """E[Y(1)] = (gamma - 1/gamma) phi(z_tau) / 2 is the sharp upper bound."""
    gamma, n, reps = 2.0, 2000, 60
    truth = 0.5 * (gamma - 1 / gamma) * norm.pdf(norm.ppf(gamma / (1 + gamma)))
    rng = np.random.default_rng(7)
    sharp, box, low, mean_y1 = [], [], [], []
    for _ in range(reps):
        df, y1 = _confounded(rng, n, gamma)
        sharp.append(_bounds(df, gamma, covariates=["x"])[1])
        box.append(_bounds(df, gamma, method="hajek")[1])
        low.append(_bounds(df, 1.5, covariates=["x"])[1])
        mean_y1.append(y1.mean())

    def se(v):
        return np.std(v, ddof=1) / np.sqrt(reps)

    assert abs(np.mean(mean_y1) - truth) < 4 * se(mean_y1)  # the design is right
    assert abs(np.mean(sharp) - truth) < 4 * se(sharp)  # valid and tight
    # the box without balancing is sqrt(Var(X) + 1) = 1.41 times as far out
    assert abs(np.mean(box) - np.sqrt(2) * truth) < 4 * se(box)
    # assuming less confounding than there is misses the truth
    assert np.mean(low) + 4 * se(low) < truth


# --- invariances and refusals ---------------------------------------------


def test_balanced_bounds_follow_the_units_and_origin_of_the_reward(binary_log):
    df = binary_log.assign(pi=(binary_log["a"] == 1).astype(float))
    base = np.array(_bounds(df, 2.0, covariates=["x1", "x2"]))
    moved = df.assign(r=1e6 * df["r"] + 3e6, x1=1e8 * df["x1"])
    got = np.array(_bounds(moved, 2.0, covariates=["x1", "x2"]))
    np.testing.assert_allclose(got, 1e6 * base + 3e6, rtol=1e-9)


def test_a_constant_reward_has_a_known_value(binary_log):
    df = binary_log.assign(pi=0.5, r=1.0)
    for kw in (dict(covariates=["x1"]), dict(method="hajek")):
        np.testing.assert_allclose(_bounds(df, 3.0, **kw), [1.0, 1.0], rtol=1e-12)


def test_too_few_rows_for_the_quantile_is_refused_or_flagged(binary_log):
    df = binary_log.assign(pi=0.5)
    rare = df.copy()
    rare.loc[rare.index[:3], "a"] = 9
    with pytest.raises(sp.exceptions.DataInsufficient, match="'9': 3"):
        _bounds(rare, 2.0, covariates=["x1", "x2"])
    with pytest.warns(sp.AssumptionWarning, match="fewer than 10 rows"):
        _bounds(rare, 2.0)


def test_covariates_are_refused_where_they_would_be_ignored(binary_log):
    df = binary_log.assign(pi=0.5)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="does not use"):
        _bounds(df, 2.0, method="hajek", covariates=["x1"])
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="method must be"):
        _bounds(df, 2.0, method="sharp")
