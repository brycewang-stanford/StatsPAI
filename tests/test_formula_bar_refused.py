"""A ``| fe`` block is refused by every estimator that cannot absorb it.

Until 1.48 two routes let the block pass without a word.

* ``create_design_matrices`` checked for it only when patsy failed. On
  integer or boolean columns patsy evaluates ``d | g`` as a bitwise OR, so
  ``sp.regress("y ~ d | g")`` fitted one meaningless column.
* ``parse_formula`` files the block under ``fixed_effects``, which
  ``sp.iv`` / ``sp.ivreg``, ``sp.poisson``, the multinomial / ordered models
  and the zero-inflated family never read. They returned the estimates of
  the model without the block.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core.utils import bar_block
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    """A design where the group effect moves both treatment and outcome."""
    rng = np.random.default_rng(0)
    n = 600
    g = rng.integers(0, 5, n)
    z = rng.normal(size=n)
    z2 = rng.normal(size=n)
    x = rng.normal(size=n)
    d = z + z2 + 0.5 * g + rng.normal(size=n)
    return pd.DataFrame(
        {
            "g": g,
            "z": z,
            "z2": z2,
            "x": x,
            "d": d,
            "y": 2.0 * d + 1.5 * g + x + rng.normal(size=n),
            "c": rng.poisson(1 + 0.3 * g),
            "o": rng.integers(0, 3, n),
            "k": rng.integers(0, 2, n),
            "s": rng.integers(0, 2, n),
        }
    )


IV = "y ~ (d ~ z + z2) + x | g"

REFUSED = {
    # patsy route: the integer columns patsy would OR together
    "regress, one integer regressor": lambda df: sp.regress("y ~ k | g", df),
    "regress, two regressors": lambda df: sp.regress("y ~ d + x | g", df),
    "logit, one integer regressor": lambda df: sp.logit("s ~ k | g", df),
    "probit": lambda df: sp.probit("s ~ k | g", df),
    "glm, one integer regressor": lambda df: sp.glm("y ~ k | g", data=df),
    # parser route: the block used to be dropped
    "ivreg": lambda df: sp.ivreg(IV, df),
    "iv 2sls": lambda df: sp.iv(IV, data=df),
    "iv liml": lambda df: sp.iv(IV, data=df, method="liml"),
    "iv fuller": lambda df: sp.iv(IV, data=df, method="fuller"),
    "iv gmm": lambda df: sp.iv(IV, data=df, method="gmm"),
    "iv jive": lambda df: sp.iv(IV, data=df, method="jive"),
    "iv with absorb=": lambda df: sp.iv(IV, data=df, absorb=["g"]),
    "iv, fixest three-part": lambda df: sp.ivreg("y ~ x | g | d ~ z", df),
    "iv_compare": lambda df: sp.iv_compare(IV, data=df),
    "poisson": lambda df: sp.poisson("c ~ x | g", data=df),
    "mlogit": lambda df: sp.mlogit("o ~ x | g", data=df),
    "ologit": lambda df: sp.ologit("o ~ x | g", data=df),
    "oprobit": lambda df: sp.oprobit("o ~ x | g", data=df),
    "zip_model": lambda df: sp.zip_model(formula="c ~ x | g", data=df),
    "zinb": lambda df: sp.zinb(formula="c ~ x | g", data=df),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_bar_block_is_refused(df, case):
    with pytest.raises(MethodIncompatibility) as err:
        REFUSED[case](df)
    assert "g" in str(err.value)
    assert err.value.recovery_hint


def test_recovery_routes_agree_on_the_within_estimate(df):
    """The two calls the IV message names give the same number."""
    absorbed = sp.iv("y ~ (d ~ z + z2) + x", data=df, absorb=["g"])
    fixest = sp.feols("y ~ x | g | d ~ z + z2", data=df)
    dummies = sp.ivreg("y ~ (d ~ z + z2) + x + C(g)", df)
    pooled = sp.ivreg("y ~ (d ~ z + z2) + x", df)
    assert absorbed.params["d"] == pytest.approx(fixest.params["d"], rel=1e-8)
    assert absorbed.params["d"] == pytest.approx(dummies.params["d"], rel=1e-8)
    # what the silent drop used to return instead
    assert abs(pooled.params["d"] - dummies.params["d"]) > 0.05


def test_two_part_iv_formula_still_means_instruments(df):
    """R's ``y ~ regressors | instruments`` is not a fixed-effect block."""
    block = sp.ivreg("y ~ (d ~ z + z2) + x", df)
    for method in ("2sls", "liml"):
        two_part = sp.iv("y ~ x + d | x + z + z2", data=df, method=method)
        same = sp.iv("y ~ (d ~ z + z2) + x", data=df, method=method)
        assert two_part.params["d"] == pytest.approx(same.params["d"], rel=1e-10)
    assert sp.ivreg("y ~ x + d | x + z + z2", df).params["d"] == pytest.approx(
        block.params["d"], rel=1e-10
    )


def test_estimators_that_absorb_still_do(df):
    within = sp.feols("y ~ d + x | g", data=df).params["d"]
    dummies = sp.regress("y ~ d + x + C(g)", df).params["d"]
    assert within == pytest.approx(dummies, rel=1e-8)
    assert sp.ppmlhdfe("c ~ x | g", data=df).params["x"] == pytest.approx(
        sp.poisson("c ~ x + C(g)", data=df).params["x"], rel=1e-6
    )


def test_a_bar_inside_a_term_is_left_alone(df):
    data = df.assign(**{"a|b": df["x"]})
    assert 'Q("a|b")' in sp.regress('y ~ Q("a|b")', data).params.index
    either = sp.regress("y ~ I(k | s)", df)
    by_hand = sp.regress("y ~ either", df.assign(either=df["k"] | df["s"]))
    assert either.params.iloc[1] == pytest.approx(by_hand.params["either"])


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("y ~ x", None),
        ("y ~ x | g", "g"),
        ("y ~ x | g + h", "g + h"),
        ("y ~ x | g | d ~ z", "g | d ~ z"),
        ("y ~ I(a | b)", None),
        ("y ~ x + (1 | g)", None),
        ('y ~ Q("a|b")', None),
        ("y ~ `a|b`", None),
        (None, None),
    ],
)
def test_bar_block(formula, expected):
    assert bar_block(formula) == expected


def test_hurdle_bar_block_is_the_zero_part(df):
    """``y ~ x | z`` in a hurdle model is pscl's zero-part formula, not a
    fixed-effect block: it fits and puts ``g`` in the zero hurdle only."""
    res = sp.hurdle(formula="c ~ x | g", data=df)
    ref = sp.hurdle(formula="c ~ x", data=df, zero=["g"])
    np.testing.assert_allclose(res.params.to_numpy(), ref.params.to_numpy(), rtol=1e-10)
