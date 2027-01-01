"""What 2.0 removed is refused, and the error says what to use instead.

Each item warned for at least one minor release before. None of the removed
parameters changed a number when it was removed, so leaving it out reproduces
the earlier result; the removed estimators name their replacement.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai._deprecated_keywords import deprecated_keywords, removed_keywords
from statspai.exceptions import MethodIncompatibility

KEYWORDS = [
    ("iv_forest", "n_bootstrap", "no effect"),
    ("instrumental_forest", "n_bootstrap", "no effect"),
    ("mr_raps", "beta_init", "starting values"),
    ("mr_raps", "tau2_init", "starting values"),
    ("rd_optimized", "n_cells", "no effect"),
    ("dml_panel", "binary_treatment", "changed no number"),
    ("front_door", "n_mc", "exact"),
    ("scest", "lasso_lambda", "Q="),
    ("scest", "ridge_lambda", "Q="),
    ("scpi", "lasso_lambda", "Q="),
    ("scpi", "ridge_lambda", "Q="),
    ("proximal_regression", "propensity_bounds", "no propensity"),
    ("drdid", "group", "treat="),
]


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    z, u = rng.normal(size=(2, n))
    d = (z + u + rng.normal(size=n) > 0).astype(int)
    y = d + u + rng.normal(size=n)
    return pd.DataFrame(
        {"y": y, "d": d, "z": z, "t": np.arange(n) % 2, "id": np.arange(n) // 2}
    )


@pytest.mark.parametrize(("name", "keyword", "hint"), KEYWORDS)
def test_removed_keyword(name, keyword, hint):
    fn = getattr(sp, name)
    with pytest.raises(TypeError) as err:
        fn(**{keyword: 1})
    message = str(err.value)
    assert f"'{keyword}=' was removed in StatsPAI 2.0" in message and hint in message
    assert keyword not in inspect.signature(fn).parameters
    assert keyword not in (getattr(fn, "__statspai_aliases__", None) or {})
    described = [p["name"] for p in sp.describe_function(name)["params"]]
    assert keyword not in described


@pytest.mark.parametrize(
    ("call", "hint"),
    [
        (
            lambda df: sp.continuous_did(
                df, y="y", dose="z", time="t", id="id", method="cgs"
            ),
            "sp.cgs_continuous_did",
        ),
        (
            lambda df: sp.iv_bounds(
                df,
                y="y",
                treatment="d",
                instrument="z",
                assumption="less_than_late",
            ),
            "monotone_iv",
        ),
        (
            lambda df: sp.interactive_fe(
                df, "y", ["z"], id="id", time="t", method="pca"
            ),
            "Leave method= out",
        ),
        (
            lambda df: sp.causal_forest(
                Y=df.y, T=df.d, X=df[["z"]], split_rule="legacy"
            ),
            "split_rule='grf'",
        ),
        (
            lambda df: sp.iv(
                method="post_lasso", y="y", endog="d", instruments=["z"], data=df
            ),
            "sp.rlasso_iv",
        ),
        (
            lambda df: sp.iv(
                method="bch", y="y", endog="d", instruments=["z"], data=df
            ),
            "sp.rlasso_iv",
        ),
        (
            lambda df: sp.gap_closing(
                df, y="y", group="d", x=["z"], inference="analytical"
            ),
            "inference='bootstrap'",
        ),
    ],
)
def test_removed_value(data, call, hint):
    with pytest.raises(MethodIncompatibility) as err:
        call(data)
    assert hint in err.value.recovery_hint


def test_removed_names_point_at_the_replacement():
    with pytest.raises(AttributeError, match="sp.average_treatment_effect"):
        sp.honest_variance
    with pytest.raises(AttributeError, match="sp.rlasso_iv"):
        sp.iv.bch_post_lasso_iv
    assert "honest_variance" not in sp.list_functions()


def test_old_positional_calls_fail_loudly(data):
    """A removed parameter in the middle must not shift the ones after it."""
    with pytest.raises(TypeError, match="positional"):
        sp.scest(data, "y", "id", "t", 1, 3, "simplex", 0.1)
    for fn, after in (
        (sp.scest, "Q"),
        (sp.scpi, "Q"),
        (sp.proximal_regression, "by_arm"),
        (sp.front_door, "seed"),
    ):
        kind = inspect.signature(fn).parameters[after].kind
        assert kind is inspect.Parameter.KEYWORD_ONLY, (fn.__name__, after)


def test_the_table_functions_stay_without_a_warning(data):
    fit = sp.regress("y ~ d", data=data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "d" in sp.esttab(fit).to_text()
        assert "d" in sp.modelsummary(fit)
        builder = sp.OutReg2()
        builder.add_model(fit)
        assert "tabular" in builder.to_latex()


def test_the_two_decorators():
    @deprecated_keywords(removed_in="9.0", old="new")
    def renamed(new=1):
        return new

    with pytest.warns(DeprecationWarning, match="no earlier than StatsPAI 9.0") as rec:
        assert renamed(old=3) == 3
    assert rec[0].filename == __file__
    with pytest.raises(TypeError, match="only 'new'"):
        renamed(old=1, new=2)
    assert renamed.__statspai_deprecated_aliases__ == {"old": "new"}

    @removed_keywords(removed_in="2.0", gone="leave it out")
    def shorter(x=1):
        return x

    assert shorter(x=4) == 4 and list(inspect.signature(shorter).parameters) == ["x"]
    for decorator in (deprecated_keywords, removed_keywords):
        with pytest.raises(ValueError, match="at least one"):
            decorator(removed_in="2.0")
