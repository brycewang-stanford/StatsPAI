"""A misspelled column is reported by name, whether or not pyfixest is installed.

Up to 2.0.0 an installation without pyfixest answered
``sp.feols("y ~ xx | g", df)`` with "pyfixest is not installed".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ColumnNotFound, MissingDependencyError
from statspai.fixest import wrapper


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 400
    d = pd.DataFrame(
        {"firm": np.repeat(np.arange(40), 10), "year": np.tile(range(10), 40)}
    )
    d["price"] = rng.normal(size=n)
    d["tax"] = rng.uniform(1, 2, size=n)
    d["sales"] = d["price"] + rng.normal(size=n)
    d["count"] = rng.poisson(2.0, size=n)
    d["won"] = rng.integers(0, 2, size=n)
    d["pop"] = rng.uniform(1, 2, size=n)
    return d


@pytest.fixture
def no_pyfixest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wrapper, "_pyfixest_installed", lambda: False)


CALLS = {
    "regressor": (
        lambda d, **k: sp.feols("sales ~ prce | firm", d, **k),
        "prce",
        "price",
    ),
    "no effects": (lambda d, **k: sp.feols("sales ~ prce", d, **k), "prce", "price"),
    "fixed effect": (
        lambda d, **k: sp.feols("sales ~ price | frm", d, **k),
        "frm",
        "firm",
    ),
    "outcome": (
        lambda d, **k: sp.feols("sale ~ price | firm", d, **k),
        "sale",
        "sales",
    ),
    "cluster": (
        lambda d, **k: sp.feols("sales ~ price | firm", d, cluster="frm", **k),
        "frm",
        "firm",
    ),
    "weights": (
        lambda d, **k: sp.feols("sales ~ price | firm", d, weights="popp", **k),
        "popp",
        "pop",
    ),
    "instrument": (
        lambda d, **k: sp.feols("sales ~ 1 | firm | price ~ taxx", d, **k),
        "taxx",
        "tax",
    ),
    "several models": (
        lambda d, **k: sp.feols("sales ~ csw(price, taxx) | firm", d, **k),
        "taxx",
        "tax",
    ),
    "log outcome": (
        lambda d, **k: sp.feols("np.log(pop) ~ prce | firm", d, **k),
        "prce",
        "price",
    ),
    "fepois": (
        lambda d, **k: sp.fepois("count ~ prce | firm", d, **k),
        "prce",
        "price",
    ),
    "feglm": (
        lambda d, **k: sp.feglm("won ~ prce | firm", d, family="logit", **k),
        "prce",
        "price",
    ),
}


def _names_the_column(err: ColumnNotFound, wrong: str, right: str) -> None:
    assert err.diagnostics["missing_columns"] == [wrong]
    assert err.diagnostics["did_you_mean"] == {wrong: right}
    assert "pyfixest" not in str(err) + err.recovery_hint
    assert not [c for c in err.diagnostics["available_columns"] if c.startswith("__")]


@pytest.mark.parametrize("name", CALLS)
def test_column_is_named_without_pyfixest(df, no_pyfixest, name) -> None:
    call, wrong, right = CALLS[name]
    with pytest.raises(ColumnNotFound) as info:
        call(df)
    _names_the_column(info.value, wrong, right)


@pytest.mark.parametrize("name", CALLS)
def test_column_is_named_by_the_native_engine(df, name) -> None:
    call, wrong, right = CALLS[name]
    with pytest.raises(ColumnNotFound) as info:
        call(df, backend="native")
    _names_the_column(info.value, wrong, right)


def test_coef_only_names_the_column(df) -> None:
    with pytest.raises(ColumnNotFound) as info:
        sp.feols("sales ~ prce | firm", df, coef_only=True)
    _names_the_column(info.value, "prce", "price")


def test_call_that_needs_pyfixest_still_says_so(df, no_pyfixest) -> None:
    """All columns exist; only pyfixest reads ``firm^year``."""
    with pytest.raises(MissingDependencyError, match="pyfixest is not installed"):
        sp.feols("sales ~ price | firm^year", df)
