"""``inference=`` of the decompositions without an analytical variance.

``dfl_decompose``, ``ffl_decompose`` and ``gap_closing`` have no variance
formula. Their default was ``"analytical"``, which returned no standard error;
it is ``"none"`` now and the old word is a deprecated spelling of it.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

DIRECT: Dict[str, Callable[..., Any]] = {
    "dfl": sp.dfl_decompose,
    "ffl": sp.ffl_decompose,
    "gap_closing": sp.gap_closing,
}
FIELDS = {
    "dfl": ["gap", "composition", "structure"],
    "ffl": ["gap", "composition", "structure", "spec_error", "reweight_error"],
    "gap_closing": ["observed_gap", "counterfactual_gap", "closed_gap"],
}


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    g = rng.integers(0, 2, 300)
    x1 = rng.normal(0.5 * g, 1.0)
    x2 = rng.normal(size=300)
    y = 1 + 0.8 * x1 + 0.4 * x2 + 0.3 * g + rng.normal(size=300)
    return pd.DataFrame({"y": y, "g": g, "x1": x1, "x2": x2})


def _values(name: str, res: Any) -> np.ndarray:
    return np.array([getattr(res, f) for f in FIELDS[name]], dtype=float)


@pytest.mark.parametrize("route", ["direct", "dispatcher"])
@pytest.mark.parametrize("name", sorted(DIRECT))
def test_analytical_is_a_deprecated_none(
    name: str, route: str, data: pd.DataFrame
) -> None:
    args = dict(y="y", group="g", x=["x1", "x2"])

    def call(**kw: Any) -> Any:
        if route == "direct":
            return DIRECT[name](data, **args, **kw)
        return sp.decompose(name, data=data, **args, **kw)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        default = call()
        none = call(inference="none")
    with pytest.warns(DeprecationWarning, match="inference='none'") as caught:
        old = call(inference="analytical")
    # Python's default filter hides the warning unless it names the caller's file
    where = [w.filename for w in caught if w.category is DeprecationWarning]
    assert where == [__file__]
    for res in (default, none, old):
        assert res.se is None and res.ci is None
        np.testing.assert_array_equal(_values(name, res), _values(name, default))
    boot = call(inference="bootstrap", n_boot=20)
    np.testing.assert_array_equal(_values(name, boot), _values(name, default))
    assert all(v > 0 for v in boot.se.values())


@pytest.mark.parametrize("name", sorted(DIRECT))
def test_default_and_refusal(name: str, data: pd.DataFrame) -> None:
    fn = DIRECT[name]
    assert inspect.signature(fn).parameters["inference"].default == "none"
    with pytest.raises(MethodIncompatibility, match="'none', 'bootstrap'"):
        fn(data, y="y", group="g", x=["x1"], inference="delta")
