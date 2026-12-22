"""``sp.feglm`` leaves out a redundant regressor when nothing can take it over.

fixest drops a regressor the fixed effects absorb, or the later member of a
collinear set, and notes it. ``sp.feols`` and ``sp.fepois`` did the same on
StatsPAI's engine when pyfixest is not installed; ``sp.feglm`` raised
instead, and so did ``family="negbin"`` and ``bias_correction=True``, which
pyfixest cannot fit at all. Which column made the normal equations singular
also depended on the LAPACK build, so the refusal now names the columns from
the residualised design.

Every test checks an identity: a column that adds nothing must leave the
fit equal to the fit without it.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import NumericalInstability
from statspai.fixest import wrapper


def _data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 600
    d = pd.DataFrame(
        {
            "g": rng.integers(0, 15, n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    d["y"] = rng.negative_binomial(3, 1 / (1 + np.exp(0.3 * d.x1) / 3))
    d["b"] = (d.x1 + 0.5 * d.x2 + rng.logistic(size=n) > 0).astype(int)
    d["c"] = 1.0  # constant
    d["x3"] = 2.0 * d.x1  # a copy of x1
    d["gl"] = 0.5 * d.g  # absorbed by the g effects
    return d


CASES = [
    ("logit", "b", {"family": "logit"}),
    ("probit", "b", {"family": "probit"}),
    ("negbin", "y", {"family": "negbin"}),
    ("logit-bc", "b", {"family": "logit", "bias_correction": True}),
]


def _fit(fml: str, d: pd.DataFrame, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = sp.feglm(fml, d, **kw)
    notes = [str(w.message) for w in caught if "omitted" in str(w.message)]
    return res, notes


@pytest.mark.parametrize("label, y, kw", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize(
    "extra, rhs",
    [("c", "x1 + c + x2"), ("x3", "x1 + x2 + x3"), ("gl", "x1 + gl + x2")],
    ids=["constant", "duplicate", "absorbed"],
)
def test_redundant_column_is_left_out(monkeypatch, label, y, kw, extra, rhs):
    # Without pyfixest every case runs on StatsPAI's engine.
    monkeypatch.setattr(wrapper, "_pyfixest_installed", lambda: False)
    d = _data()
    base, _ = _fit(f"{y} ~ x1 + x2 | g", d, **kw)
    res, notes = _fit(f"{y} ~ {rhs} | g", d, **kw)
    assert list(res.params.index) == ["x1", "x2"]
    assert res.model_info["omitted"] == [extra]
    assert len(notes) == 1 and f"'{extra}'" in notes[0]
    np.testing.assert_allclose(res.params, base.params, rtol=1e-12, atol=0)
    np.testing.assert_allclose(res.std_errors, base.std_errors, rtol=1e-12, atol=0)


@pytest.mark.parametrize("family", ["logit", "probit"])
def test_constant_column_without_fixed_effects(monkeypatch, family):
    # No fixed effects: the Python IRLS path, where the constant duplicates
    # the intercept.
    monkeypatch.setattr(wrapper, "_pyfixest_installed", lambda: False)
    d = _data()
    base, _ = _fit("b ~ x1 + x2", d, family=family)
    res, notes = _fit("b ~ x1 + c + x2", d, family=family)
    assert res.model_info["omitted"] == ["c"]
    assert len(notes) == 1
    np.testing.assert_allclose(res.params, base.params, rtol=1e-12, atol=0)


def test_fepois_constant_column_without_fixed_effects(monkeypatch):
    monkeypatch.setattr(wrapper, "_pyfixest_installed", lambda: False)
    d = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = sp.fepois("y ~ x1 + x2", d)
        res = sp.fepois("y ~ x1 + c + x2", d)
    assert res.model_info["omitted"] == ["c"]
    np.testing.assert_allclose(res.params, base.params, rtol=1e-12, atol=0)


def test_backend_native_still_refuses():
    d = _data()
    with pytest.raises(NumericalInstability) as ei:
        sp.feglm("b ~ x1 + c + x2 | g", d, family="logit", backend="native")
    assert ei.value.diagnostics.get("absorbed") == ["c"]
