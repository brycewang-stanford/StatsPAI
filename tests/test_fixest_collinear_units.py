"""Redundant regressors are left out whatever the units of the data.

pyfixest compares what is left of a regressor's sum of squares with an
absolute tolerance. Rounding error alone exceeds it for values in the
hundreds, and an exact copy stayed in: coefficients near zero, standard
errors of 32, no warning. ``omitted`` below is what R ``fixest`` 0.14.0
drops from the same designs in units of one.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.fixest import wrapper

SCALES = [1e-5, 1.0, 1e2, 1e4, 1e6]


def _data(scale, seed=0, n=400):
    r = np.random.default_rng(seed)
    a, b = r.normal(3, 1, n), r.normal(1, 2, n)
    h = r.integers(0, 20, n)
    eta = 0.2 * a + 0.1 * b + 0.05 * h
    d = pd.DataFrame({"a": a, "b": b, "d": r.gamma(2, 1, n), "g": h % 7}) * scale
    d["c"] = d.a + d.b
    d["e"] = 2 * d.a - d.d + d.b
    d["h"], d["w"] = h, r.normal(size=n)
    d["y"] = eta + r.normal(size=n)
    d["k"] = r.poisson(np.exp(eta - 0.6))
    d["z"] = (eta - 0.8 + r.logistic(size=n) > 0).astype(int)
    return d


FITS = {
    "ols": ("y", sp.feols, {}),
    "poisson": ("k", sp.fepois, {}),
    "logit": ("z", sp.feglm, {"family": "logit"}),
}
CASES = [
    ("a + b + c", ["c"]),
    ("a + c + b", ["b"]),
    ("a + g + b", ["g"]),
    ("a + g + c + b", ["g", "b"]),
    ("a + b + c + d + e", ["c", "e"]),
    ("c + a + b + e + d", ["b", "d"]),
]


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("model", FITS)
@pytest.mark.parametrize("rhs,omitted", CASES, ids=[c[0] for c in CASES])
def test_exact_combinations_are_left_out(model, rhs, omitted, scale):
    y, fit, kw = FITS[model]
    d = _data(scale)
    with pytest.warns(UserWarning, match="omitted"):
        out = fit(f"{y} ~ {rhs} | h", d, vcov="hetero", **kw)
    kept = [v for v in rhs.split(" + ") if v not in omitted]
    assert list(out.params.index) == kept
    assert sorted(out.model_info["omitted"]) == sorted(omitted)
    # the same model written without the redundant regressors, in units of one
    ref = fit(f"{y} ~ {' + '.join(kept)} | h", _data(1.0), vcov="hetero", **kw)
    np.testing.assert_allclose(out.params * scale, ref.params, rtol=1e-6)
    np.testing.assert_allclose(out.std_errors * scale, ref.std_errors, rtol=1e-6)


@pytest.mark.parametrize("scale", SCALES)
def test_every_model_of_a_multiple_estimation(scale):
    d = _data(scale)
    with pytest.warns(UserWarning, match="omitted"):
        fits = sp.feols("y ~ a + sw(b, b + c) | h", d, vcov="iid")
    assert [list(m.params.index) for m in fits] == [["a", "b"], ["a", "b"]]
    np.testing.assert_allclose(fits[0].params, fits[1].params, rtol=1e-9)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("name,y", [("feols", "y"), ("fepois", "k")])
def test_pyfixest_backend_leaves_the_copy_out(name, y, scale):
    """In large units it may refuse instead, depending on the BLAS."""
    pytest.importorskip("pyfixest")
    if name == "fepois" and scale == 1e6:
        pytest.skip("pyfixest cannot absorb h at this scale, copy or not")
    for seed in range(4):
        d = _data(scale, seed)
        fit = getattr(sp, name)
        try:
            out = fit(f"{y} ~ a + b + c | h", d, vcov="iid", backend="pyfixest")
        except sp.NumericalInstability:
            assert scale == 1e6
            continue
        ref = fit(f"{y} ~ a + b | h", d, vcov="iid")
        assert list(out.params.dropna().index) == ["a", "b"]
        np.testing.assert_allclose(out.params, ref.params, rtol=1e-6)


def _iv_data(scale, small=1.0):
    d = _data(scale)
    r = np.random.default_rng(9)
    d["w2"], d["s"] = r.normal(size=len(d)), small * r.normal(size=len(d))
    d["x"] = d.w + 0.5 * d.w2 + r.normal(size=len(d))
    d["y"] += d.x + d.s / small
    d["w3"] = d.w + d.a / scale
    return d


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize(
    "fml,plain,omitted",
    [
        ("y ~ a + b + c | h | x ~ w", "y ~ a + b | h | x ~ w", ["c"]),
        ("y ~ a + g + b | h | x ~ w", "y ~ a + b | h | x ~ w", ["g"]),
        ("y ~ a + b | h | x ~ w + w2 + c", "y ~ a + b | h | x ~ w + w2", ["c"]),
        ("y ~ a | h | x ~ w + w3", "y ~ a | h | x ~ w", ["w3"]),
    ],
)
def test_instrumental_variables(fml, plain, omitted, scale):
    d = _iv_data(scale)
    with pytest.warns(UserWarning, match="omitted"):
        out = sp.feols(fml, d, vcov="hetero")
    ref = sp.feols(plain, d, vcov="hetero")
    assert out.model_info["omitted"] == omitted
    pd.testing.assert_series_equal(out.params, ref.params, rtol=1e-9)
    pd.testing.assert_series_equal(out.std_errors, ref.std_errors, rtol=1e-9)


@pytest.mark.filterwarnings("ignore")
def test_the_cluster_jackknife_of_pyfixest_names_the_cause():
    """Large units: the refits without a cluster disagree on the copy."""
    pytest.importorskip("pyfixest")
    r = np.random.default_rng(119)
    d = pd.DataFrame({"a": r.normal(3, 1, 600), "a2": r.normal(1, 0.7, 600)}) * 1e6
    d["b"], d["f"] = 0.3 * d.a + 0.7 * d.a2, r.integers(0, 20, 600)
    d["y"] = d.a / 1e6 + r.normal(size=600)
    try:
        out = sp.feols("y ~ a + a2 + b | f", d, vcov={"CRV3": "f"})
    except sp.NumericalInstability:
        pass
    else:
        assert list(out.params.dropna().index) == ["a", "a2"]
    out = sp.feols("y ~ a + a2 + b | f", d, vce="CR3", cluster="f")
    assert list(out.params.index) == ["a", "a2"]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("backend", ["auto", "pyfixest"])
@pytest.mark.parametrize("iv", ["", " | x ~ w"])
@pytest.mark.parametrize("scale", [1e2, 1e4, 1e6])
def test_a_regressor_in_small_units_is_not_lost_with_the_copy(scale, iv, backend):
    """The copy ``c`` goes; ``s`` (values near 1e-4) stays, or it is an error."""
    if backend == "pyfixest":
        pytest.importorskip("pyfixest")
    d = _iv_data(scale, small=1e-4)
    ref = sp.feols(f"y ~ a + b + s | h{iv}", d, vcov="iid")
    try:
        out = sp.feols(f"y ~ a + b + c + s | h{iv}", d, vcov="iid", backend=backend)
    except (sp.NumericalInstability, np.linalg.LinAlgError):
        assert backend == "pyfixest"
        return
    kept = out.params.dropna()
    assert set(kept.index) == set(ref.params.index)
    np.testing.assert_allclose(kept[ref.params.index], ref.params, rtol=1e-5)


def test_default_tolerance_is_that_of_fixest():
    assert wrapper._COLLIN_TOL == 1e-10


def test_a_combination_of_nothing_else_is_an_error():
    d = _data(1.0)
    with pytest.raises(ValueError, match="absorbed"):
        sp.feols("y ~ g | h", d)
