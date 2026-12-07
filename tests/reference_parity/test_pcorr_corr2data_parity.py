"""sp.pcorr against Stata 18 ``pcorr``; sp.corr2data against the defining
property of Stata's ``corr2data`` (exact sample moments, divisor n - 1).

The pcorr data are simulated below with a fixed seed and rounded to two
decimals; the Stata numbers come from the same rows written to CSV and
read with ``import delimited ..., asdouble`` (run 2026-12-08).
"""

import numpy as np
import pandas as pd

import statspai as sp


def _pcorr_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 40
    a = np.round(rng.normal(size=n), 2)
    b = np.round(0.5 * a + rng.normal(size=n), 2)
    c = np.round(rng.normal(size=n), 2)
    y = np.round(1 + a - 0.4 * b + 0.2 * c + rng.normal(size=n), 2)
    return pd.DataFrame({"y": y, "a": a, "b": b, "c": c})


def test_pcorr_matches_stata():
    # Stata 18: pcorr y a b c; matrix list r(p_corr) / r(sp_corr)
    out = sp.pcorr(_pcorr_data(), "y", ["a", "b", "c"])
    stata_partial = [0.565230644390707249, -0.066116686437901306, 0.071780072137912404]
    stata_semi = [0.557071470096172194, -0.053872391256505697, 0.0585099138902982]
    # same closed form as Stata; 1e-10 is rounding in a 40-row regression
    np.testing.assert_allclose(out["partial_corr"], stata_partial, rtol=1e-10)
    np.testing.assert_allclose(out["semipartial_corr"], stata_semi, rtol=1e-10)
    np.testing.assert_allclose(out["partial_corr_sq"], np.square(stata_partial))
    # Stata prints the significance to 4 decimals: 0.0002, 0.6933, 0.6685
    np.testing.assert_allclose(out["pvalue"], [0.0002, 0.6933, 0.6685], atol=5e-5)
    assert out.attrs["nobs"] == 40 and out.attrs["df_resid"] == 36


def test_corr2data_has_exact_sample_moments():
    # Stata: corr2data x y, corr(C) means(1 2) sds(2 3) -> summarize gives
    # mean 1 / 2 and sd 2 / 3 exactly (n - 1 divisor), correlate gives .5
    R = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, -0.3], [0.2, -0.3, 1.0]])
    df = sp.corr2data(30, R, means=[1, 2, 3], sds=[2, 1, 0.5], seed=3)
    # identities up to floating-point rounding
    np.testing.assert_allclose(df.mean(), [1, 2, 3], atol=1e-12)
    np.testing.assert_allclose(df.std(ddof=1), [2, 1, 0.5], rtol=1e-12)
    np.testing.assert_allclose(df.corr().to_numpy(), R, atol=1e-12)
    assert list(df.columns) == ["x1", "x2", "x3"]
