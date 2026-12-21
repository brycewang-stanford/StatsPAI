"""``sp.sensitivity_rr``: the Rambachan-Roth default and its boundaries.

The parity with R HonestDiD is in
``tests/reference_parity/test_sensitivity_rr_R_parity.py`` (slow); these are
the fast identities and the argument checks.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core.results import CausalResult
from statspai.exceptions import MethodIncompatibility

B = np.array([0.03, -0.01, 0.02, 0.20, 0.25, 0.22])
_I = np.arange(6)
S = 0.5 ** np.abs(_I[:, None] - _I[None, :]) * np.outer(
    [0.02, 0.02, 0.02, 0.05, 0.06, 0.06], [0.02, 0.02, 0.02, 0.05, 0.06, 0.06]
)


def _sens(**kw):
    kw.setdefault("honestdid_method", "Conditional")
    return sp.sensitivity_rr(B, sigma=S, num_pre_periods=3, **kw)


def test_default_is_the_honest_did_relative_magnitude_set_for_the_average():
    """Same numbers as sp.honest_did on the post-period average."""
    m = [0.0, 0.5, 1.0]
    out = _sens(Mbar=m)
    ref = sp.honest_did_from_moments(
        B,
        S,
        num_pre_periods=3,
        m_grid=m,
        method="relative_magnitude",
        honestdid_method="Conditional",
        l_vec="average",
    )
    np.testing.assert_array_equal(out.ci_lower, ref["ci_lower"].to_numpy())
    np.testing.assert_array_equal(out.ci_upper, ref["ci_upper"].to_numpy())
    assert out.method == "relative_magnitude"
    assert out.interval == "arp_conditional"
    assert out.att == pytest.approx(B[3:].mean(), rel=1e-14)
    lv = np.full(3, 1 / 3)
    assert out.att_se == pytest.approx(np.sqrt(lv @ S[3:, 3:] @ lv), rel=1e-14)


def test_breakdown_is_the_first_grid_value_covering_zero():
    out = _sens(Mbar=[0.0, 0.5, 1.0, 2.0, 4.0])
    covers = (out.ci_lower <= 0) & (out.ci_upper >= 0)
    if covers.any():
        assert out.breakdown_mbar == out.mbar_grid[np.argmax(covers)]
    else:
        assert out.breakdown_mbar == np.inf
    # the sets are nested in Mbar
    assert np.all(np.diff(out.ci_lower) <= 1e-12)
    assert np.all(np.diff(out.ci_upper) >= -1e-12)


def test_default_grids():
    rm = sp.sensitivity_rr(B, sigma=S, num_pre_periods=3, n_grid=3)
    np.testing.assert_allclose(rm.mbar_grid, [0.0, 1.0, 2.0])
    assert rm.honestdid_method == "C-LF"  # HonestDiD's default
    sd = sp.sensitivity_rr(B, sigma=S, num_pre_periods=3, method="smoothness", n_grid=4)
    np.testing.assert_allclose(sd.mbar_grid, np.linspace(0, 3 * sd.att_se, 4))
    assert sd.honestdid_method == "FLCI" and sd.interval == "flci"


def test_single_period_target():
    out = _sens(Mbar=[0.0, 1.0], e=1)
    assert out.att == pytest.approx(B[4])
    ref = sp.honest_did_from_moments(
        B,
        S,
        num_pre_periods=3,
        e=1,
        m_grid=[0.0, 1.0],
        method="relative_magnitude",
        honestdid_method="Conditional",
    )
    np.testing.assert_array_equal(out.ci_upper, ref["ci_upper"].to_numpy())


def test_clf_keeps_the_legacy_band():
    es = pd.DataFrame(
        {
            "relative_time": [-3, -2, -1, 0, 1],
            "att": [0.02, 0.01, 0.0, 0.3, 0.35],
            "se": [0.05, 0.05, 0.0, 0.1, 0.1],
        }
    )
    res = CausalResult(
        method="x",
        estimand="ATT",
        estimate=0.325,
        se=0.08,
        pvalue=0.0,
        ci=(0.0, 1.0),
        alpha=0.05,
        n_obs=100,
        model_info={"event_study": es, "vcv_pre": np.diag([0.05, 0.05]) ** 2},
    )
    out = sp.sensitivity_rr(res, Mbar=[0.0, 0.01], method="c-lf")
    assert out.method == "C-LF" and out.honestdid_method is None
    half = (out.ci_upper - out.ci_lower) / 2
    # the band widens by Mbar times the mean horizon (h = 1.5 here)
    assert half[1] - half[0] == pytest.approx(0.01 * 1.5, rel=1e-12)
    assert np.allclose((out.ci_upper + out.ci_lower) / 2, 0.325)


def test_without_covariance_falls_back_loudly():
    es = pd.DataFrame(
        {
            "relative_time": [-2, -1, 0, 1],
            "att": [0.01, 0.0, 0.4, 0.3],
            "se": [0.05, 0.0, 0.1, 0.1],
        }
    )
    res = CausalResult(
        method="x",
        estimand="ATT",
        estimate=0.35,
        se=0.08,
        pvalue=0.0,
        ci=(0.0, 1.0),
        alpha=0.05,
        n_obs=100,
        model_info={"event_study": es},
    )
    with pytest.warns(UserWarning, match="covariance is unavailable"):
        out = sp.sensitivity_rr(res, Mbar=[0.0, 1.0])
    assert out.interval == "worst_case_bias"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(method="bogus"), "method must be"),
        (dict(e=0, l_vec="average"), "not both"),
        (dict(Mbar=[-1.0]), "non-negative"),
        (dict(method="C-LF", honestdid_method="Conditional"), "legacy"),
        (dict(seed=1.5), "seed"),
    ],
)
def test_invalid_arguments_raise(kwargs, match):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(MethodIncompatibility, match=match):
            sp.sensitivity_rr(B, sigma=S, num_pre_periods=3, **kwargs)


def test_summary_names_the_inference_method():
    out = _sens(Mbar=[0.0])
    assert "relative_magnitude (Conditional)" in out.summary()
    assert out.to_dict()["honestdid_method"] == "Conditional"
