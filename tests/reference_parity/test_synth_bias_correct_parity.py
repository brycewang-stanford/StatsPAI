"""``sp.synth(bias_correct=)`` vs Stata ``allsynth, bcorrect()``.

``synth_bias_correct_Stata.csv`` holds the classic and the bias-corrected
gaps of the treated unit and of the 17 placebos (``allsynth``, release of
2026-02-09), the donor weights it used, and its RMSPE-rank p-values. Stata
rounds the donor weights to three decimals, rescales them to sum to one and
stores the gaps in single precision (outcomes near 30: 2e-6). Our weights
rounded the same way give its weights, gaps and corrected gaps to that
precision; the exact weights are up to 2e-3 away.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.synth._bias_correct import bias_contrasts

_FIX = Path(__file__).parent / "_fixtures"
_SPEC = dict(
    covariates=["x1", "x2"],
    special_predictors=[("y", 5, "mean"), ("y", 10, "mean"), ("y", 14, "mean")],
    v_method="regression",
)
# placebos whose predictors lie inside the donors' hull: the donor weights are
# not unique and the two programs return different ones
_NOT_UNIQUE = (3, 9)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return pd.read_csv(_FIX / "synth_bias_correct.csv")


@pytest.fixture(scope="module")
def stata() -> pd.DataFrame:
    return pd.read_csv(_FIX / "synth_bias_correct_Stata.csv")


def _fit(panel, **kw):
    return sp.synth(
        panel, "y", "unit", "year", treated_unit=1, treatment_time=15, **_SPEC, **kw
    )


def _pieces(panel, stata):
    """Outcomes, predictors and Stata's weights, one row per unit."""
    Y = panel.pivot(index="unit", columns="year", values="y")
    pre = panel[panel.year < 15].groupby("unit")[["x1", "x2"]].mean()
    X = np.column_stack([pre, Y[[5, 10, 14]]])
    W = (
        stata.dropna(subset=["co_unit"])
        .pivot(index="unit", columns="co_unit", values="co_weight")
        .reindex(index=range(1, 19), columns=range(1, 19))
        .to_numpy(copy=True)
    )
    np.fill_diagonal(W, np.nan)
    return Y.to_numpy(), X, W


#: half a unit in the last place of a float near 30, summed over a gap
SINGLE = 3e-6


def test_correction_with_statas_weights(panel, stata) -> None:
    Y, X, W = _pieces(panel, stata)
    out = bias_contrasts(X, Y, W[0, 1:], W[1:], "ols", None, "donors")
    ref = stata.pivot(index="unit", columns="year", values="gap_bc").to_numpy()
    np.testing.assert_allclose(out["contrasts"] @ Y, ref, rtol=0, atol=SINGLE)


def test_our_weights_rounded_as_stata_does(panel, stata) -> None:
    Y, X, W_stata = _pieces(panel, stata)
    info = _fit(panel, bias_correct="ols", bias_placebo="donors").model_info
    own = info["weights"].set_index("unit")["weight"].reindex(range(1, 19))
    W = info["placebo_weights"].reindex(index=range(1, 19), columns=range(1, 19))
    W.loc[1] = own.fillna(0.0)
    W = np.round(W.to_numpy(dtype=float, copy=True), 3)
    np.fill_diagonal(W, np.nan)
    W /= np.nansum(W, axis=1, keepdims=True)
    unique = [u - 1 for u in range(1, 19) if u not in _NOT_UNIQUE]
    np.testing.assert_allclose(W[unique], W_stata[unique], rtol=0, atol=1e-7)
    out = bias_contrasts(X, Y, W[0, 1:], W[1:], "ols", None, "donors")
    corrected = out["contrasts"] @ Y
    plain = Y - np.nan_to_num(W) @ Y
    for ours, name in ((corrected, "gap_bc"), (plain, "gap")):
        ref = stata.pivot(index="unit", columns="year", values=name).to_numpy()
        np.testing.assert_allclose(ours[unique], ref[unique], rtol=0, atol=SINGLE)


def test_full_call(panel, stata) -> None:
    res = _fit(panel, bias_correct="ols", bias_placebo="donors")
    info = res.model_info
    ref = stata.pivot(index="year", columns="unit", values="gap_bc")
    raw = stata.pivot(index="year", columns="unit", values="gap")
    table = info["gap_table"]
    # three-decimal weights times outcomes that differ by a few units
    np.testing.assert_allclose(table["gap"], ref[1], rtol=0, atol=2e-3)
    np.testing.assert_allclose(table["gap_uncorrected"], raw[1], rtol=0, atol=2e-3)
    got = pd.DataFrame(info["placebo_gaps"], columns=info["placebo_units"])
    same = [u for u in got if u not in _NOT_UNIQUE]
    np.testing.assert_allclose(got[same], ref[same], rtol=0, atol=2e-3)
    # p-values over the whole post-treatment period (Stata: last period)
    last = stata[(stata.unit == 1) & (stata.year == 20)].iloc[0]
    assert res.pvalue == pytest.approx(last.p_bc, abs=1e-6)
    assert info["uncorrected"]["pvalue"] == pytest.approx(last.p, abs=1e-6)


def test_exact_match_leaves_no_bias(panel) -> None:
    """Where the synthetic control reproduces the predictors, the correction
    is zero: units 3 and 9 have corrected gaps equal to the raw ones."""
    raw, bc = _fit(panel), _fit(panel, bias_correct="ols")
    units = list(raw.model_info["placebo_units"])
    cols = [units.index(u) for u in _NOT_UNIQUE]
    np.testing.assert_allclose(
        bc.model_info["placebo_gaps"][:, cols],
        raw.model_info["placebo_gaps"][:, cols],
        atol=1e-6,
    )


def test_linear_outcome_is_recovered() -> None:
    """Outcome exactly linear in one predictor, treated unit outside the
    donors' range: the classic gap is biased by the slope times the distance
    to the nearest donor, the corrected effect is the true 3."""
    z = np.r_[1.5, np.linspace(-1.0, 1.0, 9)]
    rows = [
        (u, t, zu, 10 + (1 + 0.1 * t) * zu + 0.2 * t + 3.0 * (u == 0 and t >= 8))
        for u, zu in enumerate(z)
        for t in range(12)
    ]
    df = pd.DataFrame(rows, columns=["u", "t", "z", "y"])
    kw = dict(covariates=["z"], placebo=False)
    classic = sp.synth(df, "y", "u", "t", 0, 8, **kw)
    fixed = sp.synth(df, "y", "u", "t", 0, 8, bias_correct="ols", **kw)
    assert classic.estimate == pytest.approx(3 + 0.5 * (1 + 0.1 * 9.5), abs=1e-4)
    assert fixed.estimate == pytest.approx(3.0, abs=1e-10)
    bias = fixed.model_info["gap_table"]["bias"]
    np.testing.assert_allclose(bias, 0.5 * (1 + 0.1 * np.arange(12)), atol=1e-4)
    # ridge tends to ols as the penalty vanishes and to no correction as it grows
    ends = [
        sp.synth(df, "y", "u", "t", 0, 8, bias_correct="ridge", bias_penalty=p, **kw)
        for p in (1e-10, 1e10)
    ]
    assert ends[0].estimate == pytest.approx(3.0, abs=1e-6)
    assert ends[1].estimate == pytest.approx(classic.estimate, abs=1e-6)


def test_ridge_penalty_minimises_the_leave_one_out_error(panel) -> None:
    """The reported penalty beats its neighbours in a brute-force
    leave-one-donor-out loop with the documented objective."""
    info = _fit(panel, bias_correct="ridge", placebo=False).model_info
    Y = panel.pivot(index="unit", columns="year", values="y")
    pre = panel[panel.year < 15].groupby("unit")[["x1", "x2"]].mean()
    X = np.column_stack([pre, Y[[5, 10, 14]]])[1:]
    Y = Y.to_numpy()[1:]
    n, k = X.shape
    Z = (X - X.mean(0)) / X.std(0)

    def loss(lam: float) -> float:
        total = 0.0
        for i in range(n):
            keep = np.arange(n) != i
            # mean(e**2) over the full sample size, as in the closed form
            D = np.column_stack([np.ones(n - 1), Z[keep]])
            P = np.diag(np.r_[0.0, np.full(k, n * lam)])
            b = np.linalg.solve(D.T @ D + P, D.T @ Y[keep])
            total += float(((Y[i] - np.r_[1.0, Z[i]] @ b) ** 2).sum())
        return total

    best = info["bias_penalty"]
    assert loss(best) < min(loss(best * 10**0.1), loss(best / 10**0.1))


def test_interval_inverts_the_corrected_rank_test() -> None:
    """With 24 donors the interval is finite and excludes zero exactly when
    the p-value is below alpha; shifting the treated unit's post-treatment
    outcomes shifts the estimate one for one."""
    rng = np.random.default_rng(8)
    n, t = 25, 16
    z = rng.normal(size=(n, 2))
    y = z @ rng.normal(size=(2, t)) + rng.normal(size=(n, t)) * 0.3
    df = pd.DataFrame(
        {
            "u": np.repeat(np.arange(n), t),
            "t": np.tile(np.arange(t), n),
            "y": y.ravel(),
            "a": np.repeat(z[:, 0], t),
            "b": np.repeat(z[:, 1], t),
        }
    )
    kw = dict(
        covariates=["a", "b"],
        v_method="regression",
        bias_correct="ols",
        alpha=0.1,
    )
    fits = []
    for shift in (0.0, 5.0):
        moved = df.copy()
        moved.loc[(moved.u == 0) & (moved.t >= 12), "y"] += shift
        fits.append(sp.synth(moved, "y", "u", "t", 0, 12, **kw))
    assert fits[1].estimate - fits[0].estimate == pytest.approx(5.0, abs=1e-8)
    for res in fits:
        assert np.isfinite(res.ci).all()
        assert (res.ci[0] <= 0 <= res.ci[1]) == (res.pvalue >= 0.1)
    # H0: effect = 5 in the shifted data is H0: effect = 0 in the other
    np.testing.assert_allclose(np.subtract(fits[1].ci, fits[0].ci), 5.0, atol=1e-6)


def test_options_are_checked(panel) -> None:
    for kw, words in (
        (dict(bias_correct="lasso"), "bias_correct must be"),
        (dict(bias_correct="ols", bias_placebo="pool"), "bias_placebo must be"),
        (dict(bias_correct="ols", bias_penalty=1.0), "applies to"),
        (dict(bias_correct="ridge", bias_penalty=-1.0), "must be positive"),
        (dict(bias_placebo="donors"), "need bias_correct"),
        (dict(bias_correct="ols", method="sdid"), "is available for"),
    ):
        spec = {} if kw.get("method") else _SPEC
        with pytest.raises(sp.MethodIncompatibility, match=words):
            sp.synth(panel, "y", "unit", "year", 1, 15, **spec, **kw)
    # 14 pre-treatment outcomes as predictors, 17 donors: too few for least
    # squares once there are 8 donors; ridge still runs
    small = panel[panel.unit <= 9]
    args = (small, "y", "unit", "year", 1, 15)
    with pytest.raises(sp.DataInsufficient, match="donors, or the predictors"):
        sp.synth(*args, bias_correct="ols")
    ridge = sp.synth(*args, bias_correct="ridge")
    assert ridge.model_info["bias_penalty"] > 0
