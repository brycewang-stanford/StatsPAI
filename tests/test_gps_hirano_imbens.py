"""Known-truth tests of ``sp.gpscore``, ``sp.dose_response`` with
``method='hirano_imbens'``, and the density bounds of ``method='dr'``."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.linear_model import LinearRegression

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x, z = rng.normal(size=n), rng.normal(size=n)
    t = 3 + 0.8 * x - 0.4 * z + rng.normal(size=n)
    y = 1 + 0.5 * t + x + rng.normal(size=n)
    return pd.DataFrame({"y": y, "t": t, "x": x, "z": z})


# ---------------------------------------------------------------- the score


def test_score_is_the_normal_density_of_the_regression():
    df = _data()
    res = sp.gpscore(df, "t", ["x", "z"])
    A = np.column_stack([np.ones(300), df.x, df.z])
    b, *_ = np.linalg.lstsq(A, df.t, rcond=None)
    s = np.sqrt(np.mean((df.t - A @ b) ** 2))
    assert np.asarray(res.gps) == pytest.approx(norm.pdf(df.t, A @ b, s), rel=1e-9)
    assert np.asarray(res.density(2.0)) == pytest.approx(
        norm.pdf(2, A @ b, s), rel=1e-9
    )
    # reported balance improves on the raw comparison
    info = res.model_info
    assert info["max_abs_t"] < 0.5 * info["max_abs_t_raw"]


def test_balance_by_hand_with_two_blocks():
    """One interval against the rest, recomputed from the definition."""
    df = _data(80, 3)
    cut = float(df.t.median())
    res = sp.gpscore(df, "t", ["x"], cutpoints=[cut], gps_blocks=2)
    inside = (df.t <= cut).to_numpy()
    x = df.x.to_numpy()
    r = np.asarray(res.density(float(np.median(df.t[inside]))))
    own = np.sort(r[inside])
    first = own[: len(own) // 2].max()
    total, variance = 0.0, 0.0
    for block in (r <= first, (r > first) & (r <= own.max())):
        a, b = x[block & inside], x[block & ~inside]
        pooled = (a.var() * len(a) + b.var() * len(b)) / (len(a) + len(b) - 2)
        share = block.sum() / 80
        total += share * (b.mean() - a.mean())
        variance += share**2 * pooled * (1 / len(a) + 1 / len(b))
    row = res.balance.loc[(1, "x")]
    assert row["difference"] == pytest.approx(total, rel=1e-10)
    assert row["std_error"] == pytest.approx(np.sqrt(variance), rel=1e-10)


def test_zero_skewness_transforms_have_zero_skewness():
    df = _data()
    df["w"] = np.exp(0.5 * df.t) + 0.3
    for transform in ("lnskew0", "bcskew0"):
        res = sp.gpscore(df, "w", ["x"], transform=transform)
        z = res._model.z
        assert np.mean((z - z.mean()) ** 3) / z.std() ** 3 == pytest.approx(0, abs=1e-8)


def test_box_cox_recovers_the_log():
    df = _data(2000, 1)
    df["w"] = np.exp(df.t)
    res = sp.gpscore(df, "w", ["x", "z"], transform="boxcox")
    # standard error of the power here is about 0.015
    assert res.model_info["transform_params"]["lambda"] == pytest.approx(0, abs=0.05)
    log = sp.gpscore(df, "w", ["x", "z"], transform="log")
    assert log.params["x"] == pytest.approx(0.8, abs=0.08)
    assert log.normality["pvalue"] > 0.01


def test_gpscore_errors():
    df = _data()
    with pytest.raises(MethodIncompatibility, match="transform"):
        sp.gpscore(df, "t", ["x"], transform="sqrt")
    with pytest.raises(MethodIncompatibility, match="positive treatment"):
        sp.gpscore(df.assign(t=df.t - 3), "t", ["x"], transform="log")
    with pytest.raises(MethodIncompatibility, match="continuous"):
        sp.gpscore(df.assign(t=(df.t > 3) * 1), "t", ["x"])
    with pytest.raises(MethodIncompatibility, match="collinear"):
        sp.gpscore(df.assign(x2=2 * df.x), "t", ["x", "x2"])
    with pytest.raises(MethodIncompatibility, match="inside the range"):
        sp.gpscore(df, "t", ["x"], cutpoints=[99.0])
    with pytest.raises(MethodIncompatibility, match="gps_blocks"):
        sp.gpscore(df, "t", ["x"], gps_blocks=1)
    with pytest.raises(DataInsufficient, match="interval"):
        sp.gpscore(df, "t", ["x"], cutpoints=[float(df.t.min())])


# ---------------------------------------------------------------- the curve


def _stacked_sandwich(df, doses, link):
    """Standard errors from numerically differentiated stacked moments."""
    y, t = df.y.to_numpy(), df.t.to_numpy()
    A = np.column_stack([np.ones(len(df)), df.x, df.z])
    n, k = A.shape
    mean = (lambda v: v) if link == "linear" else (lambda v: 1 / (1 + np.exp(-v)))

    def design(tt, r):
        return np.column_stack([np.ones(n), tt, tt**2, r, r**2, tt * r])

    def moments(par):
        b, s, g, th = par[:k], par[k], par[k + 1 : k + 7], par[k + 7 :]
        e = t - A @ b
        F = design(t, norm.pdf(e / s) / s)
        out = [A * e[:, None], (e**2 - s**2)[:, None]]
        out.append(F * (y - mean(F @ g))[:, None])
        for dose, value in zip(doses, th):
            at = np.full(n, dose)
            f = design(at, norm.pdf((dose - A @ b) / s) / s)
            out.append((mean(f @ g) - value)[:, None])
        return np.hstack(out)

    return moments, k


@pytest.mark.parametrize("link", ["linear", "logit"])
def test_analytic_errors_equal_the_numerical_sandwich(link):
    df = _data(250, 5)
    if link == "logit":
        df["y"] = (df.y > df.y.median()) * 1.0
    doses = [2.0, 3.0, 4.5]
    res = sp.dose_response(
        df,
        "y",
        "t",
        ["x", "z"],
        method="hirano_imbens",
        doses=doses,
        n_bootstrap=0,
        outcome_type=link,
    )
    moments, _ = _stacked_sandwich(df, doses, link)
    info = res.model_info
    par = np.r_[
        list(info["treatment_coefficients"].values()),
        info["sigma"],
        list(info["outcome_coefficients"].values()),
        res.detail["response"],
    ]
    at = moments(par)
    assert at.mean(axis=0) == pytest.approx(np.zeros(at.shape[1]), abs=1e-7)
    J = np.empty((at.shape[1], len(par)))
    for j in range(len(par)):
        h = np.zeros(len(par))
        h[j] = 1e-5 * max(1, abs(par[j]))
        J[:, j] = (moments(par + h) - moments(par - h)).mean(axis=0) / (2 * h[j])
    Ji = np.linalg.inv(J)
    V = Ji @ (at.T @ at / len(df)) @ Ji.T / len(df)
    # central differences on the reference side
    assert res.detail["se"].to_numpy() == pytest.approx(
        np.sqrt(np.diag(V))[-3:], rel=1e-5
    )


def test_bootstrap_agrees_with_the_analytic_error():
    df = _data(400, 8)
    kw = dict(method="hirano_imbens", doses=[2.0, 3.0, 4.0], delta=0.5)
    exact = sp.dose_response(df, "y", "t", ["x", "z"], n_bootstrap=0, **kw)
    boot = sp.dose_response(df, "y", "t", ["x", "z"], n_bootstrap=400, **kw)
    # Monte Carlo error of a bootstrap standard error with 400 draws: 3.5%
    for col in ("se", "delta_se"):
        assert boot.detail[col].to_numpy() == pytest.approx(
            exact.detail[col].to_numpy(), rel=0.2
        )
    assert boot.se == pytest.approx(exact.se, rel=0.2)
    assert boot.estimate == exact.estimate


def test_coverage_when_the_outcome_regression_is_right():
    """Dose independent of the covariates, quadratic truth: the polynomial in
    (T, R) holds it, so the intervals must cover. 250 draws: the binomial
    standard error of a 95% rate is 1.4 points."""
    rng = np.random.default_rng(42)
    hits = np.zeros(3)
    doses = np.array([1.0, 2.0, 3.0])
    truth = 1 + doses + 0.5 * doses**2
    for _ in range(250):
        x = rng.normal(size=200)
        t = 2 + rng.normal(size=200)
        y = 1 + t + 0.5 * t**2 + x + rng.normal(size=200)
        res = sp.dose_response(
            pd.DataFrame({"y": y, "t": t, "x": x}),
            "y",
            "t",
            ["x"],
            method="hirano_imbens",
            doses=doses,
            n_bootstrap=0,
        )
        d = res.detail
        hits += ((d.ci_lower <= truth) & (truth <= d.ci_upper)).to_numpy()
    assert np.all(hits / 250 > 0.90) and np.all(hits / 250 < 0.99)


def test_options_of_another_method_are_refused():
    df = _data()
    with pytest.raises(MethodIncompatibility, match="belong"):
        sp.dose_response(df, "y", "t", ["x"], method="dr", transform="log")
    with pytest.raises(MethodIncompatibility, match="belong"):
        sp.dose_response(df, "y", "t", ["x"], method="hirano_imbens", trim=0.01)
    with pytest.raises(MethodIncompatibility, match="treatment_model"):
        sp.dose_response(
            df,
            "y",
            "t",
            ["x"],
            method="hirano_imbens",
            outcome_model=LinearRegression(),
        )
    with pytest.raises(MethodIncompatibility, match="not defined at dose"):
        sp.dose_response(
            df[df.t > 0],
            "y",
            "t",
            ["x"],
            method="hirano_imbens",
            transform="log",
            doses=[-1.0, 2.0],
            n_bootstrap=0,
        )


# ------------------------------------------------- method='dr', density bounds


def _thin_overlap(n=300, seed=2):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = x + 0.4 * rng.normal(size=n)
    t[:4] = [9.0, -9.0, 8.5, -8.0]  # doses the covariate rules out
    y = 1 + t + 0.5 * x + rng.normal(size=n)
    return pd.DataFrame({"y": y, "t": t, "x": x})


_DR = dict(
    method="dr",
    treatment_model=LinearRegression(),
    outcome_model=LinearRegression(),
    n_folds=1,
    bandwidth=0.6,
    doses=[-1.0, 0.0, 1.0],
)


def _by_definition(df, floor=None, trim=None):
    """The pseudo-outcome curve of Kennedy et al. (2017) written out."""
    y, t, x = (df[c].to_numpy() for c in ("y", "t", "x"))
    n = len(df)
    A = np.column_stack([np.ones(n), x])
    fit = A @ np.linalg.lstsq(A, t, rcond=None)[0]
    held_out = np.empty(n)
    for fold in np.array_split(np.arange(n), 5):
        rest = np.setdiff1d(np.arange(n), fold)
        coef = np.linalg.lstsq(A[rest], t[rest], rcond=None)[0]
        held_out[fold] = A[fold] @ coef
    sq = (t - held_out) ** 2
    var = np.maximum(A @ np.linalg.lstsq(A, sq, rcond=None)[0], 1e-3 * sq.mean())
    B = np.column_stack([A, t])
    g = np.linalg.lstsq(B, y, rcond=None)[0]
    xi, keep = np.empty(n), np.ones(n, bool)
    for i in range(n):
        dens = norm.pdf(t[i], fit, np.sqrt(var))
        own = dens[i]
        if trim is not None:
            keep[i] = own * t.std(ddof=1) >= trim
        if floor is not None:
            own = max(own, floor / t.std(ddof=1))
        xi[i] = (y[i] - B[i] @ g) / own * dens.mean() + np.mean(A @ g[:2] + g[2] * t[i])
    out = []
    for dose in (-1.0, 0.0, 1.0):
        k = np.sqrt(norm.pdf((t[keep] - dose) / 0.6))
        D = np.column_stack([np.ones(keep.sum()), t[keep] - dose])
        out.append(np.linalg.lstsq(D * k[:, None], xi[keep] * k, rcond=None)[0][0])
    return np.array(out), int((~keep).sum())


def test_density_bounds_match_an_independent_implementation():
    df = _thin_overlap()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NumericalInstability) as err:
            sp.dose_response(df, "y", "t", ["x"], **_DR)
        floored = sp.dose_response(df, "y", "t", ["x"], density_floor=0.02, **_DR)
        trimmed = sp.dose_response(df, "y", "t", ["x"], trim=0.02, **_DR)
    assert "density_floor" in err.value.recovery_hint
    assert floored.detail["response"].to_numpy() == pytest.approx(
        _by_definition(df, floor=0.02)[0], rel=1e-9
    )
    curve, dropped = _by_definition(df, trim=0.02)
    assert trimmed.detail["response"].to_numpy() == pytest.approx(curve, rel=1e-9)
    assert trimmed.model_info["n_trimmed"] == dropped >= 4
    assert floored.model_info["n_floored"] == dropped


def test_bounds_that_do_not_bind_change_nothing():
    df = _data(200, 4)
    kw = dict(_DR, doses=[2.0, 3.0, 4.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = sp.dose_response(df, "y", "t", ["x", "z"], **kw)
        low = 0.5 * plain.model_info["min_scaled_density"]
        for bound in ({"density_floor": low}, {"trim": low}):
            res = sp.dose_response(df, "y", "t", ["x", "z"], **bound, **kw)
            pd.testing.assert_frame_equal(res.detail, plain.detail)


def test_floor_keeps_the_curve_when_the_outcome_model_is_right():
    """E[Y(t)] = 1 + t. The bound bites on the impossible doses; the outcome
    regression is right, so the curve stays on the truth."""
    df = _thin_overlap(1500, 6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.dose_response(df, "y", "t", ["x"], density_floor=0.02, **_DR)
    d = res.detail
    assert d.response.to_numpy() == pytest.approx([0.0, 1.0, 2.0], abs=0.35)
    assert res.model_info["n_floored"] > 0


def test_density_bound_range():
    with pytest.raises(MethodIncompatibility, match="between 0 and 1"):
        sp.dose_response(_data(), "y", "t", ["x"], method="dr", density_floor=3)
