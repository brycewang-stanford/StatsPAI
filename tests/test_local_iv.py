"""``sp.local_iv``: known truths, identities, standard errors, refusals."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from statspai.iv import _local_iv_core as core

SEMI = {"method": "semiparametric"}
POLY = {"method": "polynomial"}


def _draw(n, seed, gain=0.8):
    """MTE(x, u) = .5 + .3 x - gain * Phi^{-1}(u); mean of x is zero."""
    rng = np.random.default_rng(seed)
    x, z, v, e = rng.normal(size=(4, n))
    p = stats.norm.cdf(0.2 + 0.3 * x + 0.8 * z)
    d = (stats.norm.cdf(v) < p).astype(float)
    y = 1 + 0.5 * x + d * (0.5 + 0.3 * x - gain * v) + 0.5 * v + 0.3 * e
    out = pd.DataFrame({"y": y, "d": d, "x": x, "z": z, "g": np.arange(n) % 50})
    return out.assign(p=p, up=stats.norm.cdf(0.5 + 0.3 * x + 0.8 * z))


@pytest.fixture(scope="module")
def df():
    return _draw(1500, 0)


@pytest.fixture(scope="module")
def big():
    return _draw(60_000, 1)


def test_normal_model_recovers_the_truth(big):
    res = sp.local_iv(big, "y", "d", "z", "x", policy="up")
    p, x = big["p"].to_numpy(), big["x"].to_numpy()

    def K(q):
        return 0.8 * stats.norm.pdf(stats.norm.ppf(q))

    level = 0.5 + 0.3 * x
    mte = level - 0.8 * stats.norm.ppf(p)
    f = stats.norm.pdf(stats.norm.ppf(p))
    up = big["up"].to_numpy()
    truth = {
        "ATE": level.mean(),
        "ATT": (p * level + K(p)).mean() / p.mean(),
        "ATU": ((1 - p) * level - K(p)).mean() / (1 - p).mean(),
        "PRTE": ((up - p) * level + K(up) - K(p)).mean() / (up - p).mean(),
        "MPRTE1": (f * mte).mean() / f.mean(),
        "MPRTE2": mte.mean(),
        "MPRTE3": (p * mte).mean() / p.mean(),
    }
    for name, value in truth.items():
        row = res.effects.loc[name]
        assert abs(row["estimate"] - value) < 4 * row["se"], name
        assert row["se"] < 0.05
    assert res.heterogeneity["essential"] < 1e-6
    assert res.heterogeneity["observed"] < 1e-6


def test_semiparametric_curve_follows_the_truth(big):
    res = sp.local_iv(big, "y", "d", "z", "x", x_points=400, **SEMI)
    u = res.mte["u"].to_numpy()
    mid = (u > 0.15) & (u < 0.85)
    truth = 0.5 - 0.8 * stats.norm.ppf(u)
    assert np.abs(res.mte["mte"].to_numpy() - truth)[mid].max() < 0.2
    beta = res.coefficients["estimate"]
    assert beta["beta0:x"] == pytest.approx(0.5, abs=0.05)
    assert beta["beta1-beta0:x"] == pytest.approx(0.3, abs=0.08)


def test_constant_effect_is_found_constant():
    d = _draw(4000, 3, gain=0.0)
    res = sp.local_iv(d, "y", "d", "z", "x", degree=1, **POLY)
    assert res.heterogeneity["essential"] > 0.01
    late = res.effects.loc["LATE"]
    assert abs(late["estimate"] - 0.5) < 4 * late["se"] + 0.1


@pytest.mark.parametrize("kw", [{}, {**POLY, "degree": 3}, {"propensity": "logit"}])
def test_identities_between_the_effects(df, kw):
    res = sp.local_iv(df, "y", "d", "z", "x", policy="up", **kw)
    est = res.effects["estimate"]
    H = np.column_stack([df["x"], np.ones(len(df)), df["z"]])
    p = core.fit_propensity(df["d"].to_numpy(), H, kw.get("propensity", "probit")).p
    share = p.mean()
    mixed = share * est["ATT"] + (1 - share) * est["ATU"]
    assert est["ATE"] == pytest.approx(mixed, rel=1e-10)
    if not kw:
        one = sp.local_iv(df, "y", "d", "z", "x", x={"x": 0.0}, u_grid=p[:40])
        curve = one.mte.sort_values("u")["mte"].to_numpy()
        slope = res.coefficients.loc["beta1-beta0:x", "estimate"]
        const = res.coefficients.loc["beta1-beta0:_cons", "estimate"]
        mills = res.coefficients.loc["k:mills", "estimate"]
        u = np.sort(p[:40])
        np.testing.assert_allclose(curve, const + mills * stats.norm.ppf(u))
        assert est["ATE"] == pytest.approx(const + slope * df["x"].mean())
        assert one.effects.loc["ATE", "estimate"] == pytest.approx(const)


def test_effects_are_integrals_of_the_curve(df):
    """The exact moments equal the weighted sum over a fine grid."""
    fam = core.KFamily("polynomial", 3)
    u = (np.arange(20_000) + 0.5) / 20_000
    k = fam.k(u)
    np.testing.assert_allclose(k.mean(axis=0), 0.0, atol=1e-8)
    for p in (0.2, 0.7):
        np.testing.assert_allclose(
            fam.K(np.array([p]))[0], k[u < p].sum(axis=0) / 20_000, atol=1e-8
        )
    step = 1e-6
    for family in (fam, core.KFamily("normal", 1)):
        at = np.array([0.1, 0.4, 0.8])
        num = (family.K(at + step) - family.K(at - step)) / (2 * step)
        np.testing.assert_allclose(family.k(at), num, atol=1e-7)
        num = (family.k(at + step) - family.k(at - step)) / (2 * step)
        np.testing.assert_allclose(family.dk(at), num, rtol=1e-6)


def test_two_stage_standard_errors_match_the_spread_of_the_estimates():
    """180 samples: mean reported SE against the spread (its error is 5%)."""
    est, se = [], []
    for seed in range(180):
        res = sp.local_iv(_draw(600, 100 + seed), "y", "d", "z", "x", policy="up")
        est.append(res.effects["estimate"].to_numpy())
        se.append(res.effects["se"].to_numpy())
    ratio = np.mean(se, axis=0) / np.std(est, axis=0, ddof=1)
    assert (np.abs(ratio - 1) < 0.2).all(), ratio


def test_bootstrap_repeats_both_stages(df):
    kw = dict(policy="up", degree=1, propensity="logit", **POLY)
    inst = df.assign(z2=df["z"] ** 2)
    analytic = sp.local_iv(inst, "y", "d", ["z", "z2"], "x", **kw)
    boot = sp.local_iv(inst, "y", "d", ["z", "z2"], "x", bootstrap=200, seed=1, **kw)
    ratio = boot.effects["se"] / analytic.effects["se"]
    assert ((ratio > 0.8) & (ratio < 1.25)).all(), ratio
    again = sp.local_iv(inst, "y", "d", ["z", "z2"], "x", bootstrap=200, seed=1, **kw)
    pd.testing.assert_frame_equal(boot.effects, again.effects)


def test_cluster_variance_with_singleton_clusters_is_the_robust_one(df):
    d = df.assign(id=np.arange(len(df)))
    robust = sp.local_iv(d, "y", "d", "z", "x").effects["se"]
    single = sp.local_iv(d, "y", "d", "z", "x", cluster="id").effects["se"]
    np.testing.assert_allclose(robust, single, rtol=1e-10)
    copies = pd.concat([d] * 3, ignore_index=True)
    clustered = sp.local_iv(copies, "y", "d", "z", "x", cluster="id").effects["se"]
    n, N, K = len(d), 3 * len(d), 5
    factor = np.sqrt(n / (n - 1) * (N - 1) / (N - K) / (n / (n - K)))
    np.testing.assert_allclose(clustered, robust * factor, rtol=1e-8)


def test_semiparametric_options(df):
    small = df.head(500)
    base = sp.local_iv(small, "y", "d", "z", "x", **SEMI)
    assert base.effects["se"].isna().all()
    fine = sp.local_iv(small, "y", "d", "z", "x", x_points=500, **SEMI)
    np.testing.assert_allclose(
        base.effects["estimate"], fine.effects["estimate"], atol=2e-3
    )
    part = sp.local_iv(small, "y", "d", "z", "x", rescale=False, **SEMI)
    share = len(part.mte) / 99
    assert part.effects.loc["ATE", "estimate"] == pytest.approx(
        share * base.effects.loc["ATE", "estimate"], rel=1e-10
    )
    boot = sp.local_iv(
        small, "y", "d", "z", None, bootstrap=20, seed=2, cluster="g", **SEMI
    )
    assert (boot.effects["se"] > 0).all()
    assert "cluster bootstrap" in boot.summary()


def test_local_polynomial_is_weighted_least_squares():
    rng = np.random.default_rng(4)
    x = rng.uniform(size=200)
    y = np.column_stack([np.sin(4 * x), x**2])
    for kernel, fun in (
        ("gaussian", lambda t: np.exp(-t * t / 2)),
        ("epanechnikov", lambda t: np.clip(1 - t * t / 5, 0, None)),
    ):
        w = np.sqrt(fun((x - 0.4) / 0.1))
        V = np.vander(x - 0.4, 3, increasing=True) * w[:, None]
        want = np.linalg.lstsq(V, y * w[:, None], rcond=None)[0]
        for order in (0, 1):
            got = core.local_polynomial(
                np.array([0.4]), x, y, np.array([0.1]), 2, kernel, order
            )
            np.testing.assert_allclose(got[0], want[order], rtol=1e-8)


def test_linear_first_stage_is_clipped_with_a_warning(df):
    with pytest.warns(UserWarning, match="outside"):
        res = sp.local_iv(df, "y", "d", "z", "x", propensity="linear", **POLY)
    assert any("outside [0, 1]" in note for note in res.model_info["notes"])


def test_outputs(df):
    import matplotlib

    matplotlib.use("Agg")
    res = sp.local_iv(df, "y", "d", "z", ["x", "I(x**2)"])
    assert "essential heterogeneity" in repr(res)
    tidy = res.tidy()
    assert list(tidy["term"])[:4] == ["ATE", "ATT", "ATU", "LATE"]
    np.testing.assert_allclose(tidy["conf_low"], res.effects["ci_lower"], rtol=1e-12)
    wide = res.tidy(conf_level=0.99)
    assert (wide["conf_high"] > tidy["conf_high"]).all()
    stata = sp.local_iv(df, "y", "d", "z", "x", parity="stata")  # t quantiles
    np.testing.assert_allclose(
        stata.tidy()["conf_high"], stata.effects["ci_upper"], rtol=1e-12
    )
    json.dumps(res.to_dict())
    ax = res.plot()
    assert ax.get_xlabel().startswith("Unobserved")
    narrow = sp.local_iv(df.query("p > .3 and p < .7"), "y", "d", "z", "x")
    assert "extrapolate" in narrow.summary()
    import matplotlib.pyplot as plt

    plt.close("all")


@pytest.mark.parametrize(
    "kw, error, match",
    [
        ({"method": "spline"}, MethodIncompatibility, "method"),
        ({"vce": "cluster"}, MethodIncompatibility, "go together"),
        ({"vce": "iid"}, MethodIncompatibility, "iid"),
        ({"propensity": "linear"}, MethodIncompatibility, "inside"),
        ({"degree": 0, **POLY}, MethodIncompatibility, "at least 1"),
        ({"instruments": []}, IdentificationFailure, "no instrument"),
        ({"treat": "x"}, MethodIncompatibility, "0/1"),
        ({"x": {"z": 1.0}}, MethodIncompatibility, "each covariate"),
        ({"policy": "x"}, MethodIncompatibility, "propensity scores"),
        ({"instruments": "x"}, IdentificationFailure, "collinear"),
        ({"u_grid": [0.0, 0.5]}, MethodIncompatibility, "u_grid"),
        ({"u_grid": [0.5], "parity": "stata"}, MethodIncompatibility, "fixes"),
        ({"instruments": "perfect"}, IdentificationFailure, "separates|overlap"),
        ({"instruments": "binary", "covariates": None}, IdentificationFailure, "coll"),
    ],
)
def test_refusals(df, kw, error, match):
    sign = np.where(df["d"] == 1, 1.0, -1.0)
    d = df.assign(perfect=sign * (1 + df["x"].abs()), binary=(df["z"] > 0) * 1.0)
    args = {"y": "y", "treat": "d", "instruments": "z", "covariates": "x", **kw}
    with pytest.raises(error, match=match):
        sp.local_iv(d, **args)


def test_too_few_rows(df):
    with pytest.raises(DataInsufficient, match="too few"):
        sp.local_iv(df.head(6), "y", "d", "z", "x")
