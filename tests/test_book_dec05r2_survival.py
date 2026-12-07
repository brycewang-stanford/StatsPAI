"""Round-2 book fixes, survival: Gompertz / inverse-Gaussian / shared
frailty in ``sp.survreg``, ``sp.gformula_survival`` and ``sp.snaft``.

Stata reference numbers on the shared fixtures live in
``tests/reference_parity/test_survreg_gompertz_frailty_stata_parity.py``,
``test_gformula_survival_stata_parity.py`` and ``test_snaft_whatif_parity.py``;
this file holds the book examples, identities and edge cases.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

from statspai.exceptions import MethodIncompatibility  # noqa: E402

# Rabe-Hesketh and Skrondal, angina8.dta (exercise times, 21 subjects x 2
# regimes x 4 occasions), in file order.
_SECOND = [
    150,
    172,
    118,
    143,
    136,
    445,
    393,
    226,
    205,
    287,
    211,
    207,
    250,
    306,
    206,
    224,
    221,
    244,
    147,
    250,
    215,
    232,
    258,
    268,
    150,
    290,
    205,
    210,
    235,
    248,
    298,
    207,
    87,
    157,
    135,
    105,
    129,
    121,
    110,
    102,
    301,
    357,
    388,
    388,
    425,
    580,
    613,
    514,
    342,
    390,
    441,
    468,
    441,
    504,
    519,
    484,
    215,
    210,
    188,
    189,
    208,
    264,
    210,
    172,
    131,
    125,
    99,
    115,
    154,
    110,
    123,
    105,
    108,
    114,
    136,
    111,
    89,
    145,
    172,
    123,
    228,
    224,
    251,
    206,
    250,
    230,
    264,
    216,
    190,
    199,
    243,
    222,
    147,
    403,
    290,
    208,
    234,
    249,
    267,
    241,
    231,
    540,
    370,
    316,
    218,
    194,
    197,
    223,
    224,
    432,
    291,
    212,
    199,
    329,
    197,
    176,
    152,
    733,
    492,
    303,
    406,
    431,
    448,
    328,
    417,
    743,
    566,
    391,
    194,
    168,
    168,
    159,
    213,
    250,
    150,
    180,
    277,
    264,
    276,
    251,
    490,
    559,
    557,
    439,
    424,
    512,
    560,
    478,
    406,
    651,
    624,
    554,
    234,
    232,
    281,
    237,
    229,
    327,
    280,
    321,
    227,
    199,
    223,
    227,
    265,
    565,
    504,
    517,
]
_CENSORED = {5, 6, 53, 54, 55, 101, 117, 125, 141, 142, 165, 166, 167}


@pytest.fixture(scope="module")
def angina() -> pd.DataFrame:
    n = len(_SECOND)
    idx = np.arange(n)
    df = pd.DataFrame(
        {
            "second": np.asarray(_SECOND, float),
            "uncen": [0.0 if i in _CENSORED else 1.0 for i in range(n)],
            "subj": idx // 8 + 1,
            "regime": (idx // 4) % 2,
            "occ": idx % 4 + 1,
        }
    )
    df["treat"] = ((df.regime == 1) & (df.occ > 1)).astype(float)
    for k in (2, 3, 4):
        df[f"occ{k}"] = (df.occ == k).astype(float)
    return df


def _sr(df: pd.DataFrame, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.survreg(data=df, **kw)


# ---------------------------------------------------------------- survreg


def test_book_lognormal_shared_gamma_frailty(angina):
    """Rabe-Hesketh and Skrondal 15.10.1:
    ``streg i.occ treat, distribution(lognormal) shared(subj)
    frailty(gamma)`` (Stata 18, after ``stset second, failure(uncen)
    id(id)``)."""
    r = _sr(
        angina,
        duration="second",
        event="uncen",
        x=["occ2", "occ3", "occ4", "treat"],
        dist="lognormal",
        shared="subj",
    )
    names = ["occ2", "occ3", "occ4", "treat", "_cons", "log(sigma)", "log(theta)"]
    b = [
        1.14515934842604e-01,
        2.16563923506189e-02,
        -9.27118681910131e-02,
        1.99280830392084e-01,
        5.18272016798052e00,
        -1.33140377553020e00,
        6.18954658772864e-01,
    ]
    se = [
        6.98113649144699e-02,
        6.97459256895176e-02,
        6.89199365403408e-02,
        5.75946761776735e-02,
        7.82714187114481e-02,
        1.06508607693908e-01,
        3.41724757657467e-01,
    ]
    np.testing.assert_allclose(r.params[names].to_numpy(), b, rtol=1e-6)
    np.testing.assert_allclose(r.std_errors[names].to_numpy(), se, rtol=1e-6)
    assert r.model_info["ll_log_time"] == pytest.approx(-7.37912880572093e01, rel=1e-9)
    # LR test of theta = 0: chibar2(01) = 99.88 (Stata output)
    assert r.model_info["lr_theta_chi2"] == pytest.approx(99.88, abs=5e-3)
    assert r.model_info["n_groups"] == 21
    assert r.model_info["frailty"] == "gamma"  # assumed, as Stata does


@pytest.mark.parametrize("kind", ["gamma", "invgaussian"])
def test_shared_frailty_with_singleton_groups_is_unshared(angina, kind):
    """Identity: a shared frailty whose groups are single rows is the
    row-level frailty (the group likelihood reduces to the unshared one)."""
    kw = dict(duration="second", event="uncen", x=["treat"], dist="weibull")
    df = angina.assign(row=np.arange(len(angina)))
    a = _sr(df, frailty=kind, **kw)
    b = _sr(df, frailty=kind, shared="row", **kw)
    np.testing.assert_allclose(b.params.to_numpy(), a.params.to_numpy(), rtol=1e-6)
    assert b.model_info["ll"] == pytest.approx(a.model_info["ll"], rel=1e-10)


def test_ph_metric_of_frailty_model_is_reparameterisation(angina):
    """Identity: PH coefficients of the Weibull frailty fit are
    ``-b_aft / sigma`` and log(theta) is unchanged."""
    kw = dict(
        duration="second",
        event="uncen",
        x=["treat"],
        dist="weibull",
        frailty="invgaussian",
    )
    aft = _sr(angina, **kw)
    ph = _sr(angina, metric="ph", **kw)
    sigma = np.exp(aft.params["log(sigma)"])
    assert ph.params["treat"] == pytest.approx(-aft.params["treat"] / sigma, rel=1e-10)
    assert ph.params["ln_p"] == pytest.approx(-aft.params["log(sigma)"], rel=1e-10)
    assert ph.params["log(theta)"] == pytest.approx(aft.params["log(theta)"], rel=1e-12)


def test_gompertz_nests_the_exponential():
    """Data drawn from a constant hazard: the Gompertz gamma is near 0
    and the Gompertz log-likelihood is at least the exponential's (nested,
    gamma = 0)."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=800)
    t = rng.exponential(1 / np.exp(-1.0 + 0.5 * x))
    df = pd.DataFrame({"t": t, "d": 1, "x": x})
    g = _sr(df, duration="t", event="d", x=["x"], dist="gompertz")
    e = _sr(df, duration="t", event="d", x=["x"], dist="exponential", metric="ph")
    assert g.model_info["ll"] >= e.model_info["ll"] - 1e-9
    assert abs(g.params["gamma"]) < 3 * g.std_errors["gamma"]
    assert g.params["x"] == pytest.approx(e.params["x"], abs=0.05)


def test_survreg_refusals(angina):
    kw = dict(duration="second", event="uncen", x=["treat"])
    with pytest.raises(MethodIncompatibility, match="accelerated-failure-time"):
        _sr(angina, dist="gompertz", metric="aft", **kw)
    with pytest.raises(MethodIncompatibility, match="proportional-hazards form"):
        _sr(angina, dist="lognormal", metric="ph", **kw)
    with pytest.raises(MethodIncompatibility, match="not available"):
        _sr(angina, frailty="lognormal", **kw)
    with pytest.raises(MethodIncompatibility, match="shared frailty"):
        _sr(angina, shared="subj", robust="robust", **kw)
    with pytest.raises(MethodIncompatibility, match="group column"):
        _sr(angina, shared="nope", **kw)


# ------------------------------------------------------ gformula_survival


def _discrete_data(seed: int = 0, n: int = 600, K: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    a = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(float)
    h = 1 / (1 + np.exp(-(-2.0 + 0.5 * a + 0.4 * x)))
    t = np.minimum(rng.geometric(h), K)
    died = (t < K) | (rng.random(n) < h)
    return pd.DataFrame({"t": t, "d": died.astype(int), "a": a, "x": x})


def test_saturated_hazard_model_reproduces_kaplan_meier():
    """Identity: with hazard model ``a * C(time)`` (saturated) and no
    covariates, the standardised survival in each arm is that arm's
    Kaplan-Meier curve (product of 1 - d_k / n_k)."""
    df = _discrete_data()
    r = sp.gformula_survival(
        df, duration="t", event="d", treat="a", formula="a * C(time)"
    )
    for arm in (0, 1):
        g = df[df.a == arm]
        s, km = 1.0, []
        for k in range(1, 7):
            at_risk = (g.t >= k).sum()
            dead = ((g.t == k) & (g.d == 1)).sum()
            s *= 1 - dead / at_risk
            km.append(s)
        np.testing.assert_allclose(r.curves[f"S{arm}"].to_numpy()[1:], km, rtol=1e-9)


def test_gformula_survival_result_protocol():
    r = sp.gformula_survival(
        _discrete_data(1), duration="t", event="d", treat="a", formula="a + time + x"
    )
    assert r.curves["S0"].iloc[0] == 1.0 and r.curves["se_diff"].iloc[0] == 0.0
    assert r.estimate == pytest.approx(r.survival[1] - r.survival[0], rel=1e-12)
    assert r.ci[0] < r.estimate < r.ci[1]
    assert set(r.params.index) == {"S0", "S1", "diff"}
    assert "g-formula" in r.summary()


def test_gformula_survival_refusals():
    df = _discrete_data()
    kw = dict(duration="t", event="d", treat="a")
    with pytest.raises(MethodIncompatibility, match="whole number"):
        sp.gformula_survival(df.assign(t=df.t + 0.5), formula="a + time", **kw)
    with pytest.raises(MethodIncompatibility, match="time_var"):
        sp.gformula_survival(df.assign(time=1), formula="a + time", **kw)
    with pytest.raises(MethodIncompatibility, match="binary"):
        sp.gformula_survival(df.assign(a=2.0), formula="a + time", **kw)


# ------------------------------------------------------------------ snaft


def _snaft_data(seed: int = 2, n: int = 500, K: float = 10.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    a = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(float)
    t0 = rng.exponential(6 * np.exp(0.3 * x))
    t = t0 * np.exp(-0.4 * a)  # T^{a=0} = T exp(psi A), psi = 0.4
    return pd.DataFrame(
        {"t": np.minimum(t, K), "d": (t <= K).astype(int), "a": a, "x": x}
    )


def test_snaft_recovers_psi_in_simulation():
    r = sp.snaft(
        _snaft_data(), duration="t", event="d", treat="a", horizon=10, covariates=["x"]
    )
    assert r.ci[0] < 0.4 < r.ci[1]
    assert r.time_ratio == pytest.approx(np.exp(-r.psi), rel=1e-12)


def test_snaft_jump_points_come_from_events_only():
    """Rows alive at the horizon never have their counterfactual time
    observed, so the statistic jumps at the same psi with or without them
    (the book's Program 17.5 keeps the deaths only); only the centring of
    the variance differs."""
    df = _snaft_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = np.asarray(sp.logit("a ~ x", data=df).predict(df), float)
    df["p"] = p
    full = sp.snaft(df, duration="t", event="d", treat="a", horizon=10, propensity="p")
    dead = sp.snaft(
        df[df.d == 1], duration="t", event="d", treat="a", horizon=10, propensity="p"
    )
    np.testing.assert_array_equal(full.profile["lower"], dead.profile["lower"])
    assert full.n_events == dead.n_events == dead.n
    assert full.n == len(df)


def test_snaft_refusals():
    df = _snaft_data()
    kw = dict(duration="t", event="d", treat="a", horizon=10)
    with pytest.raises(MethodIncompatibility, match="exactly one"):
        sp.snaft(df, **kw)
    early = df.copy()
    early.loc[early.index[0], ["t", "d"]] = [1.0, 0]
    with pytest.raises(MethodIncompatibility, match="censored before the horizon"):
        sp.snaft(early, covariates=["x"], **kw)
