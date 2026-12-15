"""``sp.bayes_recurrent`` and ``sp.bayes_apc``: exact posteriors by
quadrature, identities between models, and input checks."""

import numpy as np
import pandas as pd
import pytest
from scipy import special

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _events(n=24, seed=11, shape=1.5, sd=0.7):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        u, t, end = rng.normal(0, sd), 0.0, rng.uniform(1.5, 4.0)
        while t < end:
            gap = rng.weibull(shape) * np.exp(-(0.2 + 0.6 * (i % 2) + u) / shape)
            rows.append((i, i % 2, t, min(t + gap, end), int(t + gap < end)))
            t += gap
    return pd.DataFrame(rows, columns=["id", "x", "start", "stop", "event"])


@pytest.fixture(scope="module")
def events():
    return _events()


def _quadrature(d, a, b):
    """No covariates: the frailty by Gauss-Hermite, then a grid over the
    constant, the log shape and the log sd. Priors written from the docs."""
    g, y = d["id"].to_numpy(), d["event"].to_numpy(dtype=float)
    z, w = np.polynomial.hermite_e.hermegauss(30)
    lw = np.log(w / w.sum())
    A = np.linspace(-1.2, 1.8, 41)
    V = np.linspace(-0.6, 0.8, 36)
    # down to sd = 0.001: with a weak frailty much of the mass is near zero
    S = np.linspace(-7.0, 0.9, 64)
    D = np.bincount(g, y)
    lp = np.empty((41, len(V), len(S)))
    la, lb = a > 0, np.log(b)
    loga = np.log(np.where(la, a, 1.0))
    for j, v in enumerate(V):
        p = np.exp(v)
        H = np.bincount(g, np.exp(p * lb) - np.where(la, np.exp(p * loga), 0.0))
        base = (y * (v + (p - 1) * lb)).sum() + v - p  # Gamma(1, 1) on exp(v)
        for k, t in enumerate(S):
            s = np.exp(t)
            eta = A[:, None] + s * z
            ll = D[:, None, None] * eta - H[:, None, None] * np.exp(eta)
            lp[:, j, k] = (
                special.logsumexp(ll + lw, axis=2).sum(axis=0) + base - s * s / 2 + t
            )
    lp -= 0.5 * A[:, None, None] ** 2 / 100.0
    q = np.exp(lp - lp.max())
    q /= q.sum()
    return (
        q.sum(axis=(1, 2)) @ A,
        q.sum(axis=(0, 2)) @ np.exp(V),
        q.sum(axis=(0, 1)) @ np.exp(S),
    )


@pytest.mark.parametrize("timescale", ["gap", "calendar"])
def test_weibull_frailty_by_quadrature(events, timescale):
    fit = sp.bayes_recurrent(
        "stop + event ~ 1",
        events,
        id="id",
        entry="start",
        timescale=timescale,
        draws=2500,
        burnin=200,
        seed=2,
    )
    a, b = events["start"].to_numpy(), events["stop"].to_numpy()
    if timescale == "gap":
        a, b = np.zeros(len(b)), b - a
    for nm, v in zip(("Intercept", "shape", "sd:frailty"), _quadrature(events, a, b)):
        row = fit.table.loc[nm]
        assert abs(row["mean"] - v) < 4 * row["mcse"]


def test_starts_are_found_within_subject(events):
    """Without entry= the start is the subject's previous stop; subjects may
    be interleaved."""
    kw = dict(id="id", draws=100, burnin=50, seed=4)
    a = sp.bayes_recurrent("stop + event ~ x", events, entry="start", **kw)
    b = sp.bayes_recurrent("stop + event ~ x", events, **kw)
    assert a.draws.to_numpy() == pytest.approx(b.draws.to_numpy(), rel=1e-7)
    mixed = events.sort_values("stop")
    c = sp.bayes_recurrent("stop + event ~ x", mixed, **kw)
    assert c.model_info["time_at_risk"] == pytest.approx(a.model_info["time_at_risk"])


def test_exponential_and_one_piece_are_the_same_model(events):
    kw = dict(id="id", draws=300, burnin=50, seed=6)
    a = sp.bayes_recurrent("stop + event ~ x", events, baseline="exponential", **kw)
    b = sp.bayes_recurrent(
        "stop + event ~ x", events, baseline="piecewise", cuts=1, **kw
    )
    assert b.draws.to_numpy() == pytest.approx(a.draws.to_numpy(), rel=1e-5, abs=1e-6)
    ll = a.log_lik(index=np.arange(3)) - b.log_lik(index=np.arange(3))
    assert ll == pytest.approx(np.zeros_like(ll), abs=1e-5)


def test_piecewise_hazard_closed_form(events):
    """No covariates and no frailty: with a vague normal prior each log
    hazard has (nearly) the log-gamma posterior of the gamma conjugate."""
    cuts = [0.2, 0.5]
    fit = sp.bayes_recurrent(
        "stop + event ~ 1",
        events,
        id="id",
        frailty=False,
        baseline="piecewise",
        cuts=cuts,
        prior_var=1e6,
        draws=3000,
        burnin=100,
        seed=1,
    )
    gap = (events["stop"] - events["start"]).to_numpy()
    e = np.array([0, 0.2, 0.5, np.inf])
    expo = np.clip(np.minimum(gap[:, None], e[1:]) - e[:-1], 0, None).sum(axis=0)
    piece = np.searchsorted(e, gap, side="left") - 1
    d = np.bincount(piece, events["event"], minlength=3)
    # flat prior on the log hazard: hazard ~ Gamma(d, expo)
    mean, sd = special.digamma(d) - np.log(expo), np.sqrt(special.polygamma(1, d))
    assert (np.abs(fit.params - mean) < 4 * fit.table["mcse"]).all()
    assert fit.std_errors.to_numpy() == pytest.approx(sd, rel=0.08)


def test_survival_curve(events):
    fit = sp.bayes_recurrent("stop + event ~ x", events, id="id", draws=400, seed=3)
    new = pd.DataFrame({"x": [0, 1]}, index=["a", "b"])
    s = fit.survival(new, [0.3, 1.0], frailty="typical")
    r = fit.draws
    H = np.exp(r["Intercept"] + r["x"]) * 0.3 ** r["shape"]
    got = s[(s["row"] == "b") & (s["time"] == 0.3)]["survival"].iloc[0]
    assert got == pytest.approx(np.exp(-H).mean())
    assert list(fit.hazard_ratios().index) == ["x"]
    assert len(fit.frailties) == 24


def test_bad_survival_input(events):
    with pytest.raises(MethodIncompatibility, match="do not end after"):
        g = events.assign(stop=events["stop"] - events["start"])
        sp.bayes_recurrent("stop + event ~ x", g, id="id")
    with pytest.raises(MethodIncompatibility, match="timescale"):
        sp.bayes_recurrent("stop + event ~ x", events, id="id", timescale="total")
    with pytest.raises(MethodIncompatibility, match="time \\+ event"):
        sp.bayes_recurrent("stop ~ x", events, id="id")
    with pytest.raises(DataInsufficient, match="events"):
        sp.bayes_recurrent("stop + event ~ x", events.assign(event=0), id="id")
    with pytest.raises(MethodIncompatibility, match="collinear"):
        e = events.assign(w=1.0)
        sp.bayes_recurrent("stop + event ~ x + w", e, id="id")
    with pytest.raises(MethodIncompatibility, match="nobody is at risk"):
        sp.bayes_recurrent(
            "stop + event ~ x", events, id="id", baseline="piecewise", cuts=[1, 90]
        )


# ------------------------------------------------------- age-period-cohort


@pytest.fixture(scope="module")
def rates():
    rng = np.random.default_rng(9)
    a, p = (v.ravel() for v in np.meshgrid(np.arange(6), np.arange(5)))
    d = pd.DataFrame({"a": a, "p": p, "n": 4000.0})
    eta = -5 + 0.5 * a - 0.03 * a**2 + 0.1 * np.sin(p) + 0.1 * (p - a)
    d["y"] = rng.poisson(d["n"] * np.exp(eta))
    return d


def test_drift_moves_slopes_and_not_rates(rates):
    """The trend shared by the three effects is a convention: giving it to
    cohort or to period leaves the fitted rates and the prior of their
    curvatures unchanged."""
    kw = dict(exposure="n", draws=1500, burnin=200, seed=2)
    c = sp.bayes_apc(rates, "y", "a", "p", drift="cohort", **kw)
    q = sp.bayes_apc(rates, "y", "a", "p", drift="period", **kw)
    rc, rq = np.log(c.posterior_epred()), np.log(q.posterior_epred())
    ess = min(c.table["ess"].min(), q.table["ess"].min())
    se = np.sqrt((rc.var(axis=0) + rq.var(axis=0)) / ess)
    assert (np.abs(rc.mean(axis=0) - rq.mean(axis=0)) < 4 * se).all()
    per = c.draws[[f"period[{i}]" for i in range(5)]].to_numpy()
    assert np.abs(per.sum(axis=1)).max() < 1e-8
    assert np.abs(per @ np.arange(5)).max() < 1e-7
    coh = q.draws[[f"cohort[{i}]" for i in range(-5, 5)]].to_numpy()
    assert np.abs(coh @ np.arange(10)).max() < 1e-7
    assert (
        np.abs(per @ np.arange(5)).max()
        < np.abs(
            q.draws[[f"period[{i}]" for i in range(5)]].to_numpy() @ np.arange(5)
        ).max()
    )


def test_apc_agrees_with_nested_laplace(rates):
    pr = ("pc", 1.0, 0.05)
    fit = sp.bayes_apc(
        rates,
        "y",
        "a",
        "p",
        exposure="n",
        smooth_prior=pr,
        draws=2000,
        burnin=300,
        seed=5,
    )
    g = sp.inla(
        "y ~ 0",
        rates.assign(c=rates["p"] - rates["a"]),
        effects={
            "a": {"model": "rw2", "constraint": None, "prior": pr},
            "p": {"model": "rw2", "constraint": "trend", "prior": pr},
            "c": {"model": "rw2", "prior": pr},
        },
        family="poisson",
        exposure="n",
    )
    ref = np.concatenate([g.effects[k]["mean"].to_numpy() for k in "apc"])
    t = fit.table.iloc[: len(ref)]
    # Monte Carlo error plus 0.05 sd for the Laplace approximation
    tol = 4 * t["mcse"].to_numpy() + 0.05 * t["sd"].to_numpy()
    assert (np.abs(t["mean"].to_numpy() - ref) < tol).all()


def test_apc_input(rates):
    with pytest.raises(MethodIncompatibility, match="order"):
        sp.bayes_apc(rates, "y", "a", "p", order=3)
    with pytest.raises(MethodIncompatibility, match="exposure= is for"):
        sp.bayes_apc(rates, "y", "a", "p", exposure="n", trials="n")
    with pytest.raises(DataInsufficient, match="cases"):
        sp.bayes_apc(rates.assign(y=0), "y", "a", "p")
    with pytest.raises(MethodIncompatibility, match="unknown entries"):
        sp.bayes_apc(rates, "y", "a", "p", smooth_prior={"ages": ("pc", 1, 0.1)})
