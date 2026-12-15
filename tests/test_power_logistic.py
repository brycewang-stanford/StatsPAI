"""Known truths of ``sp.power_logistic`` and ``sp.power("logistic")``.

The comparison with R WebPower is in
``tests/reference_parity/test_power_logistic_parity.py``.
"""

import math

import numpy as np
import pytest
from scipy import integrate, special, stats

import statspai as sp
from statspai.exceptions import ConvergenceFailure, MethodIncompatibility


def test_binary_predictor_has_the_closed_form_variance():
    """Var(log odds ratio) = 1/(n0 p0 q0) + 1/(n1 p1 q1)."""
    r = sp.power_logistic(n=240, p0=0.2, p1=0.35, parameter=0.25)
    v = 1 / (0.75 * 0.2 * 0.8) + 1 / (0.25 * 0.35 * 0.65)
    assert r.params["unit_variance"] == pytest.approx(v, rel=1e-12)
    shift = math.sqrt(240 / v) * (special.logit(0.35) - special.logit(0.2))
    z = stats.norm.isf(0.025)
    power = stats.norm.sf(z - shift) + stats.norm.cdf(-z - shift)
    assert r.power == pytest.approx(power, rel=1e-12)


def test_three_spellings_of_the_effect_agree():
    a = sp.power_logistic(n=200, p0=0.2, p1=0.4)
    b = sp.power_logistic(n=200, p0=0.2, odds_ratio=(0.4 / 0.6) / (0.2 / 0.8))
    c = sp.power("logistic", n=200, p0=0.2, effect_size=a.effect_size)
    assert a.power == pytest.approx(b.power, rel=1e-12)
    assert a.power == pytest.approx(c.power, rel=1e-12)
    assert a.params["p1"] == pytest.approx(0.4, rel=1e-12)


@pytest.mark.parametrize(
    "family, parameter, pdf, lo, hi",
    [
        ("normal", (0.5, 2.0), stats.norm(0.5, 2.0).pdf, -20, 21),
        ("lognormal", (0.0, 0.5), stats.lognorm(0.5).pdf, 0, 60),
        ("exponential", 0.5, stats.expon(scale=2.0).pdf, 0, 90),
        ("uniform", (-1.0, 3.0), stats.uniform(-1, 4).pdf, -1, 3),
    ],
)
@pytest.mark.parametrize("b1", [0.4, 25.0])
def test_variance_is_the_inverse_expected_information(
    family, parameter, pdf, lo, hi, b1
):
    b0 = special.logit(0.2)
    c = -b0 / b1  # the probability jumps here when b1 is large
    cuts = sorted(
        {lo, hi, *(v for v in (c - 2, c - 0.2, c, c + 0.2, c + 2) if lo < v < hi)}
    )

    def moment(k):
        def f(x):
            eta = b0 + b1 * x
            return x**k * special.expit(eta) * special.expit(-eta) * pdf(x)

        return sum(
            integrate.quad(f, a, b, epsabs=0, epsrel=1e-11, limit=200)[0]
            for a, b in zip(cuts[:-1], cuts[1:])
        )

    m0, m1, m2 = moment(0), moment(1), moment(2)
    r = sp.power_logistic(
        n=100, p0=0.2, effect_size=b1, family=family, parameter=parameter
    )
    assert r.params["unit_variance"] == pytest.approx(m0 / (m0 * m2 - m1**2), rel=1e-8)


def test_solving_for_n_and_for_the_effect_invert_the_power():
    r = sp.power_logistic(p0=0.1, p1=0.2, power=0.9, alpha=0.01)
    exact = r.params["n_exact"]
    assert r.n == math.ceil(exact)
    back = sp.power_logistic(n=exact, p0=0.1, p1=0.2, alpha=0.01)
    assert back.power == pytest.approx(0.9, rel=1e-10)
    m = sp.mde("logistic", n=300, p0=0.1, family="normal", alternative="less")
    assert m.effect_size < 0
    again = sp.power_logistic(
        n=300, effect_size=m.effect_size, p0=0.1, family="normal", alternative="less"
    )
    assert again.power == pytest.approx(0.8, rel=1e-10)


def test_simulated_rejection_rate():
    """3000 samples of size 400; the Monte Carlo error of the rate is 0.009."""
    rng = np.random.default_rng(2)
    n, b0, b1 = 400, special.logit(0.3), 0.3
    x = rng.normal(size=(3000, n))
    y = rng.random((3000, n)) < special.expit(b0 + b1 * x)
    b = np.zeros((3000, 2))
    for _ in range(7):  # Newton for every sample at once
        p = special.expit(b[:, :1] + b[:, 1:] * x)
        w, e = p * (1 - p), y - p
        s0, s1, s2 = w.sum(1), (w * x).sum(1), (w * x * x).sum(1)
        g0, g1 = e.sum(1), (e * x).sum(1)
        det = s0 * s2 - s1**2
        b += np.column_stack([(s2 * g0 - s1 * g1) / det, (s0 * g1 - s1 * g0) / det])
    z = b[:, 1] / np.sqrt(s0 / det)
    rate = np.mean(np.abs(z) > 1.959964)
    r = sp.power_logistic(n=n, p0=0.3, effect_size=b1, family="normal")
    assert abs(r.power - rate) < 0.03


def test_power_curve_and_no_effect():
    r = sp.power("logit", n=range(50, 300, 50), p0=0.3, p1=0.5)
    assert len(r.power) == 5 and np.all(np.diff(r.power) > 0)
    null = sp.power_logistic(n=100, p0=0.3, p1=0.3)
    assert null.power == pytest.approx(0.05, rel=1e-12)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n": 100, "effect_size": 0.3}, "p0= is missing"),
        ({"n": 100, "p0": 0.2}, "exactly two"),
        ({"n": 100, "p0": 0.2, "p1": 0.3, "power": 0.8}, "exactly two"),
        ({"n": 100, "p0": 0.2, "p1": 0.3, "odds_ratio": 2}, "one effect"),
        ({"n": 100, "p0": 1.2, "p1": 0.3}, "probabilities"),
        ({"n": 100, "p0": 0.2, "p1": 0.3, "family": "gamma"}, "family"),
        ({"n": 100, "p0": 0.2, "p1": 0.3, "parameter": (0, 1)}, "parameter"),
        ({"power": 0.8, "p0": 0.2, "p1": 0.1, "alternative": "greater"}, "wrong side"),
        ({"power": 0.8, "p0": 0.2, "p1": 0.2}, "no sample size"),
    ],
)
def test_bad_requests(kwargs, match):
    with pytest.raises(MethodIncompatibility, match=match):
        sp.power_logistic(**kwargs)


def test_unreachable_power_says_so():
    with pytest.raises(ConvergenceFailure, match="largest power"):
        sp.mde("logistic", n=20, p0=0.01)
