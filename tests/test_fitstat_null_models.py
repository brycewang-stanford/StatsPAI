"""Intercept-only likelihoods behind ``sp.fitstat`` after two-part count and
tobit models. SPost is in ``reference_parity/test_spost_parity.py``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    rng = np.random.default_rng(8)
    n = 500
    d = pd.DataFrame({"x": rng.normal(size=n)})
    zero = rng.uniform(size=n) < 0.35
    d["y"] = np.where(zero, 0, rng.poisson(np.exp(0.6 + 0.4 * d.x)))
    d["few"] = rng.binomial(6, 0.6, n)  # fewer zeros than a Poisson
    d["t"] = np.clip(0.5 + d.x + rng.normal(size=n), 0.0, 2.0)
    d["w"] = rng.uniform(0.5, 2, n)
    return d


def test_hurdle_null_is_a_share_and_a_truncated_count(d) -> None:
    fs = sp.fitstat(sp.hurdle("y ~ x", data=d))
    y = d.y.to_numpy()
    pos, n0 = y[y > 0], int(np.sum(y == 0))
    share = n0 / y.size

    def nll(b: float) -> float:
        mu = np.exp(b)
        return -float((stats.poisson.logpmf(pos, mu) - np.log1p(-np.exp(-mu))).sum())

    best = optimize.minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    ref = n0 * np.log(share) + pos.size * np.log(1 - share) - best.fun
    assert fs["ll_0"] == pytest.approx(ref, abs=1e-8)
    assert fs["lr_df"] == 2


def test_zero_inflated_null_equals_the_hurdle_null_when_zeros_abound(d) -> None:
    zip_, hurdle = sp.zip_model("y ~ x", data=d), sp.hurdle("y ~ x", data=d)
    assert sp.fitstat(zip_)["ll_0"] == pytest.approx(
        sp.fitstat(hurdle)["ll_0"], rel=1e-13
    )


def test_zero_inflated_null_falls_back_to_the_count_model(d) -> None:
    """With too few zeros the inflation probability is 0 at the optimum."""
    from statspai.postestimation._fitstat_null import twopart_null_loglik

    y = d.few.to_numpy(float)
    plain = float(stats.poisson.logpmf(y, y.mean()).sum())
    assert twopart_null_loglik(y, negbin=False, inflated=True) == pytest.approx(
        plain, rel=1e-13
    )
    free = twopart_null_loglik(y, negbin=False, inflated=False)
    assert free > plain + 1  # the hurdle can lower the share of zeros


def test_two_sided_tobit_null(d) -> None:
    fs = sp.fitstat(sp.tobit(d, "t", ["x"], ll=0.0, ul=2.0))
    t = d.t.to_numpy()
    mid = (t > 0) & (t < 2)

    def nll(p):
        m, s = p[0], np.exp(p[1])
        return -(
            stats.norm.logpdf(t[mid], m, s).sum()
            + (t == 0).sum() * stats.norm.logcdf(0, m, s)
            + (t == 2).sum() * stats.norm.logsf(2, m, s)
        )

    best = optimize.minimize(nll, [0.5, 0.0], method="BFGS")
    assert fs["ll_0"] == pytest.approx(-best.fun, abs=1e-7)


def test_truncated_counts_report_their_log_likelihood(d) -> None:
    """The result's ``model_info['ll']`` is the truncation limit."""
    pos = d[d.y > 0]
    for fit in (sp.tpoisson(pos, "y", ["x"]), sp.tnbreg(pos, "y", ["x"])):
        fs = sp.fitstat(fit)
        assert fs["ll"] == fit.diagnostics["log_likelihood"] < 0
        assert fs["aic"] == pytest.approx(fit.diagnostics["aic"], rel=1e-12)


def test_weighted_tobit_is_refused(d) -> None:
    fit = sp.tobit(d, "t", ["x"], weights="w")
    with pytest.raises(MethodIncompatibility) as err:
        sp.fitstat(fit)
    assert "weights" in err.value.recovery_hint
