"""
Tests for Causal Impact module.

Uses simulated time-series data with known intervention effects.
"""

import numpy as np
import pandas as pd
import pytest

from statspai.causal_impact import CausalImpactEstimator, causal_impact
from statspai.core.results import CausalResult


@pytest.fixture
def ts_with_effect():
    """
    Time series with intervention at t=50.
    DGP: Y_t = 10 + 2*X_t + eps_t + 5*(t >= 50)
    True average causal effect = 5.0.
    Covariates absorb cross-sectional variation, no time trend.
    """
    rng = np.random.default_rng(42)
    n = 80
    t = np.arange(1, n + 1)
    X = rng.normal(3, 1, n)
    eps = rng.normal(0, 0.5, n)

    Y = 10 + 2 * X + eps
    Y[t >= 50] += 5.0

    return pd.DataFrame(
        {
            "time": t,
            "y": Y,
            "x": X,
        }
    )


@pytest.fixture
def ts_no_effect():
    """Time series with no intervention effect."""
    rng = np.random.default_rng(99)
    n = 80
    t = np.arange(1, n + 1)
    X = rng.normal(2, 1, n)
    Y = 5 + 1.5 * X + rng.normal(0, 0.3, n)

    return pd.DataFrame({"time": t, "y": Y, "x": X})


@pytest.fixture
def ts_no_covariates():
    """
    Time series without covariates.
    DGP: Y_t = 20 + eps_t + 3*(t >= 30)
    True effect = 3.0.
    """
    rng = np.random.default_rng(42)
    n = 60
    t = np.arange(1, n + 1)
    eps = rng.normal(0, 0.5, n)
    Y = 20 + eps
    Y[t >= 30] += 3.0

    return pd.DataFrame({"time": t, "y": Y})


class TestCausalImpactBasic:

    def test_basic_with_covariates(self, ts_with_effect):
        """Should detect intervention effect ≈ 5.0."""
        result = causal_impact(
            ts_with_effect,
            y="y",
            time="time",
            intervention_time=50,
            covariates=["x"],
        )

        assert isinstance(result, CausalResult)
        assert (
            abs(result.estimate - 5.0) < 2.0
        ), f"Causal Impact estimate = {result.estimate:.2f}, expected ≈ 5.0"

    def test_significance(self, ts_with_effect):
        """Effect should be statistically significant."""
        result = causal_impact(
            ts_with_effect,
            y="y",
            time="time",
            intervention_time=50,
            covariates=["x"],
        )
        assert result.pvalue < 0.05

    def test_no_covariates(self, ts_no_covariates):
        """Should work without covariates."""
        result = causal_impact(
            ts_no_covariates,
            y="y",
            time="time",
            intervention_time=30,
        )

        assert isinstance(result, CausalResult)
        assert abs(result.estimate - 3.0) < 2.0

    def test_no_effect(self, ts_no_effect):
        """With no real effect, estimate should be near zero."""
        result = causal_impact(
            ts_no_effect,
            y="y",
            time="time",
            intervention_time=50,
            covariates=["x"],
        )

        assert (
            abs(result.estimate) < 3.0
        ), f"Null effect estimate = {result.estimate:.2f}, should be ≈ 0"


class TestCausalImpactOutput:

    def test_detail_table(self, ts_with_effect):
        """Detail table should have full time series."""
        result = causal_impact(
            ts_with_effect,
            y="y",
            time="time",
            intervention_time=50,
            covariates=["x"],
        )

        detail = result.detail
        assert detail is not None
        assert len(detail) == 80
        assert "actual" in detail.columns
        assert "predicted" in detail.columns
        assert "effect" in detail.columns
        assert "post_intervention" in detail.columns

    def test_model_info(self, ts_with_effect):
        result = causal_impact(
            ts_with_effect,
            y="y",
            time="time",
            intervention_time=50,
            covariates=["x"],
        )

        info = result.model_info
        assert "intervention_time" in info
        assert info["intervention_time"] == 50
        assert "n_pre" in info
        assert "n_post" in info
        assert "avg_effect" in info
        assert "total_effect" in info
        assert "relative_effect" in info
        assert "cumulative_effect" in info

    def test_cumulative_effect(self, ts_with_effect):
        """Cumulative effect should grow over post-period."""
        result = causal_impact(
            ts_with_effect,
            y="y",
            time="time",
            intervention_time=50,
            covariates=["x"],
        )

        cum = result.model_info["cumulative_effect"]
        assert len(cum) == result.model_info["n_post"]
        # Cumulative should be monotonically increasing (positive effect)
        assert cum[-1] > cum[0]

    def test_summary(self, ts_with_effect):
        result = causal_impact(
            ts_with_effect,
            y="y",
            time="time",
            intervention_time=50,
            covariates=["x"],
        )
        s = result.summary()
        assert "Causal Impact" in s

    def test_citation(self, ts_with_effect):
        result = causal_impact(
            ts_with_effect,
            y="y",
            time="time",
            intervention_time=50,
            covariates=["x"],
        )
        assert "brodersen" in result.cite().lower()

    def test_repr(self, ts_with_effect):
        result = causal_impact(
            ts_with_effect,
            y="y",
            time="time",
            intervention_time=50,
            covariates=["x"],
        )
        assert "CausalResult" in repr(result)


class TestCausalImpactErrors:

    def test_missing_column(self, ts_with_effect):
        with pytest.raises(ValueError, match="not found"):
            causal_impact(
                ts_with_effect, y="nonexistent", time="time", intervention_time=50
            )

    def test_too_few_pre_periods(self):
        df = pd.DataFrame(
            {
                "time": [1, 2, 3, 4, 5],
                "y": [10, 11, 12, 13, 14],
            }
        )
        with pytest.raises(ValueError, match="pre-intervention"):
            causal_impact(df, y="y", time="time", intervention_time=3)

    def test_no_post_period(self):
        df = pd.DataFrame(
            {
                "time": [1, 2, 3, 4, 5],
                "y": [10, 11, 12, 13, 14],
            }
        )
        with pytest.raises(ValueError):
            causal_impact(df, y="y", time="time", intervention_time=100)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestInputChecksOct20:
    """2026-10-20 probe: invalid inputs surfaced as LinAlgError,
    UFuncTypeError or a silent NaN effect."""

    @staticmethod
    def _df():
        rng = np.random.default_rng(0)
        T = 100
        x = np.cumsum(rng.normal(size=T))
        y = 1 + 0.8 * x + rng.normal(size=T)
        y[70:] += 2
        return pd.DataFrame({"t": np.arange(T), "y": y, "x": x})

    @pytest.mark.parametrize(
        "mutate, kwargs, match",
        [
            (lambda d: d.assign(x=d.x.where(d.t != 5)), {}, "missing values"),
            (lambda d: d.assign(y=d.y.where(d.t != 80)), {}, "missing values"),
            (lambda d: pd.concat([d, d.iloc[[3]]]), {}, "unique"),
            (
                lambda d: d.assign(x2=2 * d.x),
                {"covariates": ["x", "x2"], "method": "plugin"},
                "collinear",
            ),
            (lambda d: d, {"intervention_time": "a"}, "cannot be compared"),
        ],
        ids=["nan-covariate", "nan-outcome", "duplicate-time", "collinear", "bad-time"],
    )
    def test_refused_with_a_typed_error(self, mutate, kwargs, match):
        from statspai.exceptions import MethodIncompatibility

        kw = {"covariates": ["x"], "intervention_time": 70, **kwargs}
        it = kw.pop("intervention_time")
        with pytest.raises(MethodIncompatibility, match=match):
            causal_impact(mutate(self._df()), "y", "t", it, **kw)


class TestBstsMethod:
    """method="bsts" (default since 1.62): R CausalImpact's model. The
    posterior is checked against R / Stata in
    tests/reference_parity/test_causal_impact_bsts.py; these are the
    behaviours around it."""

    @staticmethod
    def _df():
        return TestInputChecksOct20._df()

    def test_default_is_bsts_and_plugin_is_the_old_model(self):
        d = self._df()
        res = causal_impact(d, "y", "t", 70, covariates=["x"])
        assert res.model_info["method"] == "bsts"
        assert "CausalImpact" in res.method
        old = causal_impact(d, "y", "t", 70, covariates=["x"], method="plugin")
        assert old.model_info["method"] == "plugin"
        est = CausalImpactEstimator(d, "y", "t", 70, covariates=["x"], method="plugin")
        again = est._fit_plugin()
        assert old.estimate == again.estimate and old.se == again.se

    def test_result_is_the_summary_table(self):
        res = causal_impact(self._df(), "y", "t", 70, covariates=["x"], seed=3)
        s = res.model_info["summary"]
        avg = s.loc["Average"]
        assert res.estimate == avg["AbsEffect"]
        assert res.se == avg["AbsEffect.sd"]
        assert res.ci == (avg["AbsEffect.lower"], avg["AbsEffect.upper"])
        assert res.pvalue == avg["p"]
        # the cumulative row is n_post times the average one
        n_post = res.model_info["n_post"]
        assert np.isclose(s.loc["Cumulative", "AbsEffect"], n_post * avg["AbsEffect"])
        assert np.isclose(
            s.loc["Cumulative", "AbsEffect.sd"], n_post * avg["AbsEffect.sd"]
        )
        # the last cumulative effect is the cumulative row
        assert np.isclose(
            res.detail["cum_effect"].iloc[-1], s.loc["Cumulative", "AbsEffect"]
        )
        # p counts the observed sum: at least 1 / (draws + 1)
        assert res.pvalue >= 1.0 / (res.model_info["n_draws"] + 1)

    def test_seed_reproduces_and_moves(self):
        d = self._df()
        a = causal_impact(d, "y", "t", 70, covariates=["x"], seed=5)
        b = causal_impact(d, "y", "t", 70, covariates=["x"], seed=5)
        c = causal_impact(d, "y", "t", 70, covariates=["x"], seed=6)
        assert a.estimate == b.estimate and a.ci == b.ci
        assert a.estimate != c.estimate
        # but only by Monte Carlo error
        assert abs(a.estimate - c.estimate) < 0.5 * a.se

    def test_burnin_and_niter(self):
        d = self._df()
        res = causal_impact(d, "y", "t", 70, covariates=["x"], niter=1200, burnin=200)
        assert res.model_info["burnin"] == 200 and res.model_info["n_draws"] == 1000
        auto = causal_impact(d, "y", "t", 70, covariates=["x"])
        assert 1 <= auto.model_info["burnin"] < 1000
        assert auto.model_info["burnin_rule"] == "SuggestBurn(0.1)"

    def test_collinear_controls_are_allowed(self):
        # the spike-and-slab prior is proper, so R CausalImpact fits these
        d = self._df().assign(x2=lambda f: 2 * f.x)
        res = causal_impact(d, "y", "t", 70, covariates=["x", "x2"])
        assert np.isfinite(res.estimate) and res.se > 0

    def test_recovers_a_known_effect(self):
        rng = np.random.default_rng(8)
        n = 120
        x = np.cumsum(rng.normal(size=n))
        y = 3 + 1.5 * x + rng.normal(0, 0.4, n)
        y[90:] += 2.0
        d = pd.DataFrame({"t": np.arange(n), "y": y, "x": x})
        res = causal_impact(d, "y", "t", 90, covariates=["x"])
        lo, hi = res.ci
        assert lo < 2.0 < hi
        assert abs(res.estimate - 2.0) < 3 * res.se

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"method": "mcmc"}, "method"),
            ({"niter": 5}, "niter"),
            ({"niter": 100.0}, "niter"),
            ({"burnin": 1000}, "burnin"),
            ({"burnin": -1}, "burnin"),
            ({"prior_level_sd": 0.0}, "prior_level_sd"),
        ],
    )
    def test_refused_arguments(self, kwargs, match):
        from statspai.exceptions import MethodIncompatibility

        with pytest.raises(MethodIncompatibility, match=match):
            causal_impact(self._df(), "y", "t", 70, covariates=["x"], **kwargs)

    def test_short_chain_warns_and_constant_outcome_refused(self):
        from statspai.exceptions import MethodIncompatibility

        d = self._df()
        with pytest.warns(UserWarning, match="niter=200"):
            causal_impact(d, "y", "t", 70, covariates=["x"], niter=200)
        with pytest.raises(MethodIncompatibility, match="constant"):
            causal_impact(d.assign(y=1.0), "y", "t", 70, covariates=["x"])
