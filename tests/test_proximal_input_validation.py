"""Fail-loud input validation for the proximal / negative-control family.

These estimators previously sliced ``data[[cols]].dropna()`` with no checks,
so a typo'd column name surfaced as a cryptic ``KeyError: "['x'] not in
index"`` and an empty / all-NaN / single-row frame produced a *silent NaN*
ATE from the downstream linear algebra — exactly the "吞异常返回 NaN"
anti-pattern design principle 7 forbids.

This suite pins the hardened contract: every malformed input now raises
``sp.StatsPAIError`` (the agent-native umbrella; data-size failures use
``DataInsufficient``, also a ``ValueError``), while the happy path is
numerically untouched.  A treatment bridge of ``proximal_regression`` that
cannot be fitted raises too: there is no fallback to a constant propensity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceFailure, DataInsufficient, StatsPAIError


@pytest.fixture(scope="module")
def good():
    rng = np.random.default_rng(0)
    n = 300
    U = rng.normal(size=n)
    X = rng.normal(size=n)
    D = (0.5 * U + 0.3 * X + rng.normal(size=n) > 0).astype(int)
    return pd.DataFrame(
        dict(
            Y=1.5 * D + 1.0 * U + 0.5 * X + rng.normal(size=n),
            D=D,
            X=X,
            NCE=0.8 * U + rng.normal(size=n) * 0.5,
            NCO=0.8 * U + rng.normal(size=n) * 0.5,
            Z=0.7 * U + rng.normal(size=n) * 0.5,
            W=0.7 * U + rng.normal(size=n) * 0.5,
        )
    )


# A callable per estimator that raises on the supplied frame, parametrised so
# each malformed-input case runs against all four entry points.
def _call(name, data):
    if name == "double_negative_control":
        return sp.double_negative_control(data, y="Y", treat="D", nce="NCE", nco="NCO")
    if name == "negative_control_outcome":
        return sp.negative_control_outcome(data, nco="NCO", treat="D")
    if name == "negative_control_exposure":
        return sp.negative_control_exposure(data, y="Y", nce="NCE")
    if name == "proximal_regression":
        return sp.proximal_regression(data, y="Y", treat="D", z_proxy="Z", w_proxy="W")
    raise AssertionError(name)


ALL = [
    "double_negative_control",
    "negative_control_outcome",
    "negative_control_exposure",
    "proximal_regression",
]


def _call_bad_column(name, data):
    """Call each estimator with one column argument pointing at a name that is
    guaranteed absent, so the missing-column guard must fire."""
    if name == "double_negative_control":
        return sp.double_negative_control(data, y="Y", treat="D", nce="NCE", nco="NOPE")
    if name == "negative_control_outcome":
        return sp.negative_control_outcome(data, nco="NOPE", treat="D")
    if name == "negative_control_exposure":
        return sp.negative_control_exposure(data, y="Y", nce="NOPE")
    if name == "proximal_regression":
        return sp.proximal_regression(
            data, y="Y", treat="D", z_proxy="Z", w_proxy="NOPE"
        )
    raise AssertionError(name)


class TestMissingColumn:
    @pytest.mark.parametrize("name", ALL)
    def test_typo_raises_statspai_error_not_keyerror(self, name, good):
        with pytest.raises(StatsPAIError) as exc:
            _call_bad_column(name, good)
        # The message must name the offending column (actionable for an agent).
        assert "not found" in str(exc.value)
        assert "NOPE" in str(exc.value)

    @pytest.mark.parametrize("name", ALL)
    def test_non_dataframe_raises(self, name):
        with pytest.raises(StatsPAIError):
            _call(name, [1, 2, 3])


class TestInsufficientData:
    @pytest.mark.parametrize("name", ALL)
    def test_empty_frame_raises(self, name, good):
        with pytest.raises(DataInsufficient):
            _call(name, good.iloc[:0])

    @pytest.mark.parametrize("name", ALL)
    def test_single_row_raises(self, name, good):
        with pytest.raises(DataInsufficient):
            _call(name, good.iloc[:1])

    @pytest.mark.parametrize("name", ALL)
    def test_all_nan_outcome_raises(self, name, good):
        # Blank out a column each estimator depends on so dropna empties it.
        col = "NCO" if "outcome" in name or name.startswith("double") else "Y"
        with pytest.raises(DataInsufficient):
            _call(name, good.assign(**{col: np.nan}))

    def test_datainsufficient_is_valueerror(self, good):
        # Back-compat: callers doing ``except ValueError`` still catch it.
        with pytest.raises(ValueError):
            sp.proximal_regression(
                good.iloc[:1], y="Y", treat="D", z_proxy="Z", w_proxy="W"
            )


class TestHappyPathUnchanged:
    """Validation must not perturb a valid fit."""

    def test_estimators_still_run(self, good):
        dnc = sp.double_negative_control(
            good, y="Y", treat="D", nce="NCE", nco="NCO", covariates=["X"]
        )
        pci = sp.proximal_regression(
            good, y="Y", treat="D", z_proxy="Z", w_proxy="W", covariates=["X"]
        )
        assert np.isfinite(dnc.estimate)
        assert np.isfinite(pci.ate)


class TestTreatmentBridgeFailure:
    """Without a treatment bridge there is no doubly robust estimate."""

    def test_unsolvable_bridge_raises_and_keeps_the_outcome_bridge(
        self, good, monkeypatch
    ):
        from statspai.proximal import _bridges

        def unsolvable(*args):
            raise ConvergenceFailure("no solution", recovery_hint="stronger proxies")

        monkeypatch.setattr(_bridges, "_solve_treatment_bridge", unsolvable)
        with pytest.raises(ConvergenceFailure, match="outcome bridge alone") as e:
            sp.proximal_regression(good, y="Y", treat="D", z_proxy="Z", w_proxy="W")
        # The number it names is the proximal two-stage least squares.
        tsls = sp.proximal(good, y="Y", treat="D", proxy_z=["Z"], proxy_w=["W"])
        assert e.value.diagnostics["por"] == pytest.approx(tsls.estimate, rel=1e-9)


def test_proximal_regression_refuses_a_continuous_treatment():
    """A non-0/1 treatment used to be truncated to integers and fitted.

    The estimator contrasts D=1 with D=0, so there is nothing to report;
    sp.proximal handles the continuous case (and recovers the effect).
    """
    import numpy as np
    import pandas as pd
    import pytest

    import statspai as sp

    rng = np.random.default_rng(0)
    n = 2000
    a = rng.normal(size=n)
    q = 2 * a + rng.normal(size=n)
    s = 2 * a + rng.normal(size=n)
    d = q - a + rng.normal(size=n)
    y = 2.0 * d + 3 * a + s + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "d": d, "q": q, "s": s})
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="0/1"):
        sp.proximal_regression(df, y="y", treat="d", z_proxy="q", w_proxy="s")
    fit = sp.proximal(df, y="y", treat="d", proxy_z=["q"], proxy_w=["s"])
    assert abs(fit.estimate - 2.0) < 4 * fit.se


def test_proximal_regression_old_arguments_warn(good):
    """``propensity_bounds`` clipped a logit that no longer exists."""
    args = dict(y="Y", treat="D", z_proxy="Z", w_proxy="W")
    with pytest.warns(DeprecationWarning, match="propensity_bounds"):
        old = sp.proximal_regression(good, propensity_bounds=(0.05, 0.95), **args)
    new = sp.proximal_regression(good, **args)
    assert old.ate == new.ate
    with pytest.warns(DeprecationWarning, match="treatment_bridge_coefs"):
        assert new.propensity_coefs == new.treatment_bridge_coefs


def test_proximal_regression_needs_as_many_w_as_z(good):
    df = good.assign(Z2=good["Z"] + np.random.default_rng(1).normal(size=len(good)))
    with pytest.raises(sp.exceptions.IdentificationFailure, match="numbers are equal"):
        sp.proximal_regression(df, y="Y", treat="D", z_proxy=["Z", "Z2"], w_proxy="W")


def test_proximal_regression_warns_about_weak_proxies():
    """Z and W are noise: the first stage has nothing to work with."""
    rng = np.random.default_rng(3)
    n = 1000
    df = pd.DataFrame(rng.normal(size=(n, 3)), columns=["Y", "Z", "W"])
    df["D"] = (rng.random(n) < 0.5).astype(int)
    with pytest.warns(sp.exceptions.AssumptionWarning, match="weak"):
        try:
            sp.proximal_regression(df, y="Y", treat="D", z_proxy="Z", w_proxy="W")
        except (ConvergenceFailure, sp.exceptions.IdentificationFailure):
            pytest.fail("raised before the warning")
