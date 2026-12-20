"""Smoke tests for sp.bridge() — six bridging theorems."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture
def small_panel():
    rng = np.random.default_rng(0)
    n_units, n_time = 8, 10
    units = []
    for u in range(n_units):
        treated = u == 0
        for t in range(n_time):
            post = t >= 5
            y = (
                u * 0.5
                + t * 0.2
                + (3.0 if treated and post else 0.0)
                + rng.standard_normal()
            )
            units.append({"unit": f"u{u}", "time": t, "y": y, "treated": int(treated)})
    return pd.DataFrame(units)


@pytest.fixture
def cross_section():
    rng = np.random.default_rng(1)
    n = 400
    X = rng.standard_normal((n, 3))
    ps = 1.0 / (1.0 + np.exp(-X[:, 0]))
    D = (rng.uniform(size=n) < ps).astype(int)
    Y = X[:, 0] + X[:, 1] + 2.0 * D + rng.standard_normal(n)
    return pd.DataFrame(
        {
            "y": Y,
            "treat": D,
            "x1": X[:, 0],
            "x2": X[:, 1],
            "x3": X[:, 2],
        }
    )


def test_bridge_did_sc(small_panel):
    res = sp.bridge(
        kind="did_sc",
        data=small_panel,
        y="y",
        unit="unit",
        time="time",
        treated_unit="u0",
        treatment_time=5,
    )
    assert isinstance(res, sp.BridgeResult)
    assert res.kind == "did_sc"
    # Both paths should be in the right ballpark (true effect = 3.0)
    assert 0.5 < res.estimate_dr < 5.5
    assert "AGREE" in res.summary() or "DISAGREE" in res.summary()


def test_bridge_cb_ipw(cross_section):
    res = sp.bridge(
        kind="cb_ipw",
        data=cross_section,
        y="y",
        treat="treat",
        covariates=["x1", "x2", "x3"],
        n_boot=50,
    )
    assert isinstance(res, sp.BridgeResult)
    # True ATE = 2.0
    assert 1.0 < res.estimate_dr < 3.0


def test_bridge_ewm_cate(cross_section):
    res = sp.bridge(
        kind="ewm_cate",
        data=cross_section,
        y="y",
        treat="treat",
        covariates=["x1", "x2", "x3"],
        n_boot=50,
    )
    assert isinstance(res, sp.BridgeResult)
    assert np.isfinite(res.estimate_dr)


def test_bridge_dr_calib(cross_section):
    res = sp.bridge(
        kind="dr_calib",
        data=cross_section,
        y="y",
        treat="treat",
        covariates=["x1", "x2", "x3"],
        n_boot=50,
    )
    assert isinstance(res, sp.BridgeResult)
    assert 1.0 < res.estimate_dr < 3.0


def test_bridge_surrogate_pci(cross_section):
    df = cross_section.copy()
    df["s1"] = df["y"] * 0.6 + np.random.default_rng(2).standard_normal(len(df))
    res = sp.bridge(
        kind="surrogate_pci",
        data=df,
        long_term="y",
        short_term=["s1"],
        treat="treat",
        covariates=["x1", "x2", "x3"],
        n_boot=50,
    )
    assert isinstance(res, sp.BridgeResult)
    assert np.isfinite(res.estimate_dr)


def test_bridge_kink_rdd():
    rng = np.random.default_rng(7)
    n = 800
    R = rng.uniform(-1, 1, size=n)
    Y = np.where(R > 0, 1.5 * R, 0.5 * R) + 0.1 * rng.standard_normal(n)
    df = pd.DataFrame({"y": Y, "r": R})
    res = sp.bridge(
        kind="kink_rdd",
        data=df,
        y="y",
        running="r",
        cutoff=0.0,
        bandwidth=0.6,
    )
    assert isinstance(res, sp.BridgeResult)
    # RKD slope-jump should be near 1.0 (= 1.5 - 0.5)
    assert 0.3 < abs(res.estimate_a) < 2.0


def test_bridge_unknown_kind_raises():
    with pytest.raises(ValueError, match="Unknown bridge"):
        sp.bridge(kind="not_a_bridge", data=pd.DataFrame())


def _few_treated(n_treated: int, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    d = np.zeros(n, dtype=int)
    d[:n_treated] = 1
    x = rng.standard_normal(n)
    s = x + d + rng.standard_normal(n)
    y = x + 2.0 * d + s + rng.standard_normal(n)
    return pd.DataFrame({"y": y, "treat": d, "x1": x, "s1": s})


def test_bridge_dr_calib_counts_failed_bootstrap_draws():
    """A resample without a treated row cannot be fitted. The count in
    ``detail`` is the number of such resamples, replayed here from the
    same seed."""
    n, n_boot, seed = 40, 200, 5
    df = _few_treated(3, n)
    rng = np.random.default_rng(seed)
    lost = sum(
        df["treat"].to_numpy()[rng.integers(0, n, size=n)].sum() == 0
        for _ in range(n_boot)
    )
    assert 0 < lost < n_boot / 2
    with pytest.warns(RuntimeWarning, match=rf"{lost}/{n_boot} bootstrap replicates"):
        res = sp.bridge(
            kind="dr_calib",
            data=df,
            y="y",
            treat="treat",
            covariates=["x1"],
            n_boot=n_boot,
            seed=seed,
        )
    assert res.detail["n_boot"] == n_boot
    assert res.detail["n_boot_aipw_failed"] == lost
    assert res.detail["n_boot_calibrated_failed"] == lost
    assert sum(res.detail["boot_errors"].values()) == 2 * lost
    assert np.isfinite(res.se_a) and np.isfinite(res.se_b)


def test_bridge_dr_calib_reports_zero_failures(cross_section):
    res = sp.bridge(
        kind="dr_calib",
        data=cross_section,
        y="y",
        treat="treat",
        covariates=["x1", "x2", "x3"],
        n_boot=20,
    )
    assert res.detail["n_boot_aipw_failed"] == 0
    assert res.detail["n_boot_calibrated_failed"] == 0
    assert res.detail["boot_errors"] == {}


def test_bridge_surrogate_refuses_when_most_draws_fail():
    """Four treated and four control rows with one surrogate and one
    covariate is the smallest sample path B accepts (four rows per arm), so
    a resample works only when it draws exactly four of each: probability
    C(8, 4) / 2**8 = 0.27."""
    df = _few_treated(4, 8)
    with pytest.raises(sp.exceptions.DataInsufficient, match="bootstrap draws failed"):
        sp.bridge(
            kind="surrogate_pci",
            data=df,
            long_term="y",
            short_term=["s1"],
            treat="treat",
            covariates=["x1"],
            n_boot=200,
        )


def test_bridge_bootstrap_does_not_swallow_programming_errors():
    from statspai.bridge.core import _bootstrap_paths

    def broken(idx):
        raise TypeError("not a failed draw")

    with pytest.raises(TypeError, match="not a failed draw"):
        _bootstrap_paths(
            {"a": broken},
            (1.0,),
            n=5,
            n_boot=3,
            rng=np.random.default_rng(0),
            label="test",
        )


def _did_sc(df, **kwargs):
    return sp.bridge(
        kind="did_sc",
        data=df,
        y="y",
        unit="unit",
        time="time",
        treated_unit="u0",
        treatment_time=5,
        **kwargs,
    )


@pytest.mark.parametrize("failing_call", ["treated", "placebos"])
def test_bridge_did_sc_raises_when_the_synthetic_control_fails(
    small_panel, monkeypatch, failing_call
):
    """The DiD number used to be copied into the synthetic control path, so
    the agreement test passed by construction. Now the failure is the answer."""
    from statspai.synth.scm import SyntheticControl

    fit = SyntheticControl.fit

    def broken(self, *args, **kwargs):
        if (self.treated_unit == "u0") == (failing_call == "treated"):
            raise RuntimeError("no synthetic control")
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(SyntheticControl, "fit", broken)
    if failing_call == "treated":
        with pytest.raises(RuntimeError, match="no synthetic control"):
            _did_sc(small_panel)
    else:
        with pytest.warns(RuntimeWarning, match="placebo synthetic control"):
            with pytest.raises(sp.exceptions.DataInsufficient, match="placebo") as e:
                _did_sc(small_panel)
        # both estimates are still there for a reader who wants them
        assert {"estimate_did", "estimate_sc"} <= set(e.value.diagnostics)


def test_bridge_did_sc_standard_error_is_the_spread_of_placebo_contrasts(small_panel):
    """Each control against the other controls, written out by hand."""
    res = _did_sc(small_panel)
    wide = small_panel.pivot(index="unit", columns="time", values="y")
    change = wide.loc[:, wide.columns >= 5].mean(axis=1) - wide.loc[
        :, wide.columns < 5
    ].mean(axis=1)
    control = change.drop("u0")
    placebo = [control[u] - control.drop(u).mean() for u in control.index]
    assert res.estimate_a == pytest.approx(change["u0"] - control.mean(), rel=1e-10)
    assert res.se_a == pytest.approx(np.std(placebo, ddof=1), rel=1e-10)
    assert res.detail["n_placebo_did"] == len(control)


def test_bridge_did_sc_refuses_several_treated_units(small_panel):
    """The synthetic control path used the first unit of the list only. The
    error names ``sp.sdid`` with two methods, and that route works: its DiD
    is the contrast of mean changes, written out here."""
    with pytest.raises(
        sp.exceptions.MethodIncompatibility, match="one treated unit"
    ) as e:
        sp.bridge(
            kind="did_sc",
            data=small_panel,
            y="y",
            unit="unit",
            time="time",
            treated_unit=["u0", "u1"],
            treatment_time=5,
        )
    assert "sp.sdid" in e.value.recovery_hint
    kwargs = dict(y="y", unit="unit", time="time", treatment_time=5, seed=0)
    both = {
        m: sp.sdid(small_panel, treated_unit=["u0", "u1"], method=m, **kwargs)
        for m in ("did", "sc")
    }
    wide = small_panel.pivot(index="unit", columns="time", values="y")
    late = wide.columns >= 5
    change = wide.loc[:, late].mean(axis=1) - wide.loc[:, ~late].mean(axis=1)
    treated = change.index.isin(["u0", "u1"])
    by_hand = change[treated].mean() - change[~treated].mean()
    assert both["did"].estimate == pytest.approx(by_hand, rel=1e-9)
    assert all(np.isfinite(r.se) and r.se > 0 for r in both.values())


def test_bridge_did_sc_refuses_too_few_controls(small_panel):
    few = small_panel[small_panel["unit"].isin(["u0", "u1", "u2"])]
    with pytest.raises(sp.exceptions.DataInsufficient, match="2 control units"):
        _did_sc(few)


def test_bridge_surrogate_raises_when_a_path_cannot_be_fitted():
    """Three treated rows cannot carry a regression with three coefficients
    plus an error. The surrogate path can still be computed and used to be
    reported twice."""
    with pytest.raises(sp.exceptions.DataInsufficient, match="3 treated"):
        sp.bridge(
            kind="surrogate_pci",
            data=_few_treated(3, 60),
            long_term="y",
            short_term=["s1"],
            treat="treat",
            covariates=["x1"],
            n_boot=20,
        )


def test_bridge_kink_raises_without_rows_on_one_side():
    rng = np.random.default_rng(0)
    r = rng.uniform(0, 1, 200)
    df = pd.DataFrame({"y": r + rng.standard_normal(200), "r": r})
    with pytest.raises(sp.exceptions.DataInsufficient, match="left"):
        sp.bridge(kind="kink_rdd", data=df, y="y", running="r", cutoff=0.0)


def _call_every_bridge(kind, small_panel, cross_section, alpha):
    covariates = ["x1", "x2", "x3"]
    if kind == "did_sc":
        return _did_sc(small_panel, alpha=alpha)
    if kind == "kink_rdd":
        rng = np.random.default_rng(7)
        r = rng.uniform(-1, 1, size=800)
        y = np.where(r > 0, 1.5 * r, 0.5 * r) + 0.1 * rng.standard_normal(800)
        return sp.bridge(
            kind=kind,
            data=pd.DataFrame({"y": y, "r": r}),
            y="y",
            running="r",
            cutoff=0.0,
            bandwidth=0.6,
            alpha=alpha,
        )
    if kind == "surrogate_pci":
        df = cross_section.assign(
            s1=0.6 * cross_section["y"]
            + np.random.default_rng(2).standard_normal(len(cross_section))
        )
        return sp.bridge(
            kind=kind,
            data=df,
            long_term="y",
            short_term=["s1"],
            treat="treat",
            covariates=covariates,
            n_boot=20,
            alpha=alpha,
        )
    return sp.bridge(
        kind=kind,
        data=cross_section,
        y="y",
        treat="treat",
        covariates=covariates,
        n_boot=20,
        alpha=alpha,
    )


@pytest.mark.filterwarnings("ignore:Bridge paths disagree")
@pytest.mark.parametrize(
    "kind", ["did_sc", "cb_ipw", "dr_calib", "ewm_cate", "surrogate_pci", "kink_rdd"]
)
def test_bridge_alpha_sets_the_test_and_the_intervals(kind, small_panel, cross_section):
    """Levels on either side of the observed p-value give the two verdicts,
    and the intervals are estimate plus or minus a normal quantile."""
    from scipy.stats import norm

    p = _call_every_bridge(kind, small_panel, cross_section, 0.05).diff_p
    assert 0 < p < 1
    below = _call_every_bridge(kind, small_panel, cross_section, p / 2)
    above = _call_every_bridge(kind, small_panel, cross_section, (1 + p) / 2)
    assert below.diff_p == above.diff_p == p
    assert below.agreement and not above.agreement
    # agreement: the combination; rejection: path A alone
    assert above.estimate_dr == above.estimate_a and above.se_dr == above.se_a
    w = below.se_b**2 / (below.se_a**2 + below.se_b**2)
    assert below.estimate_dr == pytest.approx(
        w * below.estimate_a + (1 - w) * below.estimate_b, rel=1e-9
    )
    for res in (below, above):
        half = norm.ppf(1 - res.alpha / 2)
        for name, est, se in (
            ("ci_a", res.estimate_a, res.se_a),
            ("ci_b", res.estimate_b, res.se_b),
            ("ci_diff", res.diff, res.diff_se),
            ("ci_dr", res.estimate_dr, res.se_dr),
        ):
            assert getattr(res, name) == pytest.approx(
                (est - half * se, est + half * se)
            )
