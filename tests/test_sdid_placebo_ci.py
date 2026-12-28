"""``sp.sdid(ci_method='placebo')``: identities and refusals.

The numbers are compared with R and Stata in
``tests/reference_parity/test_sdid_placebo_ci_parity.py``.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _panel(n_co=24, n_tr=1, t0=8, t1=4, effect=2.0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f = rng.normal(size=t0 + t1)
    rows = []
    for u in range(n_co + n_tr):
        a, load = rng.normal(), rng.uniform(0.5, 1.5)
        for t in range(t0 + t1):
            d = int(u < n_tr and t >= t0)
            y = a + load * f[t] + rng.normal(scale=0.5) + effect * d
            rows.append((f"s{u:02d}", t, y, d))
    return pd.DataFrame(rows, columns=["u", "t", "y", "d"])


BLOCK = dict(outcome="y", unit="u", time="t", treated_unit="s00", treatment_time=8)
TREAT = dict(outcome="y", unit="u", time="t", treat="d")


@pytest.mark.parametrize("call", [BLOCK, TREAT], ids=["treated_unit", "treat"])
def test_only_the_interval_and_the_p_value_change(call):
    df = _panel()
    normal = sp.sdid(df, **call, seed=4, n_reps=30)
    explicit = sp.sdid(df, **call, seed=4, n_reps=30, ci_method="normal")
    placebo = sp.sdid(df, **call, seed=4, n_reps=30, ci_method="placebo")
    assert explicit.ci == normal.ci and explicit.pvalue == normal.pvalue
    assert "placebo_distribution" not in normal.model_info
    assert placebo.estimate == normal.estimate and placebo.se == normal.se
    z = 1.959963984540054
    np.testing.assert_allclose(
        normal.ci,
        (normal.estimate - z * normal.se, normal.estimate + z * normal.se),
        rtol=1e-12,
    )


@pytest.mark.parametrize("call", [BLOCK, TREAT], ids=["treated_unit", "treat"])
def test_one_treated_unit_uses_every_control_once_and_no_random_number(call):
    df = _panel()
    a = sp.sdid(df, **call, seed=1, n_reps=5, ci_method="placebo")
    b = sp.sdid(df, **call, seed=2, n_reps=9, ci_method="placebo")
    assert a.ci == b.ci and a.pvalue == b.pvalue
    dist = a.model_info["placebo_distribution"]
    test = a.model_info["placebo_test"]
    assert test["each_control_once"] and test["n_draws"] == 24 and test["bounded"]
    assert sorted(dist.index) == sorted(set(df["u"]) - {"s00"})
    # floor(0.05 * 25) = 1: the largest placebo sets the interval.
    half = dist.abs().max()
    np.testing.assert_allclose(a.ci, (a.estimate - half, a.estimate + half))


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.25])
@pytest.mark.parametrize("n_tr", [1, 3])
def test_the_interval_is_the_set_of_effects_not_rejected(alpha, n_tr):
    df = _panel(n_tr=n_tr)
    kw = dict(TREAT, seed=1, n_reps=60, alpha=alpha, ci_method="placebo")
    res = sp.sdid(df, **kw)
    assert res.model_info["placebo_test"]["n_draws"] == (24 if n_tr == 1 else 60)
    for bound, inside in [(res.ci[0], 1e-6), (res.ci[1], -1e-6)]:
        # Subtracting a constant effect moves the estimate and no placebo.
        for shift, rejected in [(inside, False), (-inside, True)]:
            shifted = df.assign(y=df["y"] - (bound + shift) * df["d"])
            assert (sp.sdid(shifted, **kw).pvalue <= alpha) == rejected


def test_too_few_controls_give_an_unbounded_interval_and_say_so():
    df = _panel(n_co=18)
    with pytest.warns(UserWarning, match="smallest attainable p-value is 1/19"):
        res = sp.sdid(df, **BLOCK, seed=0, ci_method="placebo")
    assert res.ci == (-np.inf, np.inf)
    assert res.pvalue >= 1 / 19
    # 19 controls are the least that support 95%.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(
            sp.sdid(_panel(n_co=19), **BLOCK, seed=0, ci_method="placebo").ci
        ).all()


def test_ties_do_not_depend_on_the_last_bit():
    """Integer outcomes and equal weights: the treated effect equals a placebo."""
    df = _panel()
    df["y"] = 0.1 * ((df["t"] >= 8) * df["u"].isin(["s00", "s01", "s02"]))
    res = sp.sdid(df, **BLOCK, method="did", seed=0, ci_method="placebo")
    est = res.model_info["placebo_distribution"]
    # Under method='did' the treated unit moves 0.1 - 0.2 / 24, the two moving
    # controls 0.1 - 0.1 / 23: strictly larger, so three of 25 are as extreme.
    np.testing.assert_allclose(res.estimate, 0.1 - 0.2 / 24)
    np.testing.assert_allclose(est.loc[["s01", "s02"]], 0.1 - 0.1 / 23)
    np.testing.assert_allclose(res.pvalue, 3 / 25)
    from statspai.core._placebo_inversion import invert_placebo_test

    tied = invert_placebo_test(0.1 + 0.2, [0.3, 0.1], 0.5, tie_tol=1e-12)
    np.testing.assert_allclose(tied["pvalue"], 2 / 3)


def test_through_the_dispatchers():
    df = _panel()
    direct = sp.sdid(df, **BLOCK, seed=0, ci_method="placebo")
    via_synth = sp.synth(
        df,
        outcome="y",
        unit="u",
        time="t",
        treated_unit="s00",
        treatment_time=8,
        method="sdid",
        ci_method="placebo",
        seed=0,
    )
    wrapper = sp.synthdid_estimate(
        df,
        y="y",
        unit="u",
        time="t",
        treat_unit="s00",
        treat_time=8,
        seed=0,
        ci_method="placebo",
    )
    assert via_synth.ci == wrapper.ci == direct.ci
    assert via_synth.pvalue == wrapper.pvalue == direct.pvalue


@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(ci_method="quantile"), "must be 'normal' or 'placebo'"),
        (dict(ci_method="placebo", se_method="jackknife"), "needs se_method='placebo'"),
        (dict(ci_method="placebo", se_method="noinference"), "needs se_method"),
        (dict(ci_method="placebo", backend="synthdid"), "native estimator only"),
    ],
)
def test_refusals(kw, match):
    with pytest.raises(MethodIncompatibility, match=match) as err:
        sp.sdid(_panel(), **BLOCK, **kw)
    assert err.value.recovery_hint


# --- what reads the result afterwards ---------------------------------------


@pytest.fixture(scope="module")
def unbounded():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.sdid(_panel(n_co=12), **BLOCK, seed=0, ci_method="placebo")


def test_an_unbounded_interval_is_not_replaced_by_the_normal_one(unbounded):
    """The summary printed estimate -/+ 1.96 se here and called it significant."""
    assert unbounded.ci == (-np.inf, np.inf)
    assert unbounded.pvalue == pytest.approx(1 / 13)
    s = unbounded.decision_summary()
    assert s.ci == (-np.inf, np.inf) and s.verdict == "not_significant"
    assert s.statistically_significant is False
    assert "95% CI [-inf, inf]" in s.text and "normal-approx" not in s.text
    assert unbounded.decision_summary(rope=0.1).verdict == "inconclusive"
    assert s.to_dict()["ci"] == [None, None]  # JSON has no infinity
    json.dumps(s.to_dict(), allow_nan=False)
    assert "[-inf, inf]" in sp.effect_summary(unbounded).text
    assert "[-inf, inf]" in unbounded.brief()
    assert "[-inf, inf]" in sp.regtable(unbounded, se_type="ci").to_text()
    assert sp.cite(unbounded, second_row="ci").endswith("[-inf, inf]")
    test = unbounded.model_info["placebo_test"]
    assert test["bounded"] is False and np.isinf(test["half_width"])


def test_an_unbounded_interval_is_drawn_to_the_edges(unbounded):
    plt = pytest.importorskip("matplotlib.pyplot")
    fig, ax = sp.coefplot(unbounded)
    left, right = ax.get_xlim()
    ends = {line.get_marker(): line.get_xdata()[-1] for line in ax.lines}
    assert ends["<"] == left and ends[">"] == right
    (bar,) = [s for c in ax.collections for s in getattr(c, "get_segments", list)()]
    np.testing.assert_allclose(bar[:, 0], unbounded.estimate)  # no normal bar
    plt.close(fig)
    tikz = sp.coefplot_tikz(unbounded)
    assert "+- (0,0)" in tikz and tikz.count("\\draw[->]") == 2


@pytest.mark.parametrize("read", ["conf_int", "tidy", "decision_summary"])
def test_another_level_says_it_is_the_normal_interval(unbounded, read):
    z = 1.2815515655446004
    want = unbounded.estimate + np.array([-z, z]) * unbounded.se
    with pytest.warns(UserWarning, match="is of another kind"):
        if read == "conf_int":
            got = unbounded.conf_int(alpha=0.2).to_numpy()[0]
        elif read == "tidy":
            got = unbounded.tidy(conf_level=0.8)[["conf_low", "conf_high"]].iloc[0]
        else:
            got = unbounded.decision_summary(alpha=0.2).ci
    np.testing.assert_allclose(np.asarray(got, dtype=float), want)


@pytest.mark.parametrize("call", [BLOCK, TREAT], ids=["treated_unit", "treat"])
def test_the_card_names_the_placebo_distribution(call):
    df = _panel()
    fit = sp.sdid(df, **call, seed=0, n_reps=20, ci_method="placebo")
    inference = sp.result_card(fit)["inference"]
    assert inference["ci_method"] == "placebo"
    assert inference["reference_distribution"] == "placebo estimates (n = 24)"
    normal = sp.sdid(df, **call, seed=0, n_reps=20)
    assert sp.result_card(normal)["inference"]["reference_distribution"] == "normal"


def test_the_agent_reply_carries_the_same_card():
    args = dict(BLOCK, seed=0, ci_method="placebo")
    reply = sp.agent.execute_tool("sdid", args, data=_panel())
    inference = reply["result_card"]["inference"]
    assert inference["reference_distribution"] == "placebo estimates (n = 24)"


@pytest.mark.parametrize("kind", ["placebo", "placebo_gap", "gap"])
def test_synthplot_reads_the_placebo_estimates(kind):
    plt = pytest.importorskip("matplotlib.pyplot")
    fit = sp.sdid(_panel(), **BLOCK, seed=0, n_reps=20, ci_method="placebo")
    out = sp.synthplot(fit, type=kind)
    ax = out[1]
    if kind == "placebo":
        # Every placebo is in the histogram, and rank / total is the p-value.
        assert sum(p.get_height() for p in ax.patches) == 24
        assert "Rank: 1/25\np = 0.040" in [t.get_text() for t in ax.texts]
    plt.close("all")
