"""``alpha`` reaches the interval, and the printed label names its level.

Several functions took ``alpha=`` and returned 95% intervals at any value of
it, and some forty summaries printed "95% CI" whatever the level was. The
example of each function is run at ``alpha=0.10`` and ``alpha=0.05``: the two
half-widths must be in the ratio of the critical values and the text must say
90%. ``tests/test_level_contract.py`` scans every function at night.
"""

from __future__ import annotations

import contextlib
import copy
import io
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from tests._frame_scan import _call
from tests._units_scan import _first_call, examples

Z = {a: stats.norm.ppf(1 - a / 2) for a in (0.10, 0.05)}


@pytest.fixture(scope="module")
def known():
    return examples()


def _fit(known, name, alpha, **more):
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        args = copy.deepcopy(_first_call(name, known[name]))
        args.update(alpha=alpha, **more)
        return _call(name, args)


def _limits(result) -> np.ndarray:
    table = result.conf_int() if hasattr(result, "conf_int") else [result.ci]
    return np.asarray(table, dtype=float).reshape(-1, 2)


@pytest.mark.parametrize(
    "name, df",
    [
        ("bartik", "resid"),
        ("lasso_iv", "resid"),
        ("mixlogit", None),
        ("cointreg", None),
        ("cox_frailty", None),
        ("kink_unified", None),
        ("gelbach", None),
        ("rd_multi_score", None),
        ("cluster_cross_interference", "clusters"),
        ("inward_outward_spillover", "resid"),
    ],
)
def test_alpha_sets_the_interval(known, name, df):
    a, b = _fit(known, name, 0.10), _fit(known, name, 0.05)
    wide, narrow = _limits(b), _limits(a)
    ratio = (narrow[:, 1] - narrow[:, 0]) / (wide[:, 1] - wide[:, 0])
    if df is None:
        want = Z[0.10] / Z[0.05]
    else:
        nu = {
            "resid": lambda r: getattr(r, "df_resid", None) or r.data_info["df_resid"],
            "clusters": lambda r: r.n_clusters - 3,
        }[df](a)
        want = stats.t.ppf(0.95, nu) / stats.t.ppf(0.975, nu)
    np.testing.assert_allclose(ratio, want, rtol=1e-8)
    np.testing.assert_allclose(narrow.mean(axis=1), wide.mean(axis=1), rtol=1e-8)


@pytest.mark.parametrize("method", ["ipw", "g-formula"])
def test_longitudinal_analyze_alpha(known, method):
    a = _fit(known, "longitudinal_analyze", 0.10, method=method, seed=1)
    b = _fit(known, "longitudinal_analyze", 0.05, method=method, seed=1)
    assert a.estimate == b.estimate and a.se == b.se
    if method == "ipw":
        assert a.ci[1] - a.estimate == pytest.approx(Z[0.10] * a.se, rel=1e-12)
        assert b.ci[1] - b.estimate == pytest.approx(Z[0.05] * b.se, rel=1e-12)
    else:  # percentiles of the same bootstrap draws
        draws = a.underlying_result.bootstrap_draws
        assert a.ci == pytest.approx(np.quantile(draws, [0.05, 0.95]), rel=1e-12)
        assert b.ci == pytest.approx(np.quantile(draws, [0.025, 0.975]), rel=1e-12)
    assert "90% CI" in a.summary() and "95% CI" in b.summary()


def test_html_table_names_the_level(known):
    """The Jupyter table of every regression result."""
    page = _fit(known, "poisson", 0.10)._repr_html_()
    assert "90% CI" in page and "95% CI" not in page
    assert "95% CI" in _fit(known, "poisson", 0.05)._repr_html_()


def test_kalman_summary_names_the_level():
    out = sp.assimilation.causal_kalman([0.4, 0.5], [0.1, 0.1], alpha=0.10)
    assert "Final 90% CI" in out.summary()


def test_did_summary_header_names_the_level():
    df = sp.dgp_did(n_units=120, n_periods=8, staggered=True, seed=0)
    out = sp.did_summary(
        df,
        y="y",
        time="time",
        first_treat="first_treat",
        group="unit",
        methods=["cs", "bjs"],
        alpha=0.10,
    )
    assert "| 90% CI |" in sp.did_summary_to_markdown(out)


def test_many_weak_ar_se_does_not_depend_on_alpha():
    """The half-width of the set over the critical value of the same level."""
    from statspai.iv.many_weak import many_weak_ar

    rng = np.random.default_rng(0)
    n = 4000
    z = rng.normal(size=(n, 1))
    u = rng.normal(size=n)
    d = z[:, 0] + u + rng.normal(size=n)
    y = 0.5 * d + u + rng.normal(size=n)
    data = pd.DataFrame({"y": y, "d": d, "z": z[:, 0]})
    out = {a: many_weak_ar(data, "y", "d", ["z"], alpha=a) for a in Z}
    # the set of a strong instrument is close to a Wald interval
    assert out[0.10].se == pytest.approx(out[0.05].se, rel=2e-3)


def test_pretrends_equivalence_verdict_uses_the_level_of_the_call():
    from statspai.did._equivalence import pretrend_equivalence

    base = pretrend_equivalence(
        pre_estimates=np.array([0.1, 0.1]),
        pre_cov=np.diag([0.0025, 0.0025]),
        n_bar=200,
        event_times=np.array([-3, -2]),
    )
    assert base.alpha == 0.05
    loose = base._replace(alpha=0.99)
    assert loose.verdict() == base.verdict(alpha=0.99)


@pytest.mark.parametrize(
    "name",
    [
        "beyond_average_late",
        "cate_eval",
        "cohen_kappa",
        "continuous_iv_late",
        "cross_validate",
        "did_analysis",
        "direct_method",
        "doubly_robust",
        "ips",
        "snips",
        "did_forest",
        "direct_standardize",
        "dist_iv",
        "dnc_gnn_did",
        "general_bunching",
        "gformula_mc",
        "gnn_causal",
        "indirect_standardize",
        "kernel_iv",
        "ltmle",
        "ltmle_survival",
        "mantel_haenszel",
        "mendelian_randomization",
        "mr_lap",
        "mr_mode",
        "network_hte",
        "policy_tree",
        "qte_hd_panel",
        "rd_bayes_hte",
        "rdmc",
        "roc_curve",
        "rwd_rct_concordance",
        "sequential_sdid",
        "shift_share_political",
        "synthesise_evidence",
        "text_treatment_effect",
    ],
)
def test_summary_names_the_level(known, name):
    if name not in known:
        pytest.skip(f"no runnable example for {name}")
    result = _fit(known, name, 0.10)
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        text = str(result.summary())
    text += shown.getvalue()
    assert re.search(r"\b90%", text), text
    assert not re.search(r"\b95 ?%", text), text


# ------------------------------------------------- exports and plot labels
def test_exports_of_a_90_percent_fit_say_90(known):
    fit = _fit(known, "synth", 0.10)
    assert "90\\% CI &" in sp.synth_to_latex(fit)
    text = sp.synth_to_markdown(fit)
    assert "| 90% CI |" in text and "95%" not in text
    # a table of two levels names neither
    both = sp.synth_to_markdown([fit, _fit(known, "synth", 0.05)])
    assert "CI (levels differ)" in both
    assert "90\\% CI" in _fit(known, "policy_tree", 0.10).to_latex()


def test_did_summary_table_and_plots_name_the_level():
    df = sp.dgp_did(n_units=120, n_periods=8, staggered=True, seed=0)
    fit = sp.did_summary(
        df,
        y="y",
        time="time",
        first_treat="first_treat",
        group="unit",
        methods=["cs", "bjs"],
        alpha=0.10,
        event_study=True,
    )
    assert "90\\% CI" in sp.did_summary_to_latex(fit)
    for kind, axis in (("overall", "get_xlabel"), ("event_study", "get_ylabel")):
        _, ax = sp.did_summary_plot(fit, kind=kind)
        assert "(90% CI)" in getattr(ax, axis)()


def test_ssaggregate_table_and_akm_interval_share_the_level(known):
    fit = _fit(known, "ssaggregate", 0.10)
    assert fit.alpha == 0.10
    limits = fit.conf_int().iloc[-1].to_numpy()
    akm = [fit.diagnostics[f"CI {side} (AKM, 90%)"] for side in ("lower", "upper")]
    np.testing.assert_allclose(limits, akm, rtol=1e-10)


def test_engle_granger_text_and_table_decide_at_the_level_of_the_call():
    rng = np.random.default_rng(26)  # rejected at 10%, not at 5%
    x = np.cumsum(rng.normal(size=80))
    y = 0.5 * x + np.cumsum(rng.normal(size=80)) * 0.35 + rng.normal(size=80)
    df = pd.DataFrame({"x": x, "y": y})
    for alpha, rank in ((0.10, 1), (0.05, 0)):
        fit = sp.engle_granger(df, variables=["y", "x"], alpha=alpha)
        assert fit.rank == rank and bool(fit.tidy()["reject"][0]) == bool(rank)
        verdict = "Cointegrated" if rank else "Not cointegrated"
        assert f"Conclusion: {verdict} at {100 * alpha:g}%" in fit.summary()
