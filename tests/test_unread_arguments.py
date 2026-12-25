"""Every argument of a public function is read, or the reason is written down.

An argument that is accepted and never read answers a question the user did not
ask: the call succeeds and the option had no effect. The first test reads the
source of every public function. ``UNREAD`` lists the arguments that cannot
have an effect, with the reason; their documentation says so too.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

DECORATED = "read by the decorator of the function"
SYMMETRY = "same signature as its siblings; the method has nothing to apply it to"
DETERMINISTIC = "the computation has no random draws or iterations"

UNREAD = {
    ("margins", "tidy"): DECORATED,
    ("margins_at", "tidy"): DECORATED,
    ("counterfactual_policy_optimization", "noise_sd"): SYMMETRY,
    ("bacon_decomposition", "alpha"): SYMMETRY,
    ("oster_bounds", "alpha"): SYMMETRY,
    ("romano_wolf", "alpha"): SYMMETRY,
    ("synth_loo", "alpha"): SYMMETRY,
    ("synth_time_placebo", "alpha"): SYMMETRY,
    ("mr_heterogeneity", "se_exposure"): SYMMETRY,
    ("mr_ivw", "se_exposure"): SYMMETRY,
    ("mr_egger", "se_exposure"): SYMMETRY,
    ("parallel_trends_plot", "id"): SYMMETRY,
    ("panel_logit", "time"): SYMMETRY,
    ("panel_probit", "time"): SYMMETRY,
    ("immortal_time_check", "time_col"): SYMMETRY,
    ("getis_ord_local", "permutations"): SYMMETRY,
    ("getis_ord_local", "seed"): DETERMINISTIC,
    ("three_sls", "maxiter"): DETERMINISTIC,
    ("icc", "seed"): DETERMINISTIC,
    ("scpi", "cores"): DETERMINISTIC,
    ("discos", "seed"): DETERMINISTIC,
    ("offline_safe_policy", "n_iter"): DETERMINISTIC,
    ("offline_safe_policy", "seed"): DETERMINISTIC,
    ("focal_cate", "seed"): DETERMINISTIC,
    ("eigenvector_centrality", "max_iter"): DETERMINISTIC,
    ("eigenvector_centrality", "tol"): DETERMINISTIC,
    ("pairwise_causal_benchmark", "llm_identifier"): SYMMETRY,
    ("design_intake", "estimand"): SYMMETRY,
}


def _unread():
    seen, out = set(), []
    for name in sp.list_functions():
        try:
            f = inspect.unwrap(getattr(sp, name))
        except Exception:
            continue
        if not inspect.isfunction(f) or f in seen:
            continue
        seen.add(f)
        try:
            node = ast.parse(textwrap.dedent(inspect.getsource(f))).body[0]
        except (OSError, SyntaxError):
            continue
        a = node.args
        names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
        names += [x.arg for x in (a.vararg, a.kwarg) if x]
        read = {x.id for b in node.body for x in ast.walk(b) if isinstance(x, ast.Name)}
        if "locals" not in read:
            # ``missing=`` belongs to the row-policy decorator everywhere
            out += [(name, x) for x in names if x not in read and x != "missing"]
    assert len(seen) > 1500
    return out


def test_no_public_argument_is_silently_unread():
    found = set(_unread())
    assert found - set(UNREAD) == set(), "accepted, never read"
    assert set(UNREAD) - found == set(), "now read: drop them from UNREAD"


@pytest.fixture(scope="module")
def curve():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 6, 200)
    return pd.DataFrame({"x": x, "y": np.sin(x) + rng.normal(0, 0.3, 200)})


def test_lpoly_without_intervals(curve):
    a = sp.lpoly(curve, y="y", x="x")
    b = sp.lpoly(curve, y="y", x="x", ci=False)
    assert np.isfinite(a.ci_lower).all()
    assert np.isnan(b.ci_lower).all() and np.isnan(b.ci_upper).all()
    np.testing.assert_array_equal(a.fitted, b.fitted)
    np.testing.assert_array_equal(a.se, b.se)


def test_machado_mata_percentile_limits():
    rng = np.random.default_rng(1)
    n = 240
    g = np.repeat([0, 1], n // 2)
    x = rng.normal(size=n) + 0.3 * g
    df = pd.DataFrame({"y": 1 + 0.5 * x + 0.2 * g + rng.normal(size=n), "g": g, "x": x})
    kw = dict(
        y="y", group="g", x=["x"], inference="bootstrap", n_boot=40, n_tau_qr=20, seed=2
    )
    a = sp.machado_mata(df, alpha=0.05, **kw).se
    b = sp.machado_mata(df, alpha=0.50, **kw).se
    np.testing.assert_array_equal(a["gap_se"], b["gap_se"])
    assert (a["gap_upper"] - a["gap_lower"] > b["gap_upper"] - b["gap_lower"]).all()


def test_plot_functions_name_an_argument_they_do_not_have():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    df = sp.dgp_did(n_units=60, n_periods=6, staggered=True, seed=0)
    fit = sp.callaway_santanna(df, y="y", t="time", g="first_treat", i="unit")
    with pytest.warns(UserWarning, match=re.escape("titel= is not an argument")):
        sp.group_time_plot(fit, titel="x")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sp.group_time_plot(fit, title="x")


def test_bauer_sinning_refuses_an_unknown_variant():
    from statspai.exceptions import MethodIncompatibility

    kw = dict(y="union", group="female", x=["education"], model="logit")
    with pytest.raises(MethodIncompatibility, match="variant must be 'yun'"):
        sp.bauer_sinning(sp.cps_wage(), variant="fairlie", **kw)


def test_blp_refuses_an_unknown_method():
    from statspai.exceptions import MethodIncompatibility
    from tests._units_scan import _first_call, examples

    args = _first_call("blp", examples()["blp"])
    args["method"] = "mpec"
    with pytest.raises(MethodIncompatibility, match="contraction"):
        sp.blp(**args)


# ----------------------------------------- choices the data cannot satisfy
def _ltmle_data(low, high):
    rng = np.random.default_rng(3)
    n = 300
    w = rng.normal(size=n)
    a = (rng.random(n) < 0.5).astype(int)
    y = np.where(rng.random(n) < 0.4 + 0.2 * a, high, low)
    return pd.DataFrame({"w": w, "a": a, "y": y})


def test_ltmle_reads_two_fractions_as_a_continuous_outcome():
    call = dict(y="y", treatments=["a"], covariates_time=[["w"]])
    fit = sp.ltmle(_ltmle_data(0.2, 0.7), **call)
    base = sp.ltmle(_ltmle_data(0.0, 1.0), outcome_type="continuous", **call)
    # y = 0.2 + 0.5 * (0/1 outcome): the effect is half as large
    np.testing.assert_allclose(fit.ate, 0.5 * base.ate, rtol=1e-10)


def test_ltmle_refuses_a_binary_outcome_outside_the_unit_interval():
    with pytest.raises(ValueError, match=r"needs an outcome in \[0, 1\]"):
        sp.ltmle(
            _ltmle_data(1.0, 4.0),
            y="y",
            treatments=["a"],
            covariates_time=[["w"]],
            outcome_type="binary",
        )


def test_bal_tab_refuses_a_treat_type_it_cannot_use():
    df = _ltmle_data(0.0, 1.0).assign(arm=lambda d: d["a"].map({0: "c", 1: "t"}))
    with pytest.raises(ValueError, match="needs a numeric treatment"):
        sp.bal_tab(df, "arm", ["w"], treat_type="continuous")
    with pytest.raises(ValueError, match="treat_type must be"):
        sp.bal_tab(df, "arm", ["w"], treat_type="multi")


def test_kernel_weights_adaptive_bandwidth_is_a_number_of_neighbours():
    xy = np.random.default_rng(0).random((12, 2))
    w = sp.kernel_weights(xy, bandwidth=4, fixed=False)
    assert {len(v) for v in w.neighbors.values()} == {4}
    for bad in (0.4, 0, 12):
        with pytest.raises(ValueError, match="number of nearest neighbours"):
            sp.kernel_weights(xy, bandwidth=bad, fixed=False)
    with pytest.raises(ValueError, match="must be positive"):
        sp.kernel_weights(xy, bandwidth=0.0)
