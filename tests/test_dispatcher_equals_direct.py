"""One entry point, one number: every ``method=`` spelling of ``sp.mr``,
``sp.synth`` and ``sp.geolift`` gives what the function behind it gives.

The functions themselves are compared with R and Stata in
``tests/reference_parity``; equality here (exact, same seed) extends those
comparisons to the dispatchers.
"""

import dataclasses
import importlib
import inspect

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.mendelian.dispatcher import _REGISTRY as MR_METHODS


def _flat(x):
    """The numbers of a result, nested containers included."""
    if isinstance(x, (bool, str)) or x is None:
        return [x]
    if isinstance(x, (int, float, np.number)):
        return [float(x)]
    if isinstance(x, dict):
        return [v for k in x for v in _flat(x[k])]
    if isinstance(x, (pd.DataFrame, pd.Series, np.ndarray)):
        return _flat(np.asarray(x).ravel().tolist())
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in _flat(y)]
    if dataclasses.is_dataclass(x):
        return [
            v
            for f in dataclasses.fields(x)
            if not f.name.startswith("_")
            for v in _flat(getattr(x, f.name))
        ]
    if hasattr(x, "__dict__"):
        return [v for k in vars(x) if k[0] != "_" for v in _flat(vars(x)[k])]
    return []


def _assert_same(a, b):
    a, b = _flat(a), _flat(b)
    assert len(a) == len(b) > 0
    for u, v in zip(a, b):
        assert u == v or (u != u and v != v)


@pytest.fixture(scope="module")
def summary_data():
    rng = np.random.default_rng(3)
    k = 20
    bx, sx = rng.uniform(0.1, 0.4, k), rng.uniform(0.01, 0.03, k)
    sy = rng.uniform(0.02, 0.05, k)
    by = 0.4 * bx + rng.normal(0, sy) + np.r_[np.zeros(16), np.full(4, 0.1)]
    return dict(beta_exposure=bx, se_exposure=sx, beta_outcome=by, se_outcome=sy)


# extra arguments that fix the seed, shorten a simulation or supply an input
MR_EXTRA = {
    "mr_median": dict(n_boot=20, seed=1),
    "mr_mode": dict(n_boot=20, seed=1),
    "mendelian_randomization": dict(seed=1),
    "mr_presso": dict(n_boot=50, seed=1),
    "mr_steiger": dict(n_exposure=5000, n_outcome=5000),
    "mr_lap": dict(overlap_fraction=0.5, overlap_rho=0.2),
}
MR_OTHER_INPUT = {"mr_multivariable", "mr_mediation", "mr_bma"}


@pytest.mark.parametrize("method", sorted(MR_METHODS))
def test_mr_method_is_the_named_function(summary_data, method):
    module, name = MR_METHODS[method]
    direct = getattr(importlib.import_module(module), name)
    if name in MR_OTHER_INPUT:
        # these take a data frame of several exposures: same function object
        assert inspect.unwrap(getattr(sp, name)) is inspect.unwrap(direct)
        return
    accepted = inspect.signature(direct).parameters
    kwargs = {k: v for k, v in summary_data.items() if k in accepted}
    kwargs.update({k: v for k, v in MR_EXTRA.get(name, {}).items() if k in accepted})
    chosen = dict(kwargs)
    if method == "penalized_median":
        chosen["penalized"] = True
    if method == "simple_mode":
        chosen["method"] = "simple"
    _assert_same(sp.mr(method, **kwargs), direct(**chosen))


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(7)
    units, periods = 10, 20
    f = np.cumsum(rng.normal(size=(periods, 2)), axis=0)
    load = rng.uniform(0, 1, (units, 2))
    y = 10 + f @ load.T + rng.normal(0, 0.2, (periods, units))
    y[14:, 0] += 2
    return pd.DataFrame(
        {
            "unit": np.repeat([f"u{i}" for i in range(units)], periods),
            "t": np.tile(np.arange(periods), units),
            "y": y.T.ravel(),
        }
    )


SYNTH = [
    (("classic", "classic_adh", "adh"), None),
    (("penalized", "ridge"), None),
    (("unconstrained",), None),
    (("augmented", "ascm"), "augsynth"),
    (("sdid",), "sdid"),
    (("factor", "gsynth"), "gsynth"),
    (("mc", "matrix_completion"), "mc_synth"),
    (("penscm", "abadie_lhour", "pairwise"), "penalized_synth"),
    (("fdid", "forward_did"), "fdid"),
    (("rcm", "hcw", "regression_control", "pda"), "synth_rcm"),
    (("sparse", "lasso"), "sparse_synth"),
    (("cluster",), "cluster_synth"),
    (("kernel",), "kernel_synth"),
    (("kernel_ridge",), "kernel_ridge_synth"),
]


@pytest.mark.parametrize("names,direct", SYNTH, ids=[names[0] for names, _ in SYNTH])
def test_synth_spellings_agree(panel, names, direct):
    where = dict(
        outcome="y", unit="unit", time="t", treated_unit="u0", treatment_time=14
    )
    if names[0] == "mc":
        where["seed"] = 1  # the folds that choose the penalty are random
    first = sp.synth(panel, method=names[0], placebo=False, **where)
    assert np.isfinite(first.estimate)
    for other in names[1:]:
        assert sp.synth(panel, method=other, placebo=False, **where).estimate == (
            first.estimate
        )
    # one treated geo: geolift is the same fit
    lift = sp.geolift(
        panel,
        outcome="y",
        geo="unit",
        time="t",
        treated_geos=["u0"],
        treatment_time=14,
        method=names[-1],
        placebo=False,
        **({"seed": 1} if names[0] == "mc" else {}),
    )
    assert lift.estimate == pytest.approx(first.estimate, rel=1e-12)
    if direct is not None and hasattr(sp, direct):
        fn = getattr(sp, direct)
        accepted = inspect.signature(fn).parameters
        extra = {"placebo": False} if "placebo" in accepted else {}
        assert fn(panel, **where, **extra).estimate == first.estimate


@pytest.mark.parametrize("agg", ["mean", "sum"])
def test_geolift_aggregates_the_treated_geos(panel, agg):
    # "mean" / "sum": the fit on the average / total of the treated geos,
    # against the same average of the donors
    d = panel.copy()
    two = d[d.unit.isin(["u0", "u1"])].groupby("t", as_index=False)["y"].agg(agg)
    rest = d[~d.unit.isin(["u0", "u1"])]
    by_hand = sp.synth(
        pd.concat([rest, two.assign(unit="treated")]),
        outcome="y",
        unit="unit",
        time="t",
        treated_unit="treated",
        treatment_time=14,
        placebo=False,
    )
    lift = sp.geolift(
        d,
        outcome="y",
        geo="unit",
        time="t",
        treated_geos=["u0", "u1"],
        treatment_time=14,
        agg=agg,
        placebo=False,
    )
    assert lift.estimate == pytest.approx(by_hand.estimate, rel=1e-9)


# ---------------------------------------------------------------------------
# sp.conformal, sp.interference, sp.rd: these look a name up and call the
# function with the caller's keywords. What has to hold is that the name
# reaches the public function of that name and that no argument is lost,
# renamed or added on the way.
# ---------------------------------------------------------------------------


class _Recorder:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self


CONFORMAL = {
    "conformal_cate": ["cate", "conformal_cate"],
    "conformal_counterfactual": ["counterfactual", "conformal_counterfactual"],
    "conformal_ite_interval": ["ite", "ite_interval", "conformal_ite_interval"],
    "conformal_regression": ["regression", "conformal_regression"],
    "weighted_conformal_prediction": [
        "weighted",
        "wcp",
        "weighted_conformal_prediction",
    ],
    "conformal_density_ite": ["density", "density_ite", "conformal_density_ite"],
    "conformal_ite_multidp": ["multidp", "multi_stage", "conformal_ite_multidp"],
    "conformal_debiased_ml": ["debiased", "debiased_ml", "conformal_debiased_ml"],
    "conformal_fair_ite": ["fair", "fair_ite", "conformal_fair_ite"],
    "conformal_continuous": [
        "continuous",
        "dose",
        "dose_response",
        "conformal_continuous",
    ],
    "conformal_interference": ["interference", "cluster", "conformal_interference"],
}
INTERFERENCE = {
    "spillover": ["spillover"],
    "two_stage_interference": [
        "two_stage",
        "saturation",
        "partial",
        "hudgens_halloran",
    ],
    "network_exposure": [
        "network_exposure",
        "aronow_samii",
        "as",
        "horvitz_thompson",
    ],
    "peer_effects": ["peer_effects", "linear_in_means", "manski", "bramoulle"],
    "network_hte": ["network_hte", "orthogonal"],
    "inward_outward_spillover": [
        "inward_outward",
        "inward_outward_spillover",
        "directed",
    ],
    "cluster_matched_pair": ["cluster_matched_pair", "matched_pair", "bai"],
    "cluster_cross_interference": [
        "cluster_cross",
        "cluster_cross_interference",
        "cross_interference",
    ],
    "cluster_staggered_rollout": [
        "cluster_staggered",
        "cluster_staggered_rollout",
        "staggered_cluster",
    ],
    "dnc_gnn_did": ["dnc_gnn", "dnc_gnn_did", "dnc"],
}


def _registry_case(monkeypatch, registry, dispatcher, name, target):
    module, attribute = registry[name]
    module = importlib.import_module(module)
    direct = getattr(module, attribute)
    if hasattr(sp, target):
        assert inspect.unwrap(getattr(sp, target)) is inspect.unwrap(direct)
    else:
        assert attribute == target
    probe = _Recorder(direct)
    monkeypatch.setattr(module, attribute, probe)
    marker = object()
    assert dispatcher(name, data=marker, alpha=0.1) is probe
    assert probe.calls == [((), {"data": marker, "alpha": 0.1})]


@pytest.mark.parametrize(
    "kind,target", [(k, t) for t, names in CONFORMAL.items() for k in names]
)
def test_conformal_kind_is_the_named_function(monkeypatch, kind, target):
    from statspai.conformal_causal.dispatcher import _REGISTRY

    _registry_case(monkeypatch, _REGISTRY, sp.conformal, kind, target)


@pytest.mark.parametrize(
    "design,target", [(k, t) for t, names in INTERFERENCE.items() for k in names]
)
def test_interference_design_is_the_named_function(monkeypatch, design, target):
    from statspai.interference.dispatcher import _REGISTRY

    _registry_case(monkeypatch, _REGISTRY, sp.interference, design, target)


def test_every_registered_name_is_listed_above():
    from statspai.conformal_causal.dispatcher import _REGISTRY as conformal
    from statspai.interference.dispatcher import _REGISTRY as interference

    assert set(conformal) == {k for v in CONFORMAL.values() for k in v}
    assert set(interference) == {k for v in INTERFERENCE.values() for k in v}


# method of sp.rd -> (public function, call, what the function must receive)
_XC = dict(y="y", x="x", c=1.5)
_RC = dict(y="y", running="x", cutoff=1.5)
_TWO = dict(x1="a", x2="b")
RD = {
    "rdrobust": ("rdrobust", _XC, _XC),
    "honest": ("rd_honest", _XC, _XC),
    "optimized": ("rd_optimized", _XC, _XC),
    "randinf": ("rdrandinf", _XC, _XC),
    "hte": ("rdhte", _XC, _XC),
    "forest": ("rd_forest", _XC, _XC),
    "boost": ("rd_boost", _XC, _XC),
    "lasso": ("rd_lasso", _XC, _XC),
    "rkd": ("rkd", _XC, _XC),
    "extrapolate": ("rd_extrapolate", _XC, _XC),
    "external_validity": ("rd_external_validity", _XC, _XC),
    "flex": ("rd_flex", _XC, _XC),
    "discrete": ("rd_discrete", _XC, _XC),
    "bias_aware_fuzzy": (
        "rd_bias_aware_fuzzy",
        dict(_XC, fuzzy="d"),
        dict(_XC, fuzzy="d"),
    ),
    "bayes_hte": ("rd_bayes_hte", _XC, _RC),
    "interference": ("rd_interference", _XC, _RC),
    "distribution": ("rd_distribution", _XC, _RC),
    "distributional_design": ("rd_distributional_design", _XC, _RC),
    "rdmc": ("rdmc", dict(y="y", x="x", c=[1, 2]), dict(y="y", x="x", cutoffs=[1, 2])),
    "rdms": ("rdms", dict(_TWO, y="y"), dict(_TWO, y="y")),
    "rd2d": ("rd2d", dict(_TWO, y="y"), dict(_TWO, y="y")),
    "multi_extrapolate": (
        "rd_multi_extrapolate",
        dict(y="y", x="x", c=[1, 2]),
        dict(y="y", x="x", cutoffs=[1, 2]),
    ),
    "rdit": ("rdit", _XC, dict(y="y", time="x", cutoff=1.5)),
}


@pytest.mark.parametrize("method", sorted(RD))
def test_rd_method_is_the_named_function(monkeypatch, method):
    name, call, expected = RD[method]
    module = importlib.import_module("statspai.rd")
    direct = getattr(module, name)
    assert inspect.unwrap(getattr(sp, name)) is inspect.unwrap(direct)
    probe = _Recorder(direct)
    monkeypatch.setattr(module, name, probe)
    marker = object()
    assert sp.rd(marker, method=method, alpha=0.1, **call) is probe
    assert probe.calls == [((), dict(expected, data=marker, alpha=0.1))]


def test_every_rd_method_is_listed_above():
    from statspai.rd import _RD_METHOD_ALIASES

    assert set(RD) == set(_RD_METHOD_ALIASES.values())


CENTRALITY = {
    "degree": ("degree_centrality", {}),
    "closeness": ("closeness_centrality", {}),
    "betweenness": ("betweenness_centrality", {}),
    "eigenvector": ("eigenvector_centrality", {}),
    "katz": ("katz_centrality", dict(alpha=0.05, beta=2.0)),
    "pagerank": ("pagerank", dict(alpha=0.7)),
    "bonacich": ("bonacich_power", dict(beta=0.05)),
}


@pytest.mark.parametrize("kind", sorted(CENTRALITY))
def test_centrality_kind_is_the_named_function(kind):
    name, options = CENTRALITY[kind]
    g = sp.karate_club()
    through = sp.centrality(g, kind=kind, **options).scores[kind]
    direct = getattr(sp, name)(g, **options)
    np.testing.assert_array_equal(np.asarray(through), np.asarray(direct))


_IVC = dict(y="y", endog="d", instruments=["z"], exog=["x"])
_IVT = dict(y="y", treat="d", instruments=["z"], exog=["x"])
IV = {
    # method: (function, where the dispatcher looks it up, call, expected)
    "jive1": ("jive1", _IVC, _IVC),
    "ujive": ("ujive", _IVC, _IVC),
    "ijive": ("ijive", _IVC, _IVC),
    "rjive": ("rjive", dict(_IVC, ridge=2.0), dict(_IVC, ridge=2.0)),
    "jive_mw": ("jive_mw", _IVC, _IVC),
    "many_weak_ar": ("many_weak_ar", _IVC, _IVC),
    "lasso": ("lasso_iv", _IVC, dict(y="y", x_endog="d", z=["z"], x_exog=["x"])),
    "post_lasso": ("bch_post_lasso_iv", _IVC, _IVC),
    "kernel": (
        "kernel_iv",
        _IVC,
        dict(y="y", treat="d", instrument=["z"], exog=["x"]),
    ),
    "npiv": ("npiv", _IVC, _IVC),
    "ivdml": (
        "ivdml",
        _IVC,
        dict(y="y", treat="d", instruments=["z"], covariates=["x"]),
    ),
    "bayes": ("bayesian_iv", _IVC, _IVC),
    "continuous_late": (
        "continuous_iv_late",
        dict(y="y", endog="d", instruments=["z"]),
        dict(y="y", treat="d", instrument="z"),
    ),
    "mte": ("mte", _IVC, _IVT),
    "ivmte_bounds": ("ivmte_bounds", _IVC, _IVT),
    "plausibly_exog_uci": ("plausibly_exogenous_uci", _IVC, _IVC),
    "plausibly_exog_ltz": ("plausibly_exogenous_ltz", _IVC, _IVC),
}


@pytest.mark.parametrize("method", sorted(IV))
def test_iv_method_is_the_named_function(monkeypatch, method):
    name, call, expected = IV[method]
    module = importlib.import_module("statspai.iv")
    probe = _Recorder(getattr(module, name))
    monkeypatch.setattr(module, name, probe)
    marker = object()
    assert sp.iv(data=marker, method=method, **call) is probe
    assert probe.calls == [((), dict(expected, data=marker))]


@pytest.fixture(scope="module")
def cross():
    rng = np.random.default_rng(12)
    n = 400
    out = pd.DataFrame(rng.normal(size=(n, 4)), columns=["z1", "z2", "x", "u"])
    out["d"] = out.z1 + 0.5 * out.z2 + 0.3 * out.x + out.u + rng.normal(size=n)
    out["y"] = 1 + 0.5 * out.d + out.x + out.u + rng.normal(size=n)
    out["t"] = (out.d > 0).astype(int)
    out["pre"] = out.x + rng.normal(size=n)
    out["g"] = rng.integers(0, 25, n)
    out["h"] = rng.integers(0, 6, n)
    out["w"] = rng.uniform(0.5, 2, n)
    out["yb"] = (out.y > 1).astype(int)
    return out


def _table(fit):
    return pd.concat([fit.params, fit.std_errors], axis=1)


F = "y ~ (d ~ z1 + z2) + x"


@pytest.mark.parametrize(
    "se",
    [{}, dict(robust="hc0"), dict(robust="hc1"), dict(cluster="g")],
    ids=str,
)
def test_iv_formula_methods_are_the_named_functions(cross, se):
    tsls = sp.iv(F, cross, method="2sls", **se)
    pd.testing.assert_frame_equal(_table(tsls), _table(sp.ivreg(F, cross, **se)))
    direct = dict(y="y", x_endog=["d"], x_exog=["x"], z=["z1", "z2"], data=cross)
    for method, options in {"liml": {}, "fuller": dict(fuller=1.0)}.items():
        a = _table(sp.iv(F, cross, method=method, **se))
        b = _table(sp.liml(**direct, **options, **se))
        np.testing.assert_allclose(np.sort(a, 0), np.sort(b, 0), rtol=1e-9)
    for alias, method in {"tsls": "2sls", "iv": "2sls", "LIML": "liml"}.items():
        a = sp.iv(F, cross, method=alias, **se)
        b = sp.iv(F, cross, method=method, **se)
        pd.testing.assert_frame_equal(_table(a), _table(b))


def test_iv_lasso_quantile_and_shift_share_routes(cross):
    pairs = [
        ("rlasso", dict(select_X=False), sp.rlasso_iv, "d z x"),
        ("ivqreg", dict(tau=0.3), sp.ivqreg, "endog instruments exog"),
    ]
    for method, options, function, names in pairs:
        d, z, x = names.split()
        direct = {"y": "y", d: "d", z: ["z1", "z2"], x: ["x"]}
        _assert_same(
            sp.iv(F, cross, method=method, **options),
            function(data=cross, **direct, **options),
        )


ANCOVA_SE = ["nonrobust", "hc0", "hc1", "hc2", "hc3", "cluster"]


@pytest.mark.parametrize("kind", ANCOVA_SE)
def test_ancova_and_negd_are_the_regression(cross, kind):
    se = dict(cluster="g") if kind == "cluster" else dict(robust=kind)

    def pair(fit, name="t"):
        return [fit.params[name], fit.std_errors[name]]

    got = sp.ancova(cross, "y", "t", ["pre", "x"], **se)
    ref = pair(sp.regress("y ~ t + pre + x", cross, **se))
    np.testing.assert_allclose([got.estimate, got.se], ref, rtol=1e-11)
    got = sp.negd(cross, "t", pre="pre", post="y", covariates=["x"], **se)
    np.testing.assert_allclose([got.estimate, got.se], ref, rtol=1e-11)
    got = sp.negd(cross, "t", pre="pre", post="y", method="change_score", **se)
    ref = pair(sp.regress("dy ~ t", cross.assign(dy=cross.y - cross.pre), **se))
    np.testing.assert_allclose([got.estimate, got.se], ref, rtol=1e-11)


@pytest.mark.parametrize(
    "se",
    [
        dict(),
        dict(cluster="g"),
        dict(cluster=["g", "h"]),
        dict(vce="hc1"),
        dict(weights="w"),
        dict(cluster="g", weights="w"),
        dict(cluster="g", vce="CR2"),
        dict(cluster="g", vce="CR3"),
    ],
    ids=str,
)
def test_hdfe_ols_is_feols(cross, se):
    a = sp.hdfe_ols("y ~ d + x | h", cross, absorb_dof="reghdfe", **se)
    options = dict(se)
    kind = options.pop("vce", None)
    if kind in ("CR2", "CR3"):
        b = sp.regress("y ~ d + x + C(h)", cross, vce=kind, **options)
    else:
        if isinstance(se.get("cluster"), list):
            options["vcov"] = {"CRV1": "+".join(options.pop("cluster"))}
        if kind is not None:
            options["vcov"] = kind.upper()
        b = sp.feols("y ~ d + x | h", cross, **options)
    for name in ("d", "x"):
        np.testing.assert_allclose(
            [a.params[name], a.std_errors[name]],
            [b.params[name], b.std_errors[name]],
            rtol=1e-8,
        )


@pytest.mark.parametrize("method", ["notears", "pc", "ges", "lingam", "fci"])
def test_causal_discovery_method_is_the_named_function(monkeypatch, cross, method):
    name = {"pc": "pc_algorithm"}.get(method, method)
    module = importlib.import_module("statspai.causal_discovery")
    probe = _Recorder(getattr(module, name))
    monkeypatch.setattr(module, name, probe)
    assert sp.causal_discovery(cross, method=method, variables=["x", "d"]) is probe
    args, kwargs = probe.calls[0]
    sent = args[0] if args else kwargs["data"]
    pd.testing.assert_frame_equal(sent, cross[["x", "d"]])


@pytest.mark.parametrize("kernel", ["triangular", "uniform"])
def test_rdd_forwards_fuzzy(cross, kernel):
    a = sp.rdd(cross, "y", "x", 0.1, fuzzy="t", kernel=kernel)
    b = sp.rdrobust(cross, "y", "x", c=0.1, fuzzy="t", kernel=kernel)
    assert (a.estimate, a.se, a.pvalue) == (b.estimate, b.se, b.pvalue)


def test_evalue_rr_common_outcome_uses_the_square_root():
    rare = sp.evalue_rr(2.0, rr_lower=1.5, rare_outcome=True)
    ref = sp.evalue(2.0, ci=(1.5, 3.0), measure="RR", rare=True)
    assert rare["evalue_estimate"] == pytest.approx(ref["evalue_estimate"], rel=1e-14)
