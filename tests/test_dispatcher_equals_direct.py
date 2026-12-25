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
