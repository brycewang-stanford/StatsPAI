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
