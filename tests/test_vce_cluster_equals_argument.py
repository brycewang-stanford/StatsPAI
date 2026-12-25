"""``vce="cluster <column>"`` gives the numbers of the function's own cluster
argument, on real data, for every DiD / IV / RD / treatment-effect function
that takes it.

``test_vce_grammar_contract.py`` proves with a probe that the column reaches
the cluster argument. Here the estimators run: both spellings must agree
exactly, and the standard error must differ from the default one, so a
function that accepted the column and ignored it would fail. The clustered
standard errors themselves are compared with R and Stata through the argument
(``tests/reference_parity``).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _staggered():
    rng = np.random.default_rng(5)
    units, periods = 90, 8
    first = np.repeat([0, 4, 6], units // 3)
    state = np.arange(units) % 15
    shock = rng.normal(0, 1, (15, periods))
    dose = np.where(first > 0, rng.uniform(0.5, 2, units), 0.0)
    rows = []
    for u in range(units):
        for t in range(1, periods + 1):
            on = first[u] > 0 and t >= first[u]
            rows.append(
                (
                    u,
                    t,
                    first[u],
                    state[u],
                    int(on),
                    dose[u],
                    0.05 * u + 0.3 * t + on * dose[u] + shock[state[u], t - 1],
                )
            )
    d = pd.DataFrame(rows, columns=["i", "t", "g", "s", "on", "dose", "y"])
    d["y"] += rng.normal(0, 0.5, len(d))
    d["gnan"] = d["g"].where(d["g"] > 0)
    d["post"] = (d["t"] >= 4).astype(int)
    d["ever"] = (d["g"] > 0).astype(int)
    d["sub"] = (d["i"] % 2).astype(int)
    return d


def _cross():
    rng = np.random.default_rng(6)
    n, groups = 900, 45
    g = np.arange(n) % groups
    u = rng.normal(0, 0.7, groups)[g]
    x = rng.normal(size=n) + 0.5 * u
    w = rng.normal(size=n)
    z = rng.normal(size=n) + 0.5 * u
    d = (0.6 * z + 0.4 * x + rng.normal(size=n) > 0).astype(int)
    y = 1 + d + x + u + rng.normal(size=n)
    r = rng.uniform(-1, 1, n)
    out = pd.DataFrame(dict(y=y, d=d, x=x, w=w, z=z, g=g, r=r))
    out["yr"] = r + (r >= 0) + u + rng.normal(0, 0.3, n)
    out["tr"] = ((r + 0.3 * rng.normal(size=n)) >= 0).astype(int)
    out["yf"] = out["tr"] + r + u + rng.normal(0, 0.3, n)
    out["late"] = rng.integers(0, 2, n)
    out["yd"] = out["yr"] + out["late"] * (r >= 0)
    out["m"] = 0.5 * d + 0.5 * z + rng.normal(size=n) + 0.5 * u
    out["sub"] = (rng.uniform(size=n) < 0.3).astype(int)
    out["day"] = np.arange(n)
    for k in range(6):
        out[f"c{k}"] = rng.normal(size=n)
    return out


STAG = _staggered()
CROSS = _cross()
P = dict(data=STAG, y="y", time="t")
GROUP = dict(P, group="i", first_treat="gnan")
CS = dict(data=STAG, y="y", g="g", t="t", i="i")
X = dict(data=CROSS, y="y", treat="d", covariates=["x", "w"])
CONTROLS = [f"c{k}" for k in range(6)] + ["x", "w"]

CASES = {
    "callaway_santanna": CS,
    "cgs_continuous_did": dict(P, dose="dose", unit="i", cohort="g", degree=1),
    "cohort_anchored_event_study": dict(P, treat="gnan", id="i", leads=2, lags=2),
    "continuous_did": dict(P, dose="dose", id="i", post="post", method="twfe"),
    "cs_jackknife": dict(P, g="g", id="i"),
    "ddd": dict(P, treat="ever", subgroup="sub", time="post"),
    "design_robust_event_study": dict(P, treat="gnan", id="i", leads=2, lags=2),
    "did_2stage": GROUP,
    "did_imputation": GROUP,
    "did_multiplegt": dict(P, group="i", treatment="on", seed=1, n_boot=20),
    "did_multiplegt_dyn": dict(P, group="i", treatment="on", dynamic=1),
    "didregress": dict(P, treat="on", group="i"),
    "etwfe": GROUP,
    "event_study": dict(P, treat_time="gnan", unit="i", window=(-2, 2)),
    "jwdid": dict(data=STAG, y="y", ivar="i", tvar="t", gvar="g"),
    "lp_did": dict(P, unit="i", treatment="on", horizons=(-2, 2)),
    "stacked_did": dict(GROUP, window=(-2, 2)),
    "sun_abraham": CS,
    "wooldridge_did": GROUP,
    "aipw": dict(X, seed=1),
    "ctmle": dict(X, random_state=1),
    "ipw": dict(X, seed=1, se_method="sandwich"),
    "tmle": dict(X, random_state=1),
    "iv_mediate": dict(data=CROSS, y="y", treat="d", mediator="m", instrument="z"),
    "rlasso_effect": dict(data=CROSS, y="y", d="d", x=CONTROLS),
    "rlasso_iv": dict(data=CROSS, y="y", d="d", z=["z"], x=CONTROLS),
    "zero_first_stage": dict(
        data=CROSS,
        y="y",
        endog="d",
        instrument="z",
        zfs="sub",
        random_state=1,
        n_boot=20,
    ),
    "rd_bias_aware_fuzzy": dict(data=CROSS, y="yf", x="r", fuzzy="tr"),
    "rd_diff_in_disc": dict(data=CROSS, y="yd", x="r", post="late"),
    "rd_honest": dict(data=CROSS, y="yr", x="r", h=0.5, M=1.0),
    "rdit": dict(data=CROSS, y="yr", time="day", cutoff=450),
    "rkd": dict(data=CROSS, y="yr", x="r"),
}


def _call(name, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, name)(**kw)


def _numbers(x, depth=0):
    if isinstance(x, (bool, str)) or x is None or depth > 6:
        return []
    if isinstance(x, (int, float, np.number)):
        return [float(x)]
    if isinstance(x, (pd.DataFrame, pd.Series)):
        x = pd.DataFrame(x).select_dtypes("number").to_numpy(float)
    if isinstance(x, np.ndarray):
        return x.astype(float).ravel().tolist() if x.dtype.kind in "fiu" else []
    if isinstance(x, dict):
        return [v for k in x for v in _numbers(x[k], depth + 1)]
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in _numbers(y, depth + 1)]
    skip = {"model_info", "diagnostics", "stages", "n_clusters"}
    return [
        v
        for k in vars(x)
        if k[0] != "_" and k not in skip
        for v in _numbers(getattr(x, k), depth + 1)
    ]


@pytest.mark.parametrize("name", sorted(CASES))
def test_string_equals_argument(name):
    kw = CASES[name]
    info = getattr(getattr(sp, name), "__statspai_vce__", None)
    argument = info["cluster"] if info else "cluster"
    column = "s" if kw["data"] is STAG else "g"
    string = _numbers(_call(name, vce=f"cluster {column}", **kw))
    named = _numbers(_call(name, **{argument: column}, **kw))
    assert len(string) == len(named) > 1
    np.testing.assert_array_equal(string, named)
    default = _numbers(_call(name, **kw))
    assert len(default) != len(named) or not np.allclose(
        default, named, rtol=1e-6, atol=0, equal_nan=True
    ), f"{name} accepts a cluster column and ignores it"
