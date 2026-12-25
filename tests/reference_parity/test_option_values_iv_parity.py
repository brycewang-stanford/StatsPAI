"""Option values of the IV entry points.

* ``ivregress 2sls | liml | gmm`` (Stata 18) under analytic and sampling
  weights, crossed with the variance words, ``small`` and iterated GMM.
  Generator: ``_fixtures/_generate_option_values_iv_Stata.do``.
* ``sp.iv(method=...)`` is a router.  The estimators behind it carry their own
  comparisons, so here every route has to return the numbers of the function it
  names, bit for bit.
* A clustered JIVE has no reference program; it is held to the identity that
  makes it a cluster-robust variance (one observation per cluster).
"""

from __future__ import annotations

import pathlib
import warnings
from functools import lru_cache
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp
import statspai.iv as iv_mod

_FIX = pathlib.Path(__file__).parent / "_fixtures"
RTOL = 1e-6


@lru_cache(maxsize=None)
def _stata() -> pd.DataFrame:
    return pd.read_csv(
        _FIX / "option_values_iv_Stata.csv",
        encoding="utf-8",
        skipinitialspace=True,
        na_values=".",
    ).set_index(["key", "coef"])


@lru_cache(maxsize=None)
def _weighted_data() -> pd.DataFrame:
    return pd.read_csv(_FIX / "iv_weights_data.csv", encoding="utf-8")


_WORDS = {
    "unadjusted": {"vce": "nonrobust"},
    "robust": {"vce": "robust"},
    "cluster": {"vce": "cluster g"},
}
_GMM = {
    "gmm_robust": {"method": "gmm", "wmatrix": "robust", "vce": "robust"},
    "gmm_cluster": {"method": "gmm", "wmatrix": "cluster", "cluster": "g"},
    "igmm_robust": {"method": "igmm", "wmatrix": "robust", "vce": "robust"},
}


def _cases():
    for word, short in (("analytic", "aw"), ("sampling", "pw")):
        for size in ("small", "large"):
            for method in ("2sls", "liml"):
                for vce, kw in _WORDS.items():
                    if short == "pw" and vce == "unadjusted":
                        continue
                    yield (
                        f"{method}_{short}_{vce}_{size}",
                        word,
                        {"method": method, "small": size == "small", **kw},
                    )
            for name, kw in _GMM.items():
                method, vce = name.split("_")
                yield (
                    f"{method}_{short}_{vce}_{size}",
                    word,
                    {"small": size == "small", **kw},
                )


@pytest.mark.parametrize("key,word,kw", list(_cases()), ids=lambda v: str(v)[:40])
def test_weight_words_match_ivregress(key: str, word: str, kw: Dict[str, Any]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.iv(
            "y ~ x1 + (d ~ z1 + z2)",
            data=_weighted_data(),
            weights="w",
            weights_as=word,
            **kw,
        )
    ref = _stata().loc[key]
    for theirs, ours in (("d", "d"), ("x1", "x1"), ("_cons", "Intercept")):
        np.testing.assert_allclose(fit.params[ours], ref.loc[theirs, "b"], rtol=RTOL)
        np.testing.assert_allclose(
            fit.std_errors[ours], ref.loc[theirs, "se"], rtol=RTOL
        )


# ─── the router ─────────────────────────────────────────────────────────


@lru_cache(maxsize=None)
def _data() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 400
    z = rng.normal(size=(n, 3))
    x, u = rng.normal(size=n), rng.normal(size=n)
    d = z @ [0.7, 0.5, 0.4] + 0.3 * x + 0.6 * u + 0.5 * rng.normal(size=n)
    b = (d > 0).astype(float)
    return pd.DataFrame(
        {
            "y": 1 + 2 * d + 0.5 * x + u + rng.normal(size=n),
            "yb": 1 + b + 0.5 * x + u,
            "d": d,
            "b": b,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
            "x": x,
            "zb": (z[:, 0] > 0).astype(float),
        }
    )


def _numbers(obj: Any, path: str = "") -> Dict[str, float]:
    """Every number a result object holds, keyed by where it sits."""
    out: Dict[str, float] = {}
    if isinstance(obj, (int, float, np.number)):
        out[path] = float(obj)
    elif isinstance(obj, pd.DataFrame):
        out.update(_numbers(obj.select_dtypes("number").to_numpy(), path))
    elif isinstance(obj, pd.Series):
        out.update(_numbers(obj.to_numpy(), path))
    elif isinstance(obj, np.ndarray):
        if obj.dtype.kind in "fiu":
            out.update({f"{path}[{i}]": float(v) for i, v in enumerate(obj.ravel())})
    elif isinstance(obj, dict):
        for key, value in obj.items():
            out.update(_numbers(value, f"{path}.{key}"))
    elif isinstance(obj, (list, tuple)):
        for key, value in enumerate(obj):
            out.update(_numbers(value, f"{path}.{key}"))
    elif hasattr(obj, "__dict__") and path.count(".") < 3:
        for key, value in vars(obj).items():
            if not key.startswith("_"):
                out.update(_numbers(value, f"{path}.{key}"))
    return out


_MANY = {"y": "y", "endog": "d", "instruments": ["z1", "z2", "z3"], "exog": ["x"]}
_BINARY = {"y": "yb", "endog": "b", "instruments": ["z1"], "exog": ["x"]}
_ONE = {"y": "y", "endog": "d", "instruments": ["z1"], "exog": ["x"]}
_TREAT = {"endog": "treat", "exog": "covariates"}
# route: (engine, names the engine uses, arguments)
_ROUTES = {
    "jive1": ("jive1", {}, _MANY),
    "ujive": ("ujive", {}, _MANY),
    "ijive": ("ijive", {}, _MANY),
    "rjive": ("rjive", {}, _MANY),
    "jive_mw": ("jive_mw", {}, _MANY),
    "many_weak_ar": ("many_weak_ar", {}, _MANY),
    "lasso": (
        "lasso_iv",
        {"endog": "x_endog", "instruments": "z", "exog": "x_exog"},
        {**_MANY, "endog": ["d"]},
    ),
    "post_lasso": ("bch_post_lasso_iv", {}, _MANY),
    "rlasso": ("rlasso_iv", {"endog": "d", "instruments": "z", "exog": "x"}, _MANY),
    "mte": ("mte", {"endog": "treat"}, _BINARY),
    "ivmte_bounds": (
        "ivmte_bounds",
        {"endog": "treat"},
        {**_BINARY, "bounds_outcome": (-6.0, 8.0)},
    ),
    "plausibly_exog_uci": (
        "plausibly_exogenous_uci",
        {},
        {**_ONE, "gamma_grid": np.linspace(-0.4, 0.4, 9)},
    ),
    "plausibly_exog_ltz": (
        "plausibly_exogenous_ltz",
        {},
        {**_ONE, "gamma_mean": 0.1, "gamma_var": 0.01},
    ),
    "npiv": ("npiv", {}, {**_ONE, "exog": None}),
    "kernel": (
        "kernel_iv",
        {"endog": "treat", "instruments": "instrument"},
        {**_ONE, "exog": None, "n_boot": 20, "seed": 4},
    ),
    "ivdml": ("ivdml", _TREAT, {**_MANY, "seed": 4}),
    "continuous_late": (
        "continuous_iv_late",
        {"endog": "treat", "instruments": "instrument"},
        {"y": "y", "endog": "d", "instruments": "zb", "n_boot": 20, "seed": 4},
    ),
    "ivqreg": ("ivqreg", {}, {**_ONE, "tau": 0.4}),
    "bayes": ("bayesian_iv", {}, {**_ONE, "n_draws": 300, "random_state": 4}),
}


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_route_returns_the_numbers_of_its_engine(route: str) -> None:
    name, rename, args = _ROUTES[route]
    args = {k: v for k, v in args.items() if v is not None}
    engine = getattr(iv_mod, name, None)
    if not callable(engine):
        engine = getattr(sp, name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        routed = sp.iv(method=route, data=_data(), **args)
        direct = engine(data=_data(), **{rename.get(k, k): v for k, v in args.items()})
    assert type(routed) is type(direct)
    ours, theirs = _numbers(routed), _numbers(direct)
    for clock in ("elapsed", "runtime", "seconds"):
        ours = {k: v for k, v in ours.items() if clock not in k}
        theirs = {k: v for k, v in theirs.items() if clock not in k}
    assert len(ours) >= 5
    assert ours.keys() == theirs.keys()
    np.testing.assert_array_equal(list(ours.values()), list(theirs.values()))


def test_shift_share_route_is_bartik() -> None:
    rng = np.random.default_rng(8)
    shares = pd.DataFrame(rng.dirichlet(np.ones(6), size=80), columns=list("abcdef"))
    shocks = pd.Series(rng.normal(size=6), index=list("abcdef"))
    d = shares.to_numpy() @ shocks.to_numpy() + 0.1 * rng.normal(size=80)
    df = pd.DataFrame({"d": d, "y": 1 + 2 * d + 0.1 * rng.normal(size=80)})
    args = {"y": "y", "endog": "d", "shares": shares, "shocks": shocks}
    routed = sp.iv(method="shift_share", data=df, **args)
    direct = sp.bartik(df, **args)
    np.testing.assert_array_equal(routed.params, direct.params)
    np.testing.assert_array_equal(routed.std_errors, direct.std_errors)


@pytest.mark.parametrize("variant", ["jive1", "jive2"])
def test_jive_cluster_of_one_is_the_robust_variance(variant: str) -> None:
    """With one row per cluster only the G/(G-1) factor separates the two."""
    df = _data().assign(row=lambda t: np.arange(len(t)))
    args = {"x_endog": ["d"], "x_exog": ["x"], "z": ["z1", "z2", "z3"]}
    one = sp.jive(df, "y", robust="cluster", cluster="row", variant=variant, **args)
    hc0 = sp.jive(df, "y", robust="hc0", variant=variant, **args)
    n = len(df)
    np.testing.assert_allclose(
        one.std_errors, hc0.std_errors * np.sqrt(n / (n - 1)), rtol=1e-12
    )
