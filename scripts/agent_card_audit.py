#!/usr/bin/env python3
"""Semantic audit of the agent cards of the 93 most-used entry points.

The registry ratchets count *fields that are present*. This audit asks
whether what the fields say is true, by calling the function:

* **required** -- every argument the signature requires is in the
  schema's ``required`` list, and every extra argument the schema marks
  required really is: calling without it fails, also by the other route
  the function offers where it has one (``y=`` / ``x=`` for a formula,
  ``pscore=`` for covariates; :data:`ALT_ROUTES`).
* **result class** -- the class the card names is the class a real call
  returns.
* **enums** -- every value a schema ``enum`` advertises is tried in a
  real call. ``ok`` means the call returned; ``precondition`` means it
  failed for a reason other than the value (it needs other arguments,
  other data, or an optional package), and the reason is recorded;
  ``rejected`` means the function refused the value the schema offers.
  A ``rejected`` value is a card defect.
* **alternatives** -- every function the card recommends instead exists.
* **provenance** -- how many card fields are curated, inherited from a
  family card, or inferred, so the three are not reported as one number.

Ninety-three functions is a deliberate limit: the ones an agent reaches
first (the curated MCP tools, the estimators with a validation-scope map,
and the functions the 2026-11-13 agent probe found by search and called),
each with a hand-written call on small data that this file owns. It is
not a sample of the registry and says nothing about the rest.

Outputs ``docs/dev/agent_card_audit.json`` and ``.md``.

Usage
-----
    python scripts/agent_card_audit.py            # run and write
    python scripts/agent_card_audit.py --check    # fail on a card defect
"""

from __future__ import annotations

import argparse
import inspect
import json
import pathlib
import sys
import warnings
from typing import Any, Callable, Dict, List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
JSON_OUT = REPO_ROOT / "docs" / "dev" / "agent_card_audit.json"
MD_OUT = REPO_ROOT / "docs" / "dev" / "agent_card_audit.md"

#: Words in an error that mean "this option value is not accepted".
_REJECTION_WORDS = (
    "must be one of",
    "must be",
    "unknown",
    "not supported",
    "unsupported",
    "invalid",
    "not a valid",
    "not recognised",
    "not recognized",
    "expected one of",
    "choose from",
)


# --------------------------------------------------------------------------- #
#  Data
# --------------------------------------------------------------------------- #
def _cross():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(20261003)
    n = 500
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    dc = 0.8 * z + 0.5 * u + rng.normal(size=n)
    d = (0.6 * x1 + rng.normal(size=n) > 0).astype(int)
    m = 0.5 * d + 0.3 * x1 + rng.normal(size=n)
    y = 1 + 1.5 * d + 0.8 * dc + x1 - 0.5 * x2 + 0.7 * m + u + rng.normal(size=n)
    r = rng.uniform(-1, 1, size=n)
    return pd.DataFrame(
        {
            "y": y,
            "d": d,
            "dc": dc,
            "z": z,
            "x1": x1,
            "x2": x2,
            "m": m,
            "r": r,
            "yrd": 1 + 2 * (r >= 0) + r + rng.normal(scale=0.5, size=n),
            "yb": (y > np.median(y)).astype(int),
            "cnt": rng.poisson(np.exp(0.2 + 0.3 * x1)),
            "sel": (rng.uniform(size=n) < 0.7 + 0.1 * d).astype(int),
            "g": (rng.uniform(size=n) < 0.5).astype(int),
            # derived without further draws, so the columns above keep
            # the values the first thirty were audited on
            "ord": pd.qcut(y, 4, labels=False),
            "cat": np.arange(n) % 3,
            "ypos": np.abs(y) + 0.1,
            # a fitted-score column for psmatch2(pscore=), no new draws
            "ps": 1.0 / (1.0 + np.exp(-0.6 * x1)),
        }
    )


def _staggered():
    import statspai as sp

    df = sp.datasets.mpdta().copy()
    df["treated"] = (
        (df["first_treat"] > 0) & (df["year"] >= df["first_treat"])
    ).astype(int)
    df["g_nan"] = df["first_treat"].where(df["first_treat"] > 0)
    df["lemp_pos"] = (df["lemp"] > df["lemp"].median()).astype(int)
    # a unit-level positive weight, for the values of weights_as=
    df["wt"] = 1.0 + (df["countyreal"] % 5)
    return df


def _synth_panel():
    import statspai as sp

    return sp.datasets.california_prop99()


def _two_by_two():
    """mpdta cut to 2003 / 2004, the 2004 cohort against the never treated."""
    df = _data("staggered")
    df = df[df["year"].isin([2003, 2004]) & df["first_treat"].isin([0, 2004])].copy()
    df["treat_grp"] = (df["first_treat"] == 2004).astype(int)
    df["post"] = (df["year"] == 2004).astype(int)
    return df.reset_index(drop=True)


def _count_panel():
    """mpdta with an overdispersed count outcome, for panel count models."""
    import numpy as np

    df = _data("staggered").copy()
    rng = np.random.default_rng(20261015)
    unit = rng.gamma(2.0, 0.5, size=df["countyreal"].nunique())
    het = unit[df["countyreal"].astype("category").cat.codes.to_numpy()]
    mu = het * np.exp(0.5 + 0.3 * df["treated"].to_numpy())
    df["cnt"] = rng.poisson(rng.gamma(2.0, mu / 2.0))
    return df


def _cs_result():
    """A Callaway-Sant'Anna fit, the input of the post-estimation functions."""
    import statspai as sp

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.callaway_santanna(_data("staggered"), **_CS)


def _survival():
    """Right-censored durations with a binary arm and one covariate."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(20261113)
    n = 400
    x1 = rng.normal(size=n)
    d = (rng.uniform(size=n) < 0.5).astype(int)
    t = rng.exponential(1.0 / np.exp(0.5 * d + 0.3 * x1))
    c = rng.exponential(2.0, size=n)
    return pd.DataFrame(
        {
            "time": np.minimum(t, c),
            "event": (t <= c).astype(int),
            "d": d,
            "x1": x1,
            "wt": 1.0 + (np.arange(n) % 3),
        }
    )


def _tseries():
    """A stationary bivariate VAR(1) and a series with a level shift."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(20261114)
    n = 240
    e = rng.normal(size=(n, 2))
    z = np.zeros((n, 2))
    for i in range(1, n):
        z[i, 0] = 0.5 * z[i - 1, 0] + 0.2 * z[i - 1, 1] + e[i, 0]
        z[i, 1] = 0.3 * z[i - 1, 1] + e[i, 1]
    t = np.arange(n)
    return pd.DataFrame(
        {
            "a": z[:, 0],
            "b": z[:, 1],
            "t": t,
            "shift": 10 + 0.05 * t + 3.0 * (t >= 160) + rng.normal(size=n),
        }
    )


_DATA: Dict[str, Any] = {}


def _data(kind: str):
    if kind not in _DATA:
        _DATA[kind] = {
            "cross": _cross,
            "staggered": _staggered,
            "synth": _synth_panel,
            "twobytwo": _two_by_two,
            "counts": _count_panel,
            "cs_result": _cs_result,
            "survival": _survival,
            "tseries": _tseries,
        }[kind]()
    return _DATA[kind]


_CS = dict(y="lemp", g="first_treat", t="year", i="countyreal")
_BJS = dict(y="lemp", group="countyreal", time="year", first_treat="first_treat")
_X = ["x1", "x2"]

#: name -> (data kind, positional args after data / formula, keyword args).
#: ``"@"`` in the positional list marks where the DataFrame goes.
CALLS: Dict[str, Tuple[str, List[Any], Dict[str, Any]]] = {
    "regress": ("cross", ["y ~ d + x1 + x2", "@"], {}),
    "ivreg": ("cross", ["y ~ x1 + (dc ~ z)", "@"], {}),
    "iv": ("cross", ["y ~ x1 + (dc ~ z)", "@"], {}),
    "logit": ("cross", ["yb ~ d + x1", "@"], {}),
    "probit": ("cross", ["yb ~ d + x1", "@"], {}),
    "poisson": ("cross", ["cnt ~ d + x1", "@"], {}),
    "qreg": ("cross", ["@", "y ~ d + x1"], {}),
    "feols": ("staggered", ["lemp ~ treated | countyreal + year", "@"], {}),
    "panel": ("staggered", ["@", "lemp ~ treated", "countyreal", "year"], {}),
    "did": (
        "staggered",
        ["@"],
        dict(y="lemp", treat="first_treat", time="year", id="countyreal"),
    ),
    "callaway_santanna": ("staggered", ["@"], dict(_CS)),
    "sun_abraham": ("staggered", ["@"], dict(_CS)),
    "did_imputation": ("staggered", ["@"], dict(_BJS)),
    "gardner_did": ("staggered", ["@"], dict(_BJS)),
    "etwfe": ("staggered", ["@"], dict(_BJS)),
    "stacked_did": ("staggered", ["@"], dict(_BJS, window=(-2, 2))),
    "event_study": (
        "staggered",
        ["@"],
        dict(
            y="lemp", treat_time="g_nan", time="year", unit="countyreal", window=(-2, 2)
        ),
    ),
    "bacon_decomposition": (
        "staggered",
        ["@"],
        dict(y="lemp", treat="treated", time="year", id="countyreal"),
    ),
    "rdrobust": ("cross", ["@"], dict(y="yrd", x="r")),
    "rddensity": ("cross", ["@"], dict(x="r")),
    "synth": (
        "synth",
        ["@"],
        dict(
            outcome="cigsale",
            unit="state",
            time="year",
            treated_unit="California",
            treatment_time=1989,
        ),
    ),
    "sdid": (
        "synth",
        ["@"],
        dict(
            outcome="cigsale",
            unit="state",
            time="year",
            treated_unit="California",
            treatment_time=1989,
        ),
    ),
    "dml": ("cross", ["@"], dict(y="y", treat="d", covariates=_X)),
    "metalearner": ("cross", ["@"], dict(y="y", treat="d", covariates=_X)),
    "causal_forest": ("cross", ["y ~ d | x1 + x2", "@"], dict(n_estimators=100)),
    "psm": ("cross", ["@"], dict(y="y", d="d", X=_X)),
    "match": ("cross", ["@"], dict(y="y", treat="d", covariates=_X)),
    "ipw": ("cross", ["@"], dict(y="y", treat="d", covariates=_X)),
    "aipw": ("cross", ["@"], dict(y="y", treat="d", covariates=_X)),
    "tmle": ("cross", ["@"], dict(y="y", treat="d", covariates=_X)),
    "ebalance": ("cross", ["@"], dict(y="y", treat="d", covariates=_X)),
    "mediate": ("cross", ["@"], dict(y="y", treat="d", mediator="m", n_boot=30)),
    "oaxaca": ("cross", ["@"], dict(y="y", group="g", x=_X)),
    "lee_bounds": (
        "cross",
        ["@"],
        dict(y="y", treat="d", selection="sel", n_bootstrap=30),
    ),
}

#: Ten more, added 2026-10-03 (count, limited-dependent and absorbed-effects
#: models). The first sweep of these found two cards (``fepois``, ``feglm``)
#: that declared a list where a plain formula returns one result.
NEXT_10_CALLS: Dict[str, Tuple[str, List[Any], Dict[str, Any]]] = {
    "nbreg": ("cross", ["cnt ~ d + x1", "@"], {}),
    "glm": ("cross", ["cnt ~ d + x1", "@"], dict(family="poisson")),
    "ppmlhdfe": ("cross", ["cnt ~ d + x1 | g", "@"], {}),
    "hdfe_ols": ("staggered", ["lemp ~ treated | countyreal + year", "@"], {}),
    "ologit": ("cross", ["ord ~ d + x1", "@"], {}),
    "mlogit": ("cross", ["cat ~ d + x1", "@"], {}),
    "tobit": ("cross", ["@"], dict(y="ypos", x=["d", "x1"], ll=0.5)),
    "cloglog": ("cross", ["yb ~ d + x1", "@"], {}),
    "fepois": ("cross", ["cnt ~ d + x1 | g", "@"], {}),
    "feglm": ("cross", ["yb ~ d + x1 | g", "@"], dict(family="logit")),
}
CALLS.update(NEXT_10_CALLS)
NEXT_10 = tuple(NEXT_10_CALLS)

#: Ten more, added 2026-10-05 (selection, mediation, decomposition,
#: weighting, bounds, RD beyond rdrobust, and the DiD estimators the first
#: forty left out).
THIRD_10_CALLS: Dict[str, Tuple[str, List[Any], Dict[str, Any]]] = {
    "heckman": ("cross", ["@"], dict(y="y", x=["d", "x1"], select="sel", z=_X)),
    "mediate": (
        "cross",
        ["@"],
        dict(y="y", treat="d", mediator="m", covariates=_X, n_boot=100),
    ),
    "oaxaca": ("cross", ["@"], dict(y="y", group="g", x=_X)),
    "ebalance": ("cross", ["@"], dict(y="y", treat="d", covariates=_X)),
    "cbps": (
        "cross",
        ["@"],
        dict(y="y", treat="d", covariates=_X, n_bootstrap=50, seed=1),
    ),
    "lee_bounds": (
        "cross",
        ["@"],
        dict(y="y", treat="d", selection="sel", n_bootstrap=50),
    ),
    "rdrandinf": ("cross", ["@"], dict(y="yrd", x="r", wl=-0.3, wr=0.3, n_perms=200)),
    "rd_honest": ("cross", ["@"], dict(y="yrd", x="r")),
    "wooldridge_did": ("staggered", ["@"], dict(_BJS)),
    "lp_did": (
        "staggered",
        ["@"],
        dict(y="lemp", unit="countyreal", time="year", treatment="treated"),
    ),
}
CALLS.update(THIRD_10_CALLS)
THIRD_10 = tuple(THIRD_10_CALLS)

#: Ten more, added 2026-10-05 (switching DiD, counterfactual and factor
#: estimators, interaction effects, dynamic panels, sensitivity, RD
#: bandwidths and discrete running variables, mixed models, k-class IV).
FOURTH_10_CALLS: Dict[str, Tuple[str, List[Any], Dict[str, Any]]] = {
    "did_multiplegt_dyn": (
        "staggered",
        ["@"],
        dict(
            y="lemp",
            group="countyreal",
            time="year",
            treatment="treated",
            n_boot=20,
            seed=1,
        ),
    ),
    "fect": (
        "staggered",
        ["@"],
        dict(y="lemp", treat="treated", unit="countyreal", time="year"),
    ),
    "interflex": ("cross", ["@"], dict(y="y", d="d", x="x1", z=["x2"])),
    "xtabond": (
        "staggered",
        ["@"],
        dict(y="lemp", x=["treated"], id="countyreal", time="year"),
    ),
    "sensemakr": (
        "cross",
        ["@"],
        dict(y="y", treat="d", controls=_X, benchmark=["x1"]),
    ),
    "oster_bounds": ("cross", ["@"], dict(y="y", treat="d", controls=_X)),
    "rdbwselect": ("cross", ["@"], dict(y="yrd", x="r")),
    "rd_discrete": ("cross", ["@"], dict(y="yrd", x="r", h=0.5)),
    "mixed": ("cross", ["@"], dict(y="y", x_fixed=["d", "x1"], group="cat")),
    "liml": ("cross", ["y ~ x1 + (dc ~ z)", "@"], {}),
}
CALLS.update(FOURTH_10_CALLS)
FOURTH_10 = tuple(FOURTH_10_CALLS)

#: Ten more, added 2026-10-15 (the CS post-estimation pair, the 2x2 doubly
#: robust DiD, switching DiD, multi-unit synthetic control, Stata-style
#: matching, panel counts, specification curves, IV diagnostics and the
#: g-formula). ``"@"`` is the fitted CS result for ``aggte`` / ``honest_did``.
FIFTH_10_CALLS: Dict[str, Tuple[str, List[Any], Dict[str, Any]]] = {
    "aggte": ("cs_result", ["@"], dict(type="dynamic", random_state=1)),
    "honest_did": ("cs_result", ["@"], {}),
    "drdid": (
        "twobytwo",
        ["@"],
        dict(y="lemp", group="treat_grp", time="post", id="countyreal"),
    ),
    "did_multiplegt": (
        "staggered",
        ["@"],
        dict(
            y="lemp",
            group="countyreal",
            time="year",
            treatment="treated",
            n_boot=20,
            seed=1,
        ),
    ),
    "gsynth": (
        "synth",
        ["@"],
        dict(
            outcome="cigsale",
            unit="state",
            time="year",
            treated_unit="California",
            treatment_time=1989,
            seed=1,
        ),
    ),
    "psmatch2": ("cross", ["@"], dict(treat="d", covariates=_X, outcome="y")),
    "xtnbreg": ("counts", ["cnt ~ treated", "@"], dict(entity="countyreal")),
    "spec_curve": (
        "cross",
        ["@"],
        dict(y="y", x="d", controls=[["x1"], ["x1", "x2"]]),
    ),
    "iv_diag": (
        "cross",
        ["@"],
        dict(y="y", endog="dc", instruments="z", exog="x1", n_boot=50, random_state=1),
    ),
    "g_computation": (
        "cross",
        ["@"],
        dict(y="y", treat="d", covariates=_X, n_boot=50, seed=1),
    ),
}
CALLS.update(FIFTH_10_CALLS)
FIFTH_10 = tuple(FIFTH_10_CALLS)

# 2026-11-13: the functions the agent probe reached through
# ``sp.search_functions`` / ``sp.describe_function`` / ``sp.function_schema``
# alone and called for real (docs/dev/2026-11-13-agent-probe.md). None of
# them is a curated MCP tool; they are what an agent finds when the task is
# not one of the headline designs.
SIXTH_CALLS: Dict[str, Tuple[str, List[Any], Dict[str, Any]]] = {
    "sqreg": ("cross", ["@"], dict(y="y", x=["d", "x1"])),
    "qte": (
        "cross",
        ["@"],
        dict(y="y", treatment="d", controls=_X, quantiles=[0.25, 0.5], n_boot=30),
    ),
    "kaplan_meier": ("survival", ["@"], dict(duration="time", event="event")),
    "cox": ("survival", [], dict(data="@", duration="time", event="event", x=["d"])),
    "var": ("tseries", ["@"], dict(variables=["a", "b"], lags=1)),
    "arima": ("tseries", ["a"], dict(data="@", order=(1, 0, 0))),
    "its": ("tseries", ["@"], dict(y="shift", time="t", intervention=160)),
    "kitagawa_decompose": ("cross", ["@"], dict(rate="yb", group="g", by="cat")),
    "cic": (
        "twobytwo",
        ["@"],
        dict(y="lemp", group="treat_grp", time="post", n_boot=30),
    ),
    "hausman_test": (
        "staggered",
        ["@"],
        dict(y="lemp", x=["treated"], id="countyreal", time="year"),
    ),
    "power": ("cross", ["rct"], dict(n=400, effect_size=0.3)),
    "rkd": ("cross", ["@"], dict(y="yrd", x="r", c=0)),
    # matched pairs as two aligned vectors (no draws: a fixed pattern)
    "rosenbaum_bounds": (
        "cross",
        [],
        dict(
            treated=[0.5 + 0.1 * ((i * 37) % 17 - 8) for i in range(40)],
            control=[0.1 * ((i * 53) % 19 - 9) for i in range(40)],
        ),
    ),
    "front_door": (
        "cross",
        ["@"],
        dict(y="y", treat="d", mediator="m", n_boot=30, seed=1),
    ),
    "lasso_select": ("cross", ["@"], dict(y="y", x=["d", "x1", "x2"], verbose=False)),
    "conformal_cate": ("cross", ["@"], dict(y="y", treat="d", covariates=_X)),
    "anderson_rubin_ci": (
        "cross",
        ["y", "dc", ["z"]],
        dict(exog=["x1"], data="@"),
    ),
    "rdplacebo": ("cross", ["@"], dict(y="yrd", x="r", c=0, n_placebo=4)),
    "evalue": ("cross", [], dict(estimate=0.5, se=0.1, sd=2.0, measure="OLS")),
    "pretrends_test": ("cs_result", ["@"], {}),
    "wild_cluster_bootstrap": (
        "staggered",
        ["@"],
        dict(y="lemp", x=["treated"], cluster="countyreal", n_boot=49, seed=1),
    ),
    "zip_model": ("cross", [], dict(data="@", y="cnt", x=["x1"], inflate=["x2"])),
    "policy_tree": (
        "cross",
        ["@"],
        dict(y="y", treat="d", covariates=_X, max_depth=1),
    ),
}
CALLS.update(SIXTH_CALLS)
SIXTH = tuple(SIXTH_CALLS)

#: The thirty audited. CALLS may hold a few more for convenience; this is
#: the list the document reports and the gate enforces.
TOP_30 = (
    "regress",
    "ivreg",
    "iv",
    "logit",
    "probit",
    "poisson",
    "qreg",
    "feols",
    "panel",
    "did",
    "callaway_santanna",
    "sun_abraham",
    "did_imputation",
    "gardner_did",
    "etwfe",
    "stacked_did",
    "event_study",
    "bacon_decomposition",
    "rdrobust",
    "rddensity",
    "synth",
    "sdid",
    "dml",
    "metalearner",
    "causal_forest",
    "psm",
    "match",
    "ipw",
    "aipw",
    "tmle",
)

#: Everything the sweep covers.
AUDITED = TOP_30 + NEXT_10 + THIRD_10 + FOURTH_10 + FIFTH_10 + SIXTH


#: An enum value that is valid only together with another argument, and
#: whose description says so. The audit retries with the context before
#: calling the value rejected.
ENUM_CONTEXT: Dict[Tuple[str, str, str], Dict[str, Any]] = {
    ("dml", "score", "ATE"): {"model": "irm"},
    ("dml", "score", "ATTE"): {"model": "irm"},
    # the native backend runs the conditional tests for relative magnitudes
    # only, and C-F through R HonestDiD only (the description says both)
    ("honest_did", "honestdid_method", "C-LF"): {"method": "relative_magnitude"},
    ("honest_did", "honestdid_method", "Conditional"): {"method": "relative_magnitude"},
    ("honest_did", "honestdid_method", "C-F"): {"backend": "r"},
    ("psmatch2", "method", "radius"): {"caliper": 0.05},
    ("psmatch2", "radius_weights", "pairs"): {"method": "radius", "caliper": 0.05},
    ("g_computation", "se_method", "analytic"): {"by_arm": True},
    # robust / cluster variances are for ML fits (REML is not a sum of
    # cluster contributions; Stata refuses it too), as the card says
    ("mixed", "vce", "robust"): {"method": "ml"},
    ("g_computation", "estimand", "dose_response"): {
        "treat": "dc",
        "treat_values": [-1.0, 0.0, 1.0],
    },
}

#: ``weights_as=`` says how to read ``weights=``, so every value of it
#: needs a weight column: a positive column each frame already has.
_WEIGHT_COLUMN = {"cross": "ypos", "staggered": "wt", "survival": "wt"}
for _name, (_kind, _, _) in CALLS.items():
    if _kind not in _WEIGHT_COLUMN:
        continue
    for _value in ("analytic", "frequency", "sampling"):
        ENUM_CONTEXT[(_name, "weights_as", _value)] = {"weights": _WEIGHT_COLUMN[_kind]}
# sp.regress reads 'frequency' as Stata [fw=]: whole-number counts
ENUM_CONTEXT[("regress", "weights_as", "frequency")] = {"weights": "cnt"}
# sp.hdfe_ols has no heteroskedasticity-robust variance for a weighted fit
ENUM_CONTEXT[("hdfe_ols", "weights_as", "sampling")]["cluster"] = "countyreal"
# the analytic reading of sp.glm belongs to the gaussian family
ENUM_CONTEXT[("glm", "weights_as", "analytic")]["family"] = "gaussian"
# a binomial fit needs an outcome in [0, 1]; the base call is a count
ENUM_CONTEXT[("glm", "family", "binomial")] = {"formula": "yb ~ d + x1"}


#: ``(function, argument the schema marks required) -> keyword arguments``
#: that replace it. The function offers this second route; if a call by it
#: succeeds without the argument, the argument is not required. Both entries
#: were card defects found on 2026-10-15 (``sp.xtnbreg`` listed ``formula``
#: and ``entity`` as required, ``sp.psmatch2`` listed ``covariates``).
ALT_ROUTES: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("xtnbreg", "formula"): {"y": "cnt", "x": ["treated"]},
    ("xtnbreg", "entity"): {"formula": "cnt ~ treated | countyreal"},
    ("psmatch2", "covariates"): {"pscore": "ps"},
}


def _invoke(name: str, overrides: Dict[str, Any] = None, drop: str = None) -> Any:
    import statspai as sp

    kind, positional, keywords = CALLS[name]
    frame = _data(kind)
    args = [frame if isinstance(a, str) and a == "@" else a for a in positional]
    # ``data="@"`` for functions whose DataFrame is not the first argument
    kwargs = {
        k: (frame if isinstance(v, str) and v == "@" else v)
        for k, v in keywords.items()
    }
    kwargs.update(overrides or {})
    if "formula" in kwargs and args and isinstance(args[0], str):
        # a context that needs another outcome replaces the formula
        args[0] = kwargs.pop("formula")
    if drop is not None:
        if drop in kwargs:
            kwargs.pop(drop)
        else:
            # A required argument passed positionally: rebuild by name.
            params = list(inspect.signature(getattr(sp, name)).parameters)
            named = dict(zip(params, args))
            named.pop(drop, None)
            args, kwargs = [], {**named, **kwargs}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, name)(*args, **kwargs)


def try_enum_value(name: str, arg: str, value: Any) -> Dict[str, Any]:
    """Call ``sp.<name>`` with ``arg=value`` and say what happened.

    ``{"status": "ok"}``, ``{"status": "ok", "with": {...}}`` when the
    value needs the companion arguments in :data:`ENUM_CONTEXT`,
    ``{"status": "precondition", "error": ...}`` when the call failed for
    a reason other than the value, or ``{"status": "rejected", ...}``.
    """
    try:
        _invoke(name, overrides={arg: value})
    except Exception as exc:  # noqa: BLE001 - classified below
        context = ENUM_CONTEXT.get((name, arg, str(value)))
        if context is not None:
            try:
                _invoke(name, overrides={arg: value, **context})
            except Exception as exc2:  # noqa: BLE001
                exc = exc2
            else:
                return {
                    "status": "ok",
                    "with": {k: str(v) for k, v in context.items()},
                }
        return {
            "status": _classify(exc, value),
            "error": f"{type(exc).__name__}: {str(exc)[:140]}",
        }
    return {"status": "ok"}


def _classify(exc: BaseException, value: Any) -> str:
    if isinstance(exc, ImportError):
        return "precondition"
    text = str(exc).lower()
    mentions = repr(value).lower() in text or str(value).lower() in text
    if mentions and any(word in text for word in _REJECTION_WORDS):
        return "rejected"
    return "precondition"


def _class_names(obj: Any) -> List[str]:
    return [c.__name__ for c in type(obj).__mro__]


def audit_function(name: str, enums: bool = True) -> Dict[str, Any]:
    import statspai as sp

    card = sp.describe_function(name)
    schema = sp.function_schema(name)["parameters"]
    fn = getattr(sp, name)
    params = inspect.signature(fn).parameters
    sig_required = [
        k
        for k, p in params.items()
        if p.default is inspect.Parameter.empty
        and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]
    schema_required = list(schema.get("required") or [])
    out: Dict[str, Any] = {"function": name, "defects": []}

    # -- required ---------------------------------------------------------
    missing = [k for k in sig_required if k not in schema_required]
    if missing:
        out["defects"].append(
            f"signature requires {missing}, schema does not list them as required"
        )
    extra_checked = {}
    for arg in schema_required:
        if arg in sig_required:
            continue
        try:
            _invoke(name, drop=arg)
        except Exception as exc:  # noqa: BLE001 - any failure proves it is needed
            extra_checked[arg] = f"fails without it ({type(exc).__name__})"
        else:
            extra_checked[arg] = "call succeeds without it"
            out["defects"].append(
                f"schema marks {arg!r} required but the call succeeds without it"
            )
    for (fname, arg), route in ALT_ROUTES.items():
        if fname != name:
            continue
        try:
            _invoke(name, overrides=route, drop=arg)
        except Exception as exc:  # noqa: BLE001 - the route needs it after all
            extra_checked[f"{arg} (with {sorted(route)})"] = (
                f"fails without it ({type(exc).__name__})"
            )
        else:
            extra_checked[f"{arg} (with {sorted(route)})"] = "call succeeds"
            if arg in schema_required:
                out["defects"].append(
                    f"schema marks {arg!r} required but the call succeeds "
                    f"without it when {sorted(route)} are passed"
                )
    out["required"] = {
        "signature": sig_required,
        "schema": schema_required,
        "schema_only": extra_checked,
    }

    # -- base call and result class --------------------------------------
    try:
        result = _invoke(name)
    except Exception as exc:  # noqa: BLE001 - reported, and a defect of the audit
        out["base_call"] = f"FAILED: {type(exc).__name__}: {str(exc)[:160]}"
        out["defects"].append("the audit's own base call fails; fix CALLS")
        return out
    out["base_call"] = "ok"
    declared = card.get("result_class") or card.get("returns")
    actual = type(result).__name__
    matches = bool(declared) and any(
        cls in str(declared) for cls in _class_names(result)
    )
    out["result_class"] = {"declared": declared, "actual": actual, "matches": matches}
    if not matches:
        out["defects"].append(
            f"card says the result is {declared!r}; the call returned {actual}"
        )

    # -- enums ------------------------------------------------------------
    enum_results: Dict[str, Dict[str, Any]] = {}
    for arg, spec in schema["properties"].items() if enums else ():
        values = spec.get("enum")
        if not values:
            continue
        per_value = {}
        for value in values:
            outcome = try_enum_value(name, arg, value)
            per_value[str(value)] = outcome
            if outcome["status"] == "rejected":
                out["defects"].append(
                    f"schema offers {arg}={value!r}; the function refuses it"
                )
        enum_results[arg] = per_value
    if enums:
        out["enums"] = enum_results

    # -- alternatives -----------------------------------------------------
    alternatives = []
    for alt in card.get("alternatives") or []:
        alt_name = (
            alt if isinstance(alt, str) else alt.get("function") or alt.get("name")
        )
        target = str(alt_name).replace("sp.", "").split("(")[0].strip()
        resolved = sp
        for part in target.split("."):
            resolved = getattr(resolved, part, None)
            if resolved is None:
                break
        alternatives.append({"name": target, "exists": resolved is not None})
        if resolved is None:
            out["defects"].append(f"alternative {target!r} is not a StatsPAI function")
    out["alternatives"] = alternatives

    # -- provenance of the card fields -----------------------------------
    prov = card.get("provenance") or {}
    counts: Dict[str, int] = {}
    if isinstance(prov, dict):
        for source in prov.values():
            counts[str(source)] = counts.get(str(source), 0) + 1
    out["provenance"] = counts
    for field in ("assumptions", "failure_modes"):
        if not card.get(field):
            out["defects"].append(f"card has no {field}")
    return out


def build(enums: bool = True, only: Tuple[str, ...] = ()) -> Dict[str, Any]:
    """Audit every function, or re-audit ``only`` and keep the rest.

    With ``only``, the entries of the other functions are read from the
    committed report. That is how the sweep is extended on a machine that
    lacks an optional backend the earlier entries were swept with: their
    ``ok`` values would otherwise be rewritten as ``precondition``.
    """
    if only:
        unknown = sorted(set(only) - set(AUDITED))
        if unknown:
            raise SystemExit(f"--only: not audited functions: {unknown}")
        kept = {
            f["function"]: f
            for f in json.loads(JSON_OUT.read_text(encoding="utf-8"))["functions"]
        }
        absent = sorted(set(AUDITED) - set(only) - set(kept))
        if absent:
            raise SystemExit(
                f"--only: no committed entry for {absent}; include them or "
                "run the full sweep"
            )
        functions = [
            audit_function(name, enums=enums) if name in only else kept[name]
            for name in AUDITED
        ]
    else:
        functions = [audit_function(name, enums=enums) for name in AUDITED]
    enum_counts = {"ok": 0, "precondition": 0, "rejected": 0}
    for f in functions:
        for per_value in (f.get("enums") or {}).values():
            for outcome in per_value.values():
                enum_counts[outcome["status"]] += 1
    return {
        "schema": 1,
        "generated_by": "scripts/agent_card_audit.py",
        "n_functions": len(functions),
        "n_with_defects": sum(1 for f in functions if f["defects"]),
        "enum_values": enum_counts,
        "functions": functions,
    }


def render(report: Dict[str, Any]) -> str:
    lines = [
        f"# Agent card audit: the {report['n_functions']} most-used entry points",
        "",
        "Generated by `python scripts/agent_card_audit.py`; do not edit by hand.",
        "",
        "Each card is checked against a real call on small data: the required "
        "arguments, the result class, every value of every schema `enum`, and "
        "the functions the card recommends instead. A registry-wide field "
        "count cannot tell whether a field is true; this can, for these "
        "functions. It says nothing about the rest of the registry.",
        "",
        f"- functions audited: **{report['n_functions']}**",
        f"- functions with a card defect: **{report['n_with_defects']}**",
        f"- enum values tried: **{sum(report['enum_values'].values())}** "
        f"({report['enum_values']['ok']} accepted, "
        f"{report['enum_values']['precondition']} need a precondition, "
        f"{report['enum_values']['rejected']} refused by the function)",
        "",
        "`precondition` means the call failed for a reason other than the "
        "value itself: it needs other arguments, other data or an optional "
        "package. Those are listed below so the card can say what the value "
        "needs. `rejected` means the schema advertises a value the function "
        "does not accept, which is a defect.",
        "",
        "| Function | Result class | Enum values ok / precondition / rejected | "
        "Card fields curated / inherited / other | Defects |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for f in report["functions"]:
        rc = f.get("result_class") or {}
        enums = f.get("enums") or {}
        tally = {"ok": 0, "precondition": 0, "rejected": 0}
        for per_value in enums.values():
            for outcome in per_value.values():
                tally[outcome["status"]] += 1
        prov = f.get("provenance") or {}
        curated = prov.get("curated", 0)
        inherited = sum(v for k, v in prov.items() if "inherit" in k)
        other = sum(prov.values()) - curated - inherited
        lines.append(
            f"| `{f['function']}` | {rc.get('actual', '--')} | "
            f"{tally['ok']} / {tally['precondition']} / {tally['rejected']} | "
            f"{curated} / {inherited} / {other} | "
            f"{'; '.join(f['defects']) or 'none'} |"
        )
    lines += ["", "## Enum values that need a precondition", ""]
    any_pre = False
    for f in report["functions"]:
        for arg, per_value in (f.get("enums") or {}).items():
            for value, outcome in per_value.items():
                if outcome["status"] == "precondition":
                    any_pre = True
                    # one line: a message with a recovery hint spans two,
                    # and a cut inside it would leave trailing whitespace
                    message = " ".join(str(outcome["error"]).split())
                    lines.append(f"- `sp.{f['function']}({arg}={value!r})`: {message}")
    if not any_pre:
        lines.append("None.")
    lines += ["", "## Arguments the schema requires beyond the signature", ""]
    for f in report["functions"]:
        extra = (f.get("required") or {}).get("schema_only") or {}
        for arg, verdict in extra.items():
            lines.append(f"- `sp.{f['function']}`: `{arg}` -- {verdict}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on a card defect")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="with --check: skip the enum sweep (required arguments, result "
        "class and alternatives only; about a minute instead of a quarter hour)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=[],
        metavar="NAME",
        help="re-audit these functions and keep the committed entries of the "
        "others (extending the sweep without redoing it)",
    )
    args = parser.parse_args()
    sys.path.insert(0, str(REPO_ROOT / "src"))
    report = build(enums=not (args.check and args.fast), only=tuple(args.only))
    if args.check:
        bad = {f["function"]: f["defects"] for f in report["functions"] if f["defects"]}
        if bad:
            for name, defects in bad.items():
                for defect in defects:
                    print(f"[agent_card_audit] sp.{name}: {defect}", file=sys.stderr)
            return 1
        print(f"[agent_card_audit] OK - {report['n_functions']} cards, no defect")
        return 0
    JSON_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    MD_OUT.write_text(render(report), encoding="utf-8")
    print(
        f"[agent_card_audit] {report['n_functions']} functions, "
        f"{report['n_with_defects']} with defects, enums {report['enum_values']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
