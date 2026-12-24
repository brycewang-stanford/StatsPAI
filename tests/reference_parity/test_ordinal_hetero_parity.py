"""Random-effects ordered models with a covariate-dependent error scale and
covariate-dependent cutpoints: Stata ``gllamm`` (``link(soprobit)``, ``s()``,
``thresh()``) and R ``ordinal::clmm2`` (``scale=``, ``nominal=``).

Fixtures: ``glmm_multilevel_data.csv``, ``ordinal_hetero_gllamm.json``
(``_generate_ordinal_hetero_gllamm.do``), ``glmm_multilevel_R.json``
(``_generate_glmm_multilevel_R.R``).  25 quadrature points on every side.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "glmm_multilevel_data.csv")


def _load(name: str) -> Dict[str, Any]:
    return dict(json.loads((FIX / name).read_text(encoding="utf-8")))


def _flat(r: Any) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Estimates and standard errors under one set of names; the random
    intercept as a standard deviation, the scale both references report."""
    b, s = dict(r.params), dict(r.std_errors)
    for k, cut in enumerate(r.thresholds.index, 1):
        b[f"cut{k}"], s[f"cut{k}"] = r.thresholds[cut], r.thresholds_se[cut]
        for g in [] if r.threshold_effects is None else r.threshold_effects:
            b[f"cut{k}:{g}"] = r.threshold_effects.loc[cut, g]
            s[f"cut{k}:{g}"] = r.threshold_effects_se.loc[cut, g]
    for g in r.scale_effects.index if r.scale_effects is not None else []:
        b[f"scale:{g}"], s[f"scale:{g}"] = r.scale_effects[g], r.scale_effects_se[g]
    ((name, v),) = r.variance_components.items()
    b["sd"] = float(np.sqrt(v))
    s["sd"] = r.variance_components_se[name] / (2.0 * b["sd"])
    return b, s


def _gllamm_name(k: str) -> str:
    eq, name = k.split(":")
    if eq.startswith("_cut1"):  # _cut11, _cut12, ...: cutpoint of level 1
        return f"cut{eq[5:]}" + ("" if name == "_cons" else f":{name}")
    return {"lns1": f"scale:{name}", "cl1": "sd"}.get(eq, name)


@pytest.mark.parametrize("robust", [False, True])
@pytest.mark.parametrize("spec", ["scale_probit", "scale_thresh_probit"])
def test_gllamm_soprobit(data: pd.DataFrame, spec: str, robust: bool) -> None:
    ref = _load("ordinal_hetero_gllamm.json")[spec + ("_robust" if robust else "")]
    kw: Dict[str, Any] = {"vce": "robust"} if robust else {}
    x = ["x", "grp"]
    if spec == "scale_thresh_probit":
        x, kw["threshold_covariates"] = ["x"], ["grp"]
    r = sp.meoprobit(data, "yop", x, "cl", scale_covariates=["w"], nAGQ=25, **kw)
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=1e-9)
    b, s = _flat(r)
    # with cutpoint covariates gllamm's numerical derivatives stop it 1.6e-6
    # from the maximum; clmm2 agrees with ours there (test_clmm2)
    rel = 1e-6 if spec == "scale_probit" else 5e-6
    for k, v in ref["b"].items():
        assert b[_gllamm_name(k)] == pytest.approx(v, rel=rel), k
    for k, v in ref["se"].items():
        assert s[_gllamm_name(k)] == pytest.approx(v, rel=rel), k


CLMM2 = {
    "clmm2_scale_probit": ("probit", "yop", ["x", "grp"], ["w"], []),
    "clmm2_scale_logit": ("logit", "yord", ["x", "grp"], ["w"], []),
    "clmm2_nominal_logit": ("logit", "yord", ["x"], [], ["grp"]),
    "clmm2_both_probit": ("probit", "yop", ["x"], ["w"], ["grp"]),
}


@pytest.mark.parametrize("spec", list(CLMM2))
def test_clmm2(data: pd.DataFrame, spec: str) -> None:
    link, y, x, scale, nominal = CLMM2[spec]
    ref = _load("glmm_multilevel_R.json")[spec]
    r = sp.meologit(
        data,
        y,
        x,
        "cl",
        link=link,
        nAGQ=25,
        scale_covariates=scale,
        threshold_covariates=nominal,
    )
    assert r.log_likelihood == pytest.approx(ref["ll"], abs=1e-9)
    b, s = _flat(r)
    s["sd"] /= b["sd"]  # clmm2 differentiates in the log standard deviation

    def name(k: str) -> str:
        if k.isdigit():
            return "sd"
        if "|" in k:
            cut, _, g = k.partition(".")
            return f"cut{cut[0]}" + ("" if g in ("", "(Intercept)") else f":{g}")
        return f"scale:{k}" if k in scale else k

    # clmm2 stops 1.1e-6 and 2.7e-6 short in the logit models: see the next test
    rel = 1e-6 if link == "probit" else 5e-6
    for (k, v), se in zip(ref["coef"].items(), ref["se"]):
        assert b[name(k)] == pytest.approx(v, rel=rel), k
        assert s[name(k)] == pytest.approx(se, rel=rel), k


def test_clmm2_optimisers_disagree_by_more_than_the_gap() -> None:
    """The model where clmm2 is 2.7e-6 from StatsPAI: its two optimisers,
    each at gradTol = 1e-9, end 1.9e-5 apart on the same coefficient."""
    ref = _load("glmm_multilevel_R.json")
    a, b = (
        np.array(list(ref[k]["coef"].values()))
        for k in ("clmm2_nominal_logit", "clmm2_nominal_logit_nlminb")
    )
    assert ref["clmm2_nominal_logit_nlminb"]["ll"] == pytest.approx(
        ref["clmm2_nominal_logit"]["ll"], abs=1e-8
    )
    assert np.abs(a / b - 1).max() > 1e-5
