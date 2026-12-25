"""Option values of the survival models.

* ``sp.discrete_hazard(frailty='none')`` with the variance over subjects or
  clusters, against Stata 18 ``cloglog`` on person-periods; the gamma mixture's
  robust and clustered variances against the likelihood written out in R (SSC
  ``pgmhaz8`` has no such variance).
* ``sp.mestreg(truncation='conditional')``: with a constant hazard it is a
  Poisson model with exposure ``t - t0``, Stata ``mepoisson``.
* ``sp.mestreg`` with a Gompertz hazard and with late entry under both rules:
  Stata's ``mestreg`` has neither, so the likelihood is written out in R.

Generators: ``_fixtures/_generate_option_values_survival_{Stata.do,R.R}``.
"""

from __future__ import annotations

import json
import pathlib
from functools import lru_cache
from typing import Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
RTOL = 1e-6


@lru_cache(maxsize=None)
def _stata() -> pd.DataFrame:
    return pd.read_csv(
        _FIX / "option_values_survival_Stata.csv",
        encoding="utf-8",
        skipinitialspace=True,
        na_values=".",
    ).set_index(["key", "coef"])


@lru_cache(maxsize=None)
def _r() -> Dict[str, Dict]:
    path = _FIX / "option_values_survival_R.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _spells() -> pd.DataFrame:
    d = pd.read_csv(_FIX / "discrete_hazard_sim.csv", encoding="utf-8")
    return d.assign(grp=d["id"] % 40)


@lru_cache(maxsize=None)
def _groups() -> pd.DataFrame:
    return pd.read_csv(_FIX / "survival_models_data.csv", encoding="utf-8")


def _same(got_b, got_se, want_b, want_se) -> None:
    got_b, want_b = np.asarray(got_b, float), np.asarray(want_b, float)
    got_se, want_se = np.asarray(got_se, float), np.asarray(want_se, float)
    assert np.isfinite(want_b).all() and np.isfinite(want_se).all()
    scale = np.maximum(np.abs(want_b), want_se)
    assert np.max(np.abs(got_b - want_b) / scale) < RTOL
    np.testing.assert_allclose(got_se, want_se, rtol=RTOL)


_SUBJECT = {
    "oim": ({}, {"vce": "nonrobust"}),
    # the scores are summed over the periods of a subject
    "cluster_id": ({"vce": "robust"}, {"cluster": "id"}),
    "cluster_grp": ({"cluster": "grp"}, {"vce": "cluster grp"}),
}


@pytest.mark.parametrize("vce", sorted(_SUBJECT))
@pytest.mark.parametrize("baseline", ["none", "log", "dummies"])
def test_discrete_hazard_without_frailty_is_cloglog(baseline: str, vce: str) -> None:
    ref = _stata().loc[f"dh_{baseline}_{vce}"]
    names = {"dead:x1": "x1", "dead:x2": "x2", "dead:_cons": "_cons"}
    if baseline == "log":
        names["dead:logt"] = "log(_period)"
    if baseline == "dummies":
        names.update({f"dead:{k}.t": f"_period={k}" for k in range(2, 13)})
    for options in _SUBJECT[vce]:
        fit = sp.discrete_hazard(
            "weeks + exit ~ x1 + x2",
            data=_spells(),
            frailty="none",
            baseline=None if baseline == "none" else baseline,
            **options,
        )
        assert set(fit.params.index) == set(names.values())
        _same(
            fit.params[list(names.values())],
            fit.std_errors[list(names.values())],
            ref.loc[list(names), "b"],
            ref.loc[list(names), "se"],
        )
        assert fit.model_info["ll"] == pytest.approx(ref.loc["ll", "b"], rel=1e-11)


@pytest.mark.parametrize(
    "column,options",
    [("oim", {}), ("robust", {"vce": "robust"}), ("cluster", {"cluster": "grp"})],
)
def test_gamma_frailty_variances(column: str, options: Dict[str, str]) -> None:
    ref = _r()["gamma_log"]
    fit = sp.discrete_hazard(
        "gweeks + gexit ~ x1 + x2", data=_spells(), baseline="log", **options
    )
    order = ["_cons", "x1", "x2", "log(_period)", "ln_varg"]
    _same(fit.params[order], fit.std_errors[order], ref["b"], ref[column])
    assert fit.model_info["ll"] == pytest.approx(ref["ll"], rel=1e-12)


def _mestreg(dist: str, rule: str, **options):
    late = {} if rule == "none" else {"start": "t0", "truncation": rule}
    return sp.mestreg(
        "t ~ x1 + x2",
        data=_groups(),
        event="e",
        group="g",
        dist=dist,
        intpoints=25,
        **late,
        **options,
    )


_VCE = {"oim": {}, "robust": {"vce": "robust"}, "cluster": {"cluster": "sup"}}


@pytest.mark.parametrize("vce", sorted(_VCE))
def test_conditional_entry_is_a_poisson_model_with_exposure(vce: str) -> None:
    tag = "cluster_sup" if vce == "cluster" else vce
    ref = _stata().loc[f"me_cond_{tag}"]
    fit = _mestreg("exponential", "conditional", **_VCE[vce])
    order = ["x1", "x2", "_cons"]
    theirs = [f"e:{t}" for t in order]
    _same(
        fit.params[order],
        fit.std_errors[order],
        ref.loc[theirs, "b"],
        ref.loc[theirs, "se"],
    )
    var = fit.variance_components.iloc[0]
    want = ref.loc["/var(_cons[g])"]
    _same([var["estimate"]], [var.iloc[1]], [want["b"]], [want["se"]])
    # Poisson counts events against exposure: the densities differ by sum d ln(t - t0)
    d = _groups()
    shift = float((d["e"] * np.log(d["t"] - d["t0"])).sum())
    assert fit.model_info["ll"] == pytest.approx(ref.loc["ll", "b"] - shift, rel=1e-10)


@pytest.mark.parametrize("vce", sorted(_VCE))
@pytest.mark.parametrize("rule", ["none", "conditional", "marginal"])
@pytest.mark.parametrize("dist", ["exponential", "weibull", "gompertz"])
def test_late_entry_and_gompertz_hazard(dist: str, rule: str, vce: str) -> None:
    ref = _r()[f"frailty_{dist}_{rule}"]
    fit = _mestreg(dist, rule, **_VCE[vce])
    order = ["_cons", "x1", "x2"]
    order += {"weibull": ["ln_p"], "gompertz": ["gamma"]}.get(dist, [])
    var = fit.variance_components.iloc[0]
    _same(
        [*fit.params[order], var["estimate"]],
        [*fit.std_errors[order], var.iloc[1]],
        ref["b"],
        ref[vce],
    )
    assert fit.model_info["ll"] == pytest.approx(ref["ll"], rel=1e-10)


def test_rmst_reference_level_only_turns_the_contrast_round() -> None:
    d = _groups()
    one = sp.rmst(d, "t", "e", group="x2", tau=4.0)
    two = sp.rmst(d, "t", "e", group="x2", tau=4.0, reference=1)
    assert two.estimate == -one.estimate and two.se == one.se
    # RMST difference, RMST ratio, RMTL ratio
    first, second = one.contrasts["estimate"], two.contrasts["estimate"]
    np.testing.assert_allclose(first[1:] * second[1:], 1.0, rtol=1e-12)


def test_survreg_cluster_word_is_the_cluster_argument() -> None:
    d = _groups()
    word = sp.survreg("t ~ x1", data=d, event="e", robust="cluster", cluster="g")
    plain = sp.survreg("t ~ x1", data=d, event="e", cluster="g")
    np.testing.assert_array_equal(word.std_errors, plain.std_errors)
