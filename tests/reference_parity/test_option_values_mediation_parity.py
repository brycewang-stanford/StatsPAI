"""Mediator and confounder models of ``sp.mediate_ipw`` and
``sp.mediate_interventional``: logit, ordered logit, Poisson, linear.

References on the same CSV bytes (``_fixtures/option_values_mediation.csv``):
Stata 18 with cmed 0.5.1 for the models it offers, and R (``glm``,
``MASS::polr``, ``lm``) for the rest and for the exact interventional means.
The R script also computes the cells cmed has. Point estimates; the standard
errors are bootstrapped.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "option_values_mediation_R.json").read_text(encoding="utf-8"))
_S = pd.read_csv(FX / "option_values_mediation_Stata.csv", skipinitialspace=True)
STATA = {c: dict(zip(g["effect"], g["estimate"])) for c, g in _S.groupby("case")}
C = ["x1", "x2"]


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "option_values_mediation.csv")


def _cde(mediator, m, model):
    return dict(mediators=mediator, effect="cde", m=m, mediator_model=model)


def _int(mediator, model, confounder, confounder_model):
    return dict(
        mediators=mediator,
        mediator_model=model,
        post_confounders=[confounder],
        confounder_model=confounder_model,
    )


IPW = {
    "cde_logit": _cde("m1", 1, "logit"),
    "cde_poisson": _cde("cnt", 1, "poisson"),
    "cde_linear": _cde("m2", 0.5, "linear"),
    "cde_ologit": _cde("lo", 1, "ologit"),
    "int_poisson_ologit": _int("cnt", "poisson", "lo", "ologit"),
    "int_linear_logit": _int("m2", "linear", "lb", "logit"),
    "int_ologit_poisson": _int("lo", "ologit", "cl", "poisson"),
    "int_linear_poisson": _int("m2", "linear", "cl", "poisson"),
}


@pytest.mark.parametrize("cell", sorted(IPW))
def test_mediate_ipw(d, cell):
    got = sp.mediate_ipw(
        d, y="yc", treat="d", covariates=C, n_boot=2, **IPW[cell]
    ).model_info["effects"]
    ref = R[cell]
    ref = {"CDE": ref[0]} if isinstance(ref, list) else ref
    for name, value in ref.items():
        assert got[name] == pytest.approx(value, rel=1e-9), name
    # Stata's logit, poisson and ologit stop about 1e-8 (relative) early
    for name, value in STATA.get(cell, {}).items():
        assert got[name] == pytest.approx(value, rel=2e-7), name


def test_detected_models_are_the_explicit_ones(d):
    where = dict(y="yc", treat="d", covariates=C, n_boot=2)
    for cell, drop in (
        ("cde_logit", "mediator_model"),
        ("cde_linear", "mediator_model"),
        ("int_poisson_ologit", "confounder_model"),
        ("int_linear_logit", "confounder_model"),
    ):
        options = dict(IPW[cell])
        a = sp.mediate_ipw(d, **where, **options).model_info["effects"]
        options.pop(drop)
        assert sp.mediate_ipw(d, **where, **options).model_info["effects"] == a


G = {
    "g_linear": dict(mediator="m2", tv_confounders=["lo"]),
    "g_logit": dict(
        mediator="m1",
        mediator_model="logit",
        tv_confounders=["lb", "cl"],
        confounder_models={"lb": "logit", "cl": "poisson"},
        interaction=True,
    ),
    "g_poisson": dict(
        mediator="cnt",
        mediator_model="poisson",
        tv_confounders=["lo"],
        confounder_models="ologit",
        interaction=True,
    ),
    "g_ologit": dict(
        mediator="lo", mediator_model="ologit", tv_confounders=["m2"], interaction=True
    ),
}


@pytest.mark.parametrize("cell", sorted(G))
def test_mediate_interventional(d, cell):
    info = sp.mediate_interventional(
        d, y="yc", treat="d", covariates=C, n_mc=None, n_boot=2, **G[cell]
    ).model_info
    got = [info[k] for k in ("total_effect", "ide", "iie")]
    want = [R[cell][k] for k in ("total", "ide", "iie")]
    np.testing.assert_allclose(got, want, rtol=1e-9)


@pytest.mark.parametrize("effect", ["natural", "paths"])
def test_mediate_linear_treat_values(d, effect):
    # a treatment coded 3 / 5 read at (3, 5) is the 0 / 1 treatment
    med = "m2" if effect == "natural" else ["m1", "m2"]
    where = dict(y="yc", mediators=med, covariates=C, effect=effect)
    a = sp.mediate_linear(d, treat="d", **where)
    b = sp.mediate_linear(
        d.assign(e=3 + 2 * d.d), treat="e", treat_values=(3, 5), **where
    )
    ea, eb = a.model_info["effects"], b.model_info["effects"]
    np.testing.assert_allclose(list(eb.values()), list(ea.values()), rtol=1e-9)
    assert b.se == pytest.approx(a.se, rel=1e-9)


def test_mediate_paths_type2_is_type1_with_the_arms_exchanged(d):
    # type 2 removes the mediators one at a time from the treated side: the
    # type 1 sequence of the control-versus-treated contrast, sign reversed.
    # (type 1 is compared with cmed and cmedR in test_mediation_cmed_parity)
    where = dict(y="yc", mediators=["m1", "m2"], covariates=C, n_boot=2)
    two = sp.mediate_paths(d, treat="d", decomposition="type2", **where)
    back = sp.mediate_paths(d.assign(e=1 - d.d), treat="e", **where)
    for name, value in two.model_info["type2"].items():
        assert value == pytest.approx(-back.model_info["type1"][name], rel=1e-9)
        assert abs(value / two.model_info["type1"][name] - 1) > 0.05
