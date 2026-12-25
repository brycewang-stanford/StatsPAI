"""Choice models: base alternative, constants and variances, R and Stata.

``sp.hevlogit`` against R ``mlogit(heterosc = TRUE)``, ``sp.rologit`` and
``sp.slogit`` against Stata 18, for the values of ``base=``,
``alt_constants=`` and ``vce=`` that no earlier comparison used. Generators:
``_fixtures/_generate_option_values_choice_R.R`` and ``..._Stata.do``.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads(
    (FIX / "option_values_choice_R.json").read_text(encoding="utf-8"),
)
STATA = pd.read_csv(FIX / "option_values_choice_Stata.csv", skipinitialspace=True)
RANKS = pd.read_csv(FIX / "b7_rank.csv")
DATA = pd.read_csv(FIX / "option_gaps_ldv.csv")
CASES = 450  # choice situations in b7_choice.csv


def _hevlogit_name(name: str) -> str:
    head, _, alt = name.partition(":")
    if name.startswith("sp."):
        return f"scale:{name[3:]}"
    label = {"(Intercept)": "Intercept", "income": "income"}.get(head)
    return f"{alt}:{label}" if label else name


@pytest.mark.parametrize("vce", ["nonrobust", "opg", "robust"])
@pytest.mark.parametrize(
    "case,options",
    [("plain", {}), ("base_c", {"base": "c"}), ("noconst", {"alt_constants": False})],
)
def test_hevlogit(case, options, vce):
    ref = R[case]
    fit = sp.hevlogit(
        "choice ~ price + time",
        pd.read_csv(FIX / "b7_choice.csv"),
        group="case",
        alt="alt",
        case_vars=["income"],
        n_points=40,
        vce=vce,
        tol=1e-12,
        **options,
    )
    names = [_hevlogit_name(n) for n in ref["names"]]
    assert set(names) == set(fit.params.index)
    assert fit.model_info["ll"] == pytest.approx(ref["ll"], rel=1e-12)
    # mlogit's BFGS stops with a gradient of 5e-13
    np.testing.assert_allclose(fit.params[names], ref["b"], rtol=1e-6)
    kind = {"nonrobust": "oim", "opg": "opg", "robust": "sandwich"}[vce]
    # Stata's factor, which the reference sandwich does not have
    factor = np.sqrt(CASES / (CASES - 1)) if vce == "robust" else 1.0
    want = np.array(ref[kind]) * factor
    np.testing.assert_allclose(fit.std_errors[names], want, rtol=1e-6)


def _rologit(**options):
    return sp.rologit(
        "rank ~ a + c", RANKS, group="id", alt="alt", tol=1e-12, **options
    )


REGION = {"case_vars": ["region"]}


@pytest.mark.parametrize(
    "case,options",
    [
        ("base1", {**REGION}),
        ("base3", {**REGION, "base": 3}),
        ("noconst", {**REGION, "alt_constants": False}),
        ("robust", {**REGION, "vce": "robust"}),
        ("cluster", {"base": 2, "vce": "cluster region"}),
        ("cluster", {"base": 2, "vce": "cluster", "cluster": "region"}),
    ],
)
def test_rologit(case, options):
    # rologit has no constants of its own: d and r are the indicators and
    # their products with region
    fit = _rologit(**options)
    ref = STATA[STATA["key"] == f"ro_{case}"].set_index("coef")
    assert fit.model_info["ll"] == pytest.approx(ref["b"]["ll"], rel=1e-12)
    ref = ref.drop(index="ll")
    label = {"d": "Intercept", "r": "region"}
    names = [f"{n[1]}:{label[n[0]]}" if len(n) == 2 else n for n in ref.index]
    assert set(names) == set(fit.params.index)
    np.testing.assert_allclose(fit.params[names], ref["b"], rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors[names], ref["se"], rtol=1e-9)


def test_rologit_words():
    plain = _rologit(**REGION)
    for more in ({"ties": "none"}, {"vce": "nonrobust"}, {"base": 1}):
        fit = _rologit(**REGION, **more)
        np.testing.assert_array_equal(fit.params, plain.params)
        np.testing.assert_array_equal(fit.std_errors, plain.std_errors)
    with pytest.raises(sp.MethodIncompatibility, match="ties"):
        sp.rologit("tied ~ a + c", RANKS, group="id", ties="none")


@pytest.mark.parametrize("vce", ["oim", "nonrobust", "robust"])
@pytest.mark.parametrize("base", [1, 2])
def test_slogit_base(base, vce):
    fit = sp.slogit("cat ~ x1 + x2", DATA, base=base, vce=vce, tol=1e-12)
    key = f"sl_{base}_{'robust' if vce == 'robust' else 'oim'}"
    ref = STATA[STATA["key"] == key].set_index("coef")
    free = {1: ["phi1_3", "theta1", "theta3"], 2: ["phi1_2", "theta1", "theta2"]}
    names = {f"dim1:{x}": x for x in ("x1", "x2")}
    # the base category is numbered by its value in Stata, 0 among them
    names.update(zip([f"{n}:_cons" for n in free[base]], fit.params.index[2:]))
    ref_ll = ref["b"]["ll"]
    ref = ref.loc[list(names)]
    ours = list(names.values())
    np.testing.assert_allclose(fit.params[ours], ref["b"], rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors[ours], ref["se"], rtol=1e-9)
    assert fit.model_info["ll"] == pytest.approx(ref_ll, rel=1e-12)
