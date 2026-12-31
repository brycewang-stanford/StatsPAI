"""``vce(cluster a b)`` through ``sp.stata`` / ``sp.from_stata`` vs Stata 18.

Through 1.69.0 the translator read only the first name for ``regress``,
``areg``, ``xtreg, fe`` and ``ppmlhdfe`` (GitHub issue #63), so the standard
errors were those of one-way clustering, with ``complete=True``. Commands
without multiway clustering dropped the second name in the same way.

Data and reference numbers: ``_fixtures/_generate_multiway_translation.do``
(an unbalanced panel with singleton groups).
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(_FIX / "multiway_translation_data.csv")
REF = pd.read_csv(_FIX / "multiway_translation_Stata.csv")

CASES = {
    "regress": "regress y x z, vce(cluster id mover)",
    "regress_pw": "regress y x z [pw=w], vce(cluster id mover)",
    "regress_factor": "regress y x z i.half, vce(cluster firm t)",
    "regress_nocons": "regress y x z, noconstant vce(cluster id mover)",
    "areg": "areg y x z, absorb(region) vce(cluster id mover)",
    "areg_three": "areg y x z, absorb(region) vce(cluster id mover t)",
    "areg_aw": "areg y x z [aw=w], absorb(region) vce(cluster id mover)",
    "areg_id": "areg y x z, absorb(id) vce(cluster id mover)",
    "xtreg": "xtreg y x z, fe vce(cluster firm region)",
    "xtreg_factor": "xtreg y x z i.half##c.x, fe vce(cluster id firm)",
    "xtreg_pw": "xtreg y x z [pw=wid], fe vce(cluster firm region)",
    "xtreg_three": "xtreg y x z, fe vce(cluster id firm region)",
    "ppmlhdfe": "ppmlhdfe n x z, absorb(region) cluster(id mover)",
}


def _run(line: str):
    script = f"xtset id t\n{line}" if line.startswith("xtreg") else line
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.stata(script, data=DATA)


@pytest.mark.parametrize("case", sorted(CASES))
def test_every_cluster_variable_reaches_the_fit(case: str) -> None:
    fit = _run(CASES[case])
    ref = REF[REF["case"] == case].set_index("term")
    # the likelihood iterations of ppmlhdfe stop at 1e-8 in Stata
    rtol = 1e-7 if case == "ppmlhdfe" else 1e-9
    # the result of sp.hdfe_ols has its interval in tidy()
    ci = (
        fit.conf_int()
        if hasattr(fit, "conf_int")
        else fit.tidy().set_index("term")[["conf_low", "conf_high"]]
    )
    if case == "xtreg_pw":
        # With pweights and several cluster variables Stata 18 counts 2
        # parameters, not 3; [aw=] and one cluster variable count 3, as here.
        np.testing.assert_allclose(
            fit.std_errors[["x", "z"]] / ref.loc[["x", "z"], "se"].astype(float),
            np.sqrt(416 / 415),
            rtol=1e-9,
        )
        return
    for term in ("x", "z"):
        got = [fit.params[term], fit.std_errors[term], fit.pvalues[term]]
        got += list(np.asarray(ci.loc[term], dtype=float))
        want = ref.loc[term, ["b", "se", "p", "lo", "hi"]].astype(float)
        np.testing.assert_allclose(got, want, rtol=rtol, err_msg=f"{case} {term}")
    if case.startswith("regress") and "_cons" in ref.index:
        np.testing.assert_allclose(
            fit.std_errors["Intercept"], ref.loc["_cons", "se"], rtol=rtol
        )


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_translation_names_every_cluster_variable(case: str) -> None:
    out = sp.from_stata(CASES[case])
    assert out["ok"] and out["complete"]
    names = CASES[case].split("cluster")[1].strip(" ()").split()
    assert out["arguments"]["cluster"] == names
    assert repr(names) in out["python_code"]


@pytest.mark.parametrize(
    "line",
    [
        # Stata 18: r(198), one variable only
        "logit d x, vce(cluster a b)",
        "poisson n x, vce(cluster a b)",
        "glm n x, family(poisson) vce(cluster a b)",
        "tobit y x, ll(0) vce(cluster a b)",
        "heckman y x, select(d = z x) vce(cluster a b)",
        "stcox x, vce(cluster a b)",
        "xtreg y x, re vce(cluster a b)",
        # Stata 18: several names belong in vce()
        "regress y x, cluster(a b)",
        "areg y x, absorb(g) cluster(a b)",
        # Stata runs these, sp.regress / sp.ppmlhdfe have two dimensions
        "regress y x, vce(cluster a b c)",
        "ppmlhdfe n x, absorb(g) cluster(a b c)",
        "jwdid y x, ivar(id) tvar(t) gvar(g) cluster(a b)",
        "did_imputation y id t g, cluster(a b)",
    ],
)
def test_several_names_are_refused_not_dropped(line: str) -> None:
    out = sp.from_stata(line)
    assert not out["ok"]
    assert "a b" in out["error"]


def test_a_regressor_written_twice_enters_once() -> None:
    out = sp.from_stata("areg y x i.g##c.x, absorb(f) vce(cluster id)")
    assert out["arguments"]["formula"] == "y ~ x + i.g + i.g:x | f"


def test_one_name_written_twice_is_one_cluster_variable() -> None:
    out = sp.from_stata("logit d x, vce(cluster a a)")
    assert out["ok"] and out["arguments"]["cluster"] == "a"
