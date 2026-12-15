"""``sp.nlsur`` against Stata 18 ``nlsur`` on the same CSV bytes.

Two exponential means, and a system whose equations share a parameter, with
the three methods and three covariances. Regenerate the reference with
``_fixtures/_generate_nlsur_Stata.do`` (``eps(1e-13)``).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "nlsur_Stata.json").read_text(encoding="utf-8"))
SYSTEMS = {
    "exp": ["k1 ~ exp({a: x z _cons})", "k2 ~ exp({b: x _cons})"],
    "shared": ["cost ~ {a=1}*exp({c}*x)", "visits ~ {d} + {c}*x"],
}
# the constant is the column ``one`` in the do-file
OURS = {"a_one": "a_cons", "b_one": "b_cons"}
CASES = sorted(k for k in REF if k != "stata_version")


@pytest.mark.parametrize("case", CASES)
def test_nlsur_matches_stata(case):
    system, method, *vce = case.split("_")
    options = {"cluster": "g"} if vce == ["cluster"] else {}
    if vce == ["robust"]:
        options = {"vce": "robust"}
    d = pd.read_csv(FIX / "latent_models.csv")
    fit = sp.nlsur(SYSTEMS[system], d, method=method, **options)
    ref = REF[case]
    names = [OURS.get(p, p) for p in ref["params"].split()]
    se = np.sqrt(ref["V"][0])
    # both programs stop on the relative change of the parameters, not on the
    # gradient: the estimates agree to 1e-6 standard errors
    assert np.max(np.abs(fit.params[names] - ref["b"][0]) / se) <= 1e-6
    np.testing.assert_allclose(fit.std_errors[names], se, rtol=1e-6)
    np.testing.assert_allclose(fit.sigma.to_numpy(), ref["Sigma"], rtol=1e-6)
    assert fit.loglik == pytest.approx(ref["ll"], rel=1e-10)
    assert fit.n_obs == ref["N"]
    np.testing.assert_allclose(fit.equations["rmse"], ref["rmse"], rtol=1e-7)
    np.testing.assert_allclose(fit.equations["r2"], ref["r2"], rtol=1e-6)
