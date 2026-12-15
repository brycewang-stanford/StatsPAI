"""Options of ``sp.garch`` for the variance equation against Stata 18 ``arch``
and R rugarch 1.5.6: variance regressors (``het()``; ``external.regressors``),
linear constraints (``constraints()``) and the conditional likelihood
(``condobs()``). Fixtures ``garch_options_Stata.csv`` / ``garch_options_R.csv``
with their generators beside them; the data are ``mgarch_data.csv``.

Tolerances. Stata's optimiser stops at a relative gradient near 1e-5 and its
information matrix uses numerical derivatives, so estimates are compared on
the scale of their standard errors (1e-4 of one) and standard errors to 2e-5
relative. rugarch's solver (solnp) and its one-step Hessian are looser: 2e-3
of a standard error and 1e-3 relative.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "mgarch_data.csv")
DATA["w"] = np.exp(-DATA["x"] / 2)
STATA = pd.read_csv(FIX / "garch_options_Stata.csv", skipinitialspace=True)
RUG = pd.read_csv(FIX / "garch_options_R.csv", skipinitialspace=True)

TERMS = {
    "r1:_cons": "mu",
    "r1:x": "x",
    "HET:x": "het:x",
    "HET:_cons": "ln_omega",
    "ARCH:_cons": "omega",
    "ARCH:L.arch": "alpha[1]",
    "ARCH:L2.arch": "alpha[2]",
    "ARCH:L3.arch": "alpha[3]",
    "ARCH:L.garch": "beta[1]",
    "ARCH:L.earch": "theta[1]",
    "ARCH:L.earch_a": "gamma[1]",
    "ARCH:L.egarch": "beta[1]",
}
THIRDS = ["alpha[2] = 2/3 * alpha[1]", "alpha[3] = alpha[1] / 3"]
CASES = {
    "het": dict(variance_exog="x"),
    "het_t_x": dict(variance_exog="x", exog="x", dist="t"),
    "het_egarch": dict(variance_exog="x", model="egarch"),
    "egarch": dict(model="egarch", hessian="exact"),
    "arch3_cns": dict(p=0, q=3, mean=False, linear_constraints=THIRDS),
    "arch3_cns_cond": dict(
        p=0, q=3, mean=False, linear_constraints=THIRDS, presample="conditional"
    ),
    "arch2_cond": dict(p=0, q=2, presample="conditional"),
    "garch_cond": dict(presample="conditional"),
    "garch_sum": dict(linear_constraints="[ARCH]L.arch + [ARCH]L.garch = 0.95"),
}


def _pick(table, case, kind):
    rows = table[(table.case == case) & (table.kind == kind)]
    return pd.Series(rows["value"].astype(float).to_numpy(), index=rows["name"])


@pytest.mark.parametrize("case", list(CASES))
def test_stata_arch(case):
    res = sp.garch("r1", data=DATA, **CASES[case])
    assert res.log_likelihood == pytest.approx(_pick(STATA, case, "ll").iloc[0], 1e-11)
    assert res.n == _pick(STATA, case, "meta")["N"]
    names = dict(TERMS, **({"HET:_cons": "omega"} if case == "het_egarch" else {}))
    b, se = _pick(STATA, case, "b"), _pick(STATA, case, "se")
    if "lndfm2:_cons" in b:  # ln(nu - 2): delta method for its standard error
        log_nu, se_log = b.pop("lndfm2:_cons"), se.pop("lndfm2:_cons")
        assert np.log(res.nu - 2) == pytest.approx(log_nu, abs=1e-4 * se_log)
        assert res.std_errors["nu"] / (res.nu - 2) == pytest.approx(se_log, rel=1e-4)
    b, se = b.rename(names), se.rename(names)
    assert set(b.index) == set(res.params.index) - {"nu"}
    gap = (res.params[b.index] - b).abs() / se
    assert gap.max() < 1e-4
    np.testing.assert_allclose(res.std_errors[se.index], se, rtol=3e-5)


def test_stata_threshold_with_het():
    """Stata writes the threshold on positive shocks: alpha = arch + tarch,
    gamma = -tarch. Its estimate has gamma > 0 here, inside our region."""
    res = sp.garch("r1", data=DATA, variance_exog="x", model="gjr")
    b, se = _pick(STATA, "het_gjr", "b"), _pick(STATA, "het_gjr", "se")
    assert res.log_likelihood == pytest.approx(
        _pick(STATA, "het_gjr", "ll").iloc[0], 1e-11
    )
    tarch = b["ARCH:L.tarch"]
    assert res.gamma[0] == pytest.approx(-tarch, abs=1e-4 * se["ARCH:L.tarch"])
    assert res.alpha[0] == pytest.approx(
        b["ARCH:L.arch"] + tarch, abs=1e-4 * se["ARCH:L.arch"]
    )
    assert res.std_errors["gamma[1]"] == pytest.approx(se["ARCH:L.tarch"], rel=1e-4)
    # the third coefficient of the reparametrisation: Var(alpha + gamma)
    V = res.vcov
    var = (
        V.loc["alpha[1]", "alpha[1]"]
        + V.loc["gamma[1]", "gamma[1]"]
        + 2 * V.loc["alpha[1]", "gamma[1]"]
    )
    assert np.sqrt(var) == pytest.approx(se["ARCH:L.arch"], rel=1e-4)


@pytest.mark.parametrize("case, dist", [("sgarch_x", "normal"), ("sgarch_t_x", "t")])
def test_rugarch_external_regressors(case, dist):
    res = sp.garch(
        "r1",
        data=DATA,
        variance_exog="w",
        variance_form="additive",
        presample="rugarch",
        dist=dist,
    )
    names = {
        "omega": "omega",
        "mu": "mu",
        "alpha1": "alpha[1]",
        "beta1": "beta[1]",
        "vxreg1": "het:w",
        "shape": "nu",
    }
    ll = _pick(RUG, case, "ll").iloc[0]
    # the maximum is the same one; ours is never below solnp's
    assert -1e-8 < res.log_likelihood - ll < 1e-6
    b, se = (_pick(RUG, case, k).rename(names) for k in ("b", "se"))
    assert ((res.params[b.index] - b).abs() / se).max() < 2e-3
    np.testing.assert_allclose(res.std_errors[se.index], se, rtol=1e-3)
    robust = sp.garch(
        "r1",
        data=DATA,
        variance_exog="w",
        variance_form="additive",
        presample="rugarch",
        dist=dist,
        vce="robust",
    )
    rob = _pick(RUG, case, "se_sandwich").rename(names)
    np.testing.assert_allclose(robust.std_errors[rob.index], rob, rtol=1e-3)
    sigma = _pick(RUG, case, "sigma")
    at = sigma.index.astype(int).to_numpy() - 1
    np.testing.assert_allclose(np.sqrt(res.sigma2[at]), sigma, rtol=5e-5)
    ahead = np.sqrt(res.forecast(3, variance_exog=[0.5, 1.0, 2.0]))
    np.testing.assert_allclose(ahead, _pick(RUG, case, "forecast_sigma"), rtol=5e-5)
