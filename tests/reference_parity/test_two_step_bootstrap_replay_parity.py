"""``sp.two_step_bootstrap`` against R on identical resamples.

The function draws whole-sample resamples and runs two user-supplied steps
on each. R has no command with that interface and cannot draw numpy's
resamples, so ``two_step_boot_draws.json`` records the rows of every
resample (the first step receives the resampled frame, so no extra argument
is needed), and ``_generate_two_step_boot_R.R`` runs the same two-step
estimator in R on those rows: base ``lm``, probit ``glm`` (iterated until
the deviance stops changing) and ``fixest::feols`` 0.14.0. The covariance is
``stats::var`` over the replicates and the interval ``quantile(type = 7)``.

=============  =======================================================
case           estimator
=============  =======================================================
``rows``       two-stage least squares by hand, row resampling
``cluster``    Heckman two-step (probit, then OLS with the inverse
               Mills ratio on the selected rows), pairs cluster
``idcluster``  first stage, then OLS with a fixed effect per drawn
               cluster (Stata ``idcluster()``)
=============  =======================================================

Compared: the estimates, every replicate, the covariance matrix, the
standard errors and the percentile limits. Tolerance 1e-12 relative for the
two linear cases (observed 1e-15) and 1e-8 for the Heckman case, where two
probit optimisers stop at slightly different points (observed 9e-10 on the
worst of 320 replicated coefficients, 7e-11 on the standard errors).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
FILES = {
    "data": "two_step_boot_data.csv",
    "draws": "two_step_boot_draws.json",
    "R": "two_step_boot_R.json",
}
DATA = pd.read_csv(_FIX / FILES["data"])
DRAWS = json.loads((_FIX / FILES["draws"]).read_text(encoding="utf-8"))
REF = json.loads((_FIX / FILES["R"]).read_text(encoding="utf-8"))
R_NAMES = {"(Intercept)": "Intercept"}
RTOL = {"rows": 1e-12, "idcluster": 1e-12, "cluster": 1e-8}


def _first_stage(formula):
    def step(frame):
        fit = sp.regress(formula, data=frame)
        rhs = [c for c in fit.params.index if c != "Intercept"]
        dhat = fit.params["Intercept"] + frame[rhs] @ fit.params[rhs]
        return frame.assign(dhat=dhat)

    return step


def _mills(frame):
    b = sp.probit("s ~ z + x", data=frame).params
    xb = b["Intercept"] + b["z"] * frame["z"] + b["x"] * frame["x"]
    kept = frame.assign(mills=stats.norm.pdf(xb) / stats.norm.cdf(xb))
    return kept[kept["s"] == 1]


STEPS = {
    "rows": (
        _first_stage("d ~ z + x"),
        lambda f: sp.regress("y ~ dhat + x", data=f),
    ),
    "cluster": (_mills, lambda f: sp.regress("y ~ d + x + mills", data=f)),
    "idcluster": (
        _first_stage("d ~ z"),
        lambda f: sp.feols("y ~ dhat | cid", data=f),
    ),
}


@pytest.mark.parametrize("case", sorted(STEPS))
def test_two_step_bootstrap_equals_r_on_the_same_resamples(case):
    rec, ref, rtol = DRAWS[case], REF[case], RTOL[case]
    step1, step2 = STEPS[case]
    seen = []

    def recording_step1(frame):
        seen.append(frame["row"].tolist())
        return step1(frame)

    kw = {k: rec[k] for k in ("seed", "cluster", "idcluster") if k in rec}
    res = sp.two_step_bootstrap(
        recording_step1, step2, DATA, n_boot=rec["n_boot"], **kw
    )
    # R refitted the resamples this call has just drawn
    assert seen[1:] == rec["rows"]

    names = [R_NAMES.get(n, n) for n in np.atleast_1d(ref["names"])]
    est = res.params.reindex(names)
    boot = res.model_info["boot_distribution"][names]
    assert len(boot) == rec["n_boot"] == 80
    np.testing.assert_allclose(est, np.ravel(ref["estimate"]), rtol=rtol)
    np.testing.assert_allclose(
        boot.to_numpy(), np.reshape(ref["replicates"], boot.shape), rtol=rtol
    )
    order = [list(res.params.index).index(n) for n in names]
    V = np.asarray(res.data_info["var_cov"])[np.ix_(order, order)]
    # atol: an off-diagonal entry is a difference of larger products
    scale = float(np.max(np.diag(V)))
    np.testing.assert_allclose(V, ref["cov"], rtol=rtol, atol=rtol * scale)
    np.testing.assert_allclose(
        res.std_errors.reindex(names), np.ravel(ref["se"]), rtol=rtol
    )
    ci = res.model_info["percentile_ci"].loc[names]
    np.testing.assert_allclose(ci["ci_lower"], np.ravel(ref["lower"]), rtol=rtol)
    np.testing.assert_allclose(ci["ci_upper"], np.ravel(ref["upper"]), rtol=rtol)


def test_the_naive_standard_error_is_step_twos_own():
    """``naive_se`` on the data itself: R's ``summary(lm)`` would treat the
    fitted regressor as data in the same way; here it is the second step's
    standard error, reported next to the bootstrap one."""
    step1, step2 = STEPS["rows"]
    res = sp.two_step_bootstrap(step1, step2, DATA, n_boot=10, seed=1)
    own = step2(step1(DATA)).std_errors
    np.testing.assert_allclose(res.model_info["naive_se"], own, rtol=1e-12)
    np.testing.assert_allclose(
        res.model_info["se_ratio"], res.std_errors / own, rtol=1e-12
    )
