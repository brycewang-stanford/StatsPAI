"""``sp.survreg(shared=, vce='streg')`` against Stata 18 ``streg, shared()``.

The default standard errors are the exact observed information; for the
Weibull and Gompertz proportional-hazards models Stata's differ by 2 to 6%
because two group sums in one block of its analytic Hessian carry each
other's factor (see ``survival/_survreg_frailty.py::streg_information``).
Fixture: ``_fixtures/_generate_survreg_shared.do``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(cox=None, survreg=None)

FIX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(FIX / "survreg_shared_stata.csv")
NAMES = {
    "/ln_p": "ln_p",
    "/gamma": "gamma",
    "/lnsigma": "log(sigma)",
    "/lngamma": "log(sigma)",
    "/lntheta": "log(theta)",
}


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "survival_models_data.csv")


def _fit(data, spec, vce):
    dist, metric, frailty = spec.split("_")
    return sp.survreg(
        "t ~ x1 + x2",
        data=data,
        event="e",
        dist=dist,
        metric=metric,
        shared="g",
        frailty=frailty,
        vce=vce,
    )


def _want(spec, stat):
    q = REF[(REF["spec"] == spec) & (REF["stat"] == stat)].set_index("term")["value"]
    return q.rename(index=lambda t: NAMES.get(t, str(t).split(":")[-1])).astype(float)


@pytest.mark.parametrize("spec", list(REF["spec"].unique()))
def test_streg_option(spec, data):
    fit = _fit(data, spec, "streg")
    b, se = _want(spec, "b"), _want(spec, "se")
    assert len(b) == len(fit.params)
    # observed 2e-7 and 1e-7: Stata's optimiser
    np.testing.assert_allclose(fit.params[b.index], b, rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors[se.index], se, rtol=1e-6)
    assert fit.model_info["vce"] == "streg"


@pytest.mark.parametrize("frailty", ["gamma", "invgaussian"])
def test_default_is_the_exact_information(frailty, data):
    """Second differences of the group likelihood written out by hand."""
    from scipy import special

    fit = _fit(data, f"weibull_ph_{frailty}", "nonrobust")
    X = np.column_stack([np.ones(len(data)), data[["x1", "x2"]]])
    t, e, g = data["t"].to_numpy(), data["e"].to_numpy(), data["g"].to_numpy() - 1
    D = np.bincount(g, e)

    def ll(q):
        p, th = np.exp(q[3]), np.exp(q[4])
        xb = X @ q[:3]
        H = np.bincount(g, np.exp(xb) * t**p)
        out = np.sum(e * (xb + q[3] + (p - 1) * np.log(t)))
        if frailty == "gamma":
            a = 1 / th
            out += np.sum(
                D * q[4]
                + special.gammaln(a + D)
                - special.gammaln(a)
                - (a + D) * np.log1p(th * H)
            )
            return out
        # E[v^D exp(-v H)] of an inverse Gaussian with mean one
        z = np.sqrt(1 + 2 * th * H) / th
        return out + np.sum(
            0.5 * np.log(2 / (np.pi * th))
            + 1 / th
            - 0.5 * (D - 0.5) * np.log(1 + 2 * th * H)
            + np.log(special.kve(D - 0.5, z))
            - z
        )

    at, h, E = fit.params.to_numpy(), 2e-4, np.eye(5)
    H2 = np.array(
        [
            [
                ll(at + h * (a + b))
                - ll(at + h * (a - b))
                - ll(at - h * (a - b))
                + ll(at - h * (a + b))
                for b in E
            ]
            for a in E
        ]
    ) / (4 * h * h)
    se = np.sqrt(np.diag(np.linalg.inv(-H2)))
    # 1e-5: error of the second differences
    np.testing.assert_allclose(fit.std_errors, se, rtol=1e-5)


def test_refusals(data):
    with pytest.raises(MethodIncompatibility, match="vce='streg'"):
        sp.survreg("t ~ x1", data=data, event="e", vce="streg")
    with pytest.raises(MethodIncompatibility, match="metric='ph'"):
        sp.survreg("t ~ x1", data=data, event="e", shared="g", vce="streg")
