"""``sp.cmtest``: the RESET form and the duration test against R ``micsr``.

Fixture: ``_fixtures/_generate_cmtest_reset.R``. Two micsr numbers are not
followed, and are pinned here by an independent calculation instead:

* the Hessian form of the tobit RESET. The outer-product forms agree to
  1e-13, so the moments and the scores are the same on both sides and only
  the derivative matrix differs. ``sp.cmtest`` equals the robust score test
  computed below from finite differences of a separately written tobit
  likelihood;
* censored rows of the duration test. micsr uses ``(c + 1)^k``, the power
  of the first censored moment; the moment itself is ``E(e^k | e > c)``,
  e.g. ``(c + 1)^2 + 1``. The simulation in ``tests/test_cmtest_extra.py``
  checks the size of the test under censoring.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
X = ["x1", "x2", "x3"]


@pytest.fixture(scope="module")
def ref() -> dict:
    return json.loads((_FIX / "cmtest_reset_micsr.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(_FIX / "cmtest_data.csv")


@pytest.mark.parametrize(
    "key, kwargs",
    [
        ("probit_reset", {}),
        ("probit_reset_opg", {"opg": True}),
        ("probit_reset_234", {"powers": (2, 3, 4)}),
        ("probit_reset_2", {"powers": 2}),
    ],
)
def test_probit_reset(key, kwargs, data, ref):
    out = sp.cmtest(sp.probit(data=data, y="yb", x=X), "reset", **kwargs)
    want = ref[key]
    # 1e-6: micsr::binomreg stops 1e-8 short of the optimum (observed 8e-7)
    got = abs(out["z"]) if out["df"] == 1 else out["statistic"]
    assert got == pytest.approx(abs(want["statistic"]), rel=1e-6)
    assert out["pvalue"] == pytest.approx(want["pvalue"], rel=1e-6)


def _tobit_llobs(theta, y, W):
    xb, s = W @ theta[:-1], np.exp(theta[-1])
    inside = stats.norm.logpdf(y, xb, s)
    return np.where(y > 0, inside, stats.norm.logcdf(-xb / s))


def test_tobit_reset(data, ref):
    fit = sp.tobit(data, "yc", X)
    opg = sp.cmtest(fit, "reset", opg=True)
    # same optimum on both sides (observed 3e-14)
    assert opg["statistic"] == pytest.approx(
        ref["tobit_reset_opg"]["statistic"], rel=1e-9
    )

    # robust score test of xb^2 and xb^3 by central differences
    y = data["yc"].to_numpy()
    D = np.column_stack([np.ones(len(data)), data[X]])
    b = fit.params.to_numpy()
    xb = D @ b[:4]
    W = np.column_stack([D, xb**2, xb**3])
    at = np.concatenate([b[:4], [0.0, 0.0, np.log(b[4])]])
    h = 1e-4
    E = np.eye(at.size) * h

    def scores(t):
        return np.column_stack(
            [
                (_tobit_llobs(t + e, y, W) - _tobit_llobs(t - e, y, W)) / (2 * h)
                for e in E
            ]
        )

    G = scores(at)
    H = np.column_stack(
        [(scores(at + e).sum(0) - scores(at - e).sum(0)) / (2 * h) for e in E]
    )
    new, old = [4, 5], [0, 1, 2, 3, 6]
    A = G[:, new] - G[:, old] @ np.linalg.solve(
        H[np.ix_(old, old)], H[np.ix_(old, new)]
    )
    m = G[:, new].sum(0)
    lm = m @ np.linalg.solve(A.T @ A, m)
    # 1e-5: rounding of the second central differences (observed 1e-7)
    assert sp.cmtest(fit, "reset")["statistic"] == pytest.approx(lm, rel=1e-5)


@pytest.mark.parametrize("opg", [False, True])
@pytest.mark.parametrize("powers", [(2, 3), (2, 3, 4)])
def test_unit_exponential_on_complete_durations(powers, opg, ref):
    d = pd.read_csv(_FIX / "survival_models_data.csv").assign(one=1)
    fit = sp.survreg("t ~ x1 + x2", data=d, event="one")
    # weibreg stops at a score of 5e-6
    shape = np.exp(-fit.params["log(sigma)"])
    np.testing.assert_allclose(
        np.append(fit.params.to_numpy()[:3], shape), ref["weibull_coef"], rtol=1e-6
    )
    out = sp.cmtest(fit, powers=powers, opg=opg)
    key = "weibull_" + "".join(map(str, powers)) + ("_opg" if opg else "")
    assert out["test"] == "Conditional moment test (exponential)"
    assert out["df"] == ref[key]["df"]
    assert out["statistic"] == pytest.approx(ref[key]["statistic"], rel=2e-6)
