"""ATT and ATU of ``sp.bayes_mte``: integrals of the MTE over the treated
(``U_D < p``) and the untreated, and the maximum-likelihood plug-in score.

Until 1.60 both averaged ``MTE(p_i)`` over an arm, which reverses their order
around the ATE under selection on gains, and the plug-in score came from a
ridge-penalised logit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate
from scipy.stats import norm

import statspai as sp
from statspai.bayes.mte import _logit_propensity, treated_untreated_functionals

ABSCISSA = {"uniform": lambda u: u, "normal": norm.ppf}


@pytest.mark.parametrize("selection", ["uniform", "normal"])
def test_functionals_are_integrals_over_the_treated_and_the_untreated(selection):
    p = np.array([0.08, 0.3, 0.55, 0.9])
    a = ABSCISSA[selection]
    att, atu = treated_untreated_functionals(p, 3, selection)

    def mean_integral(k, lo, hi):
        return np.mean(
            [
                integrate.quad(lambda u: a(u) ** k, x, y, epsabs=1e-12)[0]
                for x, y in zip(lo, hi)
            ]
        )

    for k in range(4):
        below = mean_integral(k, 0 * p, p) / p.mean()
        above = mean_integral(k, p, 0 * p + 1) / (1 - p).mean()
        # the probit scale is clipped at PROBIT_CLIP, quad stops at 1e-12
        assert att[k] == pytest.approx(below, abs=1e-8)
        assert atu[k] == pytest.approx(above, abs=1e-8)


def test_closed_form_under_selection_on_gains():
    """MTE(u) = 2 - 2u and p uniform on (0, 1): ATT = 4/3, ATU = 2/3 around
    an ATE of 1. The average of MTE(p) over the treated is 2/3."""
    p = (np.arange(20000) + 0.5) / 20000
    b = np.array([2.0, -2.0])
    att, atu = treated_untreated_functionals(p, 1)
    assert b @ att == pytest.approx(4 / 3, abs=1e-8)
    assert b @ atu == pytest.approx(2 / 3, abs=1e-8)
    assert (b @ att) * p.mean() + (b @ atu) * (1 - p).mean() == pytest.approx(1.0)


def _frame(n, seed, scale=1.0):
    """Trivariate normal selection model with MTE(u) = 1 - Phi^{-1}(u)."""
    rng = np.random.default_rng(seed)
    z, v, e = rng.normal(size=(3, n))
    d = (0.3 + z > v).astype(int)
    effect = 1.0 - v
    return pd.DataFrame(
        {"y": 0.5 * v + d * effect + 0.3 * e, "d": d, "z": scale * z, "tau": effect}
    )


def test_plug_in_score_is_the_maximum_likelihood_logit():
    """The score equations hold, whatever the units of the instrument."""
    df = _frame(300, 5)
    d = df["d"].to_numpy(float)
    p = _logit_propensity(df[["z"]].to_numpy(), None, d)
    assert abs((d - p).sum()) < 1e-8
    assert abs(((d - p) * df["z"]).sum()) < 1e-8
    small = _logit_propensity(1e-3 * df[["z"]].to_numpy(), None, d)
    np.testing.assert_allclose(small, p, rtol=1e-9)


def test_one_treatment_arm_is_refused():
    pytest.importorskip("pymc")
    df = _frame(100, 5).assign(d=1)
    with pytest.raises(sp.exceptions.DataInsufficient, match="untreated"):
        sp.bayes_mte(df, "y", "d", "z")


def test_bayes_mte_recovers_the_effects_on_the_treated_and_the_untreated():
    """The sample means of the unit effects in each arm are the truth."""
    pytest.importorskip("pymc")
    df = _frame(4000, 11)
    truth = df.groupby("d")["tau"].mean()
    r = sp.bayes_mte(
        df,
        "y",
        "d",
        "z",
        first_stage="joint",
        mte_method="bivariate_normal",
        selection="normal",
        draws=500,
        tune=500,
        chains=2,
        random_state=1,
    )
    assert truth[1] > 1.2 > 0.8 > truth[0]
    # the logit score approximates the probit of the design to about 0.01
    assert abs(r.att - truth[1]) < 4 * r.att_sd + 0.03
    assert abs(r.atu - truth[0]) < 4 * r.atu_sd + 0.03
    assert r.att > r.ate > r.atu
