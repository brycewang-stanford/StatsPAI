"""``sp.profile_ci`` against R.

The fixture holds, per model, the exact ends (roots of the deviance
difference over full ``glm()`` refits, solved to 1e-13) and the ends that
``confint(glm)`` prints. Generator: ``_generate_profile_ci_R.R``.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIXTURES = Path(__file__).parent / "_fixtures"
R = json.loads((FIXTURES / "profile_ci_R.json").read_text(encoding="utf-8"))

# Both sides solve the same equation to about 1e-12; what is left is the
# rounding of D(b) - D(bhat), and the dispersion where one is estimated.
EXACT = 1e-7
# confint() reads the ends off a spline through refits half a standard error
# apart; the largest distance to R's own exact ends in the fixture is 3.4e-4.
SPLINE = 4e-4


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(FIXTURES / "marginaleffects_data.csv")
    d["f"] = d["g"] + 1
    d["lw"] = np.log(d["w"])
    return d


SMALL = pd.DataFrame(
    {"dose": np.repeat([0, 1, 2], 4), "ill": [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1]}
)
F = "y ~ x + z"
C = "cnt ~ x + z"
W = "w ~ x + z"

MODELS = {
    "small_logit": lambda d: sp.logit("ill ~ dose", data=SMALL),
    "logit": lambda d: sp.logit("y ~ x + z + C(g)", data=d),
    "logit_90": lambda d: sp.logit(F, data=d),
    "logit_weights": lambda d: sp.logit(F, data=d, weights="w", robust="nonrobust"),
    "probit": lambda d: sp.probit(F, data=d),
    "cloglog": lambda d: sp.cloglog(F, data=d),
    "poisson": lambda d: sp.poisson(C, data=d),
    "poisson_exposure": lambda d: sp.poisson(C, data=d, exposure="w"),
    "grouped": lambda d: sp.glm("cbind(cnt, f) ~ x + z", data=d, family="binomial"),
    "gaussian": lambda d: sp.glm(W, data=d),
    "gaussian_log": lambda d: sp.glm(W, data=d, link="log"),
    "gamma": lambda d: sp.glm(W, data=d, family="gamma"),
    "gamma_log": lambda d: sp.glm(W, data=d, family="gamma", link="log"),
    "gamma_identity": lambda d: sp.glm(W, data=d, family="gamma", link="identity"),
    "inverse_gaussian": lambda d: sp.glm(W, data=d, family="inverse_gaussian"),
}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_ends_equal_r(name, data):
    ref = R[name]
    table = sp.profile_ci(MODELS[name](data), alpha=1 - ref["level"])
    # StatsPAI puts the levels of a factor before the numeric regressors
    ours = [t.replace("(Intercept)", "Intercept") for t in ref["terms"]]
    ours = [re.sub(r"^factor\(g\)(\d)$", r"C(g)[T.\1]", t) for t in ours]
    table = table.loc[ours]
    # summary.glm() forms the Pearson dispersion from the working weights of
    # the last-but-one iteration: 4.9e-8 from its value at R's own
    # coefficients in the Gamma model, less elsewhere.
    np.testing.assert_allclose(table.attrs["dispersion"], ref["dispersion"], rtol=1e-7)
    np.testing.assert_allclose(table, ref["exact"], rtol=EXACT, atol=1e-9)
    np.testing.assert_allclose(table, ref["confint"], rtol=SPLINE)


def test_glm_with_an_offset_is_poisson_with_an_exposure(data):
    table = sp.profile_ci(sp.glm(C, data=data, family="poisson", offset="lw"))
    np.testing.assert_allclose(table, R["poisson_exposure"]["exact"], rtol=EXACT)


def test_incidence_rate_ratios_are_exponentiated_ends(data):
    table = sp.profile_ci(sp.poisson(C, data=data, irr=True))
    np.testing.assert_allclose(table, np.exp(R["poisson"]["exact"]), rtol=EXACT)


def test_negative_binomial_profiles_its_dispersion_too(data):
    # R: glm.nb() refits with the coefficient in the offset, whose own
    # alternation between theta and beta stops near 1e-7.
    ref = R["nb"]
    for fit in (
        sp.nbreg("cnt ~ x", data=data),
        sp.glm("cnt ~ x", data=data, family="negative_binomial"),
    ):
        np.testing.assert_allclose(sp.profile_ci(fit), ref["joint"], rtol=1e-6)


def test_negative_binomial_with_known_dispersion_is_confint_glm_nb(data):
    ref = R["nb"]
    fit = sp.glm(
        "cnt ~ x", data=data, family="negative_binomial", nb_alpha=1 / ref["theta"]
    )
    table = sp.profile_ci(fit)
    np.testing.assert_allclose(table, ref["held"], rtol=EXACT)
    np.testing.assert_allclose(table, ref["confint"], rtol=SPLINE)
