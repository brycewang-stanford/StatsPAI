"""``sp.survreg``: generalized gamma, ancillary covariates and their
standard errors against Stata 18 ``streg``.

Fixture: ``_fixtures/_generate_survreg_ggamma.do`` on the synthetic
``survival_models_data.csv``, Stata tolerances tightened to 1e-12.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(cox=None, survreg=None)

FIX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(FIX / "survreg_ggamma_stata.csv")
MODELS = {
    "ggamma_oim": {"dist": "ggamma"},
    "ggamma_robust": {"dist": "ggamma", "vce": "robust"},
    "ggamma_cluster": {"dist": "ggamma", "cluster": "g"},
    "ggamma_anc": {"dist": "ggamma", "ancillary": ["x2"], "ancillary2": ["x2"]},
    "weibullph_anc": {"metric": "ph", "ancillary": ["x2"]},
    "weibull_anc": {"ancillary": ["x2"]},
    "gompertz_anc": {"dist": "gompertz", "ancillary": ["x2"]},
    "lognormal_anc": {"dist": "lognormal", "ancillary": ["x1"]},
    "ggamma_entry": {"dist": "ggamma", "start": "t0"},
}


def _ours(term, names, ph):
    """Our label of a Stata parameter and its sign (ln_p = -log sigma)."""
    eq, _, name = term.strip("/").partition(":")
    if eq == "_t":
        return name, 1.0
    label, sign = {
        "lnsigma": ("log(sigma)", 1.0),
        "ln_p": ("ln_p", 1.0) if ph else ("log(sigma)", -1.0),
        "kappa": ("kappa", 1.0),
        "gamma": ("gamma", 1.0),
    }[eq]
    return (f"{label}:{name}" if f"{label}:_cons" in names else label), sign


@pytest.mark.parametrize("spec", list(MODELS))
def test_streg(spec):
    data = pd.read_csv(FIX / "survival_models_data.csv")
    formula = "t ~ x1" if spec == "ggamma_anc" else "t ~ x1 + x2"
    fit = sp.survreg(formula, data=data, event="e", **MODELS[spec])
    want = REF[REF["spec"] == spec]
    b = want[want["stat"] == "b"].set_index("term")["value"].astype(float)
    se = want[want["stat"] == "se"].set_index("term")["value"].astype(float)
    assert len(b) == len(fit.params)
    for term in b.index:
        key, sign = _ours(term, fit.params.index, spec == "weibullph_anc")
        # observed 5e-9 for one coefficient near zero, 2e-11 otherwise
        assert sign * fit.params[key] == pytest.approx(b[term], rel=1e-7), term
        assert fit.std_errors[key] == pytest.approx(se[term], rel=1e-7), term
    ll = float(want[want["stat"] == "ll"]["value"].iloc[0])
    assert fit.model_info["ll_log_time"] == pytest.approx(ll, rel=1e-11)
