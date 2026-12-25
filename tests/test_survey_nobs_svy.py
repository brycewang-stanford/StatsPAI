"""``model_info["survey_design"]["nobs_svy"]`` is Stata's ``e(N)`` after ``svy:``.

Stata keeps a row of zero weight in the estimation sample when a model
variable is missing there (Long and Freese 2014, section 3.1: 18,375 against
18,341 complete rows). Stata 18, on ``_data()`` written to CSV::

    svyset c [pw=w], strata(h)
    svy: regress y x
    svy: logit b x
    svy: probit b x
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

# e(N), _b[x], _se[x]
STATA = {
    "regress": (234, 0.375573499665566, 0.07283075563721701),
    "logit": (234, 0.5267433055274743, 0.1500553349726689),
    "probit": (234, 0.3187361583441467, 0.08845166506271121),
}


def _data() -> pd.DataFrame:
    r = np.random.RandomState(20261225)
    n = 240
    h = np.repeat(np.arange(4), 60)
    c = np.tile(np.repeat(np.arange(6), 10), 4)
    x = np.round(r.normal(size=n) + 0.3 * (c % 3), 3)
    y = np.round(0.5 * x + r.normal(size=n), 3)
    b = (y + r.normal(size=n) > 0).astype(float)
    w = np.round(np.exp(r.normal(size=n) * 0.4), 3)
    w[::7] = 0.0
    d = pd.DataFrame(dict(h=h, c=c, x=x, y=y, b=b, w=w))
    d.loc[d.index[::21], "x"] = np.nan
    d.loc[d.index[5::40], ["b", "y"]] = np.nan
    return d


@pytest.mark.parametrize("command", ["regress", "logit", "probit"])
def test_nobs_svy_is_stata_e_n(command):
    d = _data()
    design = sp.svydesign(d, weights="w", strata="h", cluster="c", nest=True)
    formula = "y ~ x" if command == "regress" else "b ~ x"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = getattr(sp, command)(formula, data=d, design=design)
    n, b, se = STATA[command]
    assert fit.model_info["survey_design"]["nobs_svy"] == n
    assert fit.model_info["survey_design"]["n"] == 240
    assert float(fit.params["x"]) == pytest.approx(b, rel=1e-7)
    assert float(fit.std_errors["x"]) == pytest.approx(se, rel=1e-7)


def test_nobs_svy_without_missing_values_is_every_row():
    d = _data().dropna()
    design = sp.svydesign(d, weights="w", strata="h", cluster="c", nest=True)
    fit = sp.logit("b ~ x", data=d, design=design)
    assert fit.model_info["survey_design"]["nobs_svy"] == len(d)
