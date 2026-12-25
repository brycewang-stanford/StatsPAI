"""Options of ``sp.glm`` and ``sp.rdmc`` that no comparison had used.

* ``glm(robust='opg')`` and ``information=`` vs Stata 18 ``glm, vce(opg | oim |
  eim)``: six family and link pairs, one with an exposure.
* ``rdmc(cutoffs=, pooling='equal')`` vs R: ``lm`` with ``sandwich`` HC1 at each
  cutoff and ``metafor::rma(weighted = FALSE)`` over the cutoffs.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FIX / "option_gaps_glm_Stata.csv").set_index("key")["value"]
R = json.loads((FIX / "option_gaps_rdmc_R.json").read_text(encoding="utf-8"))

MODELS = {
    "gau": ("gau", "gaussian", "identity", {}),
    "poi": ("poi", "poisson", "log", {}),
    "poe": ("poi", "poisson", "log", {"exposure": "exposure"}),
    "bin": ("bin", "binomial", "logit", {}),
    "prb": ("bin", "binomial", "probit", {}),
    "gam": ("gam", "gamma", "log", {}),
}
VCE = {
    "opg": {"robust": "opg"},
    "oim": {"information": "observed"},
    "eim": {"information": "expected"},
}


@pytest.mark.parametrize("vce", sorted(VCE))
@pytest.mark.parametrize("model", sorted(MODELS))
def test_glm_variance_equals_stata(model, vce):
    y, family, link, more = MODELS[model]
    df = pd.read_csv(FIX / "option_gaps_glm.csv")
    fit = sp.glm(f"{y} ~ x1 + x2", df, family=family, link=link, **VCE[vce], **more)
    for ours, theirs in (("x1", "x1"), ("x2", "x2"), ("Intercept", "_cons")):
        want = [STATA[f"{model}_{vce}_{k}_{theirs}"] for k in ("b", "se")]
        got = [fit.params[ours], fit.std_errors[ours]]
        np.testing.assert_allclose(got, want, rtol=1e-8)


@pytest.mark.parametrize("pooling", ["ivw", "equal"])
@pytest.mark.parametrize("kernel", ["triangular", "epanechnikov", "uniform"])
def test_rdmc_pooling_equals_metafor(kernel, pooling):
    ref = R[kernel]
    fit = sp.rdmc(
        pd.read_csv(FIX / "rd_iv_hte.csv"),
        y="y",
        x="x",
        cutoffs=R["cutoffs"],
        bandwidth=R["h"],
        kernel=kernel,
        pooling=pooling,
    )
    rows = pd.DataFrame(fit.cutoff_results)
    np.testing.assert_allclose(rows["estimate"], ref["est"], rtol=1e-9)
    np.testing.assert_allclose(rows["se"], ref["se"], rtol=1e-9)
    got = [fit.pooled_estimate, fit.pooled_se, *fit.pooled_ci]
    np.testing.assert_allclose(got, ref[pooling], rtol=1e-9)


def test_rdmc_refuses_an_unknown_pooling():
    df = pd.read_csv(FIX / "rd_iv_hte.csv")
    with pytest.raises(ValueError, match="pooling must be"):
        sp.rdmc(df, y="y", x="x", cutoffs=[0.0, 0.3], pooling="mean")
