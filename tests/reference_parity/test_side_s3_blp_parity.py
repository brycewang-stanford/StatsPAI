"""R and Stata sides of ``sp.blp``, first compared with pyblp.

R: BLPestimatoR, given the integration nodes ``sp.blp`` draws, for a random
coefficient on ``x1`` (one-step GMM, the only one it has); ivreg and the
two-step moments for the logit and nested logit of Berry (1994).
Stata: ``ivregress 2sls`` / ``gmm`` for the latter two. Stata's ``blp``
command cannot be given nodes, so it has no part here.

``_fixtures/_generate_side_s3_blp.R`` and ``.do`` write the fixtures.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "side_s3_blp_R.json").read_text(encoding="utf-8"))
S = pd.read_csv(FIX / "side_s3_blp_Stata.csv", index_col="key")["value"]


def close(ours, ref, rtol=1e-6, atol=0.0):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


def test_random_coefficient_matches_blpestimator():
    ref, d = R["rc"], pd.read_csv(FIX / "blp_pyblp_data.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.blp(
            d, shares="share", prices="price", x_linear=["x1"], x_random=["x1"],
            instruments=["w1", "w2", "gh_x1", "gh_w1"], n_draws=100, seed=7,
            gmm_steps=1, tol_outer=1e-10,
        )  # fmt: skip
    close(fit.linear_params, ref["theta_lin"])
    close(fit.nonlinear_params, [ref["theta_rc"]])
    close(fit.se_linear, ref["se_lin"])
    close(fit.se_nonlinear, [ref["se_rc"]])
    close(fit.gmm_objective / len(d), ref["minimum"])
    close(fit.mean_utility, ref["delta"])
    close(fit.elasticity_matrix(0), ref["el"])


def fit_logit(nested, steps):
    d = pd.read_csv(FIX / "berry_logit_data.csv")
    d = pd.concat(
        [d, sp.blp_instruments(d, ["x1", "x2"], firm_id="firm", nest="nest")], axis=1
    )
    iv = [f"{k}_{c}" for k in ("own", "rival") for c in ("count", "x1", "x2")] + ["w"]
    return sp.blp(
        d, shares="share", prices="price", x_linear=["x1", "x2"], x_random=[],
        instruments=iv + (["nest_count"] if nested else []),
        nest="nest" if nested else None, gmm_steps=steps,
    )  # fmt: skip


def stata(key, order):
    return [[S[f"{key}.{q}.{j}"] for j in order] for q in ("b", "se")]


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("nested", [False, True])
def test_logit_and_nested_logit_match_r_and_stata(nested, steps):
    name = "nested" if nested else "logit"
    fit = fit_logit(nested, steps)
    b, se = list(fit.linear_params), list(fit.se_linear)
    order = [4, 2, 3, 1]  # Stata: price, x1, x2, constant
    if nested:
        b, se = b + [fit.rho], se + [fit.se_nonlinear["rho"]]
        order = [5, 3, 4, 1, 2]
    close(b, R[name][f"b{steps}"])
    close(se, R[name][f"se{steps}"])
    close([b, se], stata(f"{name}{steps}", order))
    if steps == 2:
        close(fit.hansen_j, R[name]["j"])
        close(fit.hansen_j, S[f"{name}J"])
        if nested:
            close(fit.hansen_p, S["nestedJp"])
