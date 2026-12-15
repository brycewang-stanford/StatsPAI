"""``sp.pggls`` on unbalanced panels against ``plm::pggls`` 2.6.7
(``_fixtures/_generate_pggls_unbalanced_R.R``)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).with_name("_fixtures")
R = json.loads((FIX / "pggls_unbalanced_R.json").read_text(encoding="utf-8"))


def _fit(sample, model, **kw):
    d = pd.read_csv(FIX / "panel_ec_data.csv")
    d = {"balanced": d, "unbalanced": d[d.keep == 1], "holes": d[d.holes == 1]}[sample]
    return sp.pggls(d, "y ~ x1 + x2", id="id", time="t", model=model, **kw)


@pytest.mark.parametrize(
    "sample, model",
    [
        ("balanced", "pooling"),
        ("balanced", "within"),
        ("balanced", "fd"),
        ("unbalanced", "pooling"),
        ("unbalanced", "fd"),
        ("holes", "pooling"),
    ],
)
def test_pggls_matches_plm(sample, model):
    """The cells where plm's covariance is positive (semi)definite and no
    difference is taken across a gap."""
    ref = R[sample][model]
    fit = _fit(sample, model)
    assert fit.model_info["omega"] == "pairwise"
    np.testing.assert_allclose(fit.params, ref["coef"], rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors, ref["se"], rtol=1e-9)


@pytest.mark.parametrize("sample", ["unbalanced", "holes"])
def test_plm_within_covariance_is_indefinite_there(sample):
    """Why the within cells are not compared: the matrix plm inverts has a
    negative eigenvalue. Ours is a covariance matrix."""
    assert R[sample]["within"]["sigma_eigen_min"] < -0.1
    fit = _fit(sample, "within")
    eig = np.linalg.eigvalsh(fit.model_info["sigma"].to_numpy())
    assert fit.model_info["omega"] == "ml"
    assert abs(eig[0]) < 1e-12 and eig[1] > 0  # zero along the constant only
