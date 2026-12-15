"""sp.pca_impute against softImpute(type = "svd") on the same bytes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "pca_impute_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "pca_impute_R_data.csv")


@pytest.mark.parametrize(
    "case, rank, penalty", [("rank1", 1, 0.0), ("rank2", 2, 0.0), ("soft", 3, 1.5)]
)
def test_completed_table(case, rank, penalty):
    fit = sp.pca_impute(DATA, n_components=rank, penalty=penalty, tol=1e-12)
    assert fit.converged and fit.n_imputed == 20
    # One more step of the iteration moves the table returned by softImpute by
    # up to 2e-7 even with thresh = 0, and this one by less than 1e-12.
    np.testing.assert_allclose(fit.completed, R[case]["completed"], rtol=1e-6)
    d = np.sqrt((fit.scores**2).sum())
    np.testing.assert_allclose(d, np.ravel(R[case]["d"])[:rank], rtol=1e-6)
