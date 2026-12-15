"""sp.panel_var(method="fe") against Stata ``xtreg, fe`` and R ``pvarfeols``."""

import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = pathlib.Path(__file__).parent / "_fixtures"
COLUMNS = ["sample", "lags", "vce", "eq", "term", "b", "se", "df", "n"]


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "panel_ec_data.csv")


@pytest.mark.parametrize("sample", ["all", "holes"])
@pytest.mark.parametrize("lags", [1, 2])
@pytest.mark.parametrize("vce", ["conventional", "robust"])
def test_each_equation_is_xtreg_fe(data, sample, lags, vce):
    ref = pd.read_csv(FIX / "panel_var_fe_stata.txt", sep=r"\s+", names=COLUMNS)
    ref = ref.query("sample == @sample and lags == @lags and vce == @vce")
    d = data if sample == "all" else data[data["holes"] == 1]
    fit = sp.panel_var(
        d,
        ["y1", "y2"],
        "id",
        "t",
        lags=lags,
        method="fe",
        vce="robust" if vce == "robust" else None,
    )
    assert len(ref) == fit.coefs.size
    for row in ref.itertuples():
        assert fit.coefs.loc[row.term, row.eq] == pytest.approx(row.b, rel=1e-9)
        assert fit.std_errors.loc[row.term, row.eq] == pytest.approx(row.se, rel=1e-9)
        assert fit.n_obs == row.n
        assert fit.df_resid == row.df


def test_coefficients_are_those_of_pvarfeols(data):
    """R ``panelvar`` 0.5.6, ``pvarfeols(c("y1", "y2"), lags = 1)$OLS$coef``.

    Its standard errors are another number, and the mechanism is checked
    here: it demeans the outcome over all periods of a unit and the lags
    over the periods with a lag, so its residuals keep a unit mean that its
    variance counts as noise, and it divides by N - k, not N - n - k.
    """
    fit = sp.panel_var(data, ["y1", "y2"], "id", "t", method="ols")
    R = [
        [0.039215896337672, -0.173862171502037],
        [0.084473812488256, -0.084999360908397],
    ]
    np.testing.assert_allclose(fit.coefs.to_numpy().T, R, rtol=1e-11)
    np.testing.assert_allclose(fit.lag_matrices()[0], R, rtol=1e-11)
    d = data.sort_values(["id", "t"])
    lagged = d.groupby("id")[["y1", "y2"]].shift().dropna()
    X = lagged - lagged.groupby(d["id"]).transform("mean")
    Y = (d[["y1", "y2"]] - d.groupby("id")[["y1", "y2"]].transform("mean")).loc[X.index]
    E = Y.to_numpy() - X.to_numpy() @ fit.coefs.to_numpy()
    XXi = np.linalg.inv(X.to_numpy().T @ X.to_numpy())
    ours = np.sqrt(np.outer((E**2).sum(0) / (len(X) - 2), np.diag(XXi)))
    R_se = [
        [0.11118715065299, 0.11240135706764],
        [0.10019988925274, 0.10129411055046],
    ]
    np.testing.assert_allclose(ours, R_se, rtol=1e-11)


def test_joint_covariance_of_the_equations(data):
    """A hypothesis across equations: the covariance block is
    sigma_12 (X'X)^-1 with the within-transformed regressors."""
    fit = sp.panel_var(data, ["y1", "y2"], "id", "t", method="fe")
    V, S = fit.vcov.to_numpy(), fit.sigma_u.to_numpy()
    np.testing.assert_allclose(V[:2, 2:] / S[0, 1], V[:2, :2] / S[0, 0], rtol=1e-12)


def test_options_of_the_other_estimator_are_refused(data):
    with pytest.raises(MethodIncompatibility, match="steps"):
        sp.panel_var(data, ["y1", "y2"], "id", "t", method="fe", steps="onestep")
    with pytest.raises(MethodIncompatibility, match="vce"):
        sp.panel_var(data, ["y1", "y2"], "id", "t", vce="nonrobust")
    with pytest.raises(MethodIncompatibility, match="method must be"):
        sp.panel_var(data, ["y1", "y2"], "id", "t", method="within")
