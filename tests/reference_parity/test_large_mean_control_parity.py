"""A control whose mean is very large beside its spread, e.g. a Unix timestamp.

Moving the origin of a control changes the constant and nothing else. Through
1.67.0 the normal equations lost that: with ``ts = 1.7e9 + x`` the slopes of
``sp.feols`` / ``sp.fepois`` / ``sp.feglm`` without fixed effects were wrong
without a warning, and the robust and clustered standard errors of
``sp.regress`` were NaN or many times too large.

References: Stata 18 on the same rows (generator
``_fixtures/_generate_large_mean_control.do``). The coefficients and the
conventional standard errors are compared with Stata on the timestamp itself.
Stata's own ``regress, vce(robust)`` returns a missing standard error there,
and ``vce(cluster)`` one for ``x1`` twice the right value (``raw_robust`` and
``raw_cluster`` in the fixture), so the other variances are compared with
Stata on the control measured from its origin, which is the same model.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FX / "large_mean_control_Stata.csv", index_col="key", skipinitialspace=True
)["value"]
S = pd.to_numeric(S, errors="coerce")
ORIGIN = 1_700_000_000
OLS = "y ~ x1 + sec"


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(FX / "stata_more_commands_data.csv")
    d = d.dropna(subset=["y", "x1", "x2", "cnt", "bb", "id"]).reset_index(drop=True)
    # half away from zero, as Stata's round()
    sec0 = np.sign(d["x2"]) * np.floor(1024 * d["x2"].abs() + 0.5) / 1024
    return d.assign(
        sec=sec0 + ORIGIN, w=1.0 + d["id"] % 3, cl=d["id"] % 12, obs=np.arange(len(d))
    )


def _agree(result, key, rtol):
    for name in ("x1", "sec"):
        ours = [result.params[name], result.std_errors[name]]
        stata = [S[f"{key}.b.{name}"], S[f"{key}.se.{name}"]]
        np.testing.assert_allclose(ours, stata, rtol=rtol, err_msg=f"{key} {name}")


REGRESS = {
    "raw_nonrobust": {},
    "nonrobust": {},
    "robust": {"vce": "robust"},
    "hc2": {"vce": "hc2"},
    "hc3": {"vce": "hc3"},
    "cluster": {"cluster": "cl"},
    "aw": {"weights": "w"},
    "aw_cluster": {"weights": "w", "cluster": "cl"},
    "newey": {"vce": "newey", "hac_lags": 2},
}


@pytest.mark.parametrize("key", list(REGRESS))
def test_regress_matches_stata(data, key):
    fit = sp.regress(OLS, data, **REGRESS[key])
    # Stata's own conventional variance keeps nine digits on the raw column
    _agree(fit, key, 1e-8 if key == "raw_nonrobust" else 1e-9)


FEOLS = {
    "nonrobust": {"vcov": "iid"},
    "robust": {"vcov": "HC1"},
    "hc3": {"vcov": "HC3"},
    "cluster": {"vcov": {"CRV1": "cl"}},
    "aw": {"vcov": "iid", "weights": "w"},
    "aw_cluster": {"vcov": {"CRV1": "cl"}, "weights": "w"},
}


@pytest.mark.parametrize("key", list(FEOLS))
def test_feols_matches_stata(data, key):
    _agree(sp.feols(OLS, data, **FEOLS[key]), key, 1e-9)


def test_native_count_and_binary_models_keep_the_control(data):
    for fit, key in (
        (sp.fepois("cnt ~ x1 + sec", data), "poisson"),
        (sp.feglm("bb ~ x1 + sec", data, family="logit"), "logit"),
    ):
        for name in ("x1", "sec"):
            assert fit.params[name] == pytest.approx(S[f"{key}.b.{name}"], rel=1e-7)


def test_likelihood_commands_omit_it_as_stata_does(data):
    """Stata's ``poisson`` and ``logit`` omit the raw timestamp with a note,
    unlike ``regress``; so do ours."""
    with pytest.warns(UserWarning, match="sec omitted because of collinearity"):
        poisson = sp.poisson("cnt ~ x1 + sec", data, vce="robust")
    with pytest.warns(UserWarning, match="sec omitted because of collinearity"):
        logit = sp.logit("bb ~ x1 + sec", data, cluster="cl")
    for fit, key in ((poisson, "raw_poisson"), (logit, "raw_logit")):
        ours = [fit.params["x1"], fit.std_errors["x1"]]
        stata = [S[f"{key}.b.x1"], S[f"{key}.se.x1"]]
        np.testing.assert_allclose(ours, stata, rtol=1e-7)


def _slopes(fit):
    return np.r_[
        [fit.params[v] for v in ("x1", "sec")],
        [fit.std_errors[v] for v in ("x1", "sec")],
    ]


INVARIANT = {
    "regress CR2": lambda d: _slopes(sp.regress(OLS, d, cluster="cl", vce="CR2")),
    "regress CR3": lambda d: _slopes(sp.regress(OLS, d, cluster="cl", vce="CR3")),
    "regress two-way": lambda d: _slopes(sp.regress(OLS, d, cluster=["cl", "ord"])),
    "regress automatic HAC": lambda d: _slopes(sp.regress(OLS, d, vce="hac")),
    "fepois cluster": lambda d: _slopes(
        sp.fepois("cnt ~ x1 + sec", d, vcov={"CRV1": "cl"})
    ),
    "feglm probit": lambda d: _slopes(
        sp.feglm("bb ~ x1 + sec", d, family="probit", vcov="HC1")
    ),
    "wild cluster bootstrap": lambda d: [
        sp.wild_cluster_boot(
            sp.regress(OLS, d, cluster="cl"),
            d,
            cluster="cl",
            variable="x1",
            n_boot=199,
            seed=1,
        )[k]
        for k in ("beta_hat", "se_cluster", "t_stat", "p_boot")
    ],
    "suest": lambda d: _suest(d),
}


def _suest(d):
    out = sp.suest(d, [OLS, "cnt ~ x1 + sec"], cluster="cl")
    slopes = [k for k in out.params.index if "Intercept" not in k]
    assert len(slopes) == 4
    return np.r_[out.params[slopes], np.sqrt(np.diag(out.vcov.loc[slopes, slopes]))]


@pytest.mark.parametrize("name", list(INVARIANT))
def test_slopes_do_not_depend_on_the_origin(data, name):
    near = INVARIANT[name](data.assign(sec=data["sec"] - ORIGIN))
    far = INVARIANT[name](data)
    assert np.all(np.isfinite(near))
    np.testing.assert_allclose(far, near, rtol=1e-8)


def test_the_constant_moves_with_the_origin(data):
    """b0' = b0 - c b_sec, and its standard error follows."""
    near = sp.regress(OLS, data.assign(sec=data["sec"] - ORIGIN), vce="robust")
    far = sp.regress(OLS, data, vce="robust")
    b0 = near.params["Intercept"] - ORIGIN * near.params["sec"]
    assert far.params["Intercept"] == pytest.approx(b0, rel=1e-9)
    V = near.cov_params() if callable(getattr(near, "cov_params", None)) else None
    if V is not None:
        V = pd.DataFrame(np.asarray(V), index=near.params.index)
        V.columns = near.params.index
        v0 = (
            V.loc["Intercept", "Intercept"]
            - 2 * ORIGIN * V.loc["Intercept", "sec"]
            + ORIGIN**2 * V.loc["sec", "sec"]
        )
        assert far.std_errors["Intercept"] == pytest.approx(np.sqrt(v0), rel=1e-9)


def test_least_squares_check_sees_a_wrong_slope(data):
    """The check compares fits: a constant of 1e9 must not hide a slope."""
    from statspai.core._projection import is_least_squares_fit

    X = np.column_stack([np.ones(len(data)), data["x1"], data["sec"]])
    y = data["y"].to_numpy()
    b = sp.regress(OLS, data).params[["Intercept", "x1", "sec"]].to_numpy()
    assert is_least_squares_fit(X, y, b)
    assert not is_least_squares_fit(X, y, b + np.array([0.0, 0.01, 0.0]))
