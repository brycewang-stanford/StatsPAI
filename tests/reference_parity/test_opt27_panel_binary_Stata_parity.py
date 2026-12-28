"""``panel_logit`` / ``panel_probit`` on untidy rows against Stata 18.

Every ninth outcome is missing, a regressor has holes, units have 2 to 11 rows
and one regressor is another in other units.  ``xtlogit``, ``xtprobit``,
``xtgls`` and ``xtreg, fe`` run in
``_fixtures/_generate_opt27_panel_binary.do``; the unit means of the
correlated random-effects model are composed there with ``egen``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(
    FX / "opt27_panel_binary_Stata.csv", skipinitialspace=True, na_values="."
)
X = ["x", "z"]
FIT = {"logit": sp.panel_logit, "probit": sp.panel_probit}


@pytest.fixture(scope="module")
def d():
    d = pd.read_csv(FX / "opt27_me.csv")
    d.loc[d.index % 9 == 0, ["ybi", "yli"]] = np.nan
    return d.assign(t=d.groupby("id").cumcount())


def _ref(key):
    ref = REF[REF["key"] == key]
    assert len(ref)
    return ref.set_index(ref["coef"].str.replace("ybi:", ""))


def _check(fit, ref, names, rtol):
    ours = [
        {"m_x": "x_mean", "m_z": "z_mean", "_cons": "_cons"}.get(n, n) for n in names
    ]
    np.testing.assert_allclose(fit.params[ours], ref.loc[names, "b"], rtol=rtol)
    np.testing.assert_allclose(fit.std_errors[ours], ref.loc[names, "se"], rtol=rtol)


@pytest.mark.parametrize("key", ["re", "re_robust", "re_cluster", "cre"])
@pytest.mark.parametrize("link", ["logit", "probit"])
def test_random_effects(d, link, key):
    """The unit means of the CRE model are those of the rows that are used.

    Until 2026-12 they took in the rows a missing outcome removes.
    """
    how = {
        "re": {},
        "re_robust": dict(robust="robust"),
        "re_cluster": dict(cluster="state"),
        "cre": dict(method="cre"),
    }[key]
    how = {"method": "re", **how}
    fit = FIT[link](d, "ybi", X, id="id", time="t", **how)
    ref = _ref(f"{link}_{key}")
    names = X + (["m_x", "m_z"] if key == "cre" else []) + ["_cons"]
    # both sides stop their Newton steps below 1e-9 of a standard error
    _check(fit, ref, names, 1e-6)
    assert fit.model_info["log_likelihood"] == pytest.approx(
        ref.loc["ll", "b"], rel=1e-10
    )
    assert fit.data_info["n_obs"] == ref.loc["ll", "se"]


@pytest.mark.parametrize("case", ["logit_fe", "logit_re", "probit_re"])
def test_a_collinear_regressor_is_omitted(d, case):
    """x2 = 2 x - 3: it came back with standard errors of 1e5 or missing."""
    link, method = case.split("_")
    with pytest.warns(UserWarning, match="x2 omitted because of collinearity"):
        fit = FIT[link](d, "ybi", X + ["x2"], id="id", time="t", method=method)
    ref = _ref(case)
    assert ref.loc["o.x2", "se"] == 0  # omitted by Stata too
    names = X + ([] if method == "fe" else ["_cons"])
    assert list(fit.params.index) == names
    _check(fit, ref, names, 1e-6)


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_the_iteration_settings_do_not_move_the_optimum(d, link):
    how = dict(id="id", time="t", method="re")
    fit = FIT[link](d, "ybi", X, **how)
    for other in (dict(maxiter=1000), dict(tol=1e-5), dict(tol=1e-11)):
        again = FIT[link](d, "ybi", X, **how, **other)
        # a Newton step is quadratic: a gradient of 1e-5 leaves 1e-7 of an SE
        assert np.all(abs(again.params - fit.params) < 1e-6 * fit.std_errors)
        np.testing.assert_allclose(again.std_errors, fit.std_errors, rtol=1e-6)


GLS = {
    "gls_het": dict(panels="heteroskedastic"),
    "gls_ar1": dict(panels="iid", corr="ar1"),
    "gls_psar1": dict(panels="heteroskedastic", corr="psar1"),
}


@pytest.mark.parametrize("key", list(GLS))
@pytest.mark.filterwarnings("ignore:panel_fgls. (the time|estimated)")
def test_panel_fgls_on_untidy_rows(d, key):
    """A collinear regressor is omitted, and with AR(1) errors so is unit 105,

    seen once: its rho of zero entered the common one.
    """
    d = d.sort_values(["id", "t"])
    with pytest.warns(UserWarning, match="x2 omitted because of collinearity"):
        fit = sp.panel_fgls(d, "yli", X + ["x2"], id="id", time="t", **GLS[key])
    assert fit.data_info["n_obs"] == _ref(key).loc["ll", "se"]
    _check(fit, _ref(key), X + ["_cons"], 1e-10)


def test_mundlak_slopes_are_the_within_estimates(d):
    """Random effects with the unit means gives the fixed-effects slopes.

    An identity (Mundlak 1978), and one that held only without missing rows:
    the means were taken over rows the regression did not use.
    """
    ref = _ref("within")
    how = dict(entity="id", time="t")
    with pytest.warns(UserWarning, match="x2.*omitted because of collinearity"):
        fit = sp.panel(d, "yli ~ x + z + x2", method="mundlak", **how)
    np.testing.assert_allclose(fit.params[X], ref.loc[X, "b"], rtol=1e-9)
    # Chamberlain's projection takes the units complete in every period;
    # these data have none in all of them
    d = d[d["t"].isin(sorted(d["t"].unique())[:3])]
    chamberlain = sp.panel(d, "yli ~ x + z", method="chamberlain", balance=True, **how)
    used = d.dropna(subset=["yli", "x", "z"])
    used = used[used.groupby("id")["t"].transform("nunique") == used["t"].nunique()]
    within = sp.panel(used, "yli ~ x + z", method="fe", **how)
    np.testing.assert_allclose(chamberlain.params[X], within.params[X], rtol=1e-9)
