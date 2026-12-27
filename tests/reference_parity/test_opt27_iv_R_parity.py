"""Option values of the IV, principal-stratification and proximal tools vs R.

Generator: ``_fixtures/_generate_opt27_iv.R``. The data (369 rows, 23 firms
with gaps, missing values, ties) are committed and read by both sides.

* ``sp.iv.iv_diag``: ``ivDiag::ltz`` with and without fixed effects and
  clusters, and HC0 / HC1 / classical variances from ``sandwich``. The ltz
  numbers are printed by ``ivDiag`` at ``prec=15``.
* ``sp.iv`` / ``sp.ivreg``: ``estimatr::iv_robust`` classical and HC0 to HC3,
  with and without weights; ``clubSandwich`` CR1S / CR2 / CR3.
* ``sp.local_iv(x=, u_grid=)``, ``sp.principal_strat(method=
  'principal_score')`` and ``sp.fortified_pci(by_arm='both')``: no package has
  the quantity; R fits the pieces with ``glm`` / ``lm`` / ``nleqslv`` and the
  definition is written out there ("composed").
* ``sp.shift_share_political_panel``: ``fixest::feols`` without small-sample
  factors, for every fixed-effect / cluster / covariate combination.

All quantities are closed forms or converged optima. The tolerance is 1e-9;
it is 1e-7 where one side differentiates numerically (``numDeriv``, ``geex``).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_iv_R.json").read_text(encoding="utf-8"))
FORMULA = "y ~ (d ~ z1 + z2) + x1 + x2"


def close(got, want, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(got, float).ravel(),
        np.asarray(want, float).ravel(),
        rtol=rtol,
        atol=atol,
    )


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(FX / "opt27_iv_data.csv")


# ---------------------------------------------------------------- iv_diag
@pytest.mark.parametrize(
    "key, kw",
    [
        ("none", {}),
        ("cl", {"cluster": "firm"}),
        ("fe", {"absorb": "firm"}),
        ("fe_cl", {"absorb": "firm", "cluster": "firm"}),
    ],
)
def test_iv_diag_ltz_matches_ivdiag(raw, key, kw):
    """Through 1.66.0 the interval ignored ``vcov``, ``cluster`` and
    ``absorb``: a classical 2SLS without the fixed effects stood behind it."""
    out = sp.iv.iv_diag(
        raw.dropna(),
        "y",
        "d",
        "z1",
        ["x1", "x2"],
        n_boot=0,
        ltz_gamma_sd=0.1,
        vcov="HC1",
        **kw,
    )
    ref = R["ltz"][key]
    close([out.beta_2sls, out.se_2sls], ref["iv"][:2])
    close(out.ltz_ci, ref["ltz"][3:5])


def test_iv_diag_ltz_tipping_point_zeroes_the_estimate(raw):
    """The quoted size of gamma, put into the outcome equation, moves the 2SLS
    estimate to zero; rescaling the instrument rescales it."""
    d = raw.dropna()
    kw = dict(n_boot=0, ltz_gamma_sd=0.1)

    def tip(data):
        text = sp.iv.iv_diag(data, "y", "d", "z1", ["x1", "x2"], **kw).ltz_warning
        return float(text.split("|γ| = ")[1].split()[0])

    gamma = tip(d)
    moved = d.assign(y=d.y - gamma * d.z1)
    # four printed decimals of gamma, times a loading of about 2
    b = sp.ivreg("y ~ (d ~ z1) + x1 + x2", moved).params["d"]
    assert b == pytest.approx(0.0, abs=5e-4)
    assert tip(d.assign(z1=d.z1 / 10)) == pytest.approx(10 * gamma, abs=1e-3)


@pytest.mark.parametrize(
    "vcov, key", [("HC0", "HC0"), ("HC1", "HC1"), ("classic", "const")]
)
def test_iv_diag_variances_match_sandwich(raw, vcov, key):
    out = sp.iv.iv_diag(
        raw.dropna(), "y", "d", ["z1", "z2"], ["x1", "x2"], n_boot=0, vcov=vcov
    )
    close([out.beta_2sls, out.se_2sls], [R["hc"]["b"], R["hc"][key]])


# ----------------------------------------------------------- iv and ivreg
@pytest.mark.parametrize("function", ["iv", "ivreg"])
@pytest.mark.parametrize("key", list(R["robust"]))
def test_iv_variances_match_iv_robust(raw, function, key):
    """The leverages of HC2 / HC3 are those of the projected regressors."""
    weights, kind = key.split("|")
    ref = R["robust"][key]
    out = getattr(sp, function)(
        FORMULA,
        raw.dropna(),
        robust="nonrobust" if kind == "classical" else kind.lower(),
        **({"weights": "w"} if weights == "w" else {}),
    )
    names = ["Intercept", "d", "x1", "x2"]
    close(out.params[names], ref["b"])
    close(out.std_errors[names], ref["se"])
    # p-values down to 1e-30 multiply the 1e-15 of t by up to t^2
    close(out.pvalues[names], ref["p"], 1e-9)
    ci = out.conf_int().loc[names]
    close(ci.iloc[:, 0], ref["lo"])
    close(ci.iloc[:, 1], ref["hi"])


@pytest.mark.parametrize("kind", ["CR1S", "CR2", "CR3"])
def test_ivreg_clustered_covariances_match_clubsandwich(raw, kind):
    names = ["Intercept", "d", "x1", "x2"]
    vce = {"CR1S": "cluster", "CR2": "cr2", "CR3": "cr3"}[kind]
    out = sp.ivreg(FORMULA, raw, robust=vce, cluster="firm")
    close(out.params[names], R["cr"]["coef"])
    close(out.std_errors[names], R["cr"][kind])


def test_ivreg_weighted_clusters_match_clubsandwich(raw):
    names = ["Intercept", "d", "x1", "x2"]
    out = sp.ivreg(FORMULA, raw, weights="w", cluster="firm")
    close(out.params[names], R["cr"]["wcoef"])
    close(out.std_errors[names], R["cr"]["wCR1S"])


# --------------------------------------------------------------- local_iv
def test_local_iv_at_covariate_values():
    ref = R["mte"]
    out = sp.local_iv(
        pd.read_csv(FX / "local_iv_mte.csv"),
        "y",
        "d",
        "z",
        ["x", "w"],
        x=dict(zip(["x", "w"], ref["x"])),
        u_grid=ref["u"],
    )
    close(out.mte["mte"], ref["mte"], 1e-7)
    close(out.mte["se"], ref["se"], 1e-7)
    close(out.effects.loc["ATE", ["estimate", "se"]], [ref["ate"], ref["ate_se"]], 1e-7)
    # the two-stage scores summed over 40 clusters
    out = sp.local_iv(
        pd.read_csv(FX / "local_iv_mte.csv"),
        "y",
        "d",
        "z",
        ["x", "w"],
        x=dict(zip(["x", "w"], ref["x"])),
        u_grid=ref["u"],
        vce="cluster",
        cluster="g",
    )
    close(out.mte["se"], ref["se_cl"], 1e-7)
    close(out.effects.loc["ATE", "se"], ref["ate_se_cl"], 1e-7)


# -------------------------------------------------- political shift-share
@pytest.mark.parametrize("key", list(R["panel"]))
def test_shift_share_political_panel(key):
    data, fe, covariate, cluster = key.split("|")
    shares = pd.read_csv(FX / "synth_rest_ss_shares.csv").set_index("unit")
    shocks = pd.read_csv(FX / "synth_rest_ss_shocks.csv").set_index("time")
    name = "synth_rest_ss_panel" + ("" if data == "pan" else "_unbal")
    panel = pd.read_csv(FX / f"{name}.csv")
    if data == "late":
        panel = panel[panel["time"] >= 3]
    out = sp.shift_share_political_panel(
        panel,
        unit="unit",
        time="time",
        outcome="y",
        endog="x",
        shares=shares,
        shocks=shocks,
        covariates=None if covariate == "1" else [covariate],
        cluster=cluster,
        fe=fe,
    )
    close([out.estimate, out.se], R["panel"][key])


def test_political_panel_two_way_covariance_with_a_negative_eigenvalue():
    """Three periods. Through 1.66.0 the raw difference was reported, and a
    negative variance as a standard error of 0. ``fixest`` sets the negative
    eigenvalues to zero (its numbers are the ``late`` cells above)."""
    panel = pd.read_csv(FX / "synth_rest_ss_panel_unbal.csv")
    kw = dict(
        unit="unit",
        time="time",
        outcome="y",
        endog="x",
        shares=pd.read_csv(FX / "synth_rest_ss_shares.csv").set_index("unit"),
        shocks=pd.read_csv(FX / "synth_rest_ss_shocks.csv").set_index("time"),
        cluster="twoway",
    )
    with pytest.warns(RuntimeWarning, match="negative eigenvalue"):
        out = sp.shift_share_political_panel(
            panel[panel["time"] >= 3], covariates=["w1"], fe="time", **kw
        )
    assert out.diagnostics["n_negative_eigenvalues"] == 1
    close(out.se, R["panel"]["late|time|w1|twoway"][1])
    # one coefficient with a negative variance: nothing is left to report
    from statspai.bartik.political import _two_way_psd

    with pytest.warns(RuntimeWarning, match="NaN"):
        fixed, count = _two_way_psd(np.array([[-0.2]]))
    assert np.isnan(fixed).all() and count == 1
    whole = sp.shift_share_political_panel(panel, fe="unit", **kw)
    assert whole.diagnostics["n_negative_eigenvalues"] == 0


# -------------------------------------------------------- principal_strat
@pytest.mark.parametrize("strata", ["s", "s1"])
def test_principal_score_weighting(raw, strata):
    """``s1`` has one-sided noncompliance: no always-takers."""
    ref = R["pscore"][strata]
    out = sp.principal_strat(
        raw, "y", "t", strata, ["x1", "x2"], method="principal_score", n_boot=0
    )
    est = out.effects.set_index("stratum")["estimate"]
    close(est[["Complier PCE", "Never-taker PCE"]], [ref["complier"], ref["never"]])
    if strata == "s":
        close(est["Always-taker PCE"], ref["always"])
    else:
        assert np.isnan(est["Always-taker PCE"])
    close(list(out.strata_proportions.values()), ref["shares"])


# ---------------------------------------------------------- fortified_pci
def test_fortified_pci_with_both_bridges_by_arm():
    ref = R["fortified"]
    out = sp.fortified_pci(
        pd.read_csv(FX / "dec20b_proximal_fortified.csv"),
        "y",
        "d",
        ["z1", "z2"],
        ["w"],
        covariates=["x"],
        gamma=1,
        by_arm="both",
    )
    rows = out.detail.set_index("estimator")
    for ours, theirs in (("fPMR", "pdr"), ("fPOR", "por"), ("fPIPW", "pipw")):
        close(rows.loc[ours, "estimate"], ref[theirs])
        close(rows.loc[ours, "se"], ref[f"{theirs}_se"], 1e-7)
