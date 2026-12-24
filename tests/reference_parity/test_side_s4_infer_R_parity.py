"""Conley errors, wild bootstraps, multiple testing and the positive
correlation test vs R.

These functions were compared with Stata only. R side:
``_fixtures/_generate_side_s4_infer.R``: ``conleyreg`` 0.1.9,
``fwildclusterboot`` 0.14.3, ``wildrwolf`` 0.7.0, ``multtest``,
``NRejections``, ``mutoss``, ``GJRM``. The bootstraps and permutations are
either enumerated in full on both sides or run in R on the resamples the
function draws (``side_s4_rwolf.csv``), so nothing here is random.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = pd.read_csv(FIX / "side_s4_infer_R.csv", index_col="key")["value"]


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


def vec(key):
    n = sum(k.startswith(key + "[") for k in R.index)
    return R[[f"{key}[{i}]" for i in range(n)]].to_numpy()


def _data(name):
    return pd.read_csv(FIX / name, float_precision="round_trip")


# -------------------------------------------------------------------- Conley
# conleyreg's sphere has radius 6371.01 km, ours 6371 km: the same pairs are
# weighted alike when the cutoff is rescaled. The uniform kernel only changes
# when a pair crosses the cutoff, so it agrees as it is.
RADIUS = 6371.0 / 6371.01


@pytest.mark.parametrize("kernel, scale", [("uniform", 1.0), ("bartlett", RADIUS)])
def test_conley(kernel, scale):
    data = _data("ivreport_fx.csv")
    fit = sp.regress("y ~ x + w1 + w2 + d", data=data)
    for h in (25, 75, 150):
        got = sp.conley(fit, data, "lat", "lon", h * scale, kernel=kernel)
        close(got.params, vec(f"conley.{kernel}.{h}.b"))
        close(got.std_errors, vec(f"conley.{kernel}.{h}.se"))
        plain = sp.conley(fit, data, "lat", "lon", h, kernel=kernel)
        close(plain.std_errors, vec(f"conley.{kernel}.{h}.se"), 1e-6)


@pytest.mark.parametrize("kernel, scale", [("uniform", 1.0), ("bartlett", RADIUS)])
@pytest.mark.parametrize("lag", [0, 3])
def test_conley_panel(kernel, scale, lag):
    data = _data("ivreport_fx.csv")
    row = np.arange(len(data))
    data["id"], data["t"] = row // 10 + 1, row % 10 + 1
    for c in ("lat", "lon"):
        data[c] = data[c].to_numpy()[row // 10 * 10]
    fit = sp.regress("y ~ x + w1 + w2", data=data)
    got = sp.conley(
        fit,
        data,
        "lat",
        "lon",
        100 * scale,
        kernel=kernel,
        time="t",
        unit="id",
        lag_cutoff=lag,
    )
    close(got.std_errors, vec(f"conleyp.{kernel}.{lag}.se"))
    args = dict(kernel=kernel, time="t", unit="id", lag_cutoff=lag)
    plain = sp.conley(fit, data, "lat", "lon", 100, **args)
    close(plain.std_errors, vec(f"conleyp.{kernel}.{lag}.se"), 1e-6)


@pytest.mark.parametrize("kernel, scale", [("uniform", 1.0), ("bartlett", RADIUS)])
def test_conley_sensitivity(kernel, scale):
    data = _data("ivreport_fx.csv")
    fit = sp.regress("y ~ x + w1 + w2 + d", data=data)
    for by, rtol in ((scale, 1e-9), (1.0, 1e-6)):  # rescaled, and as it is
        tab = sp.conley_sensitivity(
            fit,
            data,
            "lat",
            "lon",
            [h * by for h in (25, 75, 150)],
            terms=list(fit.params.index),
            kernel=kernel,
            distance="haversine",
        ).table
        for h in (25, 75, 150):
            sub = tab.iloc[np.isclose(tab["cutoff_km"], h * by)]
            close(sub["estimate"], vec(f"conley.{kernel}.{h}.b"))
            close(sub["se"], vec(f"conley.{kernel}.{h}.se"), rtol)


# ----------------------------------------------------------- wild bootstraps
@pytest.mark.parametrize("h0", [0, 0.2, 0.5])
def test_subcluster_wild_bootstrap(h0):
    out = sp.subcluster_wild_bootstrap(
        _data("inference_sens_reg.csv"),
        "y",
        ["d", "x1", "x2", "s12"],
        "g6",
        subcluster="s12",
        test_var="d",
        h0=h0,
        n_boot=9999,
        weight_type="rademacher",
    )
    assert out["enumerated"] and out["n_boot"] == R[f"sub.{h0:g}.B"] == 4096
    close(out["t_stat"], R[f"sub.{h0:g}.t"])
    close(out["p_boot"], R[f"sub.{h0:g}.p"], 1e-12)


@pytest.mark.parametrize(
    "key, formula, variable, beta0",
    [
        ("over_b0", "y ~ (d1 ~ z1 + z2) + w", "d1", 0.0),
        ("over_b05", "y ~ (d1 ~ z1 + z2) + w", "d1", 0.5),
        ("just_b0", "y ~ (d1 ~ z1) + w", "d1", 0.0),
        ("nocontrol_b0", "y ~ (d1 ~ z1 + z2 + z3)", "d1", 0.0),
        ("two_d1", "y ~ (d1 + d2 ~ z1 + z2 + z3) + w", "d1", 0.0),
        ("two_d2", "y ~ (d1 + d2 ~ z1 + z2 + z3) + w", "d2", 0.0),
    ],
)
def test_iv_wild_bootstrap(key, formula, variable, beta0):
    data = _data("regcmd_wild.csv")
    fit = sp.ivreg(formula, data=data, cluster="cl")
    out = sp.iv_wild_bootstrap(
        fit, data, "cl", variable, n_boot=9999, beta0=beta0, ci_range=0.0
    )
    t, count = vec(f"wre.{key}")
    assert out["enumerated"] and out["n_boot"] == 4096
    close(out["t_stat"], t)
    close(out["p_boot"] * 4096, count, 1e-12)


@pytest.mark.parametrize(
    "key, formula, variable",
    [
        ("over", "y ~ (d1 ~ z1 + z2) + w", "d1"),
        ("two_d1", "y ~ (d1 + d2 ~ z1 + z2 + z3) + w", "d1"),
        ("two_d2", "y ~ (d1 + d2 ~ z1 + z2 + z3) + w", "d2"),
    ],
)
def test_iv_wild_bootstrap_confidence_set(key, formula, variable):
    """Every end of the set of null values with p > .05 (two pieces for
    ``two_d1``). Our bisection stops at 1e-7 standard errors."""
    data = _data("regcmd_wild.csv")
    fit = sp.ivreg(formula, data=data, cluster="cl")
    out = sp.iv_wild_bootstrap(fit, data, "cl", variable, n_boot=9999)
    ref = vec(f"wre.set.{key}")
    assert len(out["ci_set"]) == len(ref) / 2 == 1 + (key == "two_d1")
    close(np.ravel(out["ci_set"]), ref, rtol=0, atol=1e-7 * out["se_cluster"])


# ---------------------------------------------------------- multiple testing
@pytest.mark.parametrize("tag, cluster", [("r", None), ("c", "g")])
def test_romano_wolf(tag, cluster):
    args = dict(
        data=_data("side_s4_rwolf.csv"),
        y=["y1", "y2", "y3"],
        x="d",
        controls=["x"],
        cluster=cluster,
        n_boot=199,
        seed=5,
    )
    fit = sp.romano_wolf(**args, plus_one=True)
    close(fit.table["coef"], vec(f"rw.{tag}.b"))
    close(fit.table["se"], vec(f"rw.{tag}.se"))
    close(fit.table["p_rw"], vec(f"rw.{tag}.p"), 1e-12)
    # the default is the share c / B, wildrwolf's (c + 1) / (B + 1)
    share = sp.romano_wolf(**args).table["p_rw"]
    close((share * 199 + 1) / 200, fit.table["p_rw"], 1e-12)
    with pytest.raises(sp.MethodIncompatibility):
        sp.romano_wolf(**args, plus_one="yes")


@pytest.mark.parametrize("key, robust", [("wy", False), ("wyr", True)])
def test_westfall_young(key, robust):
    data = _data("side_s4_rwolf.csv").iloc[:12].copy()
    data["D"] = np.tile([0, 1], 6)
    data["y1"] += 3 * data["D"]
    data["y2"] += 2 * data["D"]
    out = sp.westfall_young(
        data,
        y=["y1", "y2", "y3"],
        treat="D",
        covariates=["x"] if robust else None,
        robust=robust,
    )
    assert out.attrs["exact"] and out.attrs["n_perms"] == 924
    close(out["t"], vec(f"{key}.t"))
    close(out["p_wy"], vec(f"{key}.adj"), 1e-12)
    if not robust:
        close(out["p_perm"], vec(f"{key}.raw"), 1e-12)


@pytest.mark.parametrize("case", ["five", "boundary", "ties", "anderson_like"])
def test_sharpened_qvalues(case):
    data = _data("sharpened_qvalues_input.csv")
    p = data.loc[data["case"] == case, "pval"].to_numpy()
    # the default rounds to single precision as Anderson's do-file does; the
    # case "boundary" sits on a grid point (0.200 there, 0.201 in double)
    grid = np.ceil(np.round(sp.sharpened_qvalues(p, exact=True) * 1000, 9)) / 1000
    q = sp.sharpened_qvalues(p)
    close(q, vec(f"bky.{case}"), 0, 0.0010001 if case == "boundary" else 1e-12)
    close(grid, vec(f"bky.{case}"), 0, 0.0010001 if case == "boundary" else 1e-12)
    # bisection on the level in R stops at 2**-45
    close(sp.sharpened_qvalues(p, exact=True), vec(f"bkyx.{case}"), 1e-10, 1e-12)


# ------------------------------------------------- positive correlation test
@pytest.mark.parametrize("key", ["same", "seemingly"])
def test_positive_correlation_biprobit(key):
    claim = {} if key == "same" else {"claim_covariates": ["x1", "x3"]}
    fit = sp.positive_correlation_test(
        _data("positive_correlation_test_data.csv"),
        "cover",
        "claim",
        covariates=["x1", "x2"],
        **claim,
    )
    close(fit.detail["ll_biprobit"], R[f"bp.{key}.ll"], 1e-12)
    close(fit.statistic, R[f"bp.{key}.lr"], 1e-9)
    # gjrm maximises its approximation of the likelihood
    close(fit.estimate, R[f"bp.{key}.rho"], 1e-6)
    close(fit.detail["athrho_se"], R[f"bp.{key}.se"], 1e-6)
    close(list(fit.detail["params"].values())[:6], vec(f"bp.{key}.b")[:6], 1e-6)


def test_positive_correlation_residuals():
    data = _data("positive_correlation_test_data.csv")
    args = dict(covariates=["x1", "x2"], method="residuals")
    fit = sp.positive_correlation_test(data, "cover", "claim", **args)
    close(fit.statistic, R["res.W"], 1e-9)
    close(fit.estimate, R["res.r"], 1e-9)
    fit = sp.positive_correlation_test(data, "cover", "claim", cluster="g", **args)
    close(fit.statistic, R["res.Wcl"], 1e-9)


def test_the_cluster_may_be_a_regressor():
    """``y ~ d + x1 + x2 + s12`` clustered on ``s12`` used to stop with
    "Singular matrix": the column was selected twice."""
    data = _data("inference_sens_reg.csv")
    copy = data.assign(cl=data["s12"])
    x = ["d", "x1", "x2", "s12"]
    kw = dict(test_var="d", n_boot=9999)
    same = sp.wild_cluster_bootstrap(data, "y", x, "s12", **kw)
    apart = sp.wild_cluster_bootstrap(copy, "y", x, "cl", **kw)
    assert same["p_boot"] == apart["p_boot"] and same["t_stat"] == apart["t_stat"]
