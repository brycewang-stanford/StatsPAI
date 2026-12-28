"""Two-way clustering when the variance of the only coefficient is negative.

``V_a + V_b - V_ab`` can fall below zero. In a larger model the negative
eigenvalues are set to zero (Cameron, Gelbach and Miller 2011) and a positive
variance usually remains. With one coefficient nothing remains: Stata's
``regress``, ``reghdfe``, ``ivreghdfe``, ``ppmlhdfe`` and ``boottest`` report no
p-value, R's ``sandwich`` returns the negative number and ``fixest`` replaces it
by 1e-16, a standard error of 1e-8. Through 1.67.0 StatsPAI printed a standard
error of 0 with p = 0 (``sp.hdfe_ols``: t = 0, p = 1). It is NaN now.

``twoway_negative_variance.csv`` holds three samples (8 x 6 clusters, 6 rows a
cell); each estimator has a negative variance in one of them at least and a
positive one in another. ``_generate_twoway_negative_variance.do`` / ``.R``
record what the programs give.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(_FIX / "twoway_negative_variance.csv")
STATA = pd.read_csv(_FIX / "twoway_negative_variance_Stata.csv")
R = pd.read_csv(_FIX / "twoway_negative_variance_R.csv")
TWO = ["g", "t"]
CRV = {"CRV1": "g+t"}
MESSAGE = "multiway clustered variance"

FITS: Dict[str, Callable[[pd.DataFrame], Any]] = {
    "regress": lambda d: sp.regress("y ~ x - 1", d, cluster=TWO, cluster_df="per_term"),
    "reghdfe": lambda d: sp.hdfe_ols("y ~ x | g", d, cluster=TWO),
    "ivreghdfe": lambda d: sp.iv("y ~ (x ~ z)", d, absorb="g", cluster=TWO),
    "feols": lambda d: sp.feols("y ~ x | g", d, vcov=CRV),
    "feols_iv": lambda d: sp.feols("y ~ 1 | g | x ~ z", d, vcov=CRV),
    "fepois": lambda d: sp.fepois("c ~ x | g", d, vcov=CRV),
}


def _case(name: str) -> pd.DataFrame:
    return DATA[DATA["case"] == name].reset_index(drop=True)


def _row(table: pd.DataFrame, cmd: str, case: str) -> pd.Series:
    return table[(table["cmd"] == cmd) & (table["case"] == case)].iloc[0]


def _numbers(fit: Any) -> Tuple[float, float, float, float]:
    x = fit.params.index.get_loc("x")
    lo = getattr(fit, "conf_int_lower", None)
    if lo is None:
        lo = fit.conf_int()["lower"] if "lower" in fit.conf_int() else None
    ends = fit.conf_int().loc["x"].iloc[0] if lo is None else np.asarray(lo)[x]
    t = np.asarray(fit.tvalues, dtype=float)[x]
    p = np.asarray(fit.pvalues, dtype=float)[x]
    return float(fit.std_errors["x"]), float(t), float(p), float(ends)


def _poisson_se(d: pd.DataFrame) -> float:
    """fixest's two-way SE of ``c ~ x | g``, by Newton on the dummies."""
    X = np.column_stack([d["x"], pd.get_dummies(d["g"]).to_numpy(float)])
    y = d["c"].to_numpy(float)
    b = np.zeros(X.shape[1])
    for _ in range(50):
        mu = np.exp(X @ b)
        b += np.linalg.solve((X * mu[:, None]).T @ X, X.T @ (y - mu))
    mu = np.exp(X @ b)
    score = (X * (y - mu)[:, None]) @ np.linalg.inv((X * mu[:, None]).T @ X)[:, 0]
    terms = [
        float((pd.Series(score).groupby([d[k] for k in keys]).sum() ** 2).sum())
        for keys in (["g"], ["t"], ["g", "t"])
    ]
    n = len(d)
    return float(np.sqrt((terms[0] + terms[1] - terms[2]) * 6 / 5 * (n - 1) / (n - 2)))


@pytest.mark.parametrize("case", ["a", "b", "c"])
@pytest.mark.parametrize("cmd", ["regress", "reghdfe", "ivreghdfe"])
def test_missing_in_stata_is_nan_here_and_the_rest_agrees(cmd: str, case: str) -> None:
    ref = _row(STATA, cmd, case)
    if np.isnan(ref["p"]):
        with pytest.warns(RuntimeWarning, match=MESSAGE):
            fit = FITS[cmd](_case(case))
        assert np.isnan(_numbers(fit)).all()
    else:
        fit = FITS[cmd](_case(case))
        se, _, p, _ = _numbers(fit)
        np.testing.assert_allclose(se, ref["se"], rtol=1e-9)
        np.testing.assert_allclose(p, ref["p"], rtol=1e-7)
    np.testing.assert_allclose(fit.params["x"], ref["b"], rtol=1e-9)


@pytest.mark.parametrize("case", ["a", "b", "c"])
@pytest.mark.parametrize("cmd", ["feols", "feols_iv", "fepois"])
def test_the_floor_of_fixest_is_nan_here_and_the_rest_agrees(
    cmd: str, case: str
) -> None:
    ref = _row(R, cmd, case)
    if ref["se"] == 1e-8:  # sqrt of the floor fixest puts on an eigenvalue
        with pytest.warns(RuntimeWarning, match="sp.wild_cluster_boot"):
            fit = FITS[cmd](_case(case))
        assert np.isnan(_numbers(fit)).all()
        assert fit.diagnostics["Multiway VCOV negative eigenvalues"] == 1
    else:
        fit = FITS[cmd](_case(case))
        want = ref["se"]
        if (cmd, case) == ("fepois", "a"):
            # The three terms cancel to 7% of the largest and fixest's own
            # number is off by 1.06e-6: the exact one is computed below.
            want = _poisson_se(_case(case))
            np.testing.assert_allclose(ref["se"], want, rtol=2e-6)
        np.testing.assert_allclose(fit.std_errors["x"], want, rtol=1e-8)
    np.testing.assert_allclose(fit.params["x"], ref["b"], rtol=1e-6)


def test_each_program_covers_both_outcomes() -> None:
    """The two tests above are not passed by the NaN branch alone."""
    for table, cmds in ((STATA, ["regress", "reghdfe", "ivreghdfe"]), (R, ["feols"])):
        for cmd in cmds:
            t = table[table["cmd"] == cmd]
            lost = t["p"].isna() if "p" in t else t["se"] == 1e-8
            assert 0 < int(lost.sum()) < 3, cmd


def test_the_raw_variance_is_still_available() -> None:
    d = _case("a")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iv = sp.iv("y ~ (x ~ z)", d, absorb="g", cluster=TWO, psd_correct=False)
    ref = _row(STATA, "ivreghdfe", "a")["v"]
    assert ref < 0
    np.testing.assert_allclose(iv.data_info["var_cov"][0, 0], ref, rtol=1e-9)
    X = d[["x"]].to_numpy()
    e = d["y"].to_numpy() - X[:, 0] * (X[:, 0] @ d["y"]) / (X[:, 0] @ X[:, 0])
    raw = sp.multiway_cluster_vcov(X, e, [d["g"], d["t"]], psd_correct=False)
    np.testing.assert_allclose(raw[0, 0], _row(R, "sandwich", "a")["v"], rtol=1e-9)
    with pytest.warns(RuntimeWarning, match=MESSAGE):
        assert np.isnan(sp.multiway_cluster_vcov(X, e, [d["g"], d["t"]])[0, 0])
    with pytest.warns(RuntimeWarning, match=MESSAGE):
        assert np.isnan(sp.cluster_robust_se(X, e, [d["g"], d["t"]])[0])


def test_wild_bootstrap_without_a_t_statistic_has_no_p_value() -> None:
    """boottest: "Test statistic could not be computed", r(p) missing.

    No draw exceeds a NaN, so the p-value used to come out as 0.
    """
    d = _case("a")
    assert np.isnan(_row(STATA, "boottest", "a")["p"])
    fit = sp.regress("y ~ x - 1", d)
    kw: Dict[str, Any] = dict(variable="x", bootcluster="g", n_boot=999, seed=1)
    with pytest.warns(RuntimeWarning, match="no t statistic"):
        out = sp.wild_cluster_boot(fit, d, cluster=TWO, **kw)
    assert np.isnan([out["p_boot"], out["t_stat"], out["se_cluster"]]).all()
    # sample c has a variance; the 2^8 sign vectors are enumerated by both
    d = _case("c")
    out = sp.wild_cluster_boot(sp.regress("y ~ x - 1", d), d, cluster=TWO, **kw)
    np.testing.assert_allclose(
        out["p_boot"], _row(STATA, "boottest", "c")["p"], rtol=1e-12
    )


@pytest.mark.parametrize(
    "fit",
    [
        lambda d: sp.iv("y ~ (x ~ z)", d, absorb="g", cluster=TWO),
        lambda d: sp.iv("y ~ (x ~ z)", d, absorb="g", cluster=TWO, method="liml"),
        lambda d: sp.iv("y ~ (x ~ z)", d, absorb="g", cluster=TWO, method="jive"),
        lambda d: sp.ivreg("y ~ (x ~ z)", d, absorb="g", cluster=TWO),
        lambda d: sp.regress("y ~ x - 1", d, cluster=TWO),
        lambda d: sp.twoway_cluster(sp.regress("y ~ x - 1", d), d, "g", "t"),
        lambda d: sp.feols("y ~ x - 1", d, vcov=CRV),
        lambda d: sp.feglm("b ~ x | g", d, family="logit", vcov=CRV),
    ],
    ids=["iv", "liml", "jive", "ivreg", "regress", "twoway", "feols", "logit"],
)
def test_no_estimator_prints_zero(fit: Callable[[pd.DataFrame], Any]) -> None:
    with pytest.warns(RuntimeWarning, match=MESSAGE):
        out = fit(_case("a"))
    assert np.isfinite(out.params["x"])
    assert np.isnan(_numbers(out)).all()


def test_ppmlhdfe_and_panel_say_why() -> None:
    with pytest.warns(RuntimeWarning, match="ppmlhdfe: the multiway clustered"):
        fit = sp.ppmlhdfe("c ~ x | g", _case("b"), cluster=TWO)
    assert np.isnan(_row(STATA, "ppmlhdfe", "b")["p"])
    assert np.isnan([fit.std_errors["x"], fit.pvalues["x"]]).all()
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"i": np.repeat(np.arange(6), 6), "t": np.tile(np.arange(6), 6)})
    d["x"] = rng.normal(size=36) * rng.exponential(size=36)
    d["y"] = rng.normal(size=36) * rng.exponential(size=36)
    for cluster in ("twoway", ["i", "t"]):
        with pytest.warns(RuntimeWarning, match="panel: the multiway clustered"):
            fit = sp.panel(d, "y ~ x", entity="i", time="t", cluster=cluster)
        assert np.isnan(_numbers(fit)).all()


def test_kleibergen_paap_wald_is_not_negative() -> None:
    """Sample c: the first-stage variance is negative (ivreg2 prints F = 0)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.iv("y ~ (x ~ z)", _case("c"), absorb="g", cluster=TWO)
    assert np.isnan(fit.diagnostics["KP rk Wald F"])
    assert np.isnan(fit.diagnostics["First-stage F (x)"])


def test_several_coefficients_keep_the_projection() -> None:
    """Unchanged: ``U max(L, 0) U'`` of the raw matrix, positive variances."""
    d = _case("a")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        args = ("y ~ (x ~ z) + b", d)
        raw = sp.iv(*args, absorb="g", cluster=TWO, psd_correct=False)
        fits = [sp.iv(*args, absorb="g", cluster=TWO)]
    V = np.asarray(raw.data_info["var_cov"])
    vals, vecs = np.linalg.eigh(V)
    assert vals[0] < 0 < vals[1]
    want = (vecs * np.maximum(vals, 0)) @ vecs.T
    with pytest.warns(RuntimeWarning, match="set to zero"):
        fits.append(sp.feols("y ~ b | g | x ~ z", d, vcov=CRV))
    np.testing.assert_allclose(fits[0].data_info["var_cov"], want, rtol=1e-9)
    for fit in fits:
        assert (fit.std_errors > 0).all()
        assert np.isfinite(fit.pvalues).all()


def test_psd_adjust_marks_only_what_is_lost() -> None:
    from statspai.inference.jackknife import psd_adjust

    fixed, n = psd_adjust(np.diag([-1.0, 4.0]))
    assert n == 1 and fixed[1, 1] == pytest.approx(4.0)
    assert np.isnan(fixed[0]).all() and np.isnan(fixed[1, 0])
    fixed, n = psd_adjust(-np.eye(2))
    assert n == 2 and np.isnan(fixed).all()
    # rounding below zero stays what it was
    tiny = np.diag([-1e-30, 4.0])
    fixed, n = psd_adjust(tiny)
    assert n == 0 and fixed is tiny


MODELS = {
    1: "x - 1",
    2: "x",
    3: "x + b",
    4: "x + b - 1",
    5: "x + b + z + x2",
    6: "x + b + z + x2 + z2",
    7: "x + b + z + x2 + z2 + x3",
    8: "x + b",
}


@pytest.mark.parametrize("case", ["a", "b", "c"])
@pytest.mark.parametrize("model", sorted(MODELS))
def test_overall_f_is_that_of_the_two_way_covariance(model: int, case: str) -> None:
    """``e(F)`` of ``regress, vce(cluster g t)``, missing where Stata's is.

    Through 1.67.0 it was the F of the fit clustered on the first variable.
    ``_generate_twoway_overall_f.do``.
    """
    table = pd.read_csv(_FIX / "twoway_overall_f_Stata.csv")
    ref = table[(table["case"] == case) & (table["model"] == model)].iloc[0]
    d = _case(case).assign(
        x2=lambda q: q.x * q.b,
        z2=lambda q: q.z * q.b,
        x3=lambda q: q.x**2,
        w=lambda q: 1 + q.x**2,
    )
    kw: Dict[str, Any] = {"weights": "w"} if model == 8 else {}
    formula = f"y ~ {MODELS[model]}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = [
            sp.regress(formula, d, cluster=TWO, cluster_df="per_term", **kw),
            sp.twoway_cluster(sp.regress(formula, d, **kw), d, "g", "t"),
        ]
        smallest = sp.regress(formula, d, cluster=TWO, **kw)
    for fit in fits:
        got = [fit.diagnostics[k] for k in ("F-statistic", "Prob (F-statistic)")]
        np.testing.assert_allclose(got, ref[["F", "p"]].astype(float), rtol=1e-8)
    if model == 2:  # one slope: F is t squared, with either cluster_df
        np.testing.assert_allclose(
            smallest.diagnostics["F-statistic"], smallest.tvalues["x"] ** 2, rtol=1e-9
        )


def test_no_silent_nan_for_the_same_reason() -> None:
    """First-stage F, the fast engine and ``iv_twoway_vcov`` say why too."""
    from statspai.inference.iv_wild import iv_twoway_vcov

    for backend in ("native", "pyfixest"):
        with pytest.warns(RuntimeWarning, match="first stage of 'x'"):
            fit = sp.feols("y ~ 1 | g | x ~ z", _case("b"), vcov=CRV, backend=backend)
        assert np.isnan(fit.diagnostics["First-stage F (x)"])
        assert fit.std_errors["x"] > 0
    calls = {
        "sp.fast.feols": lambda: sp.fast.feols(
            "y ~ x | g", _case("a"), vcov="cr1", cluster=TWO
        ),
        "sp.fast.fepois": lambda: sp.fast.fepois(
            "c ~ x | g", _case("b"), vcov="cr1", cluster=TWO
        ),
    }
    for who, call in calls.items():
        with pytest.warns(RuntimeWarning, match=f"{who}: the multiway"):
            fast = call()
        with warnings.catch_warnings():  # numpy's "invalid value in sqrt"
            warnings.simplefilter("error")
            assert fast.tidy().loc["x", ["Std. Error"]].isna().all()
            assert np.isnan(fast.se()["x"])
    ols = sp.ivreg("y ~ (x ~ z) - 1", _case("a"))
    with pytest.warns(RuntimeWarning, match="iv_twoway_vcov: the multiway"):
        out = iv_twoway_vcov(ols, _case("a"), "g", "t", psd_correct=True)
    assert np.isnan(out["std_errors"]["x"])
