"""Panel and moment estimators: option values no earlier comparison used.

References: Stata 18 ``gmm``, ``areg`` and ``xtdpdsys``, SSC ``xtabond2`` and
``reghdfe``, R plm and clubSandwich, and formulas written out in base R
(``_fixtures/_generate_option_values_panel_{Stata.do,R.R}``).
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FIX / "option_values_panel_Stata.csv", skipinitialspace=True)
R = json.loads((FIX / "option_values_panel_R.json").read_text(encoding="utf-8"))
GMM = pd.read_csv(FIX / "gmm_system_data.csv")
ABSORB = pd.read_csv(FIX / "absorb_ols_data.csv")
TOBIT = pd.read_csv(FIX / "xttobit_fe_data.csv")
SYSTEM = pd.read_csv(FIX / "panel_ec_data.csv")


def _stata(key: str) -> pd.DataFrame:
    ref = STATA[STATA["key"] == key]
    assert len(ref) and "ERROR" not in set(ref["coef"])
    names = ref["coef"].str.split(":").str[-1]
    return ref.set_index(names.str.replace("L.n", "n", regex=False))


def _check(b, se, ref_b, ref_se, rtol=1e-8):
    b, ref_b, ref_se = (np.asarray(v, float) for v in (b, ref_b, ref_se))
    assert b.shape == ref_b.shape
    scale = np.maximum(np.abs(ref_b), ref_se)
    np.testing.assert_allclose(b / scale, ref_b / scale, rtol=0, atol=rtol)
    np.testing.assert_allclose(np.asarray(se, float), ref_se, rtol=rtol)


# ------------------------------------------------------------- GMM systems
EQUATIONS = {
    "a": ("y1", ["x1"], ["p"], ["z1", "z2"]),
    "b": ("y2", ["x2", "x1"], ["p"], ["z2", "z3"]),
}
GMM_CASES = {
    "twostep_cluster": dict(vce="cluster", cluster="g"),
    "twostep_hac": dict(vce="hac", lags=3),
    "onestep_cluster": dict(method="onestep", vce="cluster", cluster="g"),
    "onestep_hac": dict(method="onestep", vce="hac", lags=3),
    "wcluster_vrobust": dict(wmatrix="cluster", cluster="g", vce="robust"),
    "whac_vrobust": dict(wmatrix="hac", lags=3, vce="robust"),
    "wunadj_vcluster": dict(wmatrix="unadjusted", vce="cluster", cluster="g"),
    "nocons": dict(constant=False),
    "nocons_cluster": dict(constant=False, wmatrix="cluster", cluster="g"),
}


@pytest.mark.parametrize("case", list(GMM_CASES))
def test_gmm_system_weight_and_variance_apart(case):
    fit = sp.gmm_system(EQUATIONS, GMM, **GMM_CASES[case])
    ref = STATA[STATA["key"] == f"gmm_{case}"].set_index("coef")
    names = ["a:p", "a:x1", "a:_cons", "b:p", "b:x2", "b:x1", "b:_cons"]
    if "nocons" in case:
        names = [v for v in names if "_cons" not in v]
    assert list(ref.index) == names
    ours = [v.replace("_cons", "Intercept") for v in names]
    assert set(fit.params.index) == set(ours)
    _check(fit.params[ours], fit.std_errors[ours], ref["b"], ref["se"])


# ---------------------------------------------------- absorbed regressions
@pytest.mark.parametrize("vce", ["iid", "cluster", "other", "robust"])
def test_dummy_variable_degrees_of_freedom(vce):
    """``absorb_dof='areg'``: every absorbed level is charged."""
    ref = _stata(f"areg_{vce}").loc[["x1", "x2"]]
    cluster = {"cluster": "firm", "other": "year"}.get(vce)
    how = {"cluster": cluster} if cluster else {}
    fit = sp.hdfe_ols(
        "y ~ x1 + x2 | firm",
        data=ABSORB,
        drop_singletons=False,
        absorb_dof="areg",
        **({"vce": "robust"} if vce == "robust" else how),
    )
    x = ["x1", "x2"]
    _check(fit.params[x], fit.std_errors[x], ref["b"], ref["se"], 1e-12)
    if vce == "robust":  # absorb_ols has the classical and clustered ones
        return
    out = sp.absorb_ols(
        ABSORB["y"].to_numpy(),
        ABSORB[x].to_numpy(),
        ABSORB[["firm"]],
        cluster=ABSORB[cluster].to_numpy() if cluster else None,
        drop_singletons=False,
        absorb_dof="areg",
    )
    _check(out["coef"], out["se"], ref["b"], ref["se"], 1e-12)


@pytest.mark.parametrize("vce", ["iid", "cluster"])
@pytest.mark.parametrize("intercept", [True, False])
def test_absorbed_slopes(intercept, vce):
    ref = _stata(f"{'slope' if intercept else 'slopeonly'}_{vce}").loc[["x1"]]
    slope = sp.SlopeSpec(ABSORB["year"].to_numpy(), ABSORB["x2"].to_numpy(), intercept)
    out = sp.absorb_ols(
        ABSORB["y"].to_numpy(),
        ABSORB[["x1"]].to_numpy(),
        ABSORB[["firm"]],
        slopes=[slope],
        cluster=ABSORB["firm"].to_numpy() if vce == "cluster" else None,
        tol=1e-13,
    )
    _check(out["coef"], out["se"], ref["b"], ref["se"])


def test_demeaned_within_slopes():
    """Residuals of ``reghdfe y, absorb(firm i.year##c.x2)``."""
    ref = pd.read_csv(FIX / "option_values_panel_demean_Stata.csv")
    slope = sp.SlopeSpec(ABSORB["year"].to_numpy(), ABSORB["x2"].to_numpy(), True)
    got, kept = sp.demean(
        ABSORB["y"].to_numpy(), ABSORB[["firm"]], slopes=[slope], tol=1e-13
    )
    np.testing.assert_array_equal(np.asarray(kept), ref["used"] == 1)
    # reghdfe's sweeps stop 3e-10 from the exact projection, ours 2e-13
    kept_rows = ABSORB[ref["used"] == 1]
    year = pd.get_dummies(kept_rows["year"]).to_numpy(float)
    firm = pd.get_dummies(kept_rows["firm"]).to_numpy(float)
    Z = np.column_stack([firm, year, year * kept_rows[["x2"]].to_numpy()])
    y = kept_rows["y"].to_numpy()
    exact = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    np.testing.assert_allclose(np.ravel(got), exact, rtol=0, atol=1e-11)
    np.testing.assert_allclose(
        np.ravel(got), ref.loc[ref["used"] == 1, "ry"], rtol=0, atol=1e-9
    )


@pytest.mark.parametrize("vce", ["CR2", "CR3", "jackknife", "hc0"])
def test_hdfe_ols_small_cluster_variances(vce):
    ref = R["absorbed"]["CR3" if vce == "jackknife" else vce]
    how = {"vce": vce} if vce == "hc0" else {"vce": vce, "cluster": "firm"}
    fit = sp.hdfe_ols("y ~ x1 + x2 | firm", data=ABSORB, **how)
    x = ["x1", "x2"]
    _check(fit.params[x], fit.std_errors[x], R["absorbed"]["coef"], ref, 1e-9)


# --------------------------------------------------------- dynamic panels
DUMMIES = [f"d{j}" for j in range(1978, 1985)]


@pytest.fixture(scope="module")
def abdata():
    d = pd.read_csv(FIX / "dynpanel_abdata.csv")
    for j in range(1978, 1985):
        d[f"d{j}"] = (d["year"] == j).astype(float)
    return d


def _dynamic(fn, data, x=("w", "k"), **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # many instruments, few clusters
        fit = fn(data, y="n", x=list(x), id="id", time="year", **kw)
    return fit.detail.set_index("variable").rename(index={"L1.n": "n"})


@pytest.mark.parametrize("vce", ["iid", "robust", "cluster"])
@pytest.mark.parametrize("equation", ["both", "diff", "level"])
def test_system_gmm_instrument_equations(abdata, equation, vce):
    """``iv(w k, eq())`` of xtabond2, full and collapsed, one and two steps."""
    how = {
        "iid": dict(robust=False, sigma2_divisor="n"),
        "robust": dict(robust=True),
        "cluster": dict(cluster="ind"),
    }[vce]
    base = dict(iv_equation=equation, **how)
    two = dict(twostep=True)
    if vce == "cluster":  # 9 clusters, 11 moments: xtabond2's inverse
        two["singular_weight"] = "invsym"
    runs = [
        ("", sp.xtabond, dict(method="system", h=3)),
        ("_c", sp.xtabond, dict(method="system", h=2, collapse=True)),
        ("_2", sp.xtabond, dict(method="system", h=3, collapse=True, **two)),
        ("_c", sp.xtdpdsys, dict(h=2, collapse=True)),
    ]
    for tag, fn, kw in runs:
        ref = _stata(f"x2_{equation}_{vce[:6]}{tag}").loc[["n", "w", "k", "_cons"]]
        got = _dynamic(fn, abdata, **{**base, **kw}).loc[ref.index]
        _check(got["coefficient"], got["se"], ref["b"], ref["se"])


@pytest.mark.parametrize("vce", ["", "_robust"])
def test_xtdpdsys_variances(abdata, vce):
    ref = _stata(f"official{vce}")
    got = _dynamic(sp.xtdpdsys, abdata, robust=bool(vce))
    ref = ref.loc[["n", "w", "k", "_cons"]]
    got = got.loc[ref.index]
    _check(got["coefficient"], got["se"], ref["b"], ref["se"])


@pytest.mark.parametrize("equation", ["both", "diff", "level"])
def test_time_dummies_by_the_rule_of_xtabond2(abdata, equation):
    """The same span as ``d1978-d1984``: the base year is the last one here."""
    ref = _stata(f"x2_{equation}_dummies")
    kw = dict(method="system", iv_equation=equation, h=3, collapse=True)
    got = _dynamic(sp.xtabond, abdata, x=["w", "k", *DUMMIES], **kw).loc[ref.index]
    _check(got["coefficient"], got["se"], ref["b"], ref["se"])
    got = _dynamic(
        sp.xtabond, abdata, time_dummies=True, time_dummy_rule="xtabond2", **kw
    )
    slopes = ["n", "w", "k"]
    _check(
        got.loc[slopes, "coefficient"],
        got.loc[slopes, "se"],
        ref.loc[slopes, "b"],
        ref.loc[slopes, "se"],
    )
    years = got.loc[[f"_T{j}" for j in range(1978, 1984)], "coefficient"].to_numpy()
    np.testing.assert_allclose(
        years + ref.loc["d1984", "b"], ref.loc[DUMMIES[:-1], "b"], atol=1e-10
    )


# ---------------------------------------------------- fixed-effects Tobit
@pytest.mark.parametrize("sample", ["censored", "truncated"])
def test_trimmed_lad(sample):
    """plm stops up to 5e-5 short of the vertex (``plm`` in the fixture, with
    the higher objective); the reference is the vertex next to it."""
    ref = R["tobit"][f"lad_{sample[:4 if sample == 'censored' else 5]}"]
    assert ref["objective"][1] < ref["objective"][0]
    d = TOBIT if sample == "censored" else TOBIT[TOBIT["y"] > 0]
    d = d.assign(k=d.groupby("id").cumcount())
    fit = sp.xttobit_fe(
        d,
        y="y",
        x=["k", "x1", "x2"],
        id="id",
        time="t",
        ll=0,
        sample=sample,
        loss="lad",
        pairs="adjacent",
        reps=2,
        seed=0,
    )
    np.testing.assert_allclose(fit.params, ref["coef"], rtol=1e-11)
    assert fit.model_info["objective"] == pytest.approx(ref["objective"][1], rel=1e-12)


@pytest.mark.parametrize("pairs", ["adjacent", "all"])
@pytest.mark.parametrize("side", ["ll", "ul"])
def test_trimmed_least_squares_sandwich(side, pairs):
    """An upper limit is the lower one of the reflected outcome."""
    d = TOBIT.assign(k=TOBIT.groupby("id").cumcount(), up=5.0 - TOBIT["y"])
    y, limit, sign = ("y", {"ll": 0}, 1) if side == "ll" else ("up", {"ul": 5.0}, -1)
    x = ["k", "x1", "x2"]
    kw = dict(y=y, x=x, id="id", time="t", pairs=pairs, vce="robust", **limit)
    fit = sp.xttobit_fe(d, **kw)
    ref = R["tobit"][f"lsq_{pairs}"]
    _check(sign * fit.params, fit.std_errors, ref["coef"], ref["se"], 1e-10)


# ------------------------------------------------------ systems of panels
@pytest.mark.parametrize("method", ["walhus", "amemiya"])
def test_system_components(method):
    """Covariances from pooled / within residuals; plm's own system at its
    components (it counts the idiosyncratic part twice, see
    ``test_panel_system_parity.py``)."""
    eqs = {"a": ("y1", ["x1", "x2"]), "b": ("y2", ["x3", "x4"])}
    ref = R["components"][method]
    fit = sp.panel_system(eqs, SYSTEM, id="id", random_method=method)
    np.testing.assert_allclose(fit.sigma_e, ref["e"], rtol=1e-9)
    np.testing.assert_allclose(fit.sigma_u, ref["u"], rtol=1e-9)
    ref = R["system"][method]
    known = dict(sigma_e=ref["idios"], sigma_u=ref["id"])
    fit = sp.panel_system(eqs, SYSTEM, id="id", **known)
    np.testing.assert_allclose(fit.params, ref["coef"], rtol=1e-8)
    ratio = np.asarray(ref["se"]) / fit.std_errors.to_numpy()
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-8)


@pytest.mark.parametrize("cell", sorted(R["single"]))
def test_one_equation_system_is_error_components_iv(cell):
    """Every instrument set at every pair of components of ``plm``."""
    _, instruments = cell.split()
    ref = R["single"][cell]
    s2e, s2u = ref["sigma2"]
    fit = sp.panel_system(
        {"a": ("y1", ["x1", "x2"], ["y2"])},
        SYSTEM,
        id="id",
        time="t",
        instruments=["x3", "x4"],
        inst_method=instruments,
        sigma_e=[[s2e]],
        sigma_u=[[s2u]],
    )
    order = [f"a:{v}" for v in ("Intercept", "y2", "x1", "x2")]
    assert set(order) == set(fit.params.index)
    np.testing.assert_allclose(fit.params[order], ref["coef"], rtol=1e-8)
    # plm multiplies the inverse by the residual variance of the GLS equation
    ratio = np.asarray(ref["se"]) / fit.std_errors[order].to_numpy()
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-8)


# --------------------------------------------------------- two-way sorts
@pytest.mark.parametrize("sort", ["independent", "dependent"])
@pytest.mark.parametrize("sample", ["all", "nyse"])
def test_percentiles_of_the_control_variable(sample, sort):
    d = pd.read_csv(FIX / "portfolio_sort_data.csv")
    nyse = d["exchcd"] == 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fit = sp.portfolio_sort(
            d,
            "ret",
            "signal",
            time="month",
            cuts=(20, 50, 80),
            control="size",
            control_cuts=(30, 70),
            control_sort=sort,
            breakpoint_sample=nyse if sample == "nyse" else None,
        )
    got = fit.returns["average"].drop(columns="high-low").to_numpy()
    ref = np.array(R["sorts"][f"{sample} {sort}"], float)
    np.testing.assert_allclose(got, ref, atol=1e-11)


def test_sas_is_the_quantile_definition_of_xtile():
    d = pd.read_csv(FIX / "portfolio_sort_data.csv")
    kw = dict(time="month", n=7)
    sas = sp.assign_portfolios(d, "price", method="sas", **kw)["portfolio"]
    stata = sp.assign_portfolios(d, "price", method="stata", **kw)["portfolio"]
    other = sp.assign_portfolios(d, "price", **kw)["portfolio"]
    assert sas.equals(stata) and not sas.equals(other)


@pytest.mark.parametrize("model", ["pooling", "fd"])
def test_pggls_automatic_rule_is_pairwise(model):
    """``omega='pairwise'`` is what ``test_pggls_unbalanced_parity.py``
    compares with plm; on the balanced panel all rules are the same."""
    d = SYSTEM[SYSTEM["keep"] == 1]
    kw = dict(id="id", time="t", model=model)
    auto = sp.pggls(d, "y ~ x1 + x2", **kw)
    named = sp.pggls(d, "y ~ x1 + x2", omega="pairwise", **kw)
    np.testing.assert_array_equal(named.params, auto.params)
    np.testing.assert_array_equal(named.std_errors, auto.std_errors)
    pair = sp.pggls(SYSTEM, "y ~ x1 + x2", omega="pairwise", **kw)
    ml = sp.pggls(SYSTEM, "y ~ x1 + x2", omega="ml", **kw)
    np.testing.assert_allclose(ml.params, pair.params, rtol=1e-8)
    np.testing.assert_allclose(ml.std_errors, pair.std_errors, rtol=1e-8)
