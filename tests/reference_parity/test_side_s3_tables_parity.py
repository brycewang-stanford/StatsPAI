"""Stata side of functions first compared with R: 2x2 tables, kappa,
E-values, regression diagnostics, cross-validation error, standardising.

Reference: Stata 18 ``csi``, ``iri``, ``kap``, ``estat hettest, iid``, ``estat
vif``, ``estat ovtest``, ``egen std()`` and the user-written ``kapci``
(st0076), ``evalue`` 1.5.0, ``episensi``, ``cv_regress`` 1.1 and ``center``.
``_fixtures/_generate_side_s3_tables.do`` writes ``side_s3_tables_Stata.csv``
at 17 digits.

Every number is a closed form, so the tolerance is 1e-9 relative
(1e-12 absolute near zero) unless the test says otherwise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
XS = ["x1", "x2"]


def _ref(name):
    d = pd.read_csv(FIX / name)
    return dict(zip(d["key"], d["value"]))


@pytest.fixture(scope="module")
def S():
    return _ref("side_s3_tables_Stata.csv")


@pytest.fixture(scope="module")
def diag():
    return pd.read_csv(FIX / "diagnostics_data.csv")


def close(ours, ref, rtol=1e-9, atol=1e-12):
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


# exposed cases, exposed non-cases, unexposed cases, unexposed non-cases
TABLES = {1: (30, 70, 20, 80), 2: (45, 105, 18, 132), 3: (12, 188, 40, 160)}


@pytest.mark.parametrize("i", TABLES)
def test_two_by_two_measures_match_csi(S, i):
    cells = TABLES[i]
    rd, rr = sp.risk_difference(*cells), sp.prevalence_ratio(*cells)
    g = lambda k: S[f"csi.{i}.{k}"]  # noqa: E731
    close([rd.estimate, *rd.ci], [g("rd"), g("lb_rd"), g("ub_rd")])
    close([rr.estimate, *rr.ci], [g("rr"), g("lb_rr"), g("ub_rr")])
    rd9 = sp.risk_difference(*cells, alpha=0.10)
    rr9 = sp.prevalence_ratio(*cells, alpha=0.10)
    close(rd9.ci, [g("lb_rd90"), g("ub_rd90")])
    close(rr9.ci, [g("lb_rr90"), g("ub_rr90")])


@pytest.mark.parametrize("i", TABLES)
def test_number_needed_to_treat_is_the_reciprocal_of_csi(S, i):
    nnt = sp.number_needed_to_treat(*TABLES[i])
    close(nnt.risk_difference, S[f"csi.{i}.rd"])
    close(nnt.estimate, 1 / abs(S[f"csi.{i}.rd"]))
    lb, ub = S[f"csi.{i}.lb_rd"], S[f"csi.{i}.ub_rd"]
    close(sorted(nnt.ci_signed), sorted([1 / lb, 1 / ub]))


RATES = {1: (40, 100, 20, 100), 2: (15, 1250.5, 41, 2300), 3: (7, 82, 3, 131)}


@pytest.mark.parametrize("i", RATES)
def test_incidence_rate_ratio_matches_iri(S, i):
    out = sp.incidence_rate_ratio(*RATES[i])
    g = lambda k: S[f"iri.{i}.{k}"]  # noqa: E731
    close([out.estimate, *out.ci], [g("irr"), g("lb_irr"), g("ub_irr")])
    # R poisson.test adds the outcomes no more likely than the observed one,
    # iri doubles the smaller tail
    central = sp.incidence_rate_ratio(*RATES[i], p_method="central")
    midp = sp.incidence_rate_ratio(*RATES[i], p_method="midp")
    close(central.p_value, g("p_twosided_exact"))
    close(midp.p_value, g("p_twosided_midp"))
    assert central.ci == out.ci


def _ratings(cells):
    r = [(a, b) for (a, b), n in cells.items() for _ in range(n)]
    return zip(*r)


THREE = {
    (1, 1): 22,
    (1, 2): 4,
    (1, 3): 2,
    (2, 1): 5,
    (2, 2): 31,
    (2, 3): 6,
    (3, 1): 1,
    (3, 2): 7,
    (3, 3): 19,
}


@pytest.mark.parametrize(
    "weights, key", [("unweighted", "none"), ("linear", "w"), ("quadratic", "w2")]
)
def test_cohen_kappa_matches_kap(S, weights, key):
    # kap's r(se) is the standard error under kappa = 0 and serves its z
    # test; the interval needs the other one, compared with kapci below
    out = sp.cohen_kappa(*map(list, _ratings(THREE)), weights=weights)
    g = lambda k: S[f"kap.{key}.{k}"]  # noqa: E731
    close(out.kappa, g("kappa"))
    close([out.observed_agreement, out.expected_agreement], [g("prop_o"), g("prop_e")])


def test_cohen_kappa_standard_error_matches_kapci(S):
    a, b = _ratings({(0, 0): 44, (0, 1): 7, (1, 0): 11, (1, 1): 28})
    out = sp.cohen_kappa(list(a), list(b))
    close(out.kappa, S["kapci.kappa"])
    close(out.se, S["kapci.se"])
    close(out.ci, [S["kapci.lb"], S["kapci.ub"]])


def test_evalue_from_result_matches_evalue_rr(S):
    for i, cells in TABLES.items():
        res = sp.relative_risk(*cells)
        out = sp.evalue_from_result(res, measure="RR")
        close(out["evalue_estimate"], S[f"ev.tab{i}.est"])
        close(out["evalue_ci"], S[f"ev.tab{i}.ci"])


@pytest.mark.parametrize(
    "key, cells, kw",
    [
        ("rd1", (200, 150, 100, 250), {}),
        ("rd2", (397, 78557, 51, 108778), {}),
        ("rd3", (397, 78557, 51, 108778), {"true": 0.001}),
        ("rd4", (60, 40, 45, 55), {"alpha": 0.10, "grid": 0.001}),
    ],
)
def test_evalue_rd_matches_evalue_rd(S, key, cells, kw):
    out = sp.evalue_rd(*cells, **kw)
    close(out["evalue_estimate"], S[f"ev.{key}.est"])
    # The E-value of the limit is a grid search on both sides. R and we
    # return the first bias factor at which the limit is reached, Stata
    # mostly the last one before it, so the two differ by the grid. Both lie
    # within one step of the root, found here on a grid of 1e-7.
    grid = kw.get("grid", 1e-4)
    root = _bias_factor(sp.evalue_rd(*cells, **{**kw, "grid": 1e-7})["evalue_ci"])
    ours, stata = _bias_factor(out["evalue_ci"]), _bias_factor(S[f"ev.{key}.ci"])
    assert -2e-7 <= ours - root <= grid
    assert abs(stata - root) <= grid * (1 + 1e-6)


def _bias_factor(e):
    return e * e / (2 * e - 1)


@pytest.mark.parametrize("i, p1, p0, rr", [(1, 0.4, 0.1, 1.8), (2, 0.2, 0.55, 3.1)])
def test_confounder_adjust_matches_episensi(S, i, p1, p0, rr):
    obs = sp.relative_risk(45, 257, 94, 945).estimate
    out = sp.confounder_adjust(
        obs,
        confounder_outcome_effect=rr,
        exposed_prev=p1,
        unexposed_prev=p0,
        measure="rr",
    )
    close(out["effect_adjusted"].iloc[0], S[f"epi.{i}.adj"])


def test_het_test_matches_estat_hettest_iid(S, diag):
    out = sp.het_test(diag, y="y", x=XS)
    close([out["statistic"], out["pvalue"]], [S["het.chi2"], S["het.p"]])
    assert out["df"] == S["het.df"]


def test_vif_matches_estat_vif(S, diag):
    out = sp.vif(diag, x=XS).set_index("variable")["VIF"]
    close([out["x1"], out["x2"]], [S["vif.x1"], S["vif.x2"]])


def test_reset_test_matches_estat_ovtest_and_the_auxiliary_f_test(S, diag):
    ov = sp.reset_test(diag, y="y", x=XS, powers=4)  # ovtest: powers 2, 3, 4
    assert (ov["df1"], ov["df2"]) == (S["ov.df"], S["ov.df_r"])
    # ovtest stores the powers of the rescaled fitted values in single
    # precision: the same regression with float powers gives its numbers, and
    # with double powers (reset4) ours
    close([S["ov_float.F"], S["ov_float.p"]], [S["ov.F"], S["ov.p"]])
    close([ov["statistic"], ov["pvalue"]], [S["ov.F"], S["ov.p"]], rtol=1e-5)
    assert abs(S["ov.F"] / S["reset4.F"] - 1) > 1e-6
    for p in (2, 3, 4):
        out = sp.reset_test(diag, y="y", x=XS, powers=p)
        close([out["statistic"], out["pvalue"]], [S[f"reset{p}.F"], S[f"reset{p}.p"]])


@pytest.mark.parametrize("trafo, key", [(None, "none"), (1, "nb1"), (2, "nb2")])
def test_dispersiontest_matches_the_auxiliary_regression(S, trafo, key):
    d = pd.read_csv(FIX / "pc_regression_counts.csv")
    out = sp.dispersiontest(sp.poisson("y ~ x1 + x2", data=d), trafo=trafo)
    close(
        [out["estimate"], out["statistic"]], [S[f"disp.{key}.est"], S[f"disp.{key}.t"]]
    )


@pytest.fixture(scope="module")
def cvdata():
    return pd.read_csv(FIX / "cv_error_cvglm.csv")


@pytest.mark.parametrize(
    "key, formula",
    [
        ("linear", "y ~ x"),
        ("poly2_factor", "y ~ poly(x, 2) + C(g)"),
        ("poly3", "y ~ x + I(x**2) + I(x**3)"),
        ("inter", "y ~ x * C(g)"),
    ],
)
def test_cv_error_leave_one_out_matches_cv_regress(S, cvdata, key, formula):
    close(sp.cv_error(formula, cvdata).mse, S[f"cv.{key}"])


def test_cv_error_k_fold_matches_regress_fold_by_fold(S, cvdata):
    out = sp.cv_error("y ~ x + C(g)", cvdata, foldid=np.arange(len(cvdata)) % 5)
    close([out.mse, out.mse_adjusted], [S["cv.k5"], S["cv.k5.adj"]])


def test_standardize_matches_egen_std_and_center(S, diag):
    d = diag.assign(d=(diag["x1"] > 0.3).astype(float))
    out = sp.standardize(d, columns=["x1", "x2", "d"]).iloc[:15]
    want = lambda v: [S[f"std.{v}.{i}"] for i in range(1, 16)]  # noqa: E731
    close(out["x1"], want("x1"))  # (x - mean) / (2 sd)
    close(out["x2"], want("x2"))
    close(out["d"], want("d"))  # a binary column is centred only
    one = sp.standardize(d, columns=["x2"], divisor=1.0)["x2"].iloc[:15]
    close(one, 2 * np.array(want("x2")))
