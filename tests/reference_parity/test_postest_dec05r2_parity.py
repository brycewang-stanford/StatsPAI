"""New round-2 post-estimation functions against Stata 18 and R.

sp.anova, sp.mkspline, sp.fracpoly, sp.nnest, sp.levpredict, sp.xttest0 and
sp.cfregress, each on simulated data rebuilt by
tests/_book_dec05r2_postest_data (written with ``%.17g`` and read with
``import delimited ..., asdouble`` in Stata, ``read.csv`` in R).

Stata 18 MP:
    anova y treat##dep                                   (d2)
    mkspline c = x1, cubic displayknots                  (d1, set type double)
    fp <z>: regress yy <z> x1                            (d1, z = x2 + .25)
    regress ly x1 x2; nnest g yb; levpredict w           (d1)
    xtreg y x, re; xttest0                               (d4)
    gmm (d1 - {p1: x z1 z2 _cons}) (d2 - {p2: x z3 _cons})
        (y - {b: x d1 d2 _cons} - {r1}*v1 - {r2}*v2) ..., onestep vce(robust)
                                                          (d5)
R 4.x: car::Anova(lm(y ~ treat*dep + x), type = 2) on d2.
"""

import numpy as np
import pytest

import statspai as sp

from .._book_dec05r2_postest_data import d1, d2, d4, d5

# Every reference below is printed by Stata / R with 15+ significant
# digits and the computations are closed form (least squares, one GMM
# solve), so 1e-7 relative covers the printed precision.
RTOL = 1e-7


def test_anova_type3_and_type2():
    d = d2()
    t3 = sp.anova("y ~ C(treat) * C(dep)", data=d)  # Stata partial SS
    assert t3.loc["C(treat)", "sum_sq"] == pytest.approx(108.74471240015930, rel=RTOL)
    assert t3.loc["C(treat):C(dep)", "sum_sq"] == pytest.approx(
        9.23491548901467, rel=RTOL
    )
    assert t3.loc["Residual", "sum_sq"] == pytest.approx(451.12111028765923, rel=RTOL)
    t2 = sp.anova("y ~ C(treat) * C(dep) + x", data=d, typ=2)  # car type 2
    assert t2.loc["C(treat)", "sum_sq"] == pytest.approx(124.5156376440, rel=RTOL)
    assert t2.loc["x", "sum_sq"] == pytest.approx(78.4067336216, rel=RTOL)


def test_mkspline_restricted_cubic():
    c = sp.mkspline(d1(), "x1", cubic=True)
    # displayknots: -1.6168 -.7299 -.0065 .679725 1.61765 (exact decimals)
    np.testing.assert_allclose(
        c.attrs["knots"], [-1.6168, -0.7299, -0.0065, 0.679725, 1.61765], atol=1e-12
    )
    assert c.iloc[:, 1].mean() == pytest.approx(0.79801390753695, rel=RTOL)
    assert c.iloc[:, 3].mean() == pytest.approx(0.0442794497958185, rel=RTOL)


def test_fracpoly_fp2():
    d = d1()
    d["z"] = d["x2"] + 0.25
    d["yy"] = d["ly"] + 0.8 * np.log(d["z"]) - 0.3 * d["z"] ** 2
    fit = sp.fracpoly("yy ~ x1", d, variable="z")
    info = fit.model_info["fp"]
    assert info["powers"] == [1.0, 1.0]
    assert fit.params["z_1"] == pytest.approx(1.97545237608628, rel=RTOL)
    assert fit.params["z_2"] == pytest.approx(-1.50715143530928, rel=RTOL)
    assert info["comparison"].loc["m = 2", "deviance"] == pytest.approx(
        589.511134456, rel=RTOL
    )
    assert info["comparison"].loc["omitted", "F"] == pytest.approx(
        23.8119286512, rel=RTOL
    )


def test_nnest_j_and_cox():
    out = sp.nnest("ly ~ x1 + x2", "ly ~ g + yb", data=d1())
    assert out.loc["J: H0 M1 / H1 M2", "statistic"] == pytest.approx(
        4.767395338877241, rel=RTOL
    )
    assert out.loc["Cox: H0 M1 / H1 M2", "statistic"] == pytest.approx(
        -8.072559180832, rel=RTOL
    )
    assert out.loc["Cox: H0 M2 / H1 M1", "statistic"] == pytest.approx(
        -52.05184139073357, rel=RTOL
    )


def test_levpredict_normal_and_duan():
    fit = sp.regress("ly ~ x1 + x2", data=d1())
    assert sp.levpredict(fit).mean() == pytest.approx(5.2786514780836, rel=RTOL)
    assert sp.levpredict(fit, method="duan").mean() == pytest.approx(
        5.26341363153522, rel=RTOL
    )


def test_xttest0_unbalanced():
    re = sp.panel(d4(), "y ~ x", entity="id", time="t", method="re")
    out = sp.xttest0(re)
    assert out["chibar2"] == pytest.approx(6.644300422900445, rel=RTOL)
    assert out["pvalue"] == pytest.approx(0.0049736765016987, rel=RTOL)


def test_cfregress_vs_stata_gmm():
    f = sp.cfregress(d5(), "y", exog=["x"], endog={"d1": ["z1", "z2"], "d2": ["z3"]})
    assert f.params["d1"] == pytest.approx(0.490303880549756, rel=RTOL)
    assert f.std_errors["d1"] == pytest.approx(0.0649834886810002, rel=RTOL)
    assert f.params["cf_d1"] == pytest.approx(0.434314515282329, rel=RTOL)
    assert f.std_errors["cf_d2"] == pytest.approx(0.0806283590857037, rel=RTOL)
