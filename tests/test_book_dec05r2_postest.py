"""Round-2 textbook items (2026-12-05) for post-estimation and system
estimators: margins vce='unconditional' and expression=, Stata's contrast
operators / @ / #, sp.anova, sp.mkspline, sp.fracpoly, sureg constraints,
three_sls(method='2sls'), sp.nnest, sp.xttest0, sp.levpredict and
sp.cfregress.

Reference numbers come from Stata 18 MP (batch mode, data written with
``float_format='%.17g'`` and read with ``import delimited ..., asdouble``)
and R 4 (car, lmtest). The data are simulated in
``_book_dec05r2_postest_data`` with fixed seeds, so the tests do not
download anything.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

from ._book_dec05r2_postest_data import d1 as _d1
from ._book_dec05r2_postest_data import d2 as _d2
from ._book_dec05r2_postest_data import d3 as _d3
from ._book_dec05r2_postest_data import d4 as _d4
from ._book_dec05r2_postest_data import d5 as _d5

# Stata displays 15 significant digits; the fits agree to ~1e-12 except
# where a tolerance is widened with its reason.
TIGHT = 1e-7


def _rows(table: pd.DataFrame, col: str = "dy/dx") -> dict:
    return dict(zip(table["variable"], zip(table[col], table["se"])))


def _close(got, ref, rtol=TIGHT):
    assert got == pytest.approx(ref, rel=rtol, abs=1e-12)


# ---------------------------------------------------------------------------
# baum C2: margins, vce(unconditional)
# ---------------------------------------------------------------------------


class TestMarginsUnconditional:
    def test_logit_robust(self):
        # logit yb x1 x2 i.g, vce(robust)
        # margins, dydx(*) vce(unconditional)
        d = _d1()
        fit = sp.logit("yb ~ x1 + x2 + C(g)", data=d, robust="robust")
        got = _rows(sp.margins(fit, d, vce="unconditional"))
        ref = {
            "x1": (0.124997025109683, 0.0212241467347561),
            "x2": (-0.0791512212565541, 0.0406910022002382),
            "2.g": (0.0728767027868656, 0.0610220850892276),
            "3.g": (-0.0657804116131161, 0.0585855221648155),
        }
        for k, (b, se) in ref.items():
            # logit ML stopping rules differ at ~1e-8 relative
            _close(got[k][0], b, 1e-6)
            _close(got[k][1], se, 1e-6)

    def test_probit_cluster(self):
        # probit yb x1 x2 i.g, vce(cluster cl); margins, dydx(*) vce(unconditional)
        d = _d1()
        fit = sp.probit("yb ~ x1 + x2 + C(g)", data=d, cluster="cl")
        got = _rows(sp.margins(fit, d, vce="unconditional"))
        ref = {
            "x1": (0.126214918545814, 0.0219332682602503),
            "x2": (-0.0799079365931593, 0.0400529682446383),
            "2.g": (0.0730842017851054, 0.0474920145039306),
            "3.g": (-0.0674467373264005, 0.0643890827773976),
        }
        for k, (b, se) in ref.items():
            _close(got[k][1], se, 1e-6)  # ML stopping rule

    def test_poisson_and_nbreg_robust(self):
        # poisson / nbreg yc x1 x2 i.g, vce(robust); margins, dydx(*) vce(uncond.)
        d = _d1()
        po = sp.poisson("yc ~ x1 + x2 + C(g)", data=d, robust="robust")
        got = _rows(sp.margins(po, d, vce="unconditional"))
        _close(got["x1"][1], 0.0881144135862615, 1e-6)
        _close(got["3.g"][1], 0.212034685630888, 1e-6)
        nb = sp.nbreg("yc ~ x1 + x2 + C(g)", data=d, robust="robust")
        got = _rows(sp.margins(nb, d, vce="unconditional"))
        # NB2 Hessian by central differences of analytic scores: 1e-6
        _close(got["x1"][0], 0.469363844412296, 1e-6)
        _close(got["x1"][1], 0.0892561769577044, 1e-5)
        _close(got["2.g"][1], 0.201749115224662, 1e-5)

    def test_regress_robust_carries_regress_dof(self):
        # regress ly x1 x2 i.g, vce(robust); margins, dydx(x1) vce(unconditional)
        d = _d1()
        fit = sp.regress("ly ~ x1 + x2 + C(g)", data=d, robust="robust")
        got = _rows(sp.margins(fit, d, variables=["x1"], vce="unconditional"))
        _close(got["x1"][0], 0.188731328893038)
        _close(got["x1"][1], 0.023899033007759)

    def test_refuses_nonrobust_fit_like_stata(self):
        # Stata: "vce(unconditional) is allowed only after estimation with
        # robust ... standard errors", r(322)
        d = _d1()
        fit = sp.poisson("yc ~ x1 + x2", data=d)
        with pytest.raises(MethodIncompatibility, match="r\\(322\\)"):
            sp.margins(fit, d, vce="unconditional")

    def test_refuses_mem_and_bad_value(self):
        d = _d1()
        fit = sp.logit("yb ~ x1 + x2", data=d, robust="robust")
        with pytest.raises(MethodIncompatibility):
            sp.margins(fit, d, vce="unconditional", method="mem")
        with pytest.raises(MethodIncompatibility):
            sp.margins(fit, d, vce="bootstrap")


# ---------------------------------------------------------------------------
# POE C1b: margins, expression()
# ---------------------------------------------------------------------------


class TestMarginsExpression:
    def test_predictive_margins_at(self):
        # regress ly x1 x2 i.g; margins, at(x1=(1 2)) expression(exp(xb()))
        d = _d1()
        fit = sp.regress("ly ~ x1 + x2 + C(g)", data=d)
        out = sp.margins_at(fit, d, at={"x1": [1, 2]}, expression="exp(xb())")
        _close(out["margin"].iloc[0], 5.56780469677515)
        _close(out["se"].iloc[0], 0.197491158628452)
        _close(out["margin"].iloc[1], 6.7243292134409)
        _close(out["se"].iloc[1], 0.373052921683304)
        # margins, at(x1=1) expression(exp(xb())*exp(0.3/2))
        out = sp.margins_at(fit, d, at={"x1": 1}, expression="exp(xb())*exp(0.3/2)")
        _close(out["margin"].iloc[0], 6.46886615353674)
        _close(out["se"].iloc[0], 0.229451990707224)

    def test_dydx_eydx_and_atmeans(self):
        d = _d1()
        fit = sp.regress("ly ~ x1 + x2 + C(g)", data=d)
        # margins, expression(exp(xb())) dydx(x1)
        got = _rows(sp.margins(fit, d, variables=["x1"], expression="exp(xb())"))
        _close(got["x1"][0], 0.882176965891811)
        _close(got["x1"][1], 0.120436492206572)
        # margins, expression(exp(xb())) eydx(x1): d ln exp(xb)/dx = b_x1
        e = sp.margins(fit, d, variables=["x1"], expression="exp(xb())", slope="eydx")
        _close(float(e["ey/dx"].iloc[0]), 0.188731328935338)
        # analytic: ey/dx of exp(xb) is b_x1 for every row, so the SE is
        # se(b_x1) exactly; Stata differs by 1.1e-7 relative (numeric
        # derivative in its eydx path), hence the looser tolerance.
        assert float(e["se"].iloc[0]) == pytest.approx(fit.std_errors["x1"], rel=1e-12)
        _close(float(e["se"].iloc[0]), 0.0244228925487896, rtol=1e-6)
        # margins, expression(exp(xb())) dydx(*) atmeans
        got = _rows(sp.margins(fit, d, expression="exp(xb())", method="mem"))
        _close(got["x1"][1], 0.112073735287229)
        _close(got["3.g"][0], 1.33296632714431)

    def test_nonlinear_expression_uses_z_like_stata(self):
        # Stata reports z for exp(xb()) after regress, t for xb()
        d = _d1()
        fit = sp.regress("ly ~ x1 + x2 + C(g)", data=d)
        nl = sp.margins(fit, d, variables=["x1"], expression="exp(xb())")
        lin = sp.margins(fit, d, variables=["x1"], expression="xb()")
        base = sp.margins(fit, d, variables=["x1"])
        from scipy import stats

        z = nl["z"].iloc[0]
        assert nl["pvalue"].iloc[0] == pytest.approx(2 * stats.norm.sf(abs(z)))
        assert lin["pvalue"].iloc[0] == pytest.approx(base["pvalue"].iloc[0])

    def test_predict_after_logit_and_callable(self):
        # logit yb x1 x2 i.g, vce(robust)
        # margins, dydx(x1) expression(predict()*(1-predict()))
        d = _d1()
        lo = sp.logit("yb ~ x1 + x2 + C(g)", data=d, robust="robust")
        got = _rows(
            sp.margins(lo, d, variables=["x1"], expression="predict()*(1-predict())")
        )
        # analytic mean of b_x1 p (1 - p) (1 - 2p) at the fitted b; Stata
        # (-0.000483517940 even at tolerance(1e-14)) carries its numeric
        # derivative error, amplified ~100x because the mean nearly
        # cancels: 9e-5 relative, hence the 2e-4 tolerance.
        b = lo.params
        eta = (
            b["Intercept"]
            + b["C(g)[T.2.0]"] * (d["g"] == 2)
            + b["C(g)[T.3.0]"] * (d["g"] == 3)
            + b["x1"] * d["x1"]
            + b["x2"] * d["x2"]
        ).to_numpy()
        p = 1 / (1 + np.exp(-eta))
        exact = float(np.mean(b["x1"] * p * (1 - p) * (1 - 2 * p)))
        _close(got["x1"][0], exact, 1e-10)
        _close(got["x1"][0], -0.000483517906030218, 2e-4)
        # SE: a central-difference delta method on the exact mean gives
        # 0.0051152996902 (agrees to 3e-11); Stata is 4e-5 relative off
        # for the same numeric-derivative reason, hence 1e-4.
        _close(got["x1"][1], 0.0051152996902, 1e-9)
        _close(got["x1"][1], 0.00511509928078617, 1e-4)
        # a callable is differentiated numerically: agrees with the string
        r = sp.regress("ly ~ x1 + x2 + C(g)", data=d)
        a = sp.margins(r, d, variables=["x1"], expression="exp(xb())")
        b = sp.margins(r, d, variables=["x1"], expression=np.exp)
        assert b["se"].iloc[0] == pytest.approx(a["se"].iloc[0], rel=1e-6)

    def test_unconditional_with_expression(self):
        # regress ly x1 x2 i.g, vce(robust)
        # margins, dydx(*) vce(unconditional) expression(exp(xb()))
        d = _d1()
        fit = sp.regress("ly ~ x1 + x2 + C(g)", data=d, robust="robust")
        got = _rows(sp.margins(fit, d, vce="unconditional", expression="exp(xb())"))
        _close(got["x1"][1], 0.118206861160207)
        _close(got["x2"][1], 0.208734017987643)
        _close(got["2.g"][1], 0.270109048188878)

    def test_bad_expressions_raise(self):
        d = _d1()
        fit = sp.regress("ly ~ x1 + x2", data=d)
        for bad in ("exp(x1)", "exp(xb()", "xb() ; 1", "predict(pr)"):
            with pytest.raises(MethodIncompatibility):
                sp.margins(fit, d, variables=["x1"], expression=bad)


# ---------------------------------------------------------------------------
# Mitchell C1: contrast operators, custom weights, @ and #
# ---------------------------------------------------------------------------


class TestContrastOperators:
    REF = {  # regress y i.e4 x; margins <op>.e4 (asdouble data)
        "g": [
            (-0.435227849410943, 0.107238353825605),
            (0.467829318559782, 0.101870770904693),
        ],
        "a": [
            (-0.20654871381911, 0.178049736618845),
            (-0.271751652116788, 0.165882312844454),
        ],
        "h": [
            (-0.580303799214592, 0.142984471767473),
            (-0.271751652116788, 0.165882312844454),
        ],
        "j": [
            (0.20654871381911, 0.178049736618845),
            (0.623772424746377, 0.135827694539591),
        ],
        "p": [
            (0.345496723445454, 0.0598622568693807),
            (-0.0171698008709663, 0.0624971956996722),
        ],
        "q": [
            (0.350383836435414, 0.0603107740111765),
            (-0.0415029017307469, 0.061389404231341),
        ],
        "hw": [
            (-0.602481355100142, 0.142883282198305),
            (-0.271751652116788, 0.165882312844454),
        ],
        "jw": [
            (0.20654871381911, 0.178049736618845),
            (0.61079773109932, 0.135768572571903),
        ],
    }

    @pytest.mark.parametrize("op", sorted(REF))
    def test_operator(self, op):
        d = _d2()
        fit = sp.regress("y ~ C(e4) + x", data=d)
        out = sp.contrast(fit, d, f"{op}.e4")
        first, last = self.REF[op]
        _close(out["contrast"].iloc[0], first[0])
        _close(out["se"].iloc[0], first[1])
        _close(out["contrast"].iloc[-1], last[0])
        _close(out["se"].iloc[-1], last[1])

    def test_polynomial_weights_are_statas(self):
        # contrast q.e4: r(L) row 1 = (-3, -1, 1, 3) / sqrt(20) / sqrt(4)
        from statspai.postestimation._contrast_ops import operator_weights

        W, labels = operator_weights("q", [1.0, 2.0, 4.0, 7.0])
        np.testing.assert_allclose(
            W[0], [-0.33541020, -0.11180340, 0.11180340, 0.33541020], atol=1e-8
        )
        # p uses the level values: contrast p.e4, r(L) row 1
        W, _ = operator_weights("p", [1.0, 2.0, 4.0, 7.0])
        np.testing.assert_allclose(
            W[0], [-0.27277236, -0.16366342, 0.05455447, 0.38188131], atol=1e-8
        )
        assert labels == ["linear", "quadratic", "cubic"]

    def test_custom_weights(self):
        # contrast {e4 -1 1 0 0} {e4 0 -1 0 1}
        d = _d2()
        fit = sp.regress("y ~ C(e4) + x", data=d)
        out = sp.contrast(fit, d, "e4", method=[[-1, 1, 0, 0], [0, -1, 0, 1]])
        _close(out["contrast"].iloc[1], 0.696508454151616)
        _close(out["se"].iloc[1], 0.171742359269426)
        with pytest.raises(MethodIncompatibility):
            sp.contrast(fit, d, "e4", method=[1, -1, 0])

    def test_logit_scale(self):
        # logit yb i.e4 x; margins g.e4 / p.e4 (Pr scale, asobserved)
        d = _d2()
        lo = sp.logit("yb ~ C(e4) + x", data=d)
        g = sp.contrast(lo, d, "g.e4")
        _close(g["contrast"].iloc[0], -0.11448546604334, 1e-6)  # ML stop rule
        _close(g["se"].iloc[0], 0.0455856708168718, 1e-6)
        p = sp.contrast(lo, d, "p.e4")
        _close(p["se"].iloc[0], 0.0238663913147147, 1e-6)

    def test_simple_effects_and_joint_tests(self):
        # regress y i.treat##i.dep x; margins r.treat@dep; contrast r.treat@dep
        d = _d2()
        fit = sp.regress("y ~ C(treat) * C(dep) + x", data=d)
        out = sp.contrast(fit, d, "r.treat@dep")
        assert out["within"].tolist() == [1.0, 1.0, 2.0, 2.0]
        _close(out["contrast"].iloc[3], 1.68381584576192)
        _close(out["se"].iloc[3], 0.184725955033212)
        # contrast r.treat@dep: Joint F(4, 353) = 31.29
        assert out.attrs["joint"]["df1"] == 4
        assert out.attrs["joint"]["stat"] == pytest.approx(31.29, abs=0.005)
        # contrast dep@treat: per-level F(1, 353) = 11.09, 8.77, 0.01; joint 6.62
        o2 = sp.contrast(fit, d, "dep", within="treat")
        jw = o2.attrs["joint_within"]
        assert [round(jw[k]["stat"], 2) for k in sorted(jw)] == [11.09, 8.77, 0.01]
        assert o2.attrs["joint"]["stat"] == pytest.approx(6.62, abs=0.005)

    def test_interaction_contrasts(self):
        # margins r.treat#r.dep and margins g.treat#a.dep
        d = _d2()
        fit = sp.regress("y ~ C(treat) * C(dep) + x", data=d)
        out = sp.contrast(fit, d, "r.treat#r.dep")
        _close(out["contrast"].iloc[1], 0.62170708577337)
        _close(out["se"].iloc[1], 0.259261366817174)
        out = sp.contrast(fit, d, "treat", method="g", interaction="a.dep")
        _close(out["contrast"].iloc[2], -0.411238215391879)
        _close(out["se"].iloc[2], 0.153198810979972)

    def test_existing_methods_unchanged(self):
        d = _d2()
        fit = sp.regress("y ~ C(e4) + x", data=d)
        out = sp.contrast(fit, d, "e4", method="gw")
        # margins gw.e4
        _close(out["contrast"].iloc[0], -0.46022881292372)
        assert out["contrast_label"].iloc[0] == "1.0 vs grand mean"
        with pytest.raises(MethodIncompatibility):
            sp.contrast(fit, d, "e4", method="h", effect="ratio")


# ---------------------------------------------------------------------------
# Mitchell C2 / Heiss C4: anova, mkspline, fp
# ---------------------------------------------------------------------------


class TestAnova:
    def test_type3_matches_stata_partial(self):
        # anova y treat##dep (Stata partial SS) =
        # car::Anova(lm(y ~ treat*dep), type=3) with contr.sum
        d = _d2()
        t = sp.anova("y ~ C(treat) * C(dep)", data=d)
        _close(t.loc["C(treat)", "sum_sq"], 108.74471240015930)
        _close(t.loc["C(dep)", "sum_sq"], 14.09203760958502)
        _close(t.loc["C(treat):C(dep)", "sum_sq"], 9.23491548901467)
        _close(t.loc["Residual", "sum_sq"], 451.12111028765923)
        # Stata: Model SS 129.58279, df 5, F 20.34
        assert t.attrs["model"]["df"] == 5
        assert t.attrs["model"]["sum_sq"] == pytest.approx(129.58279, abs=5e-5)

    def test_type2_and_type1(self):
        d = _d2()
        f = "y ~ C(treat) * C(dep) + x"
        t2 = sp.anova(f, data=d, typ=2)  # car::Anova(m, type=2)
        _close(t2.loc["C(treat)", "sum_sq"], 124.5156376440)
        _close(t2.loc["C(dep)", "sum_sq"], 13.3309764421)
        _close(t2.loc["x", "sum_sq"], 78.4067336216)
        # anova y treat##dep c.x, sequential (formula order, as Stata)
        t1 = sp.anova(f, data=d, typ=1)
        _close(t1.loc["C(treat)", "sum_sq"], 106.46210922813499)
        assert t1.loc["C(treat):C(dep)", "sum_sq"] == pytest.approx(9.2349155, abs=5e-7)
        # R anova(lm(y ~ treat + dep + x + treat:dep)): interaction last
        r1 = sp.anova("y ~ C(treat) + C(dep) + x + C(treat):C(dep)", data=d, typ=1)
        _close(r1.loc["x", "sum_sq"], 79.99341144030980)
        _close(r1.loc["C(treat):C(dep)", "sum_sq"], 7.64823767025786)

    def test_no_interaction_equals_joint_test(self):
        # without interactions type II = type III = sp.test of the term
        d = _d2()
        fit = sp.regress("y ~ C(e4) + x", data=d)
        t = sp.anova(fit, data=d, typ=2)
        w = sp.test(fit, "i.e4")
        assert t.loc["C(e4)", "F"] == pytest.approx(w["statistic"], rel=1e-10)

    def test_weights_match_r_f(self):
        # car::Anova(lm(..., weights=abs(x)+0.5), type=2): F values; R's
        # SS use the raw weights, ours are scaled to mean 1 (Stata aweights)
        d = _d2()
        d["w"] = d["x"].abs() + 0.5
        t = sp.anova("y ~ C(treat) * C(dep) + x", data=d, typ=2, weights="w")
        _close(t.loc["C(treat)", "F"], 55.42875234690906)
        _close(t.loc["x", "F"], 104.46489990313387)
        _close(t.loc["C(treat)", "sum_sq"] * d["w"].mean(), 147.8388721509453)

    def test_bad_input(self):
        d = _d2()
        with pytest.raises(MethodIncompatibility):
            sp.anova("y ~ C(treat)", data=d, typ=4)
        with pytest.raises(MethodIncompatibility):
            sp.anova("y ~ C(treat)")


class TestMkspline:
    def test_linear_coding_identities(self):
        d = _d1()
        a = sp.mkspline(d, "x1", knots=[0, 1])
        m = sp.mkspline(d, "x1", knots=[0, 1], marginal=True)
        # the segments add back to x; marginal hinges = cumulative segments
        np.testing.assert_allclose(a.sum(axis=1), d["x1"], atol=1e-12)
        np.testing.assert_allclose(m.iloc[:, 2], a.iloc[:, 2], atol=1e-12)
        # mkspline a1 0 a2 1 a3 = x1: mean(a2) = .32928 (Stata float storage)
        assert a.iloc[:, 1].mean() == pytest.approx(0.329280000152066, rel=1e-6)

    def test_pctile_and_equal_width_knots(self):
        d = _d1()
        # mkspline p 4 = x2, pctile displayknots: .461 1.019 1.4805
        p = sp.mkspline(d, "x2", n=4, pctile=True)
        np.testing.assert_allclose(p.attrs["knots"], [0.461, 1.019, 1.4805], atol=1e-12)
        # mkspline e 4 = x2: knots at min + j * range / 4; mean(e2) = .3082112
        e = sp.mkspline(d, "x2", n=4)
        assert e.iloc[:, 1].mean() == pytest.approx(0.308211242437101, rel=1e-6)

    def test_restricted_cubic(self):
        d = _d1()
        # set type double; mkspline c = x1, cubic displayknots
        c = sp.mkspline(d, "x1", cubic=True)
        np.testing.assert_allclose(
            c.attrs["knots"], [-1.6168, -0.7299, -0.0065, 0.679725, 1.61765], atol=1e-12
        )
        _close(c.iloc[:, 1].mean(), 0.79801390753695)
        _close(c.iloc[:, 3].mean(), 0.0442794497958185)
        # nknots(7) and explicit knots(-1 0 0.5 1.5)
        c7 = sp.mkspline(d, "x1", cubic=True, nknots=7)
        _close(c7.iloc[:, 5].mean(), 0.00994712904764253)
        ck = sp.mkspline(d, "x1", cubic=True, knots=[-1, 0, 0.5, 1.5])
        _close(ck.iloc[:, 2].mean(), 0.0581506130018)
        # the basis is linear beyond the last knot: second differences vanish
        grid = pd.DataFrame({"x1": np.linspace(2.0, 3.0, 5)})
        b = sp.mkspline(grid, "x1", cubic=True, knots=c.attrs["knots"])
        np.testing.assert_allclose(np.diff(b.to_numpy(), 2, axis=0), 0, atol=1e-12)

    def test_errors(self):
        d = _d1()
        with pytest.raises(MethodIncompatibility):
            sp.mkspline(d, "x1")
        with pytest.raises(MethodIncompatibility):
            sp.mkspline(d, "x1", knots=[1, 0])
        with pytest.raises(MethodIncompatibility):
            sp.mkspline(d, "x1", cubic=True, nknots=8)


class TestFracpoly:
    @staticmethod
    def _data():
        d = _d1()
        d["z"] = d["x2"] + 0.25
        d["yy"] = d["ly"] + 0.8 * np.log(d["z"]) - 0.3 * d["z"] ** 2
        d["zz"] = 10 * d["z"]
        return d

    def test_fp2_matches_stata(self):
        # gen z = x2 + .25; gen yy = ly + .8*ln(z) - .3*z^2
        # fp <z>: regress yy <z> x1  -> powers (1 1), deviance 589.511134456
        d = self._data()
        fit = sp.fracpoly("yy ~ x1", d, variable="z")
        info = fit.model_info["fp"]
        assert info["powers"] == [1.0, 1.0]
        _close(fit.params["z_1"], 1.97545237608628)
        _close(fit.params["z_2"], -1.50715143530928)
        cmp = info["comparison"]
        _close(cmp.loc["m = 2", "deviance"], 589.511134456, 1e-10)
        _close(cmp.loc["m = 1", "deviance"], 610.800242103, 1e-10)
        _close(cmp.loc["linear", "pvalue"], 1.80067072364e-12, 1e-6)
        _close(cmp.loc["omitted", "F"], 23.8119286512, 1e-9)
        assert info["df2"] == 394

    def test_dimension_scale_center_powers(self):
        d = self._data()
        # fp <z>, dimension(1): regress yy <z> x1 -> power -2
        f1 = sp.fracpoly("yy ~ x1", d, variable="z", dimension=1)
        assert f1.model_info["fp"]["powers"] == [-2.0]
        _close(f1.params["z_1"], -0.0824802686304294)
        # fp <zz>, scale: b = 10, same fit as z
        fs = sp.fracpoly("yy ~ x1", d, variable="zz", scale=True)
        assert fs.model_info["fp"]["scale_b"] == 10.0
        _close(fs.params["zz_1"], 1.97545237608627)
        # fp <zz>, center: mean 12.432125, constant 1.22941360839841
        fc = sp.fracpoly("yy ~ x1", d, variable="zz", center=True)
        _close(fc.model_info["fp"]["center_mean"], 12.432125)
        _close(fc.params["Intercept"], 1.22941360839841)
        # powers(-1 0 1): m = 1 deviance 611.187679778
        fp = sp.fracpoly("yy ~ x1", d, variable="z", powers=[-1, 0, 1])
        _close(
            fp.model_info["fp"]["comparison"].loc["m = 1", "deviance"], 611.187679778
        )

    def test_nonpositive_refused(self):
        # fp <x1>: "x1 incorrectly scaled"
        with pytest.raises(MethodIncompatibility, match="nonpositive"):
            sp.fracpoly("ly ~ 1", _d1(), variable="x1")


# ---------------------------------------------------------------------------
# Baum C4: sureg constraints and cross-equation tests; POE C3f: reg3, 2sls
# ---------------------------------------------------------------------------

EQS = {
    "y1": ("y1", ["x1", "x2"]),
    "y2": ("y2", ["x1", "x3"]),
    "y3": ("y3", ["x1", "x2", "x3"]),
}
CONS = ["[y1]x1 = [y2]x1", "[y1]x1 = [y3]x1", "[y3]x2 + [y3]x3 = 0.1"]


class TestSureg:
    def test_cross_equation_test_is_chi2(self):
        # sureg (y1 x1 x2) (y2 x1 x3) (y3 x1 x2 x3)
        # test ([y1]x1 = [y2]x1) ([y1]x1 = [y3]x1): chi2(2) = 10.8473617219043
        res = sp.sureg(EQS, _d3())
        t = sp.test(res, CONS[:2])
        _close(t["chi2"], 10.8473617219043)
        _close(t["pvalue"], 0.00441088089096578)
        assert t["distribution"] == "chi2"
        # e(V)[1,4] = cov(y1:x1, y2:x1)
        _close(res.vcov.loc["y1:x1", "y2:x1"], 0.00703246083113863)

    def test_constraints(self):
        d = _d3()
        # constraint 1-2; sureg ..., c(1 2)
        c = sp.sureg(EQS, d, constraints=CONS[:2])
        _close(c.params["y1:x1"], 0.481063327749847)
        _close(c.std_errors["y1:x1"], 0.0908532455634163)
        _close(c.params["y3:x3"], -0.354118603285637)
        _close(c.std_errors["y2:x3"], 0.0819357028711367)
        assert c.params["y2:x1"] == pytest.approx(c.params["y1:x1"], abs=1e-12)

    def test_constraints_dfk_small_and_isure(self):
        d = _d3()
        # sureg ..., c(1 2 3) dfk small  (df_r = 350)
        c = sp.sureg(EQS, d, constraints=CONS, dfk=True, small=True)
        _close(c.params["y1:x1"], 0.47009893061165)
        _close(c.std_errors["y1:x1"], 0.0922151762465854)
        _close(c.params["y3:x2"], 0.364467808820263)
        assert c.params["y3:x2"] + c.params["y3:x3"] == pytest.approx(0.1, abs=1e-12)
        assert c.df_resid == 350
        # sureg ..., c(1 2) dfk
        b = sp.sureg(EQS, d, constraints=CONS[:2], dfk=True)
        _close(b.params["y1:x1"], 0.479783340490202)
        # sureg ..., c(1 2) isure (iterated to tol 1e-8)
        i = sp.sureg(EQS, d, constraints=CONS[:2], method="iterative")
        _close(i.params["y1:x1"], 0.479621357049923, 1e-6)
        _close(i.std_errors["y1:x1"], 0.091078554878736, 1e-6)

    def test_bad_constraints(self):
        d = _d3()
        with pytest.raises(MethodIncompatibility):
            sp.sureg(EQS, d, constraints=["[y1]x1 = [y2]x1", "[y2]x1 = [y1]x1"])
        with pytest.raises(MethodIncompatibility):
            sp.sureg(EQS, d, constraints=["[y1]x9 = 0"])
        with pytest.raises(MethodIncompatibility):
            sp.sureg(EQS, d, constraints=CONS[:1], method="ols")


class TestThreeSls2sls:
    def test_reg3_2sls(self):
        # reg3 (y1 y2 x1) (y2 y1 x3), 2sls  (dfk small by default in Stata)
        d = _d3()
        eqs = {"y1": ("y1", ["x1"], ["y2"]), "y2": ("y2", ["x3"], ["y1"])}
        r = sp.three_sls(
            eqs, d, instruments=["x1", "x3"], method="2sls", dfk=True, small=True
        )
        _close(r.params["y1:y2"], 0.148551235419113)
        _close(r.std_errors["y1:y2"], 0.506945216238187)
        _close(r.std_errors["y2:y1"], 0.675687795413775)
        assert r.df_resid == 234
        assert r.vcov.loc["y1:y2", "y2:y1"] == 0.0
        # reg3 ..., 2sls nodfk nosmall
        r0 = sp.three_sls(eqs, d, instruments=["x1", "x3"], method="2sls")
        _close(r0.std_errors["y1:y2"], 0.500568293003173)
        with pytest.raises(MethodIncompatibility):
            sp.three_sls(eqs, d, instruments=["x1", "x3"], method="liml")


# ---------------------------------------------------------------------------
# Baum C8: nnest, levpredict, cfregress; POE C3e: xttest0
# ---------------------------------------------------------------------------


class TestNnest:
    def test_matches_stata_nnest(self):
        # regress ly x1 x2; nnest g yb
        out = sp.nnest("ly ~ x1 + x2", "ly ~ g + yb", data=_d1())
        _close(out.loc["J: H0 M1 / H1 M2", "statistic"], 4.767395338877241)
        _close(out.loc["J: H0 M2 / H1 M1", "statistic"], 9.591811523754238)
        _close(out.loc["Cox: H0 M1 / H1 M2", "statistic"], -8.072559180832)
        _close(out.loc["Cox: H0 M2 / H1 M1", "statistic"], -52.05184139073357)
        _close(out.loc["J: H0 M1 / H1 M2", "pvalue"], 2.62612131320e-06, 1e-9)

    def test_matches_lmtest(self):
        # lmtest::jtest(m1, m2); lmtest::coxtest(m1, m2) with
        # m1 <- lm(ly ~ x1 + x2), m2 <- lm(ly ~ x1 + g + yb)
        d = _d1()
        m1 = sp.regress("ly ~ x1 + x2", data=d)
        out = sp.nnest(m1, "ly ~ x1 + g + yb", data=d)
        _close(out.loc["J: H0 M1 / H1 M2", "estimate"], 1.12408808120305)
        _close(out.loc["J: H0 M1 / H1 M2", "se"], 0.227671445878501)
        _close(out.loc["Cox: H0 M1 / H1 M2", "estimate"], -8.59296363214253)
        _close(out.loc["Cox: H0 M1 / H1 M2", "se"], 0.623819131633304)
        _close(out.loc["Cox: H0 M1 / H1 M2", "pvalue"], 3.6154410341834e-43, 1e-6)

    def test_different_outcomes_refused(self):
        with pytest.raises(MethodIncompatibility):
            sp.nnest("ly ~ x1", "yc ~ x2", data=_d1())


def test_levpredict_matches_stata():
    # regress ly x1 x2; levpredict wn; levpredict wd, duan
    d = _d1()
    fit = sp.regress("ly ~ x1 + x2", data=d)
    wn = sp.levpredict(fit)
    wd = sp.levpredict(fit, method="duan")
    _close(wn.mean(), 5.2786514780836)
    _close(wn.iloc[0], 6.65193691181519)
    _close(wd.mean(), 5.26341363153522)
    _close(wd.iloc[0], 6.63273481174616)
    assert wd.attrs["factor"] == pytest.approx(
        np.mean(np.exp(fit.data_info["residuals"]))
    )
    with pytest.raises(MethodIncompatibility):
        sp.levpredict(fit, method="smear")


def test_xttest0_matches_stata_unbalanced():
    # xtset id t; xtreg y x, re; xttest0 -> r(lm) 6.644300422900445,
    # r(p) .0049736765016987
    re = sp.panel(_d4(), "y ~ x", entity="id", time="t", method="re")
    out = sp.xttest0(re)
    _close(out["chibar2"], 6.644300422900445)
    _close(out["pvalue"], 0.0049736765016987)
    fe = sp.panel(_d4(), "y ~ x", entity="id", time="t", method="fe")
    with pytest.raises(MethodIncompatibility):
        sp.xttest0(fe)


class TestCfregress:
    ENDOG = {"d1": ["z1", "z2"], "d2": ["z3"]}

    def test_matches_stata_gmm_robust(self):
        # Stata 18 gmm on the control-function moments, onestep vce(robust):
        # (d1 - {p1: x z1 z2 _cons}) (d2 - {p2: x z3 _cons})
        # (y - {b: x d1 d2 _cons} - {r1}*v1 - {r2}*v2) (v1*u) (v2*u)
        f = sp.cfregress(_d5(), "y", exog=["x"], endog=self.ENDOG)
        _close(f.params["d1"], 0.490303880549756)
        _close(f.std_errors["d1"], 0.0649834886810002)
        _close(f.std_errors["d2"], 0.0694216958624147)
        _close(f.params["cf_d1"], 0.434314515282329)
        _close(f.std_errors["cf_d2"], 0.0806283590857037)
        _close(f.model_info["first_stage"]["d1"]["se"]["z1"], 0.0645825314596101)
        # test [r1]_cons [r2]_cons: chi2(2) = 42.33
        assert f.model_info["endogeneity_test"]["chi2"] == pytest.approx(
            42.33, abs=0.005
        )

    def test_cluster_and_2sls_identity(self):
        d = _d5()
        # gmm ..., vce(cluster cl)
        f = sp.cfregress(
            d, "y", exog=["x"], endog=self.ENDOG, vce="cluster", cluster="cl"
        )
        _close(f.std_errors["x"], 0.0919153074202706)
        _close(f.std_errors["cf_d1"], 0.0551127456278299)
        # common instruments: coefficients = 2SLS
        # (ivregress 2sls y x (d1 d2 = z1 z2 z3))
        z = ["z1", "z2", "z3"]
        g = sp.cfregress(d, "y", exog=["x"], endog={"d1": z, "d2": z})
        _close(g.params["d1"], 0.4922721, 1e-6)  # Stata display precision
        _close(g.params["d2"], -0.3221351, 1e-6)

    def test_errors(self):
        d = _d5()
        with pytest.raises(MethodIncompatibility):
            sp.cfregress(d, "y", exog=["x"], endog={"d1": ["x"]})
        with pytest.raises(MethodIncompatibility):
            sp.cfregress(d, "y", exog=["x"], endog=self.ENDOG, vce="cluster")
