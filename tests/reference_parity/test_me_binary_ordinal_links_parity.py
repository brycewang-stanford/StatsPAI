"""``sp.meprobit``, ``sp.mecloglog`` and ``sp.meoprobit`` against Stata 18
and R glmmTMB / ordinal::clmm.

Data: ``tests/fixtures/book_dec05r2_multilevel/{toenail,schiz}.csv``, read
by Stata with ``import delimited ..., asdouble``;
``gen double trt_month = treatment*month``; for schiz
``recode imps (0/2.4=1) (2.5/4.4=2) (4.5/5.4=3) (5.5/7=4), gen(impso)``,
``gen double weeksqrt = sqrt(week)``,
``gen double interact = weeksqrt*treatment``.  Commands next to the numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "book_dec05r2_multilevel"
X = ["treatment", "month", "trt_month"]


def _toenail() -> pd.DataFrame:
    d = pd.read_csv(FIX / "toenail.csv")
    d["trt_month"] = d["treatment"] * d["month"]
    return d


def _schiz() -> pd.DataFrame:
    d = pd.read_csv(FIX / "schiz.csv")
    d["impso"] = (
        pd.cut(d["imps"], [-np.inf, 2.45, 4.45, 5.45, np.inf], labels=False) + 1
    )
    d["weeksqrt"] = np.sqrt(d["week"])
    d["interact"] = d["weeksqrt"] * d["treatment"]
    return d


def test_meprobit_laplace_matches_glmmtmb() -> None:
    # R: glmmTMB(outcome ~ treatment + month + trt_month + (1|patient),
    #    family = binomial(link = "probit")): logLik -644.045436338,
    #    beta -1.1007335577151 -0.1739141107080 -0.1893312664036
    #    -0.0610597401279; SE 0.3227367299251 0.3538719064223
    #    0.0207279724947 0.0309261710349; var 4.41694716007 (SE 1.11494698027).
    # Stata meprobit ..., intmethod(laplace) stops at e(ll) -644.0454365216
    # (2.3e-7 lower, var(_cons) 1.2e-4 away), so glmmTMB is the reference.
    fit = sp.meprobit(_toenail(), "outcome", X, "patient")
    assert fit.log_likelihood == pytest.approx(-644.045436338, rel=1e-10)
    # Tolerance 1e-5 on the estimates: glmmTMB's nlminb stops 4e-8 below
    # our log-likelihood (flat surface); 5e-6 on the standard errors.
    np.testing.assert_allclose(
        fit.fixed_effects.to_numpy(),
        [-1.1007335577151, -0.1739141107080, -0.1893312664036, -0.0610597401279],
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        fit.std_errors.to_numpy(),
        [0.3227367299251, 0.3538719064223, 0.0207279724947, 0.0309261710349],
        rtol=5e-6,
    )
    assert fit.variance_components["var(_cons)"] == pytest.approx(
        4.41694716007, rel=2e-6
    )
    assert fit.variance_components_se["var(_cons)"] == pytest.approx(
        1.11494698027, rel=2e-6
    )


def test_mecloglog_laplace_matches_stata() -> None:
    # Stata: mecloglog outcome treatment month trt_month || patient:,
    #   intmethod(laplace): e(b) -.160943739123079 -.330836577339715
    #   -.1080499473439 -2.07002010709953, var(_cons) 11.0657554723028;
    #   SE .494243041091506 .0379176983787785 .0568099823126713
    #   .41816863581465, 2.39679824625603.
    # glmmTMB(..., binomial(link = "cloglog")): logLik -615.002607857.
    # (Stata's e(ll) -615.0026067307 is 1.1e-6 above its own Laplace value
    # at the same estimates; glmmTMB's likelihood is the reference.)
    fit = sp.mecloglog(_toenail(), "outcome", X, "patient")
    assert fit.link == "cloglog"
    assert fit.log_likelihood == pytest.approx(-615.002607857, rel=1e-10)
    # Tolerance 1e-6: Stata's ML convergence rule (flat in var(_cons)).
    np.testing.assert_allclose(
        fit.fixed_effects.to_numpy(),
        [-2.07002010709953, -0.160943739123079, -0.330836577339715, -0.1080499473439],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        fit.std_errors.to_numpy(),
        [0.41816863581465, 0.494243041091506, 0.0379176983787785, 0.0568099823126713],
        rtol=1e-6,
    )
    assert fit.variance_components["var(_cons)"] == pytest.approx(
        11.0657554723028, rel=1e-6
    )
    assert fit.variance_components_se["var(_cons)"] == pytest.approx(
        2.39679824625603, rel=1e-6
    )


def test_meoprobit_aghq_matches_stata_and_clmm() -> None:
    # Stata: meoprobit impso weeksqrt treatment interact || id:,
    #   intmethod(mcaghermite) intpoints(10): e(ll) -1699.7365716241350,
    #   b -.459132545178252 -.0516682698219099 -.672261408049685,
    #   cuts -3.36637663529288 -1.6370660639766 -.426659565133042,
    #   var(_cons) 1.22738413950399; SE .0747096126598066 .179111266348972
    #   .0861153071609329, cuts .184006712860471 .164234576105175
    #   .157475744322937, var .145797226261346.
    # R: clmm(..., link = "probit", nAGQ = 10): logLik -1699.7365716239.
    fit = sp.meoprobit(
        _schiz(), "impso", ["weeksqrt", "treatment", "interact"], "id", nAGQ=10
    )
    assert fit.log_likelihood == pytest.approx(-1699.7365716239, rel=1e-11)
    # Tolerance 5e-6 relative / 1e-6 absolute: Stata's ML convergence rule;
    # treatment is near zero.
    np.testing.assert_allclose(
        fit.fixed_effects.to_numpy(),
        [-0.459132545178252, -0.0516682698219099, -0.672261408049685],
        rtol=5e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        fit.thresholds.to_numpy(),
        [-3.36637663529288, -1.6370660639766, -0.426659565133042],
        rtol=5e-6,
    )
    np.testing.assert_allclose(
        fit.std_errors.to_numpy(),
        [0.0747096126598066, 0.179111266348972, 0.0861153071609329],
        rtol=5e-6,
    )
    np.testing.assert_allclose(
        fit.thresholds_se.to_numpy(),
        [0.184006712860471, 0.164234576105175, 0.157475744322937],
        rtol=5e-6,
    )
    assert fit.variance_components["var(_cons)"] == pytest.approx(
        1.22738413950399, rel=5e-6
    )
    assert fit.variance_components_se["var(_cons)"] == pytest.approx(
        0.145797226261346, rel=5e-6
    )
