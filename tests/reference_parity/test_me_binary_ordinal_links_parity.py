"""``sp.meprobit``, ``sp.mecloglog`` and ``sp.meoprobit`` against Stata 18
and R glmmTMB / ordinal::clmm.

Data: ``tests/fixtures/book_dec05r2_multilevel/{toenail,schiz}.csv``, read
by Stata with ``import delimited ..., asdouble``;
``gen double trt_month = treatment*month``; for schiz
``recode imps (0/2.4=1) (2.5/4.4=2) (4.5/5.4=3) (5.5/7=4), gen(impso)``,
``gen double weeksqrt = sqrt(week)``,
``gen double interact = weeksqrt*treatment``.  Commands next to the numbers or
in ``_fixtures/_generate_me_links_{Stata.do,R.R}``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "book_dec05r2_multilevel"
X = ["treatment", "month", "trt_month"]


def _reference(name: str) -> dict:
    path = Path(__file__).parent / "_fixtures" / name
    return dict(json.loads(path.read_text(encoding="utf-8")))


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
    # glmmTMB at a zero gradient (me_links_R.json). Stata meprobit ...,
    # intmethod(laplace) stops at e(ll) -644.0454365216 (2.3e-7 lower,
    # var(_cons) 1.2e-4 away), so glmmTMB is the reference.
    ref = _reference("me_links_R.json")
    fit = sp.meprobit(_toenail(), "outcome", X, "patient")
    assert fit.log_likelihood == pytest.approx(ref["ll"], rel=1e-11)
    np.testing.assert_allclose(fit.fixed_effects, ref["b"], rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors, ref["se"], rtol=1e-6)
    var, se = fit.variance_components, fit.variance_components_se
    assert var["var(_cons)"] == pytest.approx(ref["var"], rel=1e-6)
    assert se["var(_cons)"] == pytest.approx(ref["se_var"], rel=1e-6)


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


def test_meoprobit_aghq_matches_stata() -> None:
    ref = _reference("me_links_Stata.json")["meoprobit_q30"]
    fit = sp.meoprobit(
        _schiz(), "impso", ["weeksqrt", "treatment", "interact"], "id", nAGQ=30
    )
    assert fit.log_likelihood == pytest.approx(ref["ll"], rel=1e-12)
    # Stata: slopes, cutpoints, var(_cons)
    b = [*fit.fixed_effects, *fit.thresholds, fit.variance_components["var(_cons)"]]
    se = [
        *fit.std_errors,
        *fit.thresholds_se,
        fit.variance_components_se["var(_cons)"],
    ]
    np.testing.assert_allclose(b, list(ref["b"].values()), rtol=1e-6)
    np.testing.assert_allclose(se, list(ref["se"].values()), rtol=1e-6)


def test_meoprobit_10_points_matches_clmm() -> None:
    # R: clmm(..., link = "probit", nAGQ = 10): logLik -1699.7365716239.
    fit = sp.meoprobit(
        _schiz(), "impso", ["weeksqrt", "treatment", "interact"], "id", nAGQ=10
    )
    assert fit.log_likelihood == pytest.approx(-1699.7365716239, rel=1e-11)
