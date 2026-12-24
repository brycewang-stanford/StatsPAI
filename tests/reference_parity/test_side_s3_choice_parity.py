"""R side of the discrete choice and latent variable models.

Reference: survival ``coxph``, VGAM ``rrvglm`` / ``vglm``, mlogit
``hmftest``, gmnl, lavaan ``sem``, lme4 ``glmer``, and the same likelihoods
written with ``pbivnorm`` and Gauss-Hermite rules of statmod.
``_fixtures/_generate_side_s3_choice.R`` writes ``side_s3_choice_R.json``.
Estimates are compared in standard errors (1e-6 of one), standard errors at
1e-6 relative, log-likelihoods at 1e-9.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "side_s3_choice_R.json").read_text(encoding="utf-8"))

_VCE = (
    ({}, "se"),
    ({"vce": "robust"}, "se_robust"),
    ({"cluster": "g"}, "se_cluster"),
)


def read(name):
    return pd.read_csv(FIX / name)


def close(ours, ref, rtol=1e-6, atol=0.0):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


def compare(fit, ref, names, se="se", factor=1.0):
    b, s = np.array(ref["b"], float), np.array(ref[se], float) * factor
    close(fit.params[names] / s, b / s, rtol=0, atol=1e-6)
    close(fit.std_errors[names], s)


def loglik(fit):
    return fit.loglik if hasattr(fit, "loglik") else fit.model_info["log_likelihood"]


@pytest.mark.parametrize(
    "case, y, ties",
    [
        ("full", "rank", "exact"),
        ("tied_efron", "tied", "efron"),
        ("tied_breslow", "tied", "breslow"),
        ("partial_efron", "partial", "efron"),
        ("partial_breslow", "partial", "breslow"),
    ],
)
def test_rologit_matches_coxph(case, y, ties):
    """The partial likelihood of a Cox model stratified by respondent. The
    ``exact`` ties of coxph are the conditional logit's, not the marginal
    likelihood of rologit, so that option is compared without ties."""
    ref = R["rologit"][case]
    fit = sp.rologit(f"{y} ~ a + c", data=read("b7_rank.csv"), group="id", ties=ties)
    compare(fit, ref, ["a", "c"])
    info = fit.model_info
    close([info["ll"], info["ll_null"]], [ref["ll"], ref["ll0"]], rtol=1e-10)


def test_slogit_matches_rrvglm():
    """rrvglm fixes other corners of the same rank-one coefficient matrix:
    the slopes of the outcomes and the likelihood are compared with it, the
    parameters and standard errors with the likelihood maximised in R."""
    d, ref = read("b7_discrete.csv"), R["slogit"]
    names = ["x1", "x2", "b", "/phi1_2", "/phi1_3", "/theta1", "/theta2", "/theta3"]
    fit = sp.slogit("y ~ x1 + x2 + b", data=d)
    compare(fit, ref, names)
    close([fit.model_info["ll"]] * 2, [ref["ll"], ref["pkg_ll"]], rtol=1e-10)
    slopes = -np.outer([1, *fit.params[["/phi1_2", "/phi1_3"]]], fit.params[names[:3]])
    close(slopes, ref["pkg_slopes"])
    for kw, se in (({"vce": "robust"}, "se_robust"), ({"cluster": "g"}, "se_cluster")):
        compare(sp.slogit("y ~ x1 + x2 + b", data=d, **kw), ref, names, se)
    two = sp.slogit("y ~ x1 + x2 + b", data=d, dimension=2)
    close(two.model_info["ll"], ref["rank2_ll"], rtol=1e-10)
    p = two.params
    phi = np.array([[1, 0], [0, 1], [p["/phi1_3"], p["/phi2_3"]]])
    beta = np.array([[p[f"dim{k}:{v}"] for v in ("x1", "x2", "b")] for k in (1, 2)])
    close(-phi @ beta, ref["rank2_slopes"])


def test_mlogtest_matches_vgam_and_hmftest():
    fit = sp.mlogit("y ~ x1 + x2 + b", data=read("b7_discrete.csv"), base_value=1)
    ref = R["mlogtest"]
    tests = ["wald", "lr", "combine", "lrcombine", "hausman"]
    got = sp.mlogtest(fit, test=tests)
    for name in tests[:4]:
        close(got[name]["chi2"], ref[name])
    hausman = got["hausman"].set_index("term").loc[["2", "3", "4"]]
    close(hausman["chi2"], ref["hausman"])
    # hmftest itself: a nearly singular difference magnifies mlogit's
    # stopping error in the first of the three
    assert hausman["chi2"].tolist() == pytest.approx(
        [r[0] for r in ref["hmf"]], rel=1e-5
    )
    close(hausman["df"], [r[1] for r in ref["hmf"]])
    # outcome 2: a negative statistic; hmftest prints p = 1, we give none
    close(hausman["pvalue"][["3", "4"]], [r[2] for r in ref["hmf"][1:]])
    assert ref["hmf"][0][2] == 1 and np.isnan(hausman["pvalue"]["2"])


def test_mixlogit_matches_gmnl():
    """The same 40 Halton points per person on both sides."""
    ref, names = R["mixlogit"], ["c", "mean_a", "mean_b", "sd_a", "sd_b"]

    def fn(robust):
        return sp.mixlogit(
            read("b7_mixed.csv"), y="choice", chid="case", panel_id="pid",
            x_fixed=["c"], x_random=["a", "b"], n_draws=40, halton_burn=15,
            halton_shift=False, robust=robust, tol=1e-11, maxiter=1000,
        )  # fmt: skip

    fit = fn(False)
    compare(fit, ref["ml"], names)
    compare(fit, ref["pkg"], names)
    close([loglik(fit)] * 2, [ref["ml"]["ll"], ref["pkg"]["ll"]], rtol=1e-10)
    compare(fn(True), ref["ml"], names, "se_robust")


def test_mprobit_independent_matches_quadrature_in_r():
    w = read("b7_discrete.csv")
    d = w.loc[w.index.repeat(4)].reset_index(names="id")
    d["alt"] = np.tile([1, 2, 3, 4], len(w))
    d["c"] = (d["alt"] == d["y"]).astype(int)
    ref = R["mprobit"]["independent"]
    names = [f"{j}:{v}" for j in (2, 3, 4) for v in ("_cons", "x1", "x2", "b")]
    for kw, se in _VCE:
        fit = sp.mprobit(
            d, y="c", case_vars=["x1", "x2", "b"], chid="id", alt="alt",
            correlation="independent", stddev="homoskedastic", n_points=40, **kw,
        )  # fmt: skip
        compare(fit, ref, names, se)
    close(loglik(fit), ref["ll"], rtol=1e-9)


def test_mprobit_unstructured_matches_pbivnorm():
    """With three alternatives the choice probability is one bivariate
    normal probability."""
    d, ref = read("b7_mixed.csv"), R["mprobit"]["unstructured"]
    names = ["a", "b", "c", "2:_cons", "3:_cons", "lnl2_2", "l2_1"]
    for kw, se in (({}, "se"), ({"cluster": "pid"}, "se_cluster")):
        fit = sp.mprobit(
            d, "choice", ["a", "b", "c"], chid="case", alt="alt", n_points=64, **kw
        )
        compare(fit, ref, names, se)
    close(loglik(fit), ref["ll"], rtol=1e-9)


#: lavaan's names of our parameters
_SEM = {
    "y2:L": "L=~y2", "y4:L": "L=~y4", "L:x": "L~x", "L:z": "L~z", "y2:w": "y2~w",
    "/var(e.y1)": "y1~~y1", "/var(e.y2)": "y2~~y2", "/var(e.y4)": "y4~~y4",
    "/var(e.L)": "L~~L", "y1:_cons": "y1~1", "y2:_cons": "y2~1", "y4:_cons": "y4~1",
}  # fmt: skip
_CME = {
    "lin:xt": "lin~X", "lin:z": "lin~z", "lin:_cons": "lin~1", "xt:z": "X~z",
    "xt:_cons": "X~1", "/var(e.xt)": "X~~X", "/var(e.lin)": "lin~~lin",
    "/var(error)": "w1~~w1",
}  # fmt: skip


def _lavaan(ref, names):
    at = [ref["names"].index(v) for v in names.values()]
    return {k: np.array(ref[k])[at] for k in ("b", "se", "se_robust")}


def test_gsem_matches_lavaan_and_glmer():
    d, ref = read("latent_models.csv"), R["gsem"]
    model = ["L =~ y1 + y2 + y4", "L ~ x + z", "y2 ~ w"]
    names, ml = list(_SEM), ref["sem_ml"]
    for kw, se in _VCE:
        fit = sp.gsem(model, d, **kw)
        compare(fit, ml, names, se)
    close([fit.loglik] * 2, [ml["ll"], ref["sem"]["ll"]], rtol=1e-10)
    # lavaan's own numbers: it stops 2e-6 standard errors from that maximum,
    # and its robust errors have no n / (n - 1)
    want, n = _lavaan(ref["sem"], _SEM), len(d)
    assert np.max(np.abs(fit.params[names] - want["b"]) / want["se"]) < 1e-5
    assert np.array(ml["se"]) == pytest.approx(want["se"], rel=1e-5)
    robust = want["se_robust"] * np.sqrt(n / (n - 1))
    assert np.array(ml["se_robust"]) == pytest.approx(robust, rel=1e-5)
    for y, x, family, key in (
        ("c1", "x", "poisson", "poisson"),
        ("b1", "z", "logit", "logit"),
    ):
        names = [f"{y}:_cons", f"{y}:{x}", "/var(M)"]
        for kw, se in _VCE:
            fit = sp.gsem(
                [f"{y} ~ {x} + 1*M"], d, family={y: family}, latent="M", group="id",
                intpoints=30, **kw,
            )  # fmt: skip
            compare(fit, ref[key], names, se)
        close(fit.loglik, ref[key]["ll"], rtol=1e-9)
        # glmer stops within 1e-5 standard errors of that maximum
        gap = fit.params[names].to_numpy() - ref[key]["pkg"]["b"]
        assert np.max(np.abs(gap) / ref[key]["se"]) < 1e-5


def test_cme_matches_lavaan_and_quadrature_in_r():
    d, ref = read("mismeasured.csv"), R["cme"]
    ws = {"xt": ["w1", "w2", "w3"]}
    fit = sp.cme("lin ~ xt + z", d, measurements=ws)
    want = _lavaan(ref["gaussian"], _CME)
    compare(fit, want, list(_CME))
    close(fit.loglik, ref["gaussian"]["ll"], rtol=1e-10)
    for y, family in (("count", "poisson"), ("bin", "logit"), ("pos", "gamma")):
        names = [f"{y}:_cons", f"{y}:z", f"{y}:xt", "xt:_cons", "xt:z"]
        names += ["/var(e.xt)", "/var(error)"] + ["/logs"] * (family == "gamma")
        for kw, se in _VCE:
            fit = sp.cme(
                f"{y} ~ xt + z", d, measurements=ws, family=family, intpoints=25, **kw
            )
            compare(fit, ref[family], names, se)
        close(fit.loglik, ref[family]["ll"], rtol=1e-9)
