"""The linear engine against Stata 18 on the same bytes.

Iterated GMM (``ivregress gmm, igmm``), weighted absorption in IV
(``ivreghdfe [aw]/[fw], absorb()``), Hansen J with fewer clusters than
moments (``ivreg2, partial()``), LIML, weighted HC2 with Bell-McCaffrey
degrees of freedom (``regress [aw]/[pw], vce(hc2, dfadjust)``) and pooled
Driscoll-Kraay (``xtscc``). Data and reference values:
``_fixtures/_generate_linear_engine_data.py`` and
``_fixtures/_generate_linear_engine_Stata.do``.
"""

import warnings
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "linear_engine_data.csv")
SMALL = pd.read_csv(FIX / "linear_engine_hc2_data.csv")
_raw = pd.read_csv(FIX / "linear_engine_Stata.csv", skipinitialspace=True)
REF = {(r.spec, r.stat, r.term): float(r.value) for r in _raw.itertuples()}

# Both programs solve the same closed form in double precision.
TOL = 1e-11

WEIGHTS = {
    "none": {},
    "aw": {"weights": "w", "weights_as": "analytic"},
    "pw": {"weights": "w", "weights_as": "sampling"},
    "fw": {"weights": "fw", "weights_as": "frequency"},
}
VCE = {"iid": {}, "robust": {"robust": "hc1"}, "cluster": {"cluster": "c"}}


def _fit(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _check(res, spec, terms, tol=TOL):
    for t in terms:
        ours = "Intercept" if t == "_cons" else t
        assert res.params[ours] == pytest.approx(REF[spec, "b", t], rel=tol)
        assert res.std_errors[ours] == pytest.approx(REF[spec, "se", t], rel=tol)


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("vce", ["robust", "cluster"])
@pytest.mark.parametrize("wt", list(WEIGHTS))
def test_iterated_gmm_matches_ivregress_igmm(wt, vce, small):
    res = _fit(
        sp.iv,
        "y ~ (d + d2 ~ z1 + z2 + z3) + x1",
        data=DATA,
        method="igmm",
        small=small,
        gmm_tol=1e-13,
        **WEIGHTS[wt],
        **VCE[vce],
    )
    spec = f"igmm:{wt}:{vce}:{'small' if small else ''}"
    _check(res, spec, ["d", "d2", "x1", "_cons"])
    J = res.diagnostics["Hansen J statistic"]
    assert J == pytest.approx(REF[spec, "e", "J"], rel=1e-9)
    assert res.model_info["gmm_converged"]


@pytest.mark.parametrize("vce", list(VCE))
@pytest.mark.parametrize("wt", ["aw", "fw"])
def test_weighted_absorption_matches_ivreghdfe(wt, vce):
    res = _fit(
        sp.iv,
        "y ~ x1 + (d + d2 ~ z1 + z2 + z3)",
        data=DATA,
        absorb=["f", "t"],
        **WEIGHTS[wt],
        **VCE[vce],
    )
    spec = f"absorb:{wt}:{vce}"
    # reghdfe stops its own iterations at 1e-8 relative change by default;
    # the agreement reached is about 1e-11.
    _check(res, spec, ["d", "d2", "x1"], tol=1e-9)
    if vce != "iid":
        F = res.diagnostics["KP rk Wald F"]
        assert F == pytest.approx(REF[spec, "e", "widstat"], rel=1e-8)
        J = res.diagnostics["Hansen J statistic"]
        assert J == pytest.approx(REF[spec, "e", "j"], rel=1e-7)


def test_weighted_absorption_liml_and_gmm_match_ivreghdfe():
    kw = dict(data=DATA, absorb=["f", "t"], **WEIGHTS["aw"])
    liml = _fit(sp.iv, "y ~ x1 + (d ~ z1 + z2 + z3)", method="liml", **kw)
    _check(liml, "absorb:aw:liml", ["d", "x1"], tol=1e-9)
    kappa = REF["absorb:aw:liml", "e", "kclass"]
    assert liml.model_info["kappa"] == pytest.approx(kappa, rel=1e-10)
    gmm = _fit(
        sp.iv,
        "y ~ x1 + (d ~ z1 + z2 + z3)",
        method="gmm",
        robust="hc1",
        gmm_vcov="efficient",
        **kw,
    )
    _check(gmm, "absorb:aw:gmm2s", ["d", "x1"], tol=1e-8)


@pytest.mark.parametrize("vce", [{}, {"robust": "hc1"}, {"cluster": "c"}])
def test_weighted_absorption_equals_weighted_dummies(vce):
    kw = dict(data=DATA, **WEIGHTS["aw"], **vce)
    a = _fit(sp.iv, "y ~ x1 + (d + d2 ~ z1 + z2 + z3)", absorb=["f", "t"], **kw)
    b = _fit(sp.iv, "y ~ x1 + C(f) + C(t) + (d + d2 ~ z1 + z2 + z3)", **kw)
    for t in ("d", "d2", "x1"):
        assert a.params[t] == pytest.approx(b.params[t], rel=1e-10)
        assert a.std_errors[t] == pytest.approx(b.std_errors[t], rel=1e-10)


def test_hansen_j_with_fewer_clusters_than_moments():
    """The moment covariance is singular (7 clusters, 13 moments). With the
    exogenous regressors partialled out it is not, and the statistic is the
    one ``ivreg2, partial()`` reports; it used to be a rounding residue."""
    fml = "y ~ x1 + C(t) + (d ~ z1 + z2 + z3)"
    res = _fit(sp.iv, fml, data=DATA, cluster="g")
    _check(res, "fewclusters", ["d"])
    J = res.diagnostics["Hansen J statistic"]
    assert J == pytest.approx(REF["fewclusters", "e", "j"], rel=1e-9)
    # Efficient GMM needs the inverse of that matrix: Stata refuses, r(498)
    assert REF["fewclusters_gmm", "rc", "rc"] == 498
    with pytest.raises(DataInsufficient, match="cluster"):
        _fit(sp.iv, fml, data=DATA, cluster="g", method="gmm")


@pytest.mark.parametrize("vce", ["unadjusted", "robust", "cluster"])
def test_liml_matches_ivregress(vce):
    kw = {} if vce == "unadjusted" else VCE[vce]
    fml = "y ~ x1 + (d ~ z1 + z2 + z3)"
    res = _fit(sp.liml, fml, data=DATA, **kw)
    _check(res, f"liml:{vce}", ["d", "x1", "_cons"])
    kappa = REF[f"liml:{vce}", "e", "kappa"]
    assert res.model_info["kappa"] == pytest.approx(kappa, rel=1e-13)


@pytest.mark.parametrize("wt", ["none", "aw", "pw", "pw10", "fw"])
def test_hc2_dfadjust_with_weights_matches_regress(wt):
    """``pw10`` is ``pw`` with every weight times ten: Stata's degrees of
    freedom grow with the scale of sampling weights (33 to 341 for ``x``),
    and so do these."""
    kw = dict(WEIGHTS[wt.replace("10", "")])
    if wt == "pw10":
        kw["weights"] = "w10"
    res = _fit(sp.regress, "y ~ x + z", data=SMALL, robust="hc2", dfadjust=True, **kw)
    spec = f"hc2:{wt}"
    _check(res, spec, ["x", "z", "_cons"])
    df = res.data_info["df_by_coefficient"]
    for t in ("x", "z", "_cons"):
        ours = "Intercept" if t == "_cons" else t
        assert df[ours] == pytest.approx(REF[spec, "df", t], rel=1e-10)
        assert res.pvalues[ours] == pytest.approx(REF[spec, "p", t], rel=1e-9)


@pytest.mark.parametrize("lag", [1, 3])
def test_feols_driscoll_kraay_matches_xtscc(lag):
    panel = pd.read_csv(FIX / "panel_hac_data.csv")
    res = _fit(
        sp.feols,
        "y ~ x + x2",
        panel,
        vcov="DK",
        vcov_kwargs={"time_id": "t", "lag": lag},
        backend="native",
    )
    _check(res, f"xtscc:{lag}", ["x", "x2", "_cons"])
    assert res.data_info["df_inference"] == REF[f"xtscc:{lag}", "e", "df_r"]


@pytest.mark.parametrize(
    "line, spec, terms",
    [
        (
            "ivregress gmm y x1 (d d2 = z1 z2 z3), igmm wmatrix(robust) small",
            "igmm:none:robust:small",
            ["d", "d2", "x1", "_cons"],
        ),
        (
            "ivregress gmm y x1 (d d2 = z1 z2 z3) [pw=w], igmm wmatrix(cluster c)",
            "igmm:pw:cluster:",
            ["d", "d2", "x1", "_cons"],
        ),
    ],
)
def test_the_command_itself_translates(line, spec, terms):
    call = sp.from_stata(line)
    assert call["arguments"]["method"] == "igmm"
    assert not call["untranslated_options"]
    res = _fit(sp.iv, data=DATA, **call["arguments"])
    # translated calls iterate to 1e-10 standard errors, the fixture to 1e-13
    _check(res, spec, terms, tol=1e-9)


@pytest.mark.parametrize("wt", ["aw", "pw"])
def test_the_hc2_command_translates_with_its_weight_type(wt):
    """The two weight types differ in the degrees of freedom only."""
    call = sp.from_stata(f"regress y x z [{wt}=w], vce(hc2, dfadjust)")
    res = _fit(sp.regress, data=SMALL, **call["arguments"])
    df = res.data_info["df_by_coefficient"]["x"]
    assert df == pytest.approx(REF[f"hc2:{wt}", "df", "x"], rel=1e-10)
