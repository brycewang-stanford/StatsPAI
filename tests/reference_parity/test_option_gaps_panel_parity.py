"""Spatial models with unstandardised weights, ``fect``'s ``force=``, random-
effects IV by variance components and instruments, panel LM tests, interflex,
Mendelian randomisation and RIF decompositions, by option value.

References: ``_fixtures/_generate_option_gaps_panel_R.R`` (spatialreg 1.4.3,
spdep 1.4.2, splm 1.6.5, plm 2.6.7, fect 2.4.1, interflex 1.4.0,
MendelianRandomization 0.10.0, TwoSampleMR 0.7.9) and
``_generate_option_gaps_panel_Stata.do`` (Stata 18 ``spregress``, SSC
``oaxaca_rif``). The tolerance is 1e-6 throughout; closed forms agree to
about 1e-14.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
TOL = 1e-6
R = json.loads((FX / "option_gaps_panel_R.json").read_text(encoding="utf-8"))
STATA = {}
with open(FX / "option_gaps_panel_Stata.csv", encoding="utf-8") as _fh:
    for _row in csv.DictReader(_fh):
        STATA.setdefault(_row["key"], {})[_row["coef"]] = (
            float(_row["b"]),
            float(_row["se"]),
        )


def _csv(name):
    return pd.read_csv(FX / f"option_gaps_panel_{name}.csv")


@pytest.fixture(scope="module")
def cross():
    return _csv("cs")


@pytest.fixture(scope="module")
def weights():
    return _csv("W").to_numpy(float)


@pytest.fixture(scope="module")
def long():
    return _csv("long")


def _close(ours, ref, tol=TOL, floor=0.0):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    assert ours.shape == ref.shape
    np.testing.assert_allclose(ours, ref, rtol=tol, atol=floor)


# ------------------------------------------------------------------ spatial
NAMES = {"(Intercept)": "const", "lag.x1": "W_x1", "lag.x2": "W_x2"}


@pytest.mark.parametrize("model", ["slx", "sar", "sem", "sac", "sdem"])
def test_cross_section_binary_weights(cross, weights, model):
    r = getattr(sp, model)(weights, cross, "y ~ x1 + x2", row_normalize=False)
    ref = R[f"cs_{model}"]
    _close([r.params[NAMES.get(t, t)] for t in ref["term"]], ref["b"])


def test_durbin_model_binary_weights(cross, weights):
    # Stata spregress, ivarlag(): the constant has no spatial lag. spatialreg
    # adds one when W is not row standardised (key cs_sdm_const), which for
    # binary weights is the number of neighbours.
    r = sp.sdm(weights, cross, "y ~ x1 + x2", row_normalize=False, vce="oim")
    ref = STATA["sdm"]
    names = {
        "y:x1": "x1",
        "y:x2": "x2",
        "y:_cons": "const",
        "B:x1": "W_x1",
        "B:x2": "W_x2",
        "B:y": "rho",
    }
    _close([r.params[v] for v in names.values()], [ref[k][0] for k in names])
    _close([r.std_errors[v] for v in names.values()], [ref[k][1] for k in names])


@pytest.mark.parametrize("transform,style", [("R", "W"), ("B", "B"), ("V", "S")])
def test_spatial_correlogram_styles(cross, weights, transform, style):
    w = sp.W({i: list(np.flatnonzero(row)) for i, row in enumerate(weights)})
    for method in ("I", "C"):
        tab = sp.spatial_correlogram(
            cross.y, w, 3, method=method, transform=transform
        ).iloc[:, 2:5]
        _close(tab.to_numpy(float), R[f"corgm_{method}_{style}"])
    if style == "S":
        tab = sp.spatial_correlogram(cross.y, w, 3, method="corr", transform="V")
        _close(tab.iloc[:, -1], R["corgm_corr_S"])


@pytest.mark.parametrize("effects,name", [("fe", "individual"), ("twoways", "twoways")])
@pytest.mark.parametrize("model,param", [("sar", "rho"), ("sem", "lambda")])
def test_panel_binary_weights(long, weights, effects, name, model, param):
    r = sp.spatial_panel(
        long,
        "y ~ x1 + x2",
        "id",
        "t",
        weights,
        model=model,
        effects=effects,
        row_normalize=False,
    )
    ref = R[f"sp_{model}_{name}"]
    terms = [param, "x1", "x2"]
    _close([r.params[t] for t in terms], ref["b"])
    _close([r.std_errors[t] for t in terms], ref["se"])


@pytest.mark.parametrize("unit,key", [("kkp", "kkp"), ("independent", "b")])
def test_panel_random_effects_binary_weights(long, weights, unit, key):
    # coefficients only: spml prints the GLS standard errors of the slopes,
    # ours come from the information matrix of all parameters
    r = sp.spatial_panel(
        long,
        "y ~ x1 + x2",
        "id",
        "t",
        weights,
        model="sem",
        effects="re",
        unit_effects=unit,
        row_normalize=False,
    )
    _close([r.params[t] for t in ("const", "x1", "x2")], R[f"sp_re_{key}"]["b"])


# ------------------------------------------------------------------ fect
@pytest.mark.parametrize("force", ["none", "unit", "time", "two-way"])
@pytest.mark.parametrize(
    "method,extra", [("fe", {}), ("ife", {"r": 1}), ("mc", {"lam": 0.02})]
)
def test_fect_force(long, method, extra, force):
    r = sp.fect(
        long,
        "yd",
        "d",
        "id",
        "t",
        covariates=["x1"],
        method=method,
        force=force,
        tol=1e-10,
        max_iter=100000,
        **extra,
    )
    ref = R[f"fect_{method}_{force}"]
    _close(r.estimate, ref["att"])
    _close(np.ravel(r.model_info["beta"])[0], ref["beta"])
    path = r.detail.set_index("fect_time")["att"]
    _close(path.loc[ref["time"]], ref["dyn"], floor=1e-8)


# ------------------------------------------------------------------ random-effects IV
@pytest.mark.parametrize("random_method", ["swar", "walhus", "amemiya"])
@pytest.mark.parametrize("inst_method", ["baltagi", "bvk", "am", "bms"])
def test_random_effects_iv(long, random_method, inst_method):
    r = sp.xtivreg(
        long,
        "y1",
        ["x1"],
        ["w1"],
        ["z1", "z2"],
        id="id",
        time="t",
        random_method=random_method,
        inst_method=inst_method,
    )
    ref = R[f"one_{random_method}_{inst_method}"]
    terms = [t.replace("(Intercept)", "Intercept") for t in ref["term"]]
    _close([r.params[t] for t in terms], ref["b"])
    _close([r.std_errors[t] for t in terms], ref["se"])


@pytest.mark.parametrize("key", sorted(k for k in R if k.startswith("lm_")))
def test_panel_lm_tests(long, key):
    _, test, effect = key.split("_")
    r = sp.panel_lm_test(
        long, "y1 ~ x1 + x2", id="id", time="t", test=test, effect=effect
    )
    row = r.table.iloc[0]
    _close([row["statistic"], row["pvalue"]], R[key])


# ------------------------------------------------------------------ interflex
@pytest.mark.parametrize("vce", ["robust", "homoscedastic"])
@pytest.mark.parametrize(
    "treat_type,y,d", [("discrete", "y2", "d2"), ("continuous", "yc", "dc")]
)
def test_interflex_binning(vce, treat_type, y, d):
    r = sp.interflex(
        _csv("ifx"),
        y,
        d,
        "x",
        ["z"],
        estimator="binning",
        treat_type=treat_type,
        vce=vce,
    )
    ours = r.detail[["x", "me", "se"]].to_numpy(float)
    _close(ours, R[f"ifx_{treat_type}_{vce}"])


# ------------------------------------------------------------------ Mendelian randomisation
@pytest.fixture(scope="module")
def variants():
    d = _csv("mr")
    return tuple(d[c].to_numpy() for c in ("bx", "by", "sx", "sy"))


@pytest.mark.parametrize("weighting", ["simple", "weighted", "penalized"])
def test_mr_median(variants, weighting):
    r = sp.mr_median(*variants, weighting=weighting, n_boot=5)
    _close(r["estimate"], R[f"med_{weighting}"])


@pytest.mark.parametrize("phi", [0.5, 1, 2])
@pytest.mark.parametrize("stderror", ["simple", "delta"])
@pytest.mark.parametrize("method", ["simple", "weighted"])
def test_mr_mode(variants, method, stderror, phi):
    # two of these have neighbouring grid points whose exact densities differ
    # by 1e-4: R's binned density picks the other one
    r = sp.mr_mode(*variants, method=method, stderror=stderror, phi=phi, n_boot=5)
    weighting = "unweighted" if method == "simple" else method
    _close(r.estimate, R[f"mbe_{weighting}_{stderror}_{phi}"])


def test_mr_mode_refine_is_a_stationary_point(variants):
    bx, by, sx, sy = variants
    r = sp.mr_mode(*variants, method="simple", refine=True, n_boot=5)
    ratio = by / bx
    h = 0.9 * min(ratio.std(ddof=1), 1.4826 * np.median(abs(ratio - np.median(ratio))))
    h /= len(ratio) ** 0.2
    k = np.exp(-0.5 * ((r.estimate - ratio) / h) ** 2)
    # slope of the kernel density, relative to the terms that cancel in it
    assert (
        abs(((ratio - r.estimate) * k).sum())
        < 1e-6 * (abs(ratio - r.estimate) * k).sum()
    )


@pytest.mark.parametrize("loss", ["huber", "tukey", "l2"])
def test_mr_raps_pruning(variants, loss):
    # variant 7 has a standard error above ten times the median
    keep = np.arange(25) != 6
    pruned = sp.mr_raps(*variants, loss=loss)
    by_hand = sp.mr_raps(*(v[keep] for v in variants), loss=loss, pruning=False)
    everything = sp.mr_raps(*variants, loss=loss, pruning=False)
    assert pruned.estimate == by_hand.estimate
    assert pruned.se == by_hand.se
    assert abs(everything.estimate - pruned.estimate) > 1e-8
    # mr.raps stops up to 3e-6 from the root of its estimating equation
    _close([pruned.estimate, pruned.se], R[f"raps_{loss}"][:2], tol=1e-5)


@pytest.mark.parametrize("alternative,col", [("two-sided", 1), ("greater", 2)])
def test_mr_steiger(variants, alternative, col):
    bx, by, sx, sy = (v[:6] for v in variants)
    r = sp.mr_steiger(bx, 4 * sx, 5000, by, sy, 5000, alternative=alternative)
    _close(r.steiger_pvalue, R["steiger"][col])


# ------------------------------------------------------------------ RIF decompositions
RIF = {
    "mean": "mean",
    "variance": "var",
    "gini": "gini",
    "iqr": "iqr",
    "quantile": "q(50)",
    "std": "std",
    "log_var": "varlog",
    "atkinson": "atkin(1)",
    "theil_l": "entropy(0)",
    "theil_t": "entropy(1)",
}


@pytest.mark.parametrize("reference", [0, 1])
@pytest.mark.parametrize("statistic", list(RIF))
def test_rif_decomposition(statistic, reference):
    d = pd.read_csv(FX / "option_gaps_ldv.csv")
    d["w0"] = np.exp(d.yc / 3)
    r = sp.rif_decomposition(
        "w0 ~ x1 + x2 + z", d, "bin2", statistic=statistic, reference=reference
    )
    # oaxaca_rif: group 1 minus group 2; wgt(1) takes the coefficients of
    # group 1 (bin2 == 0) as the reference
    ref = STATA[f"rif{1 - reference}_{RIF[statistic]}"]
    sign = -1
    if statistic == "quantile" and reference == 1:
        sign = 1  # groups swapped in the generator, see the note there
    size = abs(ref["overall:difference"][0])
    for ours, term in (
        (r.total_diff, "difference"),
        (r.explained, "explained"),
        (r.unexplained, "unexplained"),
    ):
        _close(sign * ours, ref[f"overall:{term}"][0], floor=TOL * size)
    parts = r.detailed.set_index("variable")["explained"]
    for x in ("x1", "x2", "z"):
        _close(sign * parts[x], ref[f"explained:{x}"][0], floor=TOL * size)


# ------------------------------------------------------------------ measurement error
FAMILIES = {
    "gaussian": ("y", "gaussian", None),
    "logit": ("b", "binomial", "logit"),
    "probit": ("b", "binomial", "probit"),
    "cloglog": ("b", "binomial", "cloglog"),
    "poisson": ("c", "poisson", None),
    "gamma": ("p", "gamma", "log"),
}


@pytest.fixture(scope="module")
def noisy():
    rng = np.random.default_rng(1)
    n = 600
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    d["w1"] = d.x + rng.normal(0, 0.5, n)
    d["w2"] = d.x + rng.normal(0, 0.5, n)
    d["y"] = 1 + d.x - 0.5 * d.z + rng.normal(size=n)
    d["b"] = (d.y > 1).astype(int)
    d["c"] = rng.poisson(np.exp(0.2 + 0.3 * d.x))
    d["p"] = np.exp(0.2 + 0.3 * d.x) * rng.gamma(2, 0.5, n)
    return d


@pytest.mark.parametrize("family", list(FAMILIES))
def test_calibration_is_the_glm_on_the_prediction(noisy, family):
    y, glm_family, link = FAMILIES[family]
    fit = sp.rcal(
        f"{y} ~ xx + z",
        noisy,
        measurements={"xx": ["w1", "w2"]},
        family=family,
        vce="naive",
    )
    d = noisy.assign(xx=np.ravel(fit.model_info["calibrated"]))
    glm = sp.glm(f"{y} ~ xx + z", d, family=glm_family, link=link)
    _close([fit.params[t] for t in ("xx", "z")], [glm.params[t] for t in ("xx", "z")])


@pytest.mark.parametrize("family", list(FAMILIES))
def test_qvf_with_itself_as_instrument_is_the_glm(noisy, family):
    y, glm_family, link = FAMILIES[family]
    d = noisy.assign(iv=noisy.w1)
    fit = sp.qvf(f"{y} ~ w1 + z", d, endog="w1", instruments="iv", family=family)
    glm = sp.glm(f"{y} ~ w1 + z", noisy, family=glm_family, link=link)
    _close([fit.params[t] for t in ("w1", "z")], [glm.params[t] for t in ("w1", "z")])
