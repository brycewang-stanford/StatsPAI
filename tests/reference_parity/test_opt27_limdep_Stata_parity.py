"""Limited dependent variable models against Stata 18, on awkward data.

The options are the usual ones (``vce=``, ``weights=``, ``offset=``,
``exposure=``); the data are what is new: clusters of unequal size with ids
that skip, weights that are zero for single rows and for whole clusters, a
factor with a rare level, a regressor that is a combination of two others,
category codes that are not 0, 1, 2, an unbalanced panel and gaps in every
kind of column. ``_fixtures/_generate_opt27_limdep_Stata.do`` ran the Stata
side on the same CSV with tight stopping rules.

``gpoisson`` of the Stata Journal is not installed here: its likelihood is
written with Stata's ``mlexp`` (composed). ``ppmlhdfe`` and ``gologit2`` are
the user commands.
"""

from __future__ import annotations

import pathlib
import re
import warnings
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
D = pd.read_csv(FIX / "opt27_limdep_data.csv")
D["lo"] = np.floor(D["yc"])
D["hi"] = D["lo"] + 1
STATA = pd.read_csv(FIX / "opt27_limdep_Stata.csv", skipinitialspace=True)
for _c in ("b", "se", "p", "ll", "ul"):  # Stata writes .b for a missing p-value
    STATA[_c] = pd.to_numeric(STATA[_c], errors="coerce")

#: relative; both sides stop on a scaled gradient, and the likelihoods with an
#: ancillary equation leave up to 6e-7 of the estimate between the two
RTOL = 1e-6

F, L, B = "x1 + x2 + C(f)", "x1 + x2", "x1 + x2 + x3"
X, X3 = ["x1", "x2", "f5", "f9"], ["x1", "x2", "x3"]
SEL: Dict[str, Any] = {"select": "bin2", "z": ["x1", "x2", "z"]}
SEL3: Dict[str, Any] = {"select": "bin2", "z": [*X3, "z"]}
VCE: Dict[str, Dict[str, Any]] = {
    "oim": {},
    "rob": {"vce": "robust"},
    "cl": {"vce": "cluster fir2"},
}
WEIGHTS: Dict[str, Dict[str, Any]] = {
    "fw": {"weights": "fw", "weights_as": "frequency"},
    "pw": {"weights": "pw", "weights_as": "sampling"},
}
WEIGHTS.update({f"{k}cl": {**v, "vce": "cluster fir2"} for k, v in WEIGHTS.items()})
Fit = Callable[..., Any]

# one formula per model, fitted under every variance above
UNWEIGHTED: Dict[str, Fit] = {
    "gn_{}_expo": lambda **k: sp.gnbreg(
        f"yn ~ {F}", D, lnalpha=["z"], exposure="expo", **k
    ),
    "gn_{}_off": lambda **k: sp.gnbreg(
        f"yn ~ {F}", D, lnalpha=["z"], offset="off", **k
    ),
    "cp_{}_expo": lambda **k: sp.cpoisson(f"yp ~ {F}", D, ul=5, exposure="expo", **k),
    "cp_{}_off": lambda **k: sp.cpoisson(f"yp ~ {F}", D, ll=1, offset="off", **k),
    "gp_{}": lambda **k: sp.gpoisson(f"yp ~ {F}", D, exposure="expo", **k),
    "zip_{}": lambda **k: sp.zip_model(f"yz ~ {F}", D, inflate=["z"], **k),
    "zinb_{}": lambda **k: sp.zinb(f"yz ~ {L}", D, inflate=["z"], **k),
    "tp_{}": lambda **k: sp.tpoisson(formula=f"yp ~ {F}", data=D[D["yp"] > 0], **k),
    "hk_{}": lambda **k: sp.heckman(D, "ysel", X, method="mle", **SEL, **k),
    "hp_{}": lambda **k: sp.heckprobit(D, "osel", X, **SEL, **k),
    "et_{}": lambda **k: sp.etregress(
        D, "yc", ["x1", "f5", "f9"], "bin2", ["x1", "z"], **k
    ),
    "bp_{}": lambda **k: sp.biprobit(D, "bin", "bin2", X, ["x1", "z"], **k),
    "hb_{}": lambda **k: sp.hetprobit(formula=f"bin ~ {F}", data=D, het="z", **k),
    "ol_{}": lambda **k: sp.ologit(f"ord ~ {F}", D, **k),
    "op_{}": lambda **k: sp.oprobit(f"ord ~ {F}", D, **k),
    "ml_{}": lambda **k: sp.mlogit(f"cat ~ {F} + z", D, base_value=10, **k),
    "sl_{}": lambda **k: sp.slogit(f"cat ~ {L} + z", D, **k),
}


def _known(weights: str) -> pd.DataFrame:
    """nbreg and cloglog refuse a missing weight; Stata drops the row."""
    return D[D[weights].notna()]


WEIGHTED: Dict[str, Fit] = {
    "gn_{}": UNWEIGHTED["gn_{}_expo"],
    "gp_{}": UNWEIGHTED["gp_{}"],
    "cp_{}": lambda **k: sp.cpoisson(f"yp ~ {F}", D, ul=5, offset="off", **k),
    "logit_{}": lambda **k: sp.logit(f"bin ~ {F}", D, **k),
    "probit_{}": lambda **k: sp.probit(f"bin ~ {F}", D, **k),
    "cloglog_{}": lambda **k: sp.cloglog(f"bin ~ {F}", _known(k["weights"]), **k),
    "er_{}": lambda **k: sp.eregress(f"yc ~ {F}", D, endogenous="w ~ x1 + z", **k),
    "ep_{}": lambda **k: sp.eprobit(f"bin ~ {F}", D, endogenous="w ~ x1 + z", **k),
    "eo_{}": lambda **k: sp.eoprobit(f"ord ~ {F}", D, endogenous="w ~ x1 + z", **k),
}
GSEM: Dict[str, Any] = {"family": {"yp": "poisson", "bin": "logit"}, "latent": "L"}
PATHS = ["yp ~ x1 + x2 + 1*L", "bin ~ z + L"]
#: weights that are zero in single rows and in all of clusters 107 and 300
ZERO: Dict[str, Fit] = {
    "nbreg": lambda **k: sp.nbreg(f"yp ~ {L}", _known("pz"), **k),
    "cloglog": lambda **k: sp.cloglog(f"bin ~ {L}", _known("pz"), **k),
    "gnbreg": lambda **k: sp.gnbreg(f"yn ~ {L}", D, lnalpha=["z"], **k),
    "cpoisson": lambda **k: sp.cpoisson(f"yp ~ {L}", D, ul=5, **k),
    "gsem": lambda **k: sp.gsem(PATHS, D, **GSEM, **k),
    "eregress": lambda **k: sp.eregress(f"yc ~ {L}", D, endogenous="w ~ x1 + z", **k),
    "eprobit": lambda **k: sp.eprobit(f"bin ~ {L}", D, extreat="bin2", **k),
    "eoprobit": lambda **k: sp.eoprobit(f"ord ~ {L}", D, extreat="bin2", **k),
    "eintreg": lambda **k: sp.eintreg(f"lo + hi ~ {L}", D, extreat="bin2", **k),
    "ppmlhdfe": lambda weights_as, **k: sp.ppmlhdfe(f"yp ~ {L} | f", D, tol=1e-13, **k),
}
COLLINEAR: Dict[str, Fit] = {
    "gn_x3": lambda: sp.gnbreg(f"yn ~ {B}", D, lnalpha=["z"]),
    "cp_x3": lambda: sp.cpoisson(f"yp ~ {B}", D, ul=5),
    "xn_fe_x3": lambda: sp.xtnbreg(f"yn ~ {B}", D, entity="pid", model="fe"),
    "xn_re_x3": lambda: sp.xtnbreg(f"yn ~ {B}", D, entity="pid", model="re"),
    "co_hp": lambda: sp.heckprobit(D, "osel", X3, **SEL3),
    "co_et": lambda: sp.etregress(D, "yc", X3, "bin2", [*X3, "z"]),
    "co_etts": lambda: sp.etregress(D, "yc", X3, "bin2", [*X3, "z"], method="twostep"),
    "co_hb": lambda: sp.hetprobit(D, "bin", X3, het="z"),
    "co_go": lambda: sp.gologit(D, "ord", X3),
    "co_fr": lambda: sp.fracreg(D, "u01", X3, "logit"),
    "co_3s": lambda: sp.three_sls(
        {"yc": ("yc", ["bin2"], X3), "cost": ("cost", ["bin2"], X3)},
        D,
        instruments=[*X3, "z", "off"],
    ),
}
PANEL: Dict[str, Fit] = {
    f"xn_{m}_{key}": (
        lambda m=m, o=o: sp.xtnbreg(f"yn ~ {F}", D, entity="pid", model=m, **o)
    )
    for m in ("fe", "re")
    for key, o in (("expo", {"exposure": "expo"}), ("off", {"offset": "off"}))
}
PPML: Dict[str, Fit] = {
    "pp_expo": lambda **k: sp.ppmlhdfe(
        f"yp ~ {L} | pid", D, weights="pw", exposure="expo", vce="robust", **k
    ),
    "pp_pw": lambda **k: sp.ppmlhdfe(
        f"yp ~ {L} | f", D, weights="pw", vce="robust", **k
    ),
    "pp_cl1": lambda **k: sp.ppmlhdfe(
        f"yp ~ {L} | f", D, weights="pw", cluster="fir2", **k
    ),
    "pp_cl2": lambda **k: sp.ppmlhdfe(
        f"yp ~ {L} | f", D, weights="pw", cluster=["fir2", "pid"], offset="off", **k
    ),
}


def _token(name: str) -> str:
    """The variable a coefficient belongs to, whatever the equation."""
    last = str(name).split(":")[-1]
    last = re.sub(r"^1\.(x2|bin2)$", r"\1", last)
    last = re.sub(r"^(\d+)\.f$|^C\(f\)\[T\.(\d+)(?:\.0)?\]$", r"f\1\2", last)
    last = re.sub(r"^\d+\.f$", "f", last)
    if last in ("_cons", "Intercept"):
        return "constant"
    return last if last in ("x1", "x2", "x3", "z", "bin2", "f5", "f9") else "other"


def _table(fit: Any) -> pd.DataFrame:
    out = pd.DataFrame(
        {"b": np.asarray(fit.params, float), "se": np.asarray(fit.std_errors, float)},
        index=[str(i) for i in pd.Series(fit.params).index],
    )
    if "rho" in out.index and "athrho" not in " ".join(out.index):
        # sp.biprobit lists rho where Stata's e(b) has athrho
        rho = out.loc["rho", "b"]
        out.loc["rho"] = [np.arctanh(rho), out.loc["rho", "se"] / (1 - rho**2)]
    return out


def _check(fit: Any, key: str, skip: str = "$^", n_is_rows: bool = False) -> None:
    """Each row of Stata's table is one row of ours, and none is left over."""
    ref = STATA[STATA["key"] == key].set_index("coef")
    assert len(ref) and "ERROR" not in ref.index, key
    ours = _table(fit)
    # rho, sigma and lambda repeat the ancillary parameters
    derived = {"rho", "sigma", "lambda"} if "athrho" in ours.index else set()
    left: List[str] = [i for i in ours.index if i not in derived]
    rows = ref.drop(index=["N", "loglik"])
    # se = 0: an omitted regressor, or a loading fixed at one
    for name, b, se in zip(rows.index, rows["b"], rows["se"]):
        if not se > 0 or re.search(skip, name):
            continue
        same = [
            i
            for i in left
            if "constant" in (_token(i), _token(name), "constant")
            and (_token(i) == _token(name) or "other" in (_token(i), _token(name)))
            and np.allclose(ours.loc[i], [b, se], rtol=RTOL, atol=0)
        ]
        assert same, f"{key}: {name} = {b!r} ({se!r}) is not in\n{ours.loc[left]}"
        left.remove(same[0])
    assert all(ours.loc[i, "se"] == 0 or np.isnan(ours.loc[i, "se"]) for i in left), (
        key,
        left,
    )
    info = getattr(fit, "data_info", None) or {}
    n = info.get("nobs", info.get("n_obs", getattr(fit, "n_obs", None)))
    assert n_is_rows or n == ref.loc["N", "b"]


# gpoisson's default variance: R glmmTMB, test_opt27_limdep_R_parity.py
CELLS = [(m, v) for m in UNWEIGHTED for v in VCE if (m, v) != ("gp_{}", "oim")]
# Stata ignores the clusters here: test_cpoisson_pweights_and_clusters
W_CELLS = [(m, w) for m in WEIGHTED for w in WEIGHTS if (m, w) != ("cp_{}", "pwcl")]


@pytest.mark.parametrize("model, vce", CELLS)
def test_unweighted(model, vce):
    _check(UNWEIGHTED[model](**VCE[vce]), model.format(vce))


@pytest.mark.parametrize("model, weights", W_CELLS)
def test_weighted(model, weights):
    options = dict(WEIGHTS[weights])
    if model[:2] in ("er", "ep", "eo") and weights.endswith("cl"):
        options.update(vce="cluster", cluster="fir2")
    _check(WEIGHTED[model](**options), model.format(weights))


@pytest.mark.parametrize("model", ["hk_{}", "hp_{}"])
def test_selection_models_weighted_and_clustered(model):
    """Their weights are sampling weights: Stata's [pweight] and [fweight]
    give the same clustered matrix, but N is the number of rows here."""
    fit = UNWEIGHTED[model](weights="fw", vce="cluster fir2")
    _check(fit, model.format("fwcl"), n_is_rows=True)


@pytest.mark.parametrize("vce", ["robust", "cluster"])
@pytest.mark.parametrize("model", list(ZERO))
def test_rows_of_weight_zero_are_not_counted(model, vce):
    """They were in N / (N - 1), and a cluster of nothing but weight zero in
    G / (G - 1): with 8 of 10 clusters left, standard errors off by 1.4%."""
    options = {"vce": vce, **({"cluster": "firm"} if vce == "cluster" else {})}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        fit = ZERO[model](weights="pz", weights_as="sampling", **options)
    assert any("zero" in str(w.message) for w in seen)
    _check(fit, f"{model}_{vce}", skip="_cons" if model == "ppmlhdfe" else "lnalpha$")


def test_gsem_frequency_weights_are_the_sample_size():
    fit = sp.gsem(PATHS, D, **GSEM, weights="fw", weights_as="frequency")
    _check(fit, "gsem_fw")
    ref = STATA[STATA["key"] == "gsem_fw"].set_index("coef")
    free = int((ref["se"] > 0).sum())
    # Stata's estat ic: -2 ll + k ln N
    bic = -2 * ref.loc["loglik", "b"] + free * np.log(ref.loc["N", "b"])
    np.testing.assert_allclose(fit.bic, bic, rtol=1e-9)


@pytest.mark.parametrize("key", list(COLLINEAR))
def test_a_collinear_regressor_is_omitted(key):
    """x3 = 2 x1 - x2 to four decimals: the coefficients used to be arbitrary,
    with standard errors of 0, nan or 1e6 and no message."""
    with pytest.warns(UserWarning, match="x3 omitted because of collinearity"):
        fit = COLLINEAR[key]()
    # the probit of the two-step fit is not in our table
    _check(fit, key, skip="^bin2:" if key == "co_etts" else "$^")


@pytest.mark.parametrize("key", list(PANEL))
def test_panel_negative_binomial(key):
    _check(PANEL[key](), key)


@pytest.mark.parametrize("key", list(PPML))
def test_ppmlhdfe(key):
    """The constant is ppmlhdfe's own; two-way clusters are included."""
    _check(PPML[key](tol=1e-13), key, skip="_cons")


def test_cpoisson_pweights_and_clusters():
    """Stata 18 ``cpoisson [pw=], vce(cluster g)`` ignores the clusters.

    With ``ul(50)`` no row is censored and the model is ``poisson``. Stata's
    ``poisson [pw=], vce(cluster)`` is what ``sp.cpoisson`` gives; ``cpoisson``
    with the same words returns its own ``vce(robust)``, 27% away.
    """
    table = STATA.dropna(subset=["se"]).set_index(["key", "coef"])["se"]
    broken, robust, poisson = (
        table[k].to_numpy() for k in ("cp50_cl", "cp50_rob", "po_cl")
    )
    np.testing.assert_allclose(broken, robust, rtol=1e-9)
    assert np.max(np.abs(broken / poisson - 1)) > 0.2
    options = {"weights": "pw", "weights_as": "sampling", "cluster": "fir2"}
    fit = sp.cpoisson(f"yp ~ {L}", D, ul=50, **options)
    _check(fit, "po_cl")
    _check(sp.poisson(f"yp ~ {L}", D, **options), "po_cl")


def test_generic_maximum_likelihood_with_clusters():
    """``sp.mle`` on the zero-truncated Poisson likelihood, clustered."""
    from scipy.special import gammaln

    d = D[D["yp"] > 0].dropna(subset=["x1", "fir2"])
    design = np.column_stack([np.ones(len(d)), d["x1"], d["x2"], d["f5"], d["f9"]])
    y = d["yp"].to_numpy(float)

    def loglik(theta, data):
        eta = design @ theta
        mu = np.exp(eta)
        return y * eta - mu - gammaln(y + 1) - np.log(1 - np.exp(-mu))

    names = ["Intercept", "x1", "x2", "f5", "f9"]
    start = dict(zip(names, [0.5, 0, 0, 0, 0]))
    for tol in (1e-6, 1e-12):
        fit = sp.mle(loglik, start, d, cluster="fir2", tol=tol)
        _check(fit, "tp_cl")
