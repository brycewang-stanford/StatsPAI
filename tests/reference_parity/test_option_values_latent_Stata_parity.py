"""Models with latent variables against Stata 18: families, weights, clusters.

``sp.cme``, ``sp.mtreatreg``, ``sp.gsem`` and ``sp.gengam`` for option values
that no earlier comparison used. ``_fixtures/_generate_option_values_latent_
Stata.do`` runs ``gsem``, the SSC ``mtreatreg`` and ``streg``.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FIX / "option_values_latent_Stata.csv", skipinitialspace=True)
FW = {"weights": "fw", "weights_as": "frequency"}
PW = {"weights": "pw", "weights_as": "sampling"}


def _data(name: str) -> pd.DataFrame:
    d = pd.read_csv(FIX / f"{name}.csv")
    n = np.arange(1, len(d) + 1)
    return d.assign(fw=1 + n % 3, pw=0.5 + (n % 7) / 4)


def _compare(fit, key: str, names: dict) -> None:
    """``names`` maps every free parameter of the fit to Stata's name."""
    ref = STATA[STATA["key"] == key].set_index("coef")
    assert "ERROR" not in ref.index and len(ref) > 0
    assert set(names) == set(fit.params.index)
    b, se = ref.loc[list(names.values()), "b"], ref.loc[list(names.values()), "se"]
    ours = fit.params[list(names)].to_numpy()
    # relative to the estimate, or to its standard error when that is larger
    scale = np.maximum(np.abs(b), se).to_numpy()
    free = se.to_numpy() > 0
    np.testing.assert_allclose(ours / scale, b / scale, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        fit.std_errors[list(names)].to_numpy()[free], se[free], rtol=1e-6
    )
    if hasattr(fit, "loglik"):
        assert fit.loglik == pytest.approx(ref["b"]["ll"], rel=1e-10)


CME = {
    "cme_probit": ("bin", {"family": "probit"}),
    "cme_cloglog": ("bin", {"family": "cloglog"}),
    "cme_nbmean": ("over", {"family": "nbreg", "dispersion": "mean"}),
    "cme_nbconstant": ("over", {"family": "nbreg", "dispersion": "constant"}),
    "cme_ologit": ("ord", {"family": "ologit"}),
    "cme_oprobit": ("ord", {"family": "oprobit"}),
    "cme_fw": ("over", {"family": "poisson", **FW}),
    "cme_pw": ("over", {"family": "poisson", **PW}),
}


@pytest.mark.parametrize("key", sorted(CME))
def test_cme(key):
    y, options = CME[key]
    d = _data("mismeasured")
    d["ord"] = (d["lin"] > 0) * 1 + (d["lin"] > 1.5) * 1
    d["over"] = d["count"] + 4 * (np.arange(1, len(d) + 1) % 7 == 0)
    fit = sp.cme(
        f"{y} ~ xt + z",
        d,
        measurements={"xt": ["w1", "w2", "w3"]},
        intpoints=12,
        **options,
    )
    names = {
        f"{y}:z": f"{y}:z",
        f"{y}:xt": f"{y}:X",
        "xt:_cons": "w1:_cons",
        "xt:z": "X:z",
        "/var(e.xt)": "/var(e.X)",
        "/var(error)": "/var(e.w1)",
    }
    # Stata measures the covariate from zero: these are its combinations
    if y == "ord":
        names.update({"/cut1": "cut1", "/cut2": "cut2"})
    else:
        names[f"{y}:_cons"] = "cons"
    if options["family"] == "nbreg":
        kind = "alpha" if options["dispersion"] == "mean" else "delta"
        names[f"/ln{kind}"] = f"/{y}:ln{kind}"
    _compare(fit, key, names)


MT = {
    "mt_fw": FW,
    "mt_pw": PW,
    "mt_cluster": {"vce": "cluster", "cluster": "g"},
}


@pytest.mark.parametrize("key", sorted(MT))
def test_mtreatreg(key):
    fit = sp.mtreatreg(
        "visits ~ x",
        _data("latent_models"),
        mtreat="m ~ x + z + w",
        base_value=0,
        intpoints=10,
        **MT[key],
    )
    names = {f"visits:{v}": f"visits:{v}" for v in ("x", "_cons")}
    names["/lnalpha"] = "/visits:lnalpha"
    for j in (1, 2):
        names[f"visits:m[{j}]"] = f"visits:m{j}"
        names[f"/lambda[{j}]"] = f"visits:L{j}"
        for v in ("x", "z", "w", "_cons"):
            names[f"m[{j}]:{v}"] = f"{j}.m:{v}"
    _compare(fit, key, names)


@pytest.mark.parametrize("skip", [1, 50])
def test_mtreatreg_halton_start(skip):
    fit = sp.mtreatreg(
        "visits ~ x",
        _data("latent_models"),
        mtreat="m ~ x + z + w",
        base_value=2,
        method="simulated",
        draws=50,
        skip=skip,
        tol=1e-12,
    )
    names = {f"visits:{v}": f"visits:{v}" for v in ("x", "_cons")}
    names["/lnalpha"] = "lnalpha:_cons"
    for j in (0, 1):
        names[f"visits:m[{j}]"] = f"visits:_Tcategory{j + 1}"
        names[f"/lambda[{j}]"] = f"lambda_category{j + 1}:_cons"
        for v in ("x", "z", "w", "_cons"):
            names[f"m[{j}]:{v}"] = f"_Tcategory{j + 1}:{v}"
    _compare(fit, f"mt_skip{skip}", names)


@pytest.mark.parametrize(
    "key,options",
    [("gs_mlogit", {}), ("gs_mlogit_cluster", {"vce": "cluster", "cluster": "g"})],
)
def test_gsem_multinomial(key, options):
    fit = sp.gsem(
        ["visits ~ x + 1*L", "m ~ x + z + w + L"],
        _data("latent_models"),
        family={"visits": "poisson", "m": "mlogit"},
        latent="L",
        intpoints=12,
        **options,
    )
    names = {f"visits:{v}": f"visits:{v}" for v in ("x", "L", "_cons")}
    names["/var(L)"] = "/var(L)"
    for j in (1, 2):
        for v in ("x", "z", "w", "L", "_cons"):
            names[f"m:[{j}]{v}"] = f"{j}.m:{v}"
    _compare(fit, key, names)


def test_gengam_frequency_weights():
    fit = sp.gengam("spend ~ x1 + x2", _data("costs"), **FW)
    names = {v: f"_t:{v}" for v in ("x1", "x2", "_cons")}
    names["log(sigma):_cons"] = "/lnsigma"
    names["kappa:_cons"] = "/kappa"
    _compare(fit, "gg_fw", names)
