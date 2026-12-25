"""The words of ``vce=`` / ``robust=`` in the likelihood models.

``test_option_gaps_ldv_Stata_parity.py`` and ``test_option_values_counts_
Stata_parity.py`` compare the default, the robust and the clustered variance
of these models with Stata 18. Here every other way of asking for the same
matrix is tied to those fits:

* ``'oim'`` and ``'nonrobust'`` are the default;
* ``'cluster g'`` (Stata's grammar) and ``vce='cluster', cluster='g'`` are
  ``cluster='g'``;
* ``'robust'`` carries Stata's ``N / (N - 1)`` for a maximum likelihood fit,
  ``'hc0'`` no factor and ``'hc1'`` ``N / (N - k)``.
"""

from __future__ import annotations

import pathlib
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
D = pd.read_csv(FIX / "option_gaps_ldv.csv")
POS = D[D["tob"] > 0].assign(event=1)
F = "x1 + x2"
X = ["x1", "x2"]
SEL: Dict[str, Any] = {"select": "sel", "z": ["x1", "x2", "z"]}
IV: Dict[str, Any] = {"endog": "w", "instruments": "z"}
T = {"tol": 1e-12}
Fit = Callable[..., Any]

VCE: Dict[str, Fit] = {
    "tobit": lambda **k: sp.tobit(D, "tob", X, ll=0, **k),
    "heckman": lambda **k: sp.heckman(D, "ysel", X, method="mle", **SEL, **k),
    "heckprobit": lambda **k: sp.heckprobit(D, "bsel", X, **SEL, **k),
    "hetprobit": lambda **k: sp.hetprobit(D, "bin", X, het="x2", **k),
    "hetregress": lambda **k: sp.hetregress(D, "yc", X, het="x2", **k),
    "ivprobit": lambda **k: sp.ivprobit(D, "ivb", X, **IV, **k),
    "ivtobit": lambda **k: sp.ivtobit(D, "ivt", X, ll=0, **IV, **k),
    "tnbreg": lambda **k: sp.tnbreg(D, "pos", X, ll=0, **k),
    "tpoisson": lambda **k: sp.tpoisson(D, "pos", X, ll=0, **k),
    "intreg": lambda **k: sp.intreg(D, "lo", "hi", X, **k),
    "slogit": lambda **k: sp.slogit(f"cat ~ {F}", D, **T, **k),
    "gologit": lambda **k: sp.gologit(D, "ord", X, **k),
    "ordinal_model": lambda **k: sp.ordinal_model(f"ord ~ {F}", D, **T, **k),
    "mvprobit": lambda **k: sp.mvprobit(["bin ~ x1", "bin2 ~ x1"], D, **k),
    "gnbreg": lambda **k: sp.gnbreg(f"cnt ~ {F}", D, lnalpha=["x2"], **k),
    "gpoisson": lambda **k: sp.gpoisson(f"cnt ~ {F}", D, **k),
    "cpoisson": lambda **k: sp.cpoisson(f"cnt ~ {F}", D, ul=5, **k),
    "count_reg": lambda **k: sp.count_reg(f"cnt ~ {F}", D, **k),
    "bipoisson": lambda **k: sp.bipoisson("cnt ~ x1", "cntp ~ x1", D, **k),
    "etpoisson": lambda **k: sp.etpoisson(D, "ycnt", "x1", "bin2", ["x1", "z"], **k),
}
ROBUST: Dict[str, Fit] = {
    "probit": lambda **k: sp.probit(f"bin ~ {F}", D, **T, **k),
    "logit": lambda **k: sp.logit(f"bin ~ {F}", D, **T, **k),
    "cloglog": lambda **k: sp.cloglog(f"bin ~ {F}", D, **T, **k),
    "ologit": lambda **k: sp.ologit(f"ord ~ {F}", D, **T, **k),
    "oprobit": lambda **k: sp.oprobit(f"ord ~ {F}", D, **T, **k),
    "mlogit": lambda **k: sp.mlogit(f"cat ~ {F}", D, **T, **k),
    "clogit": lambda **k: sp.clogit(f"bin ~ {F}", D, group="g", **T, **k),
    "betareg": lambda **k: sp.betareg(D, "prop", X, ["x2"], **T, **k),
    "biprobit": lambda **k: sp.biprobit(D, "bin", "bin2", X, ["x1", "z"], **T, **k),
    "fracreg": lambda **k: sp.fracreg(D, "prop", X, "logit", **T, **k),
    "truncreg": lambda **k: sp.truncreg(POS, "tob", X, ll=0, **k),
    "hurdle": lambda **k: sp.hurdle(f"cnt ~ {F}", D, **k),
    "zinb": lambda **k: sp.zinb(f"cnt ~ {F}", D, **k),
    "zip_model": lambda **k: sp.zip_model(f"cnt ~ {F}", D, **k),
    "poisson": lambda **k: sp.poisson(f"cnt ~ {F}", D, **T, **k),
    "etregress": lambda **k: sp.etregress(D, "yb", ["x1"], "wb", ["x1", "z"], **k),
}
#: models of the extended-regression and mixture families take 'cluster'
#: only together with cluster=, and refuse the one-string form
TWO_ARGUMENTS: Dict[str, Fit] = {
    "eregress": lambda **k: sp.eregress("yc ~ x1", D, endogenous="w ~ x1 + z", **k),
    "eprobit": lambda **k: sp.eprobit("bin ~ x1", D, endogenous="w ~ x1 + z", **k),
    "eoprobit": lambda **k: sp.eoprobit("ord ~ x1", D, endogenous="w ~ x1 + z", **k),
    "eintreg": lambda **k: sp.eintreg("lo + hi ~ x1", D, endogenous="w ~ x1 + z", **k),
    "fmm": lambda **k: sp.fmm("yc ~ x1", D, 2, seed=1, n_starts=2, **k),
    "nlsur": lambda **k: sp.nlsur(["yc ~ {a}+{b}*x1", "yb ~ {c}+{d}*x1"], D, **k),
}
MODELS = {
    **{k: ("vce", f) for k, f in {**VCE, **TWO_ARGUMENTS}.items()},
    **{k: ("robust", f) for k, f in ROBUST.items()},
}
#: sandwich without, and with, the degrees-of-freedom factor
HC = [
    *["gnbreg", "gpoisson", "cpoisson", "count_reg", "bipoisson"],
    *["probit", "logit", "cloglog", "ologit", "oprobit", "mlogit", "betareg"],
    *["biprobit", "fracreg", "truncreg", "hurdle", "zinb", "zip_model", "poisson"],
]


def _both(fit: Any) -> np.ndarray:
    return np.array([fit.params, fit.std_errors], dtype=float)


@pytest.mark.parametrize("model", list(MODELS))
def test_words_for_the_same_matrix(model):
    word, f = MODELS[model]
    if model != "fracreg":  # its default is the robust variance
        plain = _both(f())
        assert np.isfinite(plain).all() and (plain[1] >= 0).all()
        names = ["oim"] if model in TWO_ARGUMENTS else ["oim", "nonrobust"]
        for name in names:
            np.testing.assert_allclose(_both(f(**{word: name})), plain, rtol=1e-12)
    clustered = _both(f(cluster="g"))
    got = _both(f(**{word: "cluster", "cluster": "g"}))
    np.testing.assert_allclose(got, clustered, rtol=1e-12)
    if model in TWO_ARGUMENTS:
        with pytest.raises(sp.MethodIncompatibility):
            f(**{word: "cluster g"})
    else:
        got = _both(f(**{word: "cluster g"}))
        np.testing.assert_allclose(got, clustered, rtol=1e-12)


@pytest.mark.parametrize("model", HC)
def test_small_sample_factors_of_the_sandwich(model):
    word, f = MODELS[model]
    robust = f(**{word: "robust"})
    n = len(POS) if model == "truncreg" else len(D)
    k = len(robust.params)
    V = _both(robust)[1] ** 2 * (n - 1) / n
    hc0, hc1 = (_both(f(**{word: w}))[1] ** 2 for w in ("hc0", "hc1"))
    np.testing.assert_allclose(hc0, V, rtol=1e-12)
    np.testing.assert_allclose(hc1, V * n / (n - k), rtol=1e-12)
