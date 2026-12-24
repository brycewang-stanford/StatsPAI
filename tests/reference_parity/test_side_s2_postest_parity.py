"""predictions, comparisons, slopes, hypotheses and profile_ci vs Stata 18.

These functions were compared with R only, and R ``marginaleffects`` takes
its Jacobians by finite differences (gaps up to 4e-5 in a standard error).
Stata's ``margins`` differentiates the linear index analytically, so the
standard errors can be held much tighter here. Generator:
``_fixtures/_generate_side_s2_postest_Stata.do``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FIX / "side_s2_postest_Stata.csv",
    index_col="key",
    skipinitialspace=True,
    na_values=".",
)["value"].astype(float)
DATA = pd.read_csv(FIX / "marginaleffects_data.csv")
# margins after regress uses t with the residual degrees of freedom; the
# default here, as in marginaleffects, is the normal distribution
DF = {"lm": "model", "logit": None, "probit": None, "poisson": None}
MODELS = ["lm", "logit", "probit", "poisson"]
COLS = ["estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high"]


def mat(key):
    sub = S[[k for k in S.index if k.startswith(f"{key}[")]]
    ij = np.array([k[len(key) + 1 : -1].split(";") for k in sub.index], int) - 1
    out = np.empty(ij.max(axis=0) + 1)
    out[ij[:, 0], ij[:, 1]] = sub.to_numpy()
    return out


def close(ours, ref, rtol=5e-8, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


@pytest.fixture(scope="module")
def fits():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "lm": sp.regress("yc ~ x + I(x**2) + b + C(g)", data=DATA),
            "logit": sp.logit("y ~ x*b + z + C(g)", data=DATA),
            "probit": sp.probit("y ~ x + z + b", data=DATA),
            "poisson": sp.poisson("cnt ~ x + z + C(g)", data=DATA),
        }


def table(ours, key, rtol=5e-8):
    """One row per estimate against the matching columns of r(table)."""
    ref = mat(key).T
    ref = ref[~((ref[:, 0] == 0) & ~(ref[:, 1] > 0))]  # omitted base levels
    assert len(ours) == len(ref)
    got = ours[COLS].to_numpy(float)
    np.testing.assert_allclose(got[:, :2], ref[:, :2], rtol=rtol)
    np.testing.assert_allclose(got[:, 2], ref[:, 2], rtol=rtol)
    # d log p = z dz: the error of z is multiplied by z^2 in the tail
    err = np.abs(got[:, 3] - ref[:, 3]) / np.maximum(ref[:, 3], 1e-300)
    assert np.all(err <= rtol * (10 + ref[:, 2] ** 2))
    np.testing.assert_allclose(
        got[:, 4:] / got[:, 1:2], ref[:, 4:] / got[:, 1:2], rtol=rtol, atol=10 * rtol
    )


@pytest.mark.parametrize("m", MODELS)
def test_predictions(fits, m):
    table(sp.avg_predictions(fits[m], df=DF[m]), f"{m}.avg")
    table(sp.predictions(fits[m], by="g", df=DF[m]), f"{m}.avg_g")
    rows = sp.predictions(fits[m], df=DF[m])
    for i in range(5):
        table(rows.iloc[[i]], f"{m}.row{i + 1}")


@pytest.mark.parametrize("m", MODELS)
def test_comparisons(fits, m):
    f = fits[m]
    rows = sp.comparisons(f, "x", df=DF[m])
    for i in range(5):
        table(rows.iloc[[i]], f"{m}.comp{i + 1}")
    for spec, key in (
        (5, "x5"),
        ("sd", "sd"),
        ("2sd", "2sd"),
        ("minmax", "minmax"),
        ((-1, 2), "pair"),
    ):
        table(sp.avg_comparisons(f, {"x": spec}, df=DF[m]), f"{m}.{key}")


@pytest.mark.parametrize("m", MODELS)
def test_slopes(fits, m):
    f = fits[m]
    rows = sp.slopes(f, "x", df=DF[m])
    for i in range(5):
        table(rows.iloc[[i]], f"{m}.slope{i + 1}")
    order = {"lm": "xbg", "logit": "xbzg", "probit": "xzb", "poisson": "xzg"}[m]
    every = sp.avg_slopes(f, df=DF[m])
    every = pd.concat([every[every["term"] == t] for t in order])
    table(every, f"{m}.dydx")
    for s in ("eyex", "eydx", "dyex"):
        table(sp.avg_slopes(f, "x", slope=s, df=DF[m]), f"{m}.{s}")
    table(sp.avg_slopes(f, "x", by="g", df=DF[m]), f"{m}.dydx_g")
    table(sp.avg_slopes(f, "x", wts="w", df=DF[m]), f"{m}.dydx_w")


PAIR = {
    "lm": ("x", "I(x ** 2)"),
    "logit": ("x", "b"),
    "probit": ("x", "z"),
    "poisson": ("x", "z"),
}


@pytest.mark.parametrize("m", MODELS)
def test_hypotheses_linear(fits, m):
    i, j = (list(fits[m].params.index).index(n) + 1 for n in PAIR[m])
    h = sp.hypotheses(fits[m], f"b{i} - b{j} = 0", df=DF[m]).iloc[0]
    ref = [S[f"{m}.hyp.{n}"] for n in ("estimate", "se", "p", "lb", "ub")]
    close(h[["estimate", "std_error", "p_value", "conf_low", "conf_high"]], ref)


def test_hypotheses_nonlinear(fits):
    names = list(fits["lm"].params.index)
    i, j = names.index("x") + 1, names.index("I(x ** 2)") + 1
    h = sp.hypotheses(fits["lm"], f"-b{i} / (2 * b{j}) = 0").iloc[0]
    b, v = mat("lm.nl")[0]
    close([h["estimate"], h["std_error"]], [b, np.sqrt(v)])
    names = list(fits["logit"].params.index)
    i, j = names.index("x") + 1, names.index("x:b") + 1
    h = sp.hypotheses(fits["logit"], f"exp(b{i} + b{j}) = 0").iloc[0]
    b, v = mat("logit.nl")[0]
    close([h["estimate"], h["std_error"]], [b, np.sqrt(v)])


def test_ratios_and_a_hypothesis_on_a_table(fits):
    ref = mat("logit.ratio")
    b, se = ref[0], np.sqrt(np.diag(ref[1:]))
    f = fits["logit"]
    for kind, k in (("ratioavg", 0), ("lnratioavg", 1)):
        r = sp.avg_comparisons(f, "g", comparison=kind).iloc[0]
        close([r["estimate"], r["std_error"]], [b[k], se[k]])
    h = sp.hypotheses(sp.avg_comparisons(f, "g"), "b1 - b2 = 0").iloc[0]
    close([h["estimate"], h["std_error"]], [b[2], se[2]])


@pytest.mark.parametrize(
    "key, fit, x, other",
    [
        ("p.logit.x", "logit", "x", "z"),
        ("p.logit.z", "logit", "z", "x"),
        ("p.probit.x", "probit", "x", "z"),
        ("p.poisson.x", "poisson", "x", "z"),
    ],
)
def test_profile_ci(key, fit, x, other):
    y = "cnt" if fit == "poisson" else "y"
    ends = sp.profile_ci(getattr(sp, fit)(f"{y} ~ x + z", data=DATA)).loc[x]
    close(ends, [S[f"{key}.end-1"], S[f"{key}.end1"]])
    # pllf interpolates on its grid
    close(ends, [S[f"{key}.l_llci"], S[f"{key}.l_ulci"]], 1e-5)
