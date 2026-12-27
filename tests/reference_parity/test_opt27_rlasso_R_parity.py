"""``penalty=``, ``control=`` and the variance of the rigorous Lasso family against R.

Fixture ``opt27_rlasso_R.json`` from ``_generate_opt27_rlasso.R``: hdm 0.3.2 on the
committed ``rlasso_*.csv``. The options are the ones of hdm's own lists.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_rlasso_R.json").read_text(encoding="utf-8"))
E = pd.read_csv(FX / "rlasso_effect.csv")
IV = pd.read_csv(FX / "rlasso_iv_synth.csv")
LOGIT = pd.read_csv(FX / "rlassologit_data.csv")
CELLS = {
    "strict": dict(penalty={"c": 1.6, "gamma": 0.01}),
    "loose": dict(penalty={"c": 0.6, "gamma": 0.3}),
    "homoscedastic": dict(penalty={"homoscedastic": True, "c": 1.1}),
    "none": dict(penalty={"homoscedastic": "none", "lambda.start": 60, "c": 1.1}),
    "one_fit": dict(control={"numIter": 1}),
    "two_fits": dict(control={"numIter": 2}),
    "early_stop": dict(control={"tol": 0.3}),
    "threshold": dict(control={"threshold": 0.25}),
}


def _x(d, stem):
    return d[[c for c in d if c[0] == stem and c[1:].isdigit()]].to_numpy()


def close(got, want, rtol=1e-9):
    np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-13)


@pytest.mark.parametrize("post", [True, False])
@pytest.mark.parametrize("cell", CELLS)
def test_rlasso(cell, post):
    f, ref = (
        sp.rlasso(_x(E, "x"), E.y, post=post, **CELLS[cell]),
        R["core"][f"{cell}_{str(post).upper()}"],
    )
    close(f.beta, ref["b"])
    close(
        [f.intercept, f.lambda0, f.sigma, f.iter],
        [ref["a"], ref["lambda0"], ref["sigma"], ref["iter"]],
    )
    close(f.loadings, ref["loadings"])


@pytest.mark.parametrize("cell", CELLS)
def test_effects(cell):
    X, y = _x(E, "x"), E.y.to_numpy()
    for method in ("partialling out", "double selection"):
        f = sp.rlasso_effect(X, y, E.d.to_numpy(), method=method, **CELLS[cell])
        close([f.alpha, f.se], R["effect"][f"{cell}_{method}"])
    fits = sp.rlasso_effects(X, y, index=[0, 1, 2], **CELLS[cell]).values()
    ref = R["effects"][cell]
    close([[f.alpha for f in fits], [f.se for f in fits]], [ref["alpha"], ref["se"]])


@pytest.mark.parametrize("method", ["partialling out", "double selection"])
def test_variance_of_the_last_regression(method):
    alpha, hc0, classical, n, k = R["variance"][method.replace(" ", "_")]
    where = (_x(E, "x"), E.y.to_numpy(), E.d.to_numpy(), method)
    # hdm's double selection scales the residuals by n / (n - controls - 1)
    scale = 1.0 if method == "partialling out" else np.sqrt(n / (n - (k - 2) - 1))
    for word, se in (("robust", hc0 * scale), ("nonrobust", classical)):
        f = sp.rlasso_effect(*where, vce=word)
        close([f.alpha, f.se], [alpha, se])


@pytest.mark.parametrize("cell", CELLS)
def test_iv(cell):
    X, Z = _x(IV, "x"), _x(IV, "z")
    for z, x in ((True, True), (True, False), (False, True)):
        f = sp.rlasso_iv(
            y=IV.y.to_numpy(),
            d=IV.d.to_numpy(),
            z=Z if z else Z[:, :1],
            x=X,
            select_Z=z,
            select_X=x,
            **CELLS[cell],
        )
        close(
            [f.coef[0], f.se[0]], R["iv"][f"{cell}_{str(z).upper()}_{str(x).upper()}"]
        )


def test_iv_with_the_classical_variance():
    """``test_option_values_iv_R_parity.py`` compares ``robust=False`` with hdm."""
    where = dict(
        y=IV.y.to_numpy(), d=IV.d.to_numpy(), z=_x(IV, "z")[:, :1], x=_x(IV, "x")
    )
    kw = dict(select_Z=False)
    a = sp.rlasso_iv(**where, **kw, vce="nonrobust")
    b = sp.rlasso_iv(**where, **kw, robust=False)
    assert (a.coef[0], a.se[0]) == (b.coef[0], b.se[0])
    assert a.se[0] != sp.rlasso_iv(**where, **kw, vce="robust").se[0]


@pytest.mark.parametrize("post", [True, False])
@pytest.mark.parametrize(
    "cell, options",
    [
        ("threshold", dict(control={"threshold": 0.6})),
        ("strict", dict(penalty={"c": 1.5, "gamma": 0.02})),
        ("lambda", dict(penalty={"lambda": 25})),
    ],
)
def test_logit(cell, options, post):
    X = LOGIT.drop(columns="y").to_numpy()
    f, ref = (
        sp.rlassologit(X, LOGIT.y.to_numpy(), post=post, **options),
        R["logit"][f"{cell}_{str(post).upper()}"],
    )
    close(f.beta, ref["b"], 1e-7)  # glm and glmnet iterate
    close(
        [f.intercept, f.lambda0, f.sigma],
        [ref["a"], ref["lambda0"], ref["sigma"]],
        1e-7,
    )


def test_unknown_entries_are_refused():
    """A misspelled ``gamma`` used to leave the default in place, unsaid."""
    X, y = _x(E, "x"), E.y.to_numpy()
    for f, target in ((sp.rlasso, y), (sp.rlassologit, (y > 0) * 1.0)):
        for option in (dict(penalty={"gama": 0.1}), dict(control={"max_iter": 5})):
            with pytest.raises(MethodIncompatibility, match="has no entry") as e:
                f(X, target, **option)
            assert "Use '" in e.value.recovery_hint
