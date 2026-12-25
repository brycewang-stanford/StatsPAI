"""Every value of ``variables=``, ``comparison=``, ``slope=``, ``type=``,
``wts=``, ``by=``, ``hypothesis=``, ``equivalence=`` and ``vcov=False`` of the
six marginaleffects-style functions, against R ``marginaleffects``.

One grid over a linear, a logit and a Poisson fit; reference values from
``_fixtures/_generate_option_values_marginaleffects_R.R`` (0.32.0, Jacobians by
Richardson extrapolation). Estimates, standard errors and equivalence p-values
are compared for up to twelve rows of each table.

A slope is a central difference over ``eps`` in marginaleffects and the
derivative here. The generator runs every slope at two steps, whose
extrapolation removes the error of the difference. Two results of
marginaleffects 0.32.0 have no counterpart: ``expdydxavg`` doubles when the
step is halved (``test_average_expdydx``), and ``liftavg`` of a factor with
several contrasts pools them into one row, so lifts are compared one pair of
levels at a time.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
R = json.loads(
    (HERE / "option_values_marginaleffects_R.json").read_text(encoding="utf-8")
)
DATA = pd.read_csv(HERE / "marginaleffects_data.csv").astype({"g": int})
NEW = DATA.iloc[[2, 39, 76, 119, 8, 80]]
CASES = [c for c in R["cases"] if c["args"].get("eps") != 0.005]
HALF = [c for c in R["cases"] if c["args"].get("eps") == 0.005]


@pytest.fixture(scope="module")
def fits():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "lm": sp.regress("yc ~ x + I(x**2) + b + C(g)", data=DATA),
            "logit": sp.logit("y ~ x*b + z + C(g)", data=DATA),
            "poisson": sp.poisson("cnt ~ x + z + C(g)", data=DATA),
        }


def label(case):
    args = {k: v for k, v in case["args"].items() if v is not None}
    text = ",".join(f"{k}={v}" for k, v in args.items())
    return f"{case['model']}-{case['fun']}-{text}".replace(" ", "")


def reference(case):
    """The table of R, of a slope extrapolated to a step of zero."""
    out = pd.DataFrame(case["table"])
    if "eps" not in case["args"]:
        return out
    args = {**case["args"], "eps": 0.005}
    twin = [
        c
        for c in HALF
        if (c["model"], c["fun"], c["args"]) == (case["model"], case["fun"], args)
    ]
    assert len(twin) == 1
    half = pd.DataFrame(twin[0]["table"])
    # R multiplies expdydx by exp(-step)
    grow = case["args"].get("comparison") == "expdydx"
    for k in ("estimate", "std.error"):
        if k in out:
            a = out[k] * (np.exp(0.01) if grow else 1.0)
            b = half[k] * (np.exp(0.005) if grow else 1.0)
            out[k] = (4 * b - a) / 3
    for k in ("p.value.noninf", "p.value.nonsup", "p.value.equiv"):
        if k in out:
            out[k] = (4 * half[k] - out[k]) / 3
    return out


def run(fits, case):
    a = {k: v for k, v in case["args"].items() if v is not None}
    a.pop("eps", None)
    pos = [{"g": tuple(a.pop("pair"))}] if "pair" in a else []
    change = a.pop("change", None)
    if isinstance(change, list):
        pos = [{change[0]: change[1]}]
    elif change is not None:
        pos = [change]
    if a.pop("newdata", False):
        a["newdata"] = NEW
    return getattr(sp, case["fun"])(fits[case["model"]], *pos, **a)


@pytest.mark.parametrize("case", CASES, ids=[label(c) for c in CASES])
def test_grid(fits, case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = run(fits, case)
    want = reference(case)
    if case["fun"].startswith("avg_") or "by" in case["args"]:
        # labels of ratios differ in wording ('liftavg' there, 'lift(1 - 0)'
        # here): rows are matched by group, then by size
        assert len(got) == len(want)
        g = [k for k in ("g",) if k in want and k in got]
        got = got.assign(**{k: got[k].astype(str) for k in g})
        got = got.sort_values([*g, "estimate"])
        want = want.sort_values([*g, "estimate"])
    got = got.head(len(want))
    names = {
        "estimate": "estimate",
        "std.error": "std_error",
        "p.value.noninf": "p_value_noninf",
        "p.value.nonsup": "p_value_nonsup",
        "p.value.equiv": "p_value_equiv",
    }
    if case["args"].get("vcov") is False:
        assert "std.error" not in want
        assert "std_error" not in got or got["std_error"].isna().all()
    for theirs, ours in names.items():
        if theirs in want:
            # one expdydx row of the logit fit carries 1.17e-6 of R's numeric
            # Jacobian (ours equals the exact derivative there:
            # test_expdydx_error_is_exact); a p-value near zero multiplies the
            # error of its standard error, 2e-7, by the slope of the tail
            loose = theirs == "std.error" and "expdydx" in label(case)
            tail = theirs.startswith("p.value")
            np.testing.assert_allclose(
                got[ours].to_numpy(dtype=float),
                want[theirs].to_numpy(dtype=float),
                rtol=1.5e-6 if loose else (3e-6 if tail else 1e-6),
                atol=1e-10,
                err_msg=f"{label(case)} {theirs}",
            )


def test_average_expdydx(fits):
    """The average is the mean of the rows."""
    for fit in fits.values():
        rows = sp.comparisons(fit, "x", comparison="expdydx")["estimate"]
        for name in ("expdydx", "expdydxavg"):
            got = sp.avg_comparisons(fit, "x", comparison=name)["estimate"]
            np.testing.assert_allclose(got, rows.mean(), rtol=1e-12)


def test_expdydx_error_is_exact(fits):
    """Standard error of ``exp(p) dp/dx`` against complex-step derivatives."""
    fit = fits["logit"]
    got = sp.comparisons(fit, "x", comparison="expdydx", newdata=NEW)["std_error"]
    b, cov = fit.params.to_numpy(), np.asarray(fit.vcov())

    def value(b, r):
        eta = b[0] + b[1] * r.x + b[2] * r.b + b[3] * r.x * r.b + b[4] * r.z
        eta = eta + (b[5] * (r.g == 1) + b[6] * (r.g == 2))
        p = 1 / (1 + np.exp(-eta))
        return np.exp(p) * p * (1 - p) * (b[1] + b[3] * r.b)

    for se, (_, r) in zip(got, NEW.iterrows()):
        jac = [value(b + 1e-30j * e, r).imag / 1e-30 for e in np.eye(len(b))]
        assert se == pytest.approx(np.sqrt(np.array(jac) @ cov @ jac), rel=1e-12)
