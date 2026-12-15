"""``sp.qvf``, ``sp.rcal`` and ``sp.cme`` against Stata 18 on the same CSV bytes.

The compiled plug-in of the Stata Journal programs ``qvf`` and ``rcal`` does
not load in Stata 18 on macOS, so their estimating equations are stacked in
``gmm`` (exactly identified), whose robust covariance is the sandwich ours
computes. ``sp.cme`` is compared with ``gsem`` on the same likelihood and
quadrature. Regenerate with ``_fixtures/_generate_mismeasured_Stata.do``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "mismeasured_Stata.json").read_text(encoding="utf-8"))
FAMILY = {"count": "poisson", "bin": "logit", "lin": "gaussian", "pos": "gamma"}


def _compare(fit, case, names, b_tol, se_tol, factor=1.0):
    ref = REF[case]
    b, V = (dict(zip(ref["names"], ref[k])) for k in ("B", "V"))
    for theirs, ours in names.items():
        se = factor * np.sqrt(V[theirs])
        assert abs(fit.params[ours] - b[theirs]) <= b_tol * se, ours
        assert fit.std_errors[ours] == pytest.approx(se, rel=se_tol), ours


@pytest.mark.parametrize(
    "case", sorted(k for k in REF if k.startswith(("qvf", "rcal")))
)
def test_two_step_corrections_match_stacked_gmm(case):
    command, y = case.split("_")[:2]
    d = pd.read_csv(FIX / "mismeasured.csv")
    cluster = "g" if case.endswith("cluster") else None
    if command == "qvf":
        x = "w1"
        fit = sp.qvf(
            f"{y} ~ w1 + z",
            d,
            endog="w1",
            instruments=["w2", "v"],
            family=FAMILY[y],
            cluster=cluster,
        )
    else:
        x = "xt"
        fit = sp.rcal(
            f"{y} ~ xt + z",
            d,
            measurements={"xt": ["w1", "w2", "w3"]},
            family=FAMILY[y],
            cluster=cluster,
        )
    names = {"bx:_cons": x, "bz:_cons": "z", "b0:_cons": fit.params.index[0]}
    # gmm has no G / (G - 1) with clusters; ours, like glm, has it
    G = d["g"].nunique()
    factor = np.sqrt(G / (G - 1)) if cluster else 1.0
    # gmm differentiates its moments numerically
    _compare(fit, case, names, 1e-8, 1e-7, factor)


@pytest.mark.parametrize("case", sorted(k for k in REF if k.startswith("cme")))
def test_cme_matches_gsem(case):
    tag = case.split("_")[1]
    y = "count" if tag == "known" else tag
    d = pd.read_csv(FIX / "mismeasured.csv")
    options = {}
    if case.endswith("cluster"):
        options["cluster"] = "g"
    elif case.endswith("robust"):
        options["vce"] = "robust"
    if tag == "known":
        options["error_var"] = 0.16
    fit = sp.cme(
        f"{y} ~ xt + z",
        d,
        measurements={"xt": ["w1"] if tag == "known" else ["w1", "w2", "w3"]},
        family=FAMILY[y],
        intpoints=12,
        **options,
    )
    assert fit.loglik == pytest.approx(REF[case]["ll"], rel=1e-12)
    names = {
        f"{y}:X": f"{y}:xt",
        f"{y}:z": f"{y}:z",
        "w1:_cons": "xt:_cons",
        "X:z": "xt:z",
        "/var(e.X)": "/var(e.xt)",
    }
    if tag != "known":
        names["/var(e.w1)"] = "/var(error)"
    _compare(fit, case, names, 1e-7, 1e-6)
    # gsem measures X from zero: its constant is ours plus beta times a
    b = dict(zip(REF[case]["names"], REF[case]["B"]))
    shifted = fit.params[f"{y}:_cons"] + fit.params[f"{y}:xt"] * b["w1:_cons"]
    assert shifted == pytest.approx(b[f"{y}:_cons"], abs=1e-7)
