"""Default Bayes factors against R's ``BayesFactor`` 0.9.12-4.8.

Generator: ``_fixtures/_generate_bayes_factor_tests.R``. The package integrates
one-g models by quadrature and the others by simulation; its own error is in
the fixture.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "bayes_factor_tests.json").read_text(
        encoding="utf-8"
    )
)
A, B = REF["sleep"]["x"], REF["sleep"]["y"]


def _ref(block):
    return np.array([r["log_bf"] for r in block])


@pytest.mark.parametrize(
    "case, args, kw",
    [
        ("paired", (A, B), {"paired": True}),
        ("paired_wide", (A, B), {"paired": True, "scale": "wide"}),
        ("paired_less", (A, B), {"paired": True, "alternative": "less"}),
        ("two_sample", (A, B), {}),
        ("two_sample_interval", (A, B), {"scale": 1.0, "interval": (-0.2, 0.5)}),
        ("one_sample_mu", (B,), {"mu": 1.0}),
    ],
)
def test_ttest(case, args, kw):
    got = sp.bf_ttest(*args, **kw).models["log_bf"].to_numpy()
    # R integrates to a relative error of 1e-4 at worst (see the fixture)
    np.testing.assert_allclose(got, _ref(REF["ttest"][case]), atol=2e-8)


def test_correlation():
    att = pd.DataFrame(REF["attitude"])
    got = [
        sp.bf_correlation(A, B).log_bf10,
        sp.bf_correlation(A, B, scale="ultrawide").log_bf10,
        sp.bf_correlation("rating", "critical", data=att, scale="wide").log_bf10,
    ]
    want = [REF["correlation"][k][0]["log_bf"] for k in REF["correlation"]]
    np.testing.assert_allclose(got, want, rtol=1e-10)


@pytest.mark.parametrize("i", range(len(REF["contingency"])))
def test_contingency(i):
    ref = REF["contingency"][i]
    tab = np.array(REF["tables"][ref["table"]])
    for plan in ("poisson", "joint", "rows", "columns", "hypergeometric"):
        if ref[plan] is None:
            continue
        got = sp.bf_contingency(tab, sampling=plan, prior_concentration=ref["a"])
        assert got.log_bf10 == pytest.approx(ref[plan], rel=1e-9)


def _compare(models, ref, base=0.0):
    ref = ref if isinstance(ref, list) else [ref]
    assert len(models) == len(ref)
    for (_, row), r in zip(models.iterrows(), ref):
        # five standard errors of the two numerical integrals together
        tol = 5 * np.hypot(row["error"], r["error"]) + 1e-6
        assert abs(row["log_bf"] + base - r["log_bf"]) < tol, r


def test_anova_between():
    df = pd.DataFrame(REF["tooth"])
    ref = REF["anova"]
    _compare(sp.bf_anova("len ~ supp * dose", df).models, ref["tooth"])
    _compare(
        sp.bf_anova("len ~ supp + dose", df, covariates="dose", models="full").models,
        ref["tooth_covariate"],
    )


def test_anova_random_subjects():
    df = pd.DataFrame(REF["puzzles"])
    ref = REF["anova"]
    # anovaBF reports against the model with the subjects only
    out = sp.bf_anova("RT ~ shape * color", df, random="ID")
    assert out.null == "ID"
    _compare(out.models, ref["puzzles"])
    # lmBF reports against the mean only
    base = ref["puzzles_id"][0]["log_bf"]
    slope = sp.bf_anova("RT ~ shape + color + shape:ID", df, random="ID", models="full")
    _compare(slope.models, ref["puzzles_slope"], base)


def test_regression():
    att = pd.DataFrame(REF["attitude"])
    out = sp.bf_regression("rating ~ complaints + privileges + learning", att)
    want = {r["model"]: r["log_bf"] for r in REF["regression"]}
    assert set(out.models.index) == set(want)
    for name, v in want.items():
        assert out.models.loc[name, "log_bf"] == pytest.approx(v, abs=1e-8)
