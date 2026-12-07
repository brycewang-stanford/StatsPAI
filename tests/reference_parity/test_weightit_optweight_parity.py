"""``sp.weightit(method="optweight")`` against R ``optweight`` 2.0.1.

The reference weights are in ``_fixtures/book_dec05r2_causal.json``
(key ``optweight``). They were produced by R ``optweight`` 2.0.1 on the
frame built by :func:`_frame` below (written with ``to_csv`` and read with
``read.csv``; ``g3`` and ``m`` as factors)::

    o$ate <- optweight(t ~ x1 + x2 + b, data=d, estimand="ATE", tols=0.02)$weights
    o$ate_factor_minw0 <- optweight(t ~ x1 + x2 + b + g3, data=d,
                                    estimand="ATE", tols=0.05, min.w=0)$weights
    o$att <- optweight(t ~ x1 + x2 + b, data=d, estimand="ATT", tols=0.05)$weights
    o$atc <- optweight(t ~ x1 + x2 + b, data=d, estimand="ATC", tols=0.05)$weights
    o$multi_att <- optweight(m ~ x1 + x2 + b, data=d, estimand="ATT",
                             focal="mid", tols=0.1)$weights
    o$exact <- optweight(t ~ x1 + x2 + b, data=d, estimand="ATE", tols=0)$weights
    o$multi_ate <- optweight(m ~ x1 + x2 + b, data=d, estimand="ATE", tols=0.1)$weights

R optweight is GPL and was used as a black box (outputs only). The R
solver (OSQP, polished) reaches the exact optimum on these problems, and
the two sets of weights agree to 1.2e-14; the tolerance below, 1e-6,
leaves room for OSQP's stopping rule on other platforms.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures" / "book_dec05r2_causal.json"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 150
    x1 = np.round(rng.normal(size=n), 6)
    x2 = np.round(rng.gamma(2.0, 1.5, size=n), 6)
    b = (rng.uniform(size=n) < 0.4).astype(float)
    g3 = rng.choice(["a", "b", "c"], size=n)
    lin = 0.6 * x1 - 0.2 * x2 + 0.5 * b
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-lin))).astype(int)
    u = 0.4 * lin + rng.normal(size=n)
    m = np.where(u > 0.5, "hi", np.where(u > -0.5, "mid", "lo"))
    return pd.DataFrame({"t": t, "m": m, "x1": x1, "x2": x2, "b": b, "g3": g3})


_CASES = {
    "ate": dict(treat="t", covariates=["x1", "x2", "b"], estimand="ATE", tols=0.02),
    "ate_factor_minw0": dict(
        treat="t",
        covariates=["x1", "x2", "b", "g3"],
        estimand="ATE",
        tols=0.05,
        min_w=0.0,
    ),
    "att": dict(treat="t", covariates=["x1", "x2", "b"], estimand="ATT", tols=0.05),
    "atc": dict(treat="t", covariates=["x1", "x2", "b"], estimand="ATC", tols=0.05),
    "multi_att": dict(
        treat="m", covariates=["x1", "x2", "b"], estimand="ATT", focal="mid", tols=0.1
    ),
    "exact": dict(treat="t", covariates=["x1", "x2", "b"], estimand="ATE", tols=0.0),
    "multi_ate": dict(
        treat="m", covariates=["x1", "x2", "b"], estimand="ATE", tols=0.1
    ),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_optweight_matches_r(case: str) -> None:
    ref = np.asarray(json.loads(_FIX.read_text(encoding="utf-8"))["optweight"][case])
    kw = dict(_CASES[case])
    res = sp.weightit(
        _frame(), kw.pop("treat"), kw.pop("covariates"), method="optweight", **kw
    )
    np.testing.assert_allclose(res.weights.to_numpy(), ref, atol=1e-6)


def test_optweight_codes_every_factor_level() -> None:
    # Barrett ch. 10 (touringplans seven_dwarfs_9), the book's call
    #   optweight(park_extra_magic_morning ~ park_ticket_season + park_close
    #             + park_temperature_high, estimand="ATE", tols=0.01, min.w=0)
    # gives ESS 341.2656612069 in R 2.0.1 and in sp (max weight gap 1.8e-13).
    # The data are not redistributed here; the simulated cases above pin the
    # same conventions (factor base level kept, binary terms unstandardized).
    res = sp.weightit(
        _frame(), "t", ["x1", "g3"], method="optweight", tols=0.05, min_w=0.0
    )
    names = res.diagnostics["balance_terms"]
    # every level of g3 is a balance term, base level included
    assert {"g3[T.a]", "g3[T.b]", "g3[T.c]"} <= set(names)
