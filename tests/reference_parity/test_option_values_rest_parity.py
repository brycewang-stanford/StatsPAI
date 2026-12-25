"""Option values of survey, production-function and structural estimators.

* domains with the degrees of freedom of the subset design
  (``subpop_df='r'``), ``deff='replace'`` and jackknife designs centred on
  their own mean (``mse=False``): R ``survey``;
* ``productivity_degree`` of Olley-Pakes and Levinsohn-Petrin and the translog
  of Ackerberg-Caves-Frazer: the steps written out in R (``prodest`` has the
  cubic and Cobb-Douglas only).

Generator: ``_fixtures/_generate_option_values_rest_R.R``.

``as_svrepdesign(type='BRR')`` is not here: the half-samples depend on the
Hadamard matrix, which the two programs choose differently (12 replicates in
R, 16 here).  Both reproduce the linearised variance of a total; the variance
of a regression differs with the choice.  Given R's replicate weights the two
agree (``test_survey_replicate_parity.py``).
"""

from __future__ import annotations

import json
import pathlib
import warnings
from functools import lru_cache
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
RTOL = 1e-6


@lru_cache(maxsize=None)
def _r() -> Dict[str, Any]:
    path = _FIX / "option_values_rest_R.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def domain():
    d = pd.read_csv(_FIX / "survey_calib_data.csv", encoding="utf-8")
    first = (d["stratum"] == 1) & (d["psu"] == 1)
    d["dom3"] = ((d["agegrp"] == "a") & (d["stratum"] <= 2) & ~first).astype(int)
    return sp.svydesign(d, weights="d", strata="stratum", cluster="psu", nest=True)


@pytest.mark.parametrize("kind", ["mean", "total", "glm"])
def test_domain_degrees_of_freedom_of_the_subset(domain, kind: str) -> None:
    ref = _r()["domain"][kind]
    option = {"subpop": "dom3", "subpop_df": "r"}
    if kind == "glm":
        fit = sp.svyglm("y ~ income + age", domain, **option)
    else:
        fit = getattr(sp, f"svy{kind}")("y", domain, **option)
    for ours, theirs in (
        ("estimate", "b"),
        ("std_error", "se"),
        ("ci_lower", "lo"),
        ("ci_upper", "hi"),
    ):
        want = np.atleast_1d(ref[theirs])
        np.testing.assert_allclose(getattr(fit, ours), want, rtol=1e-9)


@pytest.mark.parametrize("deff", ["wor", "replace"])
def test_design_effects(domain, deff: str) -> None:
    fit = sp.svymean(["y", "income"], domain, deff=deff)
    np.testing.assert_allclose(fit.deff, _r()["deff"][deff], rtol=1e-9)


@pytest.mark.parametrize("mse", [True, False])
@pytest.mark.parametrize("kind", ["JKn", "JK1"])
def test_jackknife_designs_with_either_centre(kind: str, mse: bool) -> None:
    ref = _r()["replicate"][f"{kind}_{str(mse).upper()}"]
    d = pd.read_csv(_FIX / "survey_replicate_data.csv", encoding="utf-8")
    if kind == "JKn":
        design = sp.svydesign(d, weights="w", strata="stratum", cluster="psu")
    else:
        design = sp.svydesign(d, weights="w", cluster="psu")
    rep = sp.as_svrepdesign(design, type=kind, mse=mse)
    np.testing.assert_allclose(
        sp.svymean(["y", "x1"], rep).std_error, ref["mean"], rtol=1e-12
    )
    np.testing.assert_allclose(
        sp.svyglm("y ~ x1", rep).std_error, ref["glm"], rtol=1e-12
    )


# ─── production functions ───────────────────────────────────────────────

_PANEL = {"output": "y", "free": "l", "state": "k", "panel_id": "id", "time": "year"}


@pytest.fixture(scope="module")
def firms() -> pd.DataFrame:
    return pd.read_csv(_FIX / "prodest_panel.csv", encoding="utf-8")


@pytest.mark.parametrize("degree", [1, 2, 4])
@pytest.mark.parametrize("method", ["op", "lp"])
def test_degree_of_the_productivity_process(firms, method: str, degree: int) -> None:
    proxy = {"op": "lninv", "lp": "m"}[method]
    extra = {"drop_zero_proxy": False} if method == "op" else {}
    ref = _r()["markov"][f"{proxy}_{degree}"]
    options = {"proxy": proxy, "productivity_degree": degree, **extra, **_PANEL}
    alias = {"op": sp.opreg, "lp": sp.levpet}[method](firms, **options)
    np.testing.assert_allclose(
        [alias.coef["l"], alias.coef["k"]], [ref["l"], ref["k"]], rtol=RTOL
    )
    np.testing.assert_allclose(
        alias.diagnostics["stage2_objective"], ref["ssr"], rtol=1e-10
    )
    routed = sp.prod_fn(firms, method=method, **options)
    assert routed.coef == alias.coef


@pytest.mark.parametrize("degree", [1, 3])
def test_translog_acf_solves_the_written_out_moments(firms, degree: int) -> None:
    """The moments have three roots on this panel. All are reported; R's Newton
    steps from Cobb-Douglas values end at one of them."""
    ref = _r()["translog"][str(degree)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # several roots, reported
        fit = sp.acf(
            firms,
            proxy="m",
            functional_form="translog",
            productivity_degree=degree,
            **_PANEL,
        )
    assert ref["moments"] < 1e-15
    want = np.array([ref["b"][name] for name in fit.params.index])
    roots = np.array(fit.diagnostics["acf_roots"])
    assert np.abs(roots / want - 1).max(axis=1).min() < 1e-9
    assert np.abs(roots - fit.params.to_numpy()).max(axis=1).min() == 0


def test_choo_siow_reads_couples_or_their_table() -> None:
    rng = np.random.default_rng(5)
    men = rng.choice(["a", "b", "c", None], size=900, p=[0.3, 0.3, 0.2, 0.2])
    women = np.where(
        [m is None for m in men],
        rng.choice(["x", "y"], size=900),
        rng.choice(["x", "y", None], size=900, p=[0.4, 0.4, 0.2]),
    )
    rows = pd.DataFrame({"husband": men, "wife": women})
    mu = pd.crosstab(rows["husband"], rows["wife"])
    alone_m = rows.loc[rows["wife"].isna(), "husband"].value_counts()
    alone_w = rows.loc[rows["husband"].isna(), "wife"].value_counts()
    long = sp.choo_siow(rows, man="husband", woman="wife")
    table = sp.choo_siow(
        mu=mu,
        singles_men=alone_m.reindex(mu.index),
        singles_women=alone_w.reindex(mu.columns),
    )
    np.testing.assert_allclose(long.phi, table.phi, rtol=1e-14)
