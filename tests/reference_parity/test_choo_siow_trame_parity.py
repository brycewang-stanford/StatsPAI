"""sp.choo_siow against TraME-R 0.5.1 (Galichon and co-authors), the R
implementation of the Choo-Siow model (parity round 2026-12-22).

Fixture: ``_fixtures/choo_siow_trame_R.json``, written by
``_fixtures/_generate_choo_siow_trame_R.R`` (TraME is GPL-2 and GitHub only;
it is run as a black box from a private library, build notes in the
generator). TraME's TU logit model with scale 1 on both sides is the
Choo-Siow model, and its Phi is the joint surplus, as here.

Two tables:

* table 1: cupid's simulated table of ``test_choo_siow_cupid_parity.py``
  (X = 5, Y = 4, K = 6, 200,000 households, no empty cell);
* table 2: drawn by the generator from TraME's own equilibrium (X = 6,
  Y = 5, K = 4, 20,000 households), with the couple cell (6, 1) emptied
  (it expects 0.74 households): the boundary case of an empty cell.

Rows
----
* ``mle``: TraME's maximum likelihood estimator from its own start. Strict,
  1e-6 relative (observed 9.5e-8 and 1.4e-7; TraME's nloptr stops there).
  The first-order conditions show that ours is the root and TraME's is
  within its stopping rule.
* ``mle_from_theta0``: the same, started at a point given in the table
  (cupid's Newton root, the true beta): 1e-6 (observed 8.7e-12 and 1.9e-7).
* ``mme``: TraME's moment-matching estimator. Its nloptr call ends on a
  relative change of the objective that no argument reaches (status 3 on
  table 1), 7.4e-6 relative from ours (4.5e-7 on table 2, status 1);
  bounded at 1e-5 relative, ours the better root. Not a parity row.
* ``equilibrium_true`` / ``counterfactual_true``: the equilibrium for the
  true surplus at the observed margins and at new ones, 1e-11 relative
  (observed 1.5e-13).
* ``nonparametric_phi`` (table 1): TraME finds the saturated surplus
  numerically, ours is the closed form; 1e-6 absolute (observed 2.3e-7).

TraME reports no covariance; beta's covariance is compared with cupid in
``test_choo_siow_cupid_parity.py`` (1e-9).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import AssumptionWarning
from statspai.structural._choo_siow_core import ipfp_equilibrium

FIX = Path(__file__).parent / "_fixtures"
TABLES = ("table1", "table2")


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "choo_siow_trame_R.json").read_text(encoding="utf-8"))


def _inputs(ref, table):
    if table == "table1":
        cupid = json.loads((FIX / "choo_siow_cupid.json").read_text(encoding="utf-8"))
        return cupid["inputs"]
    return ref[table]["inputs"]


def _arrays(i):
    mu = np.array(i["muxy"], float)
    B = np.array(i["basis"], float)
    n = mu.sum(1) + np.array(i["mux0"], float)
    m = mu.sum(0) + np.array(i["mu0y"], float)
    return mu, B, n, m


def _fit(i, **kw):
    mu, B, _, _ = _arrays(i)
    return sp.choo_siow(
        mu=mu, singles_men=i["mux0"], singles_women=i["mu0y"], basis=B, **kw
    )


def _foc(i, beta):
    """Largest moment residual, as a share of the couples."""
    mu, B, n, m = _arrays(i)
    eq = ipfp_equilibrium(B @ beta, n, m, tol=1e-15)
    return np.max(np.abs(np.einsum("xyk,xy->k", B, mu - eq["mu"]))) / mu.sum()


@pytest.mark.parametrize("table", TABLES)
@pytest.mark.parametrize("row", ["mle", "mle_from_theta0"])
def test_beta_matches_trame_mle(ref, table, row):
    i = _inputs(ref, table)
    beta = _fit(i).params.to_numpy()
    np.testing.assert_allclose(beta, ref[table][row]["beta"], rtol=1e-6, atol=0)


@pytest.mark.parametrize("table", TABLES)
def test_ours_is_the_root_trame_stops_near_it(ref, table):
    i = _inputs(ref, table)
    assert _foc(i, _fit(i).params.to_numpy()) < 1e-12
    assert _foc(i, np.array(ref[table]["mle"]["beta"])) < 1e-6


@pytest.mark.parametrize("table", TABLES)
def test_trame_mme_differs_only_by_its_stopping_rule(ref, table):
    i = _inputs(ref, table)
    beta = _fit(i).params.to_numpy()
    r = np.array(ref[table]["mme"]["beta"])
    np.testing.assert_allclose(beta, r, rtol=1e-5, atol=0)
    assert _foc(i, beta) <= _foc(i, r)


@pytest.mark.parametrize("table", TABLES)
def test_equilibrium_matches_trame(ref, table):
    i = _inputs(ref, table)
    _, _, n, m = _arrays(i)
    phi = np.array(i["phi_true"], float)
    for key, margins in (
        ("equilibrium_true", (n, m)),
        (
            "counterfactual_true",
            (np.array(i["cf_men"], float), np.array(i["cf_women"], float)),
        ),
    ):
        r = ref[table][key]
        eq = ipfp_equilibrium(phi, *margins, tol=1e-15)
        np.testing.assert_allclose(eq["mu"], r["muxy"], rtol=1e-11)
        np.testing.assert_allclose(eq["singles_men"], r["mux0"], rtol=1e-11)
        np.testing.assert_allclose(eq["singles_women"], r["mu0y"], rtol=1e-11)


def test_counterfactual_method_matches_trame(ref):
    i = _inputs(ref, "table2")
    eq = _fit(i).counterfactual(
        new_margins=(i["cf_men"], i["cf_women"]), phi=np.array(i["phi_true"])
    )
    r = ref["table2"]["counterfactual_true"]
    np.testing.assert_allclose(eq.mu.to_numpy(), r["muxy"], rtol=1e-10)
    np.testing.assert_allclose(eq.singles_men.to_numpy(), r["mux0"], rtol=1e-10)


def test_nonparametric_phi_matches_trame(ref):
    i = _inputs(ref, "table1")
    res = sp.choo_siow(
        mu=np.array(i["muxy"], float), singles_men=i["mux0"], singles_women=i["mu0y"]
    )
    np.testing.assert_allclose(
        res.phi.to_numpy(), ref["table1"]["nonparametric_phi"], rtol=0, atol=3e-7
    )
    # the surplus has a closed form, which TraME reaches by a numerical search
    mu, n0, m0 = (np.array(i[k], float) for k in ("muxy", "mux0", "mu0y"))
    np.testing.assert_allclose(
        res.phi.to_numpy(),
        2 * np.log(mu) - np.log(n0)[:, None] - np.log(m0),
        rtol=1e-12,
        atol=1e-14,
    )


def test_empty_cell_boundary(ref):
    """Table 2 has an empty couple cell: the saturated surplus is -inf there
    (with a warning), the parametric model still uses it and matches TraME."""
    i = _inputs(ref, "table2")
    mu = np.array(i["muxy"], float)
    assert mu[5, 0] == 0
    with pytest.warns(AssumptionWarning, match="empty"):
        res = sp.choo_siow(mu=mu, singles_men=i["mux0"], singles_women=i["mu0y"])
    assert res.diagnostics["zero_couple_cells"] == [(5, 0)]
    phi = res.phi.to_numpy()
    assert phi[5, 0] == -np.inf and np.isfinite(np.delete(phi.ravel(), 25)).all()
    np.testing.assert_allclose(
        _fit(i).params.to_numpy(), ref["table2"]["mle"]["beta"], rtol=1e-6
    )


@pytest.mark.parametrize("table", TABLES)
def test_known_truth_recovered(ref, table):
    """Both tables are draws from beta_true: |z| < 3.5."""
    i = _inputs(ref, table)
    fit = _fit(i)
    z = (fit.params.to_numpy() - np.array(i["beta_true"])) / fit.std_errors.to_numpy()
    assert np.all(np.abs(z) < 3.5), z
