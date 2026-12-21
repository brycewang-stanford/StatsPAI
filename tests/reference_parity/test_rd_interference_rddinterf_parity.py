"""sp.rd_interference(neighbors=...) against R rddinterf 0.1.0.

The network boundary estimator of Dal Torrione, Arduini and Forastiere
(2024). Reference numbers come from the authors' CRAN package rddinterf
0.1.0 (MIT), run on the same bytes by
``_fixtures/_generate_rd_interference_rddinterf_R.R``: two simulated
networks (a ring with random chords, degrees 2 to 7; a degree-4 ring
lattice), the four exposure mappings, the conventional and robust
estimators, ``p = 2``, manual and per-estimand bandwidths, a nonzero cutoff
with a subset, and a two-step dependency graph.

Tolerance 1e-9 relative; observed at most 6e-11 (point estimates, boundary
means, automatic bandwidths, standard errors and intervals; effective sample
sizes exactly).

Two documented conventions:

* Intervals. rddinterf prints ``est +- 1.96 se``; StatsPAI uses
  ``norm.ppf(1 - alpha / 2)``. The test rebuilds rddinterf's interval from
  StatsPAI's estimate and standard error with 1.96.
* Robust cross-side covariance. rddinterf 0.1.0 multiplies Cov(a_r, c_l) by
  B_r and Cov(c_r, a_l) by B_l. The variance of the linear estimator
  ``a_r - h^(p+1) B_r c_r - (a_l - h^(p+1) B_l c_l)`` needs the other
  pairing. ``bc_covariance='rddinterf'`` reproduces the package; the default
  ``'exact'`` is checked against the network quadratic form of the
  estimator's weights computed in R by plain matrix algebra (``se_quadform``)
  and, in Python, against the weights themselves. They differ by 0.1% to
  1.7% of the standard error on these networks and coincide when no
  dependency link crosses the cutoff.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.rd import _interference_lp as lp
from statspai.rd import _interference_network as net

FIX = pathlib.Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "rd_interference_rddinterf_R.json").read_text(encoding="utf-8"))
RTOL = 1e-9


#: Named in full so tests/test_evidence_tracks.py sees every fixture read.
NEIGHBORS = {
    "A": "rd_interference_A_neighbors.json",
    "B": "rd_interference_B_neighbors.json",
}


def _net(tag):
    d = pd.read_csv(FIX / f"rd_interference_{tag}.csv")
    path = FIX / NEIGHBORS[tag]
    nb = json.loads(path.read_text(encoding="utf-8"))
    return d, nb


NETS = {t: _net(t) for t in "AB"}


def _two_step(nb, n):
    W = net.dependency_matrix(None, [np.asarray(v) for v in nb], n)
    return ((W @ W).toarray() > 0).astype(float)


def _fit(case, **extra):
    d, nb = NETS[case["net"]]
    a = case["args"]
    kw = dict(
        exposure=a.get("exposure"),
        contrasts=a.get("contrasts"),
        estimator=a.get("estimator", "conventional"),
        p=int(a.get("p", 1)),
        h=a.get("h"),
        b=a.get("b"),
        cutoff=float(a.get("cutoff", 0.0)),
    )
    if "subset" in a:
        kw["subset"] = np.asarray(a["subset"], dtype=bool)
    if case["dependency"] == "A2":
        kw["dependency"] = _two_step(nb, len(d))
    kw.update(extra)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return sp.rd_interference(d, y="y", running="x", neighbors=nb, **kw)


def _close(got, want, what):
    assert got == pytest.approx(want, rel=RTOL, abs=1e-12), what


@pytest.mark.parametrize("name", sorted(REF["cases"]))
def test_matches_rddinterf(name):
    case = REF["cases"][name]
    robust = case["args"].get("estimator") == "robust"
    res = _fit(case, bc_covariance="rddinterf")
    tab = res.estimates
    assert res.method == "network_boundary"
    assert set(tab.index) == set(case["estimates"])
    for est, r in case["estimates"].items():
        row = tab.loc[est]
        if r is None:  # rddinterf returns NA (bandwidth selection failed)
            assert np.isnan(row.estimate), est
            continue
        for ours, theirs in (
            ("estimate", "est"),
            ("se", "se"),
            ("mean_left", "mean_left"),
            ("mean_right", "mean_right"),
            ("h", "h"),
            ("b", "b"),
        ):
            _close(float(row[ours]), r[theirs], f"{name}/{est}/{ours}")
        assert int(row.n_left) == r["N_l"] and int(row.n_right) == r["N_r"]
        _close(row.estimate - 1.96 * row.se, r["ci_l"], f"{name}/{est}/ci_l")
        _close(row.estimate + 1.96 * row.se, r["ci_u"], f"{name}/{est}/ci_u")
        z = stats.norm.ppf(0.975)
        assert row.ci_lower == pytest.approx(row.estimate - z * row.se, rel=1e-14)
        if robust:
            assert "se_quadform" in r


@pytest.mark.parametrize(
    "name",
    sorted(
        k for k, v in REF["cases"].items() if v["args"].get("estimator") == "robust"
    ),
)
def test_exact_robust_variance_is_the_network_quadratic_form(name):
    case = REF["cases"][name]
    res = _fit(case)  # default bc_covariance='exact'
    for est, r in case["estimates"].items():
        if r is None:
            continue
        row = res.estimates.loc[est]
        _close(float(row.se), r["se_quadform"], f"{name}/{est}/se_quadform")
        _close(float(row.estimate), r["est"], f"{name}/{est}/est")


def test_exact_variance_equals_quadratic_form_of_weights_in_python():
    d, nb = NETS["A"]
    nbrs = net.parse_neighbors(nb, len(d))
    W = net.dependency_matrix(None, nbrs, len(d))
    X = d["x"].to_numpy(float)
    Y = d["y"].to_numpy(float)
    h, b, p, q = 0.45, 0.7, 1, 2
    out = lp.estimate_bc(h, b, X, Y, W, p, q, cross="exact")
    w = lp.bc_weights(h, b, X, p, q)
    assert w @ Y == pytest.approx(out["est"], rel=1e-12)
    # residuals of each side's q-order fit
    e = np.zeros_like(Y)
    for side in (X >= 0, X < 0):
        k = side * np.maximum(1 - np.abs(X / b), 0)
        Q = np.power((X / b)[:, None], np.arange(q + 1))
        beta = np.linalg.solve(Q.T @ (Q * k[:, None]), Q.T @ (k * Y))
        e[side] = (Y - Q @ beta)[side]
    v = w * e
    assert float(v @ (W @ v)) == pytest.approx(out["var"], rel=1e-10)


def test_conventions_coincide_without_cross_cutoff_links():
    d, nb = NETS["A"]
    n = len(d)
    eye = np.eye(n)
    kw = dict(
        y="y",
        running="x",
        neighbors=nb,
        exposure="one.treated",
        contrasts={"spillover": [[0, 1], [0, 0]]},
        estimator="robust",
        dependency=eye,
    )
    a = sp.rd_interference(d, bc_covariance="exact", **kw).estimates
    b = sp.rd_interference(d, bc_covariance="rddinterf", **kw).estimates
    np.testing.assert_allclose(a.se.to_numpy(), b.se.to_numpy(), rtol=1e-13)


def test_default_dependency_and_adjacency_input_are_the_same_network():
    d, nb = NETS["A"]
    n = len(d)
    A = np.zeros((n, n))
    for i, v in enumerate(nb):
        A[i, v] = 1
    W = ((np.eye(n) + A + A.T) > 0).astype(float)
    kw = dict(
        y="y",
        running="x",
        exposure="sum.treated",
        contrasts={"s10": [[0, 1], [0, 0]]},
        estimator="robust",
    )
    base = sp.rd_interference(d, neighbors=nb, **kw).estimates
    adj = sp.rd_interference(d, neighbors=A, **kw).estimates
    expl = sp.rd_interference(d, neighbors=nb, dependency=W, **kw).estimates
    pd.testing.assert_frame_equal(base, adj)
    pd.testing.assert_frame_equal(base, expl)


def test_isolated_units_leave_the_contrast_like_a_subset():
    """rddinterf stops here; StatsPAI drops the units and says so."""
    d, nb = NETS["A"]
    nb = [list(v) for v in nb]
    iso = [10, 200, 401]
    for i in iso:
        for j in nb[i]:
            nb[j] = [k for k in nb[j] if k != i]
        nb[i] = []
    kw = dict(
        y="y",
        running="x",
        neighbors=nb,
        exposure="one.treated",
        contrasts={"spillover": [[0, 1], [0, 0]]},
        overall_direct=False,
        overall_indirect=False,
        h=0.5,
    )
    with pytest.warns(UserWarning, match="no distance to its boundary"):
        res = sp.rd_interference(d, **kw)
    n_iso_in = int(sum(1 for i in iso if d["x"][i] < 0))  # D = 0 and G = 0
    assert res.diagnostics["undefined_distance"]["spillover"] == n_iso_in
    keep = np.ones(len(d), dtype=bool)
    keep[iso] = False
    ref = sp.rd_interference(d, subset=keep, **kw)
    pd.testing.assert_frame_equal(
        res.estimates.drop(columns="n_sample"), ref.estimates.drop(columns="n_sample")
    )


def test_mixed_codimension_is_warned_like_rddinterf():
    """A half of the neighbours is k = m / 2 treated: codimension m / 2 for
    even m, undefined for odd m (rddinterf ``ss_frac_treated``)."""
    d, nb = NETS["A"]  # degrees 2 to 7
    with pytest.warns(UserWarning, match="codimensions"):
        res = sp.rd_interference(
            d,
            y="y",
            running="x",
            neighbors=nb,
            exposure="frac.treated",
            contrasts={"f": [[0, 0.5], [0, 0]]},
            overall_direct=False,
            overall_indirect=False,
            h=0.6,
        )
    D = (d["x"].to_numpy() >= 0).astype(float)
    G = np.array([D[v].mean() for v in nb])
    # sizes of the units in the contrast (D = 0, G in {0, 1/2}), as rddinterf
    sizes = {len(v) for v, di, gi in zip(nb, D, G) if di == 0 and gi in (0.0, 0.5)}
    assert res.diagnostics["codimension_warning"]["f"] == sorted(
        m / 2 for m in sizes if m % 2 == 0
    )
    # odd sizes have no distance; the undefined codimension rules out the
    # automatic bandwidth, the manual h is used
    assert res.diagnostics["undefined_distance"]["f"] > 0
    assert np.isnan(res.estimates.loc["f", "codimension"])
    assert np.isfinite(res.estimates.loc["f", "estimate"])


def test_bandwidth_is_a_synonym_for_h():
    d, nb = NETS["B"]
    kw = dict(
        y="y",
        running="x",
        neighbors=nb,
        exposure="frac.treated",
        contrasts={"f21": [[0, 0.5], [0, 0.25]]},
    )
    a = sp.rd_interference(d, bandwidth=0.55, **kw).estimates
    b = sp.rd_interference(d, h=0.55, **kw).estimates
    pd.testing.assert_frame_equal(a, b)
    assert (a.h == 0.55).all()


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(), "neighbors= .* or neighbour_running="),
        (dict(neighbors="nb", kernel="uniform"), "triangular"),
        (dict(neighbors="nb", contrasts={"c": [[1, 0], [0, 0]]}), "exposure must be"),
        (
            dict(neighbors="nb", exposure="one.treated", contrasts={"c": [1, 0]}),
            r"\[\[d, g\]",
        ),
        (dict(neighbors="nb", q=1), "q must be at least"),
        (dict(neighbors="nb", h=-1.0), "positive finite"),
        (dict(neighbors=[[0]] * 3), "entries but data has"),
    ],
)
def test_input_errors(kw, match):
    d, nb = NETS["A"]
    if kw.get("neighbors") == "nb":
        kw["neighbors"] = nb
    with pytest.raises(ValueError, match=match):
        sp.rd_interference(d, y="y", running="x", **kw)


def test_running_must_be_finite_in_network_mode():
    d, nb = NETS["A"]
    d = d.copy()
    d.loc[3, "x"] = np.nan
    with pytest.raises(ValueError, match="finite for every unit"):
        sp.rd_interference(d, y="y", running="x", neighbors=nb)


def test_summary_and_citation_say_which_estimator():
    d, nb = NETS["A"]
    res = sp.rd_interference(d, y="y", running="x", neighbors=nb)
    assert "Dal Torrione" in res.summary()
    assert res.cite() == "daltorrione2024regression"
    rf = sp.rd_interference(
        d.assign(xn=d["x"].shift(1).fillna(0.0)),
        y="y",
        running="x",
        neighbour_running="xn",
    )
    assert rf.method == "two_local_linear"
    assert "Reduced form" in rf.summary()
    assert rf.cite() == "imbens2008regression"
