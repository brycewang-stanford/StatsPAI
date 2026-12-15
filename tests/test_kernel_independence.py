"""Known-truth and refusal tests of the HSIC / KCI tests and of the new
``ci_test`` options of PC, FCI and ``DAG.test_implications``."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.causal_discovery import _kernels as k
from statspai.dag._ci_tests import discrete_ci_test
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _nonlinear_fork(n, rng):
    """x and y both depend on z, nonlinearly; nothing else."""
    z = rng.uniform(-2, 2, size=n)
    x = np.cos(2 * z) + 0.4 * rng.normal(size=n)
    y = z**2 + 0.4 * rng.normal(size=n)
    return pd.DataFrame({"x": x, "y": y, "z": z})


# ------------------------------------------------------------------ KCI
def test_kci_null_moments_equal_the_eigenvector_definition():
    """Zhang et al. (2011, Prop. 5): the null law has the eigenvalues of
    w w', with w the products of the scaled eigenvectors. The shortcut by
    the elementwise product of the kernels gives the same two moments and
    the same nonzero eigenvalues."""
    rng = np.random.default_rng(0)
    d = _nonlinear_fork(60, rng).to_numpy()
    engine = k.KernelCITest(d)
    Kx, Ky = engine.statistic([0], [1], [2])
    roots = []
    for K in (Kx, Ky):
        w, v = np.linalg.eigh(0.5 * (K + K.T))
        roots.append(v * np.sqrt(np.clip(w, 0, None)))
    W = np.einsum("ti,tj->tij", *roots).reshape(60, -1)
    G = W @ W.T
    np.testing.assert_allclose(np.trace(Kx * Ky), np.trace(G), rtol=1e-9)
    np.testing.assert_allclose(np.sum((Kx * Ky) ** 2), np.sum(G**2), rtol=1e-9)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(Kx * Ky)[-10:], np.linalg.eigvalsh(G)[-10:], rtol=1e-8
    )


def test_kci_size_and_power():
    """400 samples under the null: the 5% rejection rate is within 4 Monte
    Carlo errors of 5% (0.0436). Adding 0.5 x to y is found in at least 90%
    of 60 samples."""
    rng = np.random.default_rng(11)
    p0 = [k.KernelCITest(_nonlinear_fork(100, rng).to_numpy()) for _ in range(400)]
    rate = np.mean([e.pvalue(0, 1, [2]) < 0.05 for e in p0])
    assert abs(rate - 0.05) < 4 * np.sqrt(0.05 * 0.95 / 400)
    hits = 0
    for _ in range(60):
        d = _nonlinear_fork(150, rng)
        d["y"] += 0.5 * d["x"]
        hits += k.KernelCITest(d.to_numpy()).pvalue(0, 1, [2]) < 0.05
    assert hits >= 54


def test_kci_spectral_and_gamma_agree():
    """Two approximations of one null law: within 0.03 where p is not small."""
    d = _nonlinear_fork(120, np.random.default_rng(3))
    for z in (None, "z"):
        a = sp.kci_test(d, "x", "y", z)
        b = sp.kci_test(d, "x", "y", z, method="spectral", n_null=20000)
        assert a.statistic == b.statistic
        assert abs(a.pvalue - b.pvalue) < 0.03
        assert (
            b.pvalue
            == sp.kci_test(d, "x", "y", z, method="spectral", n_null=20000).pvalue
        )


def test_kci_is_invariant_to_units_and_row_order():
    d = _nonlinear_fork(90, np.random.default_rng(5))
    e = d.assign(x=1000 * d["x"] - 7, z=-0.01 * d["z"]).sample(frac=1, random_state=1)
    a, b = sp.kci_test(d, "x", "y", "z"), sp.kci_test(e, "x", "y", "z")
    assert b.statistic == pytest.approx(a.statistic, rel=1e-8)
    assert b.pvalue == pytest.approx(a.pvalue, rel=1e-8)


# ------------------------------------------------------------------ HSIC
def test_hsic_two_variables_is_the_trace_form():
    """n * HSIC = tr(H Kx H Ky) / n, the definition of Gretton et al."""
    rng = np.random.default_rng(1)
    d = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
    res = sp.hsic_test(d, "a", "b", bandwidth=0.7)
    Ks = [
        np.exp(-np.subtract.outer(d[c].values, d[c].values) ** 2 / (2 * 0.49))
        for c in "ab"
    ]
    H = np.eye(40) - 1 / 40
    assert res.statistic == pytest.approx(
        np.trace(H @ Ks[0] @ H @ Ks[1]) / 40, rel=1e-12
    )


def test_hsic_permutation_is_exact_and_matches_gamma():
    rng = np.random.default_rng(2)
    d = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    for cols in (["a", "b"], ["a", "b", "c"]):
        g = sp.hsic_test(d, *cols)
        p = sp.hsic_test(d, *cols, method="permutation", n_perm=999)
        assert p.statistic == g.statistic
        assert p.pvalue * 1000 == pytest.approx(round(p.pvalue * 1000), abs=1e-9)
        assert abs(p.pvalue - g.pvalue) < 0.08
    s = sp.hsic_test(d, "a", "b", method="spectral", n_perm=20000)
    assert abs(s.pvalue - sp.hsic_test(d, "a", "b").pvalue) < 0.03


def test_hsic_sees_what_correlation_does_not():
    """XOR-like triple: pairwise independent, jointly dependent."""
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(2, 300))
    d = pd.DataFrame(
        {"a": a, "b": b, "c": np.sign(a * b) * np.abs(rng.normal(size=300))}
    )
    assert sp.hsic_test(d, "a", "c").pvalue > 0.05
    assert sp.hsic_test(d, "b", "c").pvalue > 0.05
    assert sp.hsic_test(d, "a", "b", "c").pvalue < 1e-6


# ------------------------------------------------------------- Cressie-Read
def test_cressie_read_is_scipy_power_divergence():
    rng = np.random.default_rng(0)
    a, b, s = rng.integers(0, 3, 300), rng.integers(0, 4, 300), rng.integers(0, 2, 300)
    stat = dof = 0
    for v in range(2):
        tab = pd.crosstab(a[s == v], b[s == v])
        r = stats.chi2_contingency(tab, correction=False, lambda_="cressie-read")
        stat, dof = stat + r[0], dof + r[2]
    out = discrete_ci_test(a, b, s, "cressie-read")
    assert out[0] == pytest.approx(stat, rel=1e-12) and out[1] == dof


def test_cressie_read_handles_empty_cells():
    a = np.array([0] * 10 + [1] * 10)
    b = np.array([0] * 10 + [1] * 10)
    stat, dof, _, _ = discrete_ci_test(a, b, None, "cressie-read")
    # two cells with O / E = 2, two empty: 1.8 * 20 * (2^(2/3) - 1)
    assert dof == 1 and stat == pytest.approx(36 * (2 ** (2 / 3) - 1), rel=1e-12)


# --------------------------------------------------------- PC, FCI, DAG
def test_pc_kci_finds_the_fork_that_fisherz_misses():
    """cos(2z) and z^2 are uncorrelated with z: the partial correlations
    are zero in the population and only the kernel test sees the edges."""
    d = _nonlinear_fork(300, np.random.default_rng(0))
    skel = sp.pc_algorithm(d, ci_test="kci")["skeleton"]
    assert skel.loc["x", "z"] == 1 and skel.loc["y", "z"] == 1
    assert skel.loc["x", "y"] == 0
    linear = sp.pc_algorithm(d, ci_test="fisherz")["skeleton"]
    assert linear.loc["x", "z"] == 0 and linear.loc["y", "z"] == 0
    pag = sp.fci(d, ci_test="kci")
    assert pag.ci_test == "kci"
    assert sorted(pag.edges) == [("x", "o-o", "z"), ("y", "o-o", "z")]


def test_ci_options_reach_the_test():
    d = _nonlinear_fork(120, np.random.default_rng(0))
    out = sp.pc_algorithm(d, ci_test="kci", ci_options={"width": 1e4})
    # a very wide Gaussian kernel is, after centring, the linear one, so the
    # kernel test then sees what the partial correlation sees
    linear = sp.pc_algorithm(d)
    assert out["skeleton"].equals(linear["skeleton"])
    assert not out["skeleton"].equals(sp.pc_algorithm(d, ci_test="kci")["skeleton"])
    with pytest.raises(MethodIncompatibility, match="ci_options"):
        sp.pc_algorithm(d, ci_options={"width": 1.0})
    with pytest.raises(MethodIncompatibility, match="n_null"):
        sp.fci(d, ci_test="kci", ci_options={"n_null": 3})


def test_cressie_read_in_pc_fci_and_test_implications():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 1500)
    b = np.where(rng.random(1500) < 0.6, a, rng.integers(0, 3, 1500))
    c = np.where(rng.random(1500) < 0.6, b, rng.integers(0, 3, 1500))
    d = pd.DataFrame({"a": a, "b": b, "c": c}).replace({0: "l", 1: "m", 2: "h"})
    truth = [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
    pc = sp.pc_algorithm(d, ci_test="cressie_read")
    assert pc["ci_test"] == "cressie-read" and pc["skeleton"].values.tolist() == truth
    assert sp.fci(d, ci_test="power-divergence").skeleton.values.tolist() == truth
    row = sp.dag("a -> b -> c").test_implications(d, test="cressie-read").iloc[0]
    g = sp.dag("a -> b -> c").test_implications(d, test="g-test").iloc[0]
    x2 = sp.dag("a -> b -> c").test_implications(d, test="chi-square").iloc[0]
    # the exponent 2/3 lies between G (0) and Pearson (1)
    assert min(g.statistic, x2.statistic) <= row.statistic
    assert row.statistic <= max(g.statistic, x2.statistic)


def test_test_implications_kci_is_kci_test():
    d = _nonlinear_fork(120, np.random.default_rng(8))
    row = sp.dag("z -> x; z -> y").test_implications(d, test="kci").iloc[0]
    assert row.p_value == sp.kci_test(d, "x", "y", "z").pvalue


# ------------------------------------------------------------- refusals
def test_rows_index_and_missing_values():
    d = _nonlinear_fork(80, np.random.default_rng(1))
    e = d.copy()
    e.index = np.zeros(80, dtype=int)
    e = pd.concat([e, pd.DataFrame({"x": [np.nan], "y": [1.0], "z": [0.0]})])
    for f in (sp.hsic_test, sp.kci_test):
        assert f(e, "x", "y").pvalue == f(d, "x", "y").pvalue
        assert f(e, "x", "y").model_info["n_dropped"] == 1


def test_typed_refusals():
    d = _nonlinear_fork(50, np.random.default_rng(1))
    with pytest.raises(MethodIncompatibility, match="two of the groups"):
        sp.kci_test(d, "x", "y", "y")
    with pytest.raises(MethodIncompatibility, match="numeric"):
        sp.hsic_test(d.assign(y="a"), "x", "y")
    with pytest.raises(DataInsufficient, match="constant"):
        sp.kci_test(d.assign(y=1.0), "x", "y")
    with pytest.raises(DataInsufficient, match="complete rows"):
        sp.kci_test(d.head(5), "x", "y")
    with pytest.raises(DataInsufficient):
        sp.hsic_test(d.assign(y=np.inf), "x", "y")
    with pytest.raises(MethodIncompatibility, match="method"):
        sp.kci_test(d, "x", "y", method="exact")
    with pytest.raises(MethodIncompatibility, match="two variables"):
        sp.hsic_test(d, "x", "y", "z", method="spectral")
    with pytest.raises(MethodIncompatibility, match="numeric"):
        sp.pc_algorithm(d.assign(y="a"), variables=["x", "y"], ci_test="kci")
