"""Options added to existing estimators against Stata 18: spearman's
p-value, pairwise alpha, OPG standard errors of nls, group means of oaxaca,
suest over different samples, predict after tobit and intreg."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(FIX / "estopt_stata.csv", sep=";", na_values=".", dtype={"term": str})
GROUPS = pd.read_csv(FIX / "estopt_groups.csv")
CENS = pd.read_csv(FIX / "estopt_censored.csv")
NEW = pd.DataFrame({"x1": [0, 1.5, -2], "x2": [1, 0.2, 1.9], "g": [0, 1, 2]})


def ref(case):
    out = REF[REF.case == case].set_index("term")
    assert len(out)
    return out


def test_spearman_beta_pvalue_equals_stata_default():
    for case, d in (("groups", GROUPS), ("nine", GROUPS.iloc[:9])):
        r = ref(f"spearman {case}").loc["rho"]
        m = sp.spearman(d, "y", "x2", pvalue="beta")
        assert m.estimates["rho"] == pytest.approx(r.b, rel=1e-12)
        assert m.pvalue == pytest.approx(r.se, rel=1e-9)


@pytest.mark.parametrize(
    "case, kw",
    [
        ("alpha", dict(missing="pairwise")),
        ("alpha std", dict(missing="pairwise", standardized=True)),
        ("alpha casewise", {}),
        ("alpha min3", dict(missing="pairwise", min_items=3)),
    ],
)
def test_cronbach_alpha_equals_stata(case, kw):
    d = pd.read_csv(FIX / "estopt_alpha.csv")
    r = ref(case).loc["alpha"]
    m = sp.cronbach_alpha(d, ["i1", "i2", "i3", "i4"], **kw)
    assert m.alpha == pytest.approx(r.b, rel=1e-12)
    assert m.average_interitem == pytest.approx(r.se, rel=1e-12)


def test_nls_opg_equals_stata_mlexp():
    d = pd.read_csv(FIX / "estopt_nls.csv")
    r = ref("nls opg")
    m = sp.nls("y ~ {a} + {b}*x^{c}", d, start={"c": 0.5}, vce="opg")
    # a and b nearly cancel, and Stata differentiates numerically: given the
    # derivatives it meets ours to 1e-9 (test_w5_causes_parity.py)
    np.testing.assert_allclose(m.params[["a", "b", "c"]], r.b, rtol=2e-6)
    np.testing.assert_allclose(m.std_errors[["a", "b", "c"]], r.se, rtol=2e-6)


@pytest.mark.parametrize("means", ["fixed", "stochastic"])
def test_oaxaca_group_means_equal_stata(means):
    r = ref("oaxaca fixed" if means == "fixed" else "oaxaca ")
    m = sp.oaxaca(GROUPS, "y", "g", ["x1", "x2"], means=means).group_means
    np.testing.assert_allclose(m.iloc[:, 0], r.b, rtol=1e-10)
    np.testing.assert_allclose(m.iloc[:, 1], r.se, rtol=1e-10)


@pytest.mark.parametrize("vce, cluster", [("robust", None), ("cluster cl", "cl")])
@pytest.mark.parametrize("second", ["g==1", "h==1"])
def test_suest_subset_equals_stata(vce, cluster, second):
    """Disjoint samples (g==0, g==1) and overlapping ones (g==0, h==1)."""
    r = ref(f"suest {vce} {second}")
    m = sp.suest(
        GROUPS,
        ["y ~ x1 + x2", "y ~ x1 + x2"],
        subset=["g==0", second],
        names=["m", "w"],
        cluster=cluster,
    )
    se = [m.std_errors.iloc[i] for i in _positions(m, r.index[:-1])]
    b = [m.params.iloc[i] for i in _positions(m, r.index[:-1])]
    np.testing.assert_allclose(b, r.b.iloc[:-1], rtol=1e-10)
    np.testing.assert_allclose(se, r.se.iloc[:-1], rtol=1e-10)
    t = m.test_equal("x1")
    assert t["chi2"] == pytest.approx(r.b["chi2"], rel=1e-9)


def _positions(m, terms):
    names = [str(k).replace("Intercept", "_cons") for k in m.params.index]
    return [names.index(t) for t in terms]


@pytest.fixture(scope="module")
def tobit():
    return sp.tobit(CENS, formula="y ~ x1 + x2 + C(g)", ll=0, ul=2.5)


@pytest.mark.parametrize(
    "stata, what",
    [
        ("xb", "xb"),
        ("ystar(0,2.5)", "ystar"),
        ("e(0,2.5)", "e"),
        ("pr(0,2.5)", "pr"),
        ("e(1,.)", "e(1,.)"),
        ("pr(.,1)", "pr(.,1)"),
    ],
)
def test_tobit_predict_equals_stata(tobit, stata, what):
    r = ref(f"tobit {stata}")
    p = tobit.predict(NEW, what=what, se=True)
    np.testing.assert_allclose(p.iloc[:, 0], r.b, rtol=1e-7, atol=1e-9)
    # Stata's predictnl differentiates numerically
    np.testing.assert_allclose(p.iloc[:, 1], r.se, rtol=1e-6)


def test_tobit_predict_stdf_equals_stata(tobit):
    np.testing.assert_allclose(
        tobit.predict(NEW, what="stdf"), ref("tobit stdf").b, rtol=1e-7
    )


@pytest.mark.parametrize("what", ["xb", "ystar(0,2)", "e(0,1)", "pr(0,1)"])
def test_intreg_het_predict_equals_stata(what):
    m = sp.intreg(CENS, "lo", "hi", ["x1", "x2"], het=["x2"])
    r = ref(f"intreg {what}")
    p = m.predict(NEW, what=what, se=True)
    np.testing.assert_allclose(p.iloc[:, 0], r.b, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(p.iloc[:, 1], r.se, rtol=1e-6)


def test_spearman_beta_pvalue_depends_on_rho_and_n_without_ties():
    """Thirty untied pairs with rho = 2415/4495 = .53726: Stata 18 gives
    .0025489 (sample of Turrell, Coding for Economists), and the t
    approximation of Stata 17 .0022024."""
    rank = np.arange(1, 31)
    other = rank.copy()
    target, gap = 2080, 0
    rng = np.random.default_rng(0)
    while gap != target:
        i, j = rng.integers(0, 30, 2)
        new = other.copy()
        new[[i, j]] = new[[j, i]]
        size = int(((new - rank) ** 2).sum())
        if abs(size - target) <= abs(gap - target):
            other, gap = new, size
    d = pd.DataFrame({"x": rank, "y": other})
    m = sp.spearman(d, "x", "y", pvalue="beta")
    assert m.estimates["rho"] == pytest.approx(2415 / 4495, rel=1e-14)
    assert m.pvalue == pytest.approx(0.0025489, abs=5e-8)
    assert sp.spearman(d, "x", "y").pvalue == pytest.approx(0.0022024, abs=5e-8)
