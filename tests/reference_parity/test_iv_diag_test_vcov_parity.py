"""``sp.iv_diag(test_vcov="vcov")``: robust Anderson-Rubin, CLR and K tests.

The three tests of ``iv_diag`` follow ``vcov`` (the default since 2.0);
``test_vcov="classic"`` assumes homoskedastic errors, as they did before:

* Anderson-Rubin: the HC0 / HC1 Wald F test of the instruments in the
  regression of ``y - b d`` on controls and instruments (homoskedastic with
  ``vcov="classic"`` or ``test_vcov="classic"``). R
  ``ivDiag::AR_test`` and ``lmtest::waldtest`` with ``sandwich::vcovHC``;
  Stata ``regress, vce(robust)`` and ``testparm``.
* CLR and K: Stata ``weakiv ..., robust`` (HC0) and ``robust small`` (HC1).

Generators: ``_fixtures/_generate_iv_diag_test_vcov_R.R``,
``_generate_iv_diag_test_vcov_Stata.do`` and ``_generate_iv_diag_clr4_Stata.do``
(four instruments), on ``opt27_iv_data.csv`` (369 rows
with missing values, 23 firms).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "iv_diag_test_vcov_R.json").read_text(encoding="utf-8"))
S = pd.read_csv(
    FX / "iv_diag_test_vcov_Stata.csv", index_col="key", skipinitialspace=True
)["value"]
S4 = pd.read_csv(FX / "iv_diag_clr4_Stata.csv", index_col="key", skipinitialspace=True)[
    "value"
]
Z = ["z1", "z2", "z3"]
SPECS = {
    "none": {},
    "x": {"exog": ["x1", "x2"]},
    "fe": {"exog": ["x1", "x2"], "absorb": "firm"},
}


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(FX / "opt27_iv_data.csv")


def _diag(data, k, spec, vcov="HC1", **options):
    options = {"n_boot": 0, "test_vcov": "vcov", **SPECS[spec], **options}
    return sp.iv_diag(data, "y", "d", Z[:k], vcov=vcov, **options)


@pytest.mark.parametrize(
    "vcov, test_vcov, kind",
    [
        ("HC0", "vcov", "HC0"),
        ("HC1", "vcov", "HC1"),
        ("classic", "vcov", "const"),
        ("HC1", "classic", "const"),
    ],
)
@pytest.mark.parametrize("spec", list(SPECS))
@pytest.mark.parametrize("k", [1, 2, 3])
def test_anderson_rubin_matches_r_waldtest(raw, k, spec, vcov, test_vcov, kind):
    data = raw.dropna(subset=["y", "d", *Z[:k], "x1", "x2", "firm"])
    ref = R["wald"][f"{k}|{spec}|{kind}"]
    for null, key in ((0.0, "zero"), (0.7, "seven")):
        out = _diag(data, k, spec, vcov, h0=null, test_vcov=test_vcov)
        assert out.n == ref["n"]
        assert out.raw["ar_df"] == tuple(ref[key][1:3])
        assert out.ar_stat == pytest.approx(ref[key][0], rel=1e-10)
        assert out.ar_pvalue == pytest.approx(ref[key][3], rel=1e-9)
    assert out.ar_ci == pytest.approx(ref["ends"], rel=1e-9)


@pytest.mark.parametrize("spec", list(SPECS))
@pytest.mark.parametrize("k", [1, 2, 3])
def test_anderson_rubin_matches_ivdiag(raw, k, spec):
    """The same statistic as R ``ivDiag::AR_test`` without other regressors.

    With them ivDiag tests residuals of the first step as if they were data:
    its residual degrees of freedom are ``n - 1 - k``. ``lmtest`` and Stata
    count the controls and the effects, and so does StatsPAI."""
    data = raw.dropna(subset=["y", "d", *Z[:k], "x1", "x2", "firm"])
    out = _diag(data, k, spec)
    f, df1, df2, p = R["ivdiag"][f"{k}|{spec}"]
    assert (df1, df2) == (k, out.n - 1 - k)
    factor = out.raw["ar_df"][1] / df2
    if spec == "none":
        assert factor == 1.0
        assert out.ar_pvalue == pytest.approx(p, rel=1e-9)
    assert out.ar_stat == pytest.approx(f * factor, rel=1e-10)


@pytest.mark.parametrize("test_vcov, vce", [("vcov", "robust"), ("classic", "ols")])
@pytest.mark.parametrize("spec", list(SPECS))
@pytest.mark.parametrize("k", [1, 2, 3])
def test_anderson_rubin_matches_stata_testparm(raw, k, spec, test_vcov, vce):
    data = raw.dropna()
    for null in ("0", "0.7"):
        out = _diag(data, k, spec, h0=float(null), test_vcov=test_vcov)
        key = f"ar.{k}.{spec}.{vce}.{null}"
        assert out.ar_stat == pytest.approx(S[f"{key}.F"], rel=1e-10)
        assert out.ar_pvalue == pytest.approx(S[f"{key}.p"], rel=1e-9)


@pytest.mark.parametrize("vcov, small", [("HC0", ""), ("HC1", "small")])
@pytest.mark.parametrize("spec", ["x", "fe"])
@pytest.mark.parametrize("k", [2, 3])
def test_clr_and_k_sets_match_stata_weakiv(raw, k, spec, vcov, small):
    """Every end of every piece, from bisection of the p-value of ``weakiv``.

    With two instruments the ends agree to 2e-8 (CLR) and 1e-10 (K). With
    three, Stata approximates both p-values: recomputed from the same file
    in 50-digit arithmetic, the CLR p-value at the ends of ``weakiv`` is
    0.05 (1 + 4e-6) and the K p-value 0.05 (1 + 7e-9); at the ends below
    both are 0.05 to 1e-14. That is 8.5e-7 and 2.7e-9 of an end."""
    out = _diag(raw.dropna(), k, spec, vcov, include_clr_ci=True, include_k_ci=True)
    tol_clr, tol_k = (2e-8, 1e-10) if k == 2 else (1e-6, 1e-8)
    for name, pieces, tol in (("clr", out.clr_set, tol_clr), ("k", out.k_set, tol_k)):
        key = f"{name}.{k}.{spec}.{small}"
        ends = [S[f"{key}.{j + 1}"] for j in range(int(S[f"{key}.n"]))]
        np.testing.assert_allclose(np.ravel(pieces), ends, rtol=tol)
    assert out.clr_ci == (out.clr_set[0][0], out.clr_set[-1][1])
    assert out.k_ci == (out.k_set[0][0], out.k_set[-1][1])


@pytest.mark.parametrize("vcov, small", [("HC0", ""), ("HC1", "small")])
@pytest.mark.parametrize("k", [3, 4])
def test_the_clr_ends_with_more_instruments(raw, k, vcov, small):
    """The CLR ends of ``weakiv`` drift with the number of instruments, 3e-5
    with four, because it approximates the integral behind the p-value.

    ``clrx`` are the ends in Stata when the two statistics that ``weakiv``
    itself reports, CLR and rk, go through the adaptive quadrature of Mata.
    Those agree with ours, and so do the K ends, which need no integral."""
    data = raw.dropna().assign(z4=lambda d: d["z1"] * d["z2"])
    out = sp.iv_diag(
        data,
        "y",
        "d",
        ["z1", "z2", "z3", "z4"][:k],
        ["x1", "x2"],
        vcov=vcov,
        n_boot=0,
        test_vcov="vcov",
        include_clr_ci=True,
        include_k_ci=True,
    )

    def ends(name):
        key = f"{name}.{k}.{small}"
        return np.array([S4[f"{key}.{j + 1}"] for j in range(int(S4[f"{key}.n"]))])

    np.testing.assert_allclose(np.ravel(out.k_set), ends("k"), rtol=1e-8)
    np.testing.assert_allclose(np.ravel(out.clr_set), ends("clrx"), rtol=1e-8)
    drift = np.max(np.abs(ends("clr") / ends("clrx") - 1))
    assert (1e-7 < drift < 1e-6) if k == 3 else (1e-6 < drift < 1e-4)


def test_hc0_is_the_robust_test_of_weakrobust(raw):
    panel = sp.weakrobust(
        raw, "y", "d", Z, ["x1", "x2"], test_vcov="robust", clr_method="exact"
    )
    out = _diag(raw, 3, "x", "HC0", include_clr_ci=True, include_k_ci=True)
    assert out.clr_ci == pytest.approx(panel["clr_ci"], rel=1e-9)
    assert out.k_ci == pytest.approx(panel["k_ci"], rel=1e-9)


# ---------------------------------------------------------------------------
#  Default, explicit and clustered
# ---------------------------------------------------------------------------

NUMBERS = ("ar_stat", "ar_pvalue", "ar_ci", "clr_ci", "k_ci", "se_2sls")


def _numbers(out):
    return np.hstack([np.ravel(getattr(out, q)) for q in NUMBERS])


def test_the_default_follows_vcov(raw):
    options = dict(include_clr_ci=True, include_k_ci=True)
    default = _diag(raw, 3, "x", test_vcov=None, **options)
    named = _diag(raw, 3, "x", test_vcov="vcov", **options)
    np.testing.assert_array_equal(_numbers(named), _numbers(default))


def test_classic_is_the_homoskedastic_test(raw):
    options = dict(include_clr_ci=True, include_k_ci=True)
    classic = _diag(raw, 3, "x", test_vcov="classic", **options)
    follow = _diag(raw, 3, "x", vcov="classic", **options)
    # vcov="classic" changes the standard error as well, not only the tests
    np.testing.assert_array_equal(_numbers(follow)[:-1], _numbers(classic)[:-1])
    ar = sp.anderson_rubin_test(raw, "y", "d", Z, ["x1", "x2"])
    assert classic.ar_stat == ar["ar_stat"]
    assert ar["ar_vcov"] == "classic"


def test_clusters_decide_when_given(raw):
    options = dict(cluster="firm", include_clr_ci=True, include_k_ci=True)
    default = _diag(raw, 2, "x", test_vcov=None, **options)
    follow = _diag(raw, 2, "x", **options)
    np.testing.assert_array_equal(_numbers(follow), _numbers(default))
    assert follow.test_vcov["ar"] == follow.test_vcov["k"] == "cluster"
    with pytest.raises(MethodIncompatibility, match="alternatives"):
        _diag(raw, 2, "x", test_vcov="classic", cluster="firm")


@pytest.mark.parametrize("bad", ["robust", "HC1", True, "VCOV"])
def test_other_values_are_refused(raw, bad):
    with pytest.raises(MethodIncompatibility, match="'classic' or 'vcov'"):
        _diag(raw, 2, "x", test_vcov=bad)


# ---------------------------------------------------------------------------
#  What the output says
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options, kind, name, se",
    [
        ({"test_vcov": "classic"}, "classic", "homoskedastic", "HC1"),
        ({"test_vcov": None}, "HC1", "HC1 robust", "HC1"),
        ({}, "HC1", "HC1 robust", "HC1"),
        ({"vcov": "HC0"}, "HC0", "HC0 robust", "HC0"),
        ({"vcov": "classic"}, "classic", "homoskedastic", "classic"),
        ({"cluster": "firm"}, "cluster", "cluster-robust", "cluster"),
    ],
)
def test_the_output_names_the_variance_of_each_test(raw, options, kind, name, se):
    out = _diag(raw, 2, "x", include_clr_ci=True, **options)
    kp = "cluster" if kind == "cluster" else "robust"
    assert out.test_vcov == {
        "se": se,
        "effective_F": se,
        "ar": kind,
        "clr": kind,
        "kp_rk": kp,
    }
    assert out.to_dict()["test_vcov"] == out.test_vcov
    text = out.summary()
    assert f"Variance of AR / CLR        : {name}\n" in text
    assert ("test_vcov='vcov'" in text) == (kind != se)
    table = out.to_frame().set_index("estimator")["variance"]
    assert table["Anderson–Rubin set"] == table["Moreira CLR set"] == name


def test_the_drawn_curve_is_the_robust_test(raw):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = _diag(raw, 2, "fe")
    ax = out.plot("diagnostic").axes[1]
    x, f = (np.asarray(v, float) for v in ax.lines[0].get_data())
    title = ax.get_title()
    plt.close("all")
    assert title.endswith("variance: HC1 robust")
    at = 200
    ref = _diag(raw, 2, "fe", h0=float(x[at]))
    assert f[at] == pytest.approx(ref.ar_stat, rel=1e-10)


# ---------------------------------------------------------------------------
#  The data as users have them
# ---------------------------------------------------------------------------


def test_row_order_index_units_and_missing_values_do_not_matter(raw):
    options = dict(include_clr_ci=True, include_k_ci=True, h0=0.4)
    base = _numbers(_diag(raw, 3, "fe", **options))
    data = raw.assign(firm=[f"firm {v}" if v == v else None for v in raw["firm"]])
    data = data.sample(frac=1, random_state=3)
    data.index = [f"row {i % 7}" for i in range(len(data))]
    np.testing.assert_allclose(
        _numbers(_diag(data, 3, "fe", **options)), base, rtol=1e-9
    )
    complete = raw.dropna(subset=["y", "d", *Z, "x1", "x2", "firm"])
    np.testing.assert_allclose(
        _numbers(_diag(complete, 3, "fe", **options)), base, rtol=1e-9
    )
    scaled = raw.assign(z1=1e6 * raw["z1"], x1=1e-6 * raw["x1"])
    np.testing.assert_allclose(
        _numbers(_diag(scaled, 3, "fe", **options)), base, rtol=1e-7
    )
