"""IV diagnostics with a control whose mean is large beside its spread.

A Unix timestamp, or a calendar year with its square, is an ordinary control.
Through 1.67.0 ``sp.iv_diag`` read its standard errors off the pseudo-inverse
of an unscaled cross-product: with a timestamp they came out near 1e-20, with
the year and its square a few per cent off. From some thousand rows on, the
least-squares cut-off of ``numpy.linalg.lstsq`` also dropped the control's
variation from ``sp.anderson_rubin_ci``, ``sp.conditional_lr_ci`` and, for a
timestamp within one day, ``sp.anderson_rubin_test``.

References: Stata 18 ``ivregress 2sls`` / ``regress`` and ``weakiv ..., robust
small``; R ``ivreg::ivreg`` / ``lm`` with ``sandwich``. Generators
``_fixtures/_generate_iv_large_mean_control_{Stata.do,R.R}``.
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import IdentificationFailure

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "iv_large_mean_control_R.json").read_text(encoding="utf-8"))
S = pd.read_csv(
    FX / "iv_large_mean_control_Stata.csv", index_col="key", skipinitialspace=True
)["value"]
EXOG = {"sec": ["sec", "x2"], "year": ["yr", "yr2", "x2"]}
KINDS = {
    "unadjusted": {"vcov": "classic"},
    "robust": {"vcov": "HC1"},
    "cluster": {"cluster": "firm"},
}


@pytest.fixture(scope="module")
def data():
    d = pd.read_csv(FX / "opt27_iv_data.csv")
    d = d.dropna(subset=["y", "d", "z1", "z2", "z3", "x1", "x2", "firm"])
    away = np.sign(d["x1"]) * np.floor(5 * d["x1"].abs() + 0.5)
    d = d.assign(sec=np.floor(1.7e9 + 2592000 * d["x1"] + 0.5), yr=2000 + away)
    return d.assign(yr2=d["yr"] ** 2)


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("model", list(EXOG))
def test_iv_diag_matches_stata_and_r(data, model, kind):
    out = sp.iv_diag(data, "y", "d", ["z1", "z2"], EXOG[model], n_boot=0, **KINDS[kind])
    assert out.n == R["n"]
    ours = [out.beta_2sls, out.se_2sls, out.beta_ols, out.se_ols]
    stata = [S[f"{model}.{kind}.{q}"] for q in ("b", "se", "ols_b", "ols_se")]
    r = R[model]
    np.testing.assert_allclose(ours, stata, rtol=2e-9)
    np.testing.assert_allclose(
        ours, [r["b"], r["se"][kind], r["ols_b"], r["ols_se"][kind]], rtol=2e-9
    )


def test_the_robust_clr_set_matches_stata_weakiv(data):
    """The set is searched in units of the standard error; with the wrong one
    it was reported as the whole line."""
    out = sp.iv_diag(
        data,
        "y",
        "d",
        ["z1", "z2"],
        EXOG["sec"],
        n_boot=0,
        test_vcov="vcov",
        include_clr_ci=True,
    )
    assert len(out.clr_set) == 1
    np.testing.assert_allclose(out.clr_ci, [S["sec.clr.1"], S["sec.clr.2"]], rtol=2e-8)


def _exact_2sls(d, exog):
    """The 2SLS coefficient of ``d`` in rational arithmetic."""
    cols = {c: [Fraction(float(v)) for v in d[c]] for c in d}
    one = [Fraction(1)] * len(d)

    def gram(a, b):
        return [[sum(p * q for p, q in zip(u, v)) for v in b] for u in a]

    def solve(a, b):
        m = [list(u) + list(v) for u, v in zip(a, b)]
        k = len(m)
        for i in range(k):
            p = next(r for r in range(i, k) if m[r][i] != 0)
            m[i], m[p] = m[p], m[i]
            m[i] = [v / m[i][i] for v in m[i]]
            for r in range(k):
                if r != i:
                    m[r] = [v - m[r][i] * w for v, w in zip(m[r], m[i])]
        return [row[k:] for row in m]

    w = [one] + [cols[c] for c in exog]
    x, z = [cols["d"]] + w, [cols["z1"], cols["z2"]] + w
    zx = gram(z, x)
    pi = solve(gram(z, z), zx)
    left = [
        [sum(pi[r][i] * zx[r][j] for r in range(len(z))) for j in range(len(x))]
        for i in range(len(x))
    ]
    zy = gram(z, [cols["y"]])
    right = [[sum(pi[r][i] * zy[r][0] for r in range(len(z)))] for i in range(len(x))]
    return float(solve(left, right)[0][0])


def test_year_and_its_square_against_exact_arithmetic(data):
    """``ivregress`` itself loses three digits here when the year is not centred."""
    part = data[["y", "d", "z1", "z2", *EXOG["year"]]]
    exact = _exact_2sls(part, EXOG["year"])
    out = sp.iv_diag(data, "y", "d", ["z1", "z2"], EXOG["year"], n_boot=0)
    assert out.beta_2sls == pytest.approx(exact, rel=1e-10)
    assert S["year.robust.b"] == pytest.approx(exact, rel=1e-10)
    assert abs(S["raw.robust.b"] / exact - 1) > 1e-3


# ---------------------------------------------------------------------------
#  A shift and a change of units of any column leave the model alone
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def large():
    """20,000 rows; ``b`` drives both ``d`` and ``y``; the true effect is 0.5."""
    rng = np.random.default_rng(4)
    n = 20000
    sec = np.round(1.7e9 + 86400 * rng.normal(size=n))
    b = (sec - 1.7e9) / 86400
    x, u = rng.normal(size=(2, n))
    z = rng.normal(size=(n, 2)) + 0.5 * b[:, None]
    d = z @ [0.05, 0.04] + b + x + u + rng.normal(size=n)
    y = 0.5 * d + 2 * b + x + u + rng.normal(size=n)
    return pd.DataFrame(
        {"y": y, "d": d, "z1": z[:, 0], "z2": z[:, 1], "x": x, "sec": sec, "b": b}
    )


def _flat(values):
    return np.hstack([np.ravel(np.asarray(v, dtype=float)) for v in values])


@pytest.mark.parametrize("n", [600, 20000])
def test_iv_diag_does_not_depend_on_the_origin_of_a_control(large, n):
    def numbers(control):
        out = sp.iv_diag(
            large.head(n),
            "y",
            "d",
            ["z1", "z2"],
            ["x", control],
            n_boot=50,
            boot_methods=("pairs", "wild"),
            random_state=1,
            ltz_gamma_sd=0.1,
            test_vcov="vcov",
            include_clr_ci=True,
            include_k_ci=True,
        )
        fields = (
            "beta_2sls se_2sls beta_ols se_ols effective_F kp_rk_f kp_rk_lm ar_stat "
            "ar_ci clr_ci k_ci ltz_ci bootstrap_ci_pairs bootstrap_ci_wild"
        )
        return _flat([getattr(out, q) for q in fields.split()])

    np.testing.assert_allclose(numbers("sec"), numbers("b"), rtol=1e-6)


@pytest.mark.parametrize(
    "name", ["anderson_rubin_ci", "conditional_lr_ci", "k_test_ci"]
)
def test_the_confidence_sets_do_not_depend_on_it_either(large, name):
    def ends(control):
        fn = getattr(sp.iv, name)
        out = fn("y", "d", ["z1", "z2"], exog=["x", control], data=large)
        return [out.lower, out.upper]

    np.testing.assert_allclose(ends("sec"), ends("b"), rtol=1e-8)


def test_nor_do_the_test_and_the_effective_f_with_seconds_of_one_day(large):
    """The spread is 1e-6 of the mean, below the cut-off the constant had."""
    data = large.assign(near=1.7e9 + np.round(1000 * large["b"]))
    data["near0"] = data["near"] - 1.7e9

    def numbers(control):
        args = ["z1", "z2"], ["x", control]
        ar = sp.anderson_rubin_test(data, "y", "d", *args, ar_vcov="HC1")
        f = sp.effective_f_test(data, "d", *args)
        return _flat([ar["ar_stat"], ar["ar_ci"], f["F_eff"], f["first_stage_F"]])

    np.testing.assert_allclose(numbers("near"), numbers("near0"), rtol=1e-7)


def test_the_origin_and_units_of_the_regressor_do_not_matter(large):
    data = large.head(600).assign(d=np.round(large["d"] * 1024) / 1024)
    moved = data.assign(d=1e3 * data["d"] + 2.0**30, z1=1e6 * data["z1"])

    def numbers(frame):
        out = sp.iv_diag(frame, "y", "d", ["z1", "z2"], ["x", "sec"], n_boot=0)
        return np.array([out.beta_2sls, out.se_2sls, out.beta_ols, out.se_ols])

    np.testing.assert_allclose(1e3 * numbers(moved), numbers(data), rtol=1e-7)


def test_leverage_in_the_panel(large):
    """The leverages of a full-rank design add up to its number of columns."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = sp.iv_diag(large.head(600), "y", "d", ["z1", "z2"], ["x", "sec"], n_boot=0)
    dots = out.plot("diagnostic").axes[3].collections[0].get_offsets()
    plt.close("all")
    assert float(np.sum(dots[:, 0])) == pytest.approx(5.0, rel=1e-9)


@pytest.mark.parametrize("options", [{}, {"absorb": "g"}])
def test_a_regressor_the_controls_span_is_refused(large, options):
    data = large.head(600).assign(g=np.arange(600) % 5)
    data["d"] = 2 * data["x"] + 1
    with pytest.raises(IdentificationFailure, match="not identified"):
        sp.iv_diag(data, "y", "d", ["z1", "z2"], ["x"], n_boot=0, **options)


# ---------------------------------------------------------------------------
#  sp.iv: through 1.67.0 the constant was dropped next to a timestamp and
#  2SLS returned 2.44 for 0.66 on the 20,000 rows of ``large``
# ---------------------------------------------------------------------------
IV_KINDS = {
    "unadjusted": {},
    "robust": {"robust": "hc1"},
    "cluster": {"cluster": "firm"},
}


@pytest.mark.parametrize("kind", list(IV_KINDS))
@pytest.mark.parametrize("model", list(EXOG))
def test_sp_iv_matches_stata_and_r(data, model, kind):
    formula = f"y ~ {' + '.join(EXOG[model])} + (d ~ z1 + z2)"
    out = sp.iv(formula, data, **IV_KINDS[kind])
    ours = [out.params["d"], out.std_errors["d"]]
    r = R[model]
    np.testing.assert_allclose(
        ours, [S[f"{model}.{kind}.b"], S[f"{model}.{kind}.se"]], rtol=2e-9
    )
    np.testing.assert_allclose(ours, [r["b"], r["se"][kind]], rtol=2e-9)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"robust": "hc1"},
        {"robust": "hc3"},
        {"cluster": "g"},
        {"cluster": ["g", "h"]},
        {"robust": "hac", "hac_lags": 3},
    ],
    ids=["classic", "hc1", "hc3", "cluster", "two-way", "hac"],
)
@pytest.mark.parametrize("method", ["2sls", "liml", "fuller", "gmm", "jive"])
@pytest.mark.parametrize("n", [600, 20000])
def test_sp_iv_does_not_depend_on_the_origin_of_a_control(large, n, method, options):
    if method == "jive" and options.get("robust") in ("hc3", "hac"):
        pytest.skip("not defined for the jackknife estimator")
    data = large.head(n).assign(g=np.arange(n) % 40, h=np.arange(n) // 25 % 37)

    def numbers(control):
        out = sp.iv(
            f"y ~ x + {control} + (d ~ z1 + z2)", data, method=method, **options
        )
        scale = 86400.0 if control == "sec" else 1.0
        found = [out.params["d"], out.std_errors["d"], out.params["x"]]
        found += [scale * out.params[control], scale * out.std_errors[control]]
        diag = out.diagnostics
        keep = [k for k in diag if any(w in k for w in ("F", "J", "Sargan", "Hausman"))]
        found += [
            diag[k] for k in sorted(keep) if isinstance(diag[k], (float, np.floating))
        ]
        return np.array(found, dtype=float)

    sec, b = numbers("sec"), numbers("b")
    assert len(sec) > 7
    np.testing.assert_allclose(sec, b, rtol=1e-7)
