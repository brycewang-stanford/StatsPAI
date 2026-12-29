"""Coverage-error plug-in bandwidth ``ce-dpi`` against R and Stata.

``sp.lpbwselect_ce_dpi``, ``sp.lprobust(bwselect='ce-dpi')`` and
``sp.did_had(bandwidth='ce-dpi')`` against R ``nprobust`` 1.0.0 and ``DIDHAD``
2.0.0 and Stata ``lpbwselect`` / ``lprobust`` 1.0.0, all run as black boxes on
``ce_dpi_data.csv`` (generators ``_fixtures/_generate_ce_dpi_*``). The formula
and the evidence for each convention are in ``docs/dev/cleanroom/lprobust.md``.
"""

import json
import warnings
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
    StatsPAIWarning,
)
from statspai.nonparametric import _lprobust_bw as bw
from statspai.nonparametric import _lprobust_ce as ce

FIX = Path(__file__).parent / "_fixtures"
HAD = Path(__file__).parents[1] / "stata_parity" / "option_parity"
R = pd.read_csv(FIX / "ce_dpi_R.csv")
STATA = pd.read_csv(FIX / "ce_dpi_Stata.csv")
R_FITS = json.loads((FIX / "ce_dpi_R.json").read_text(encoding="utf-8"))
STATA_FITS = pd.read_csv(FIX / "ce_dpi_lprobust_Stata.csv")
DATA = pd.read_csv(FIX / "ce_dpi_data.csv")

KERNEL = {
    "epa": "epanechnikov",
    "tri": "triangular",
    "uni": "uniform",
    "gau": "gaussian",
}
SPECIAL = {
    "nnmatch5": dict(n_neighbors=5),
    "bwregul0": dict(bwregul=0.0),
    "bwcheck90": dict(bwcheck=90),
    "ties": {},
    "missing": {},
    "missing_cluster": dict(vce="cr1"),
}
CASES = [c for c in R["case"].unique() if not c.startswith(("origin", "kink"))]
#: The one point of the grid where R's own answer depends on rounding; see
#: ``test_the_line_search_at_a_zero_of_the_objective``.
KINK = ("uni 3 0 TRUE nn", 0.05)


def _select(case, x0):
    """``sp.lpbwselect_ce_dpi`` for a case of the reference files."""
    x, y = DATA["x"].to_numpy(), DATA["y"].to_numpy()
    if case in SPECIAL:
        options = dict(SPECIAL[case])
        if case == "ties":
            x = DATA["xt"].to_numpy()
        if case.startswith("missing"):
            y = DATA["ym"].to_numpy()
        if case == "missing_cluster":
            options["cluster"] = DATA["gm"].to_numpy()
    else:
        kernel, p, deriv, interior, vce = case.split()
        options = dict(
            kernel=KERNEL[kernel],
            p=int(p),
            deriv=int(deriv),
            interior=interior == "TRUE",
            vce=vce,
        )
        if vce.startswith("cr"):
            options["cluster"] = DATA["g"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", StatsPAIWarning)
        return sp.lpbwselect_ce_dpi(x, y, x0, **options)


def _compare(case, reference):
    rows = reference[reference["case"] == case]
    assert len(rows) == 5
    if case == KINK[0]:
        rows = rows[rows["eval"] != KINK[1]]
    ours = pd.DataFrame([_select(case, x0) for x0 in rows["eval"]])
    for column in ("h", "b", "h_mse"):
        np.testing.assert_allclose(ours[column], rows[column], rtol=1e-6)


@pytest.mark.parametrize("case", CASES)
def test_selector_matches_nprobust(case):
    """Four kernels, p and deriv, the interior flag, every vce, clusters, the
    tuning options, ties and missing rows, at five points including both ends."""
    _compare(case, R)


@pytest.mark.parametrize("case", list(STATA["case"].unique()))
def test_selector_matches_stata(case):
    """The same cases against Stata, except interior: that option stops with
    Mata error 3001 in lpbwselect 1.0.0 when the selector is ce-dpi."""
    _compare(case, STATA)


FITS = {
    "default": {},
    "triangular": dict(kernel="triangular"),
    "p2d1": dict(p=2, deriv=1),
}


@pytest.mark.parametrize("name", list(FITS))
@pytest.mark.parametrize("program", ["R", "Stata"])
def test_lprobust_matches(program, name):
    if program == "R":
        ref = pd.DataFrame(R_FITS["lprobust"][name])
    else:
        ref = STATA_FITS[STATA_FITS["case"] == name].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", StatsPAIWarning)
        table = sp.lprobust(
            DATA, "y", "x", eval_points=R_FITS["eval"], bwselect="ce-dpi", **FITS[name]
        ).table
    for column in ("h", "b", "N", "tau_us", "tau_bc", "se_us", "se_rb"):
        np.testing.assert_allclose(table[column], ref[column], rtol=1e-6)


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(HAD / "data_87_did_had.csv")


HORIZONS = ["Placebo_2", "Placebo_1", "Effect_1", "Effect_2", "Effect_3"]


@pytest.mark.parametrize("kernel", ["epanechnikov", "triangular", "uniform"])
def test_did_had_matches_r_didhad(panel, kernel):
    ref = pd.DataFrame(R_FITS["did_had"][kernel]).T.loc[HORIZONS]
    ours = sp.did_had(
        panel,
        "y",
        "g",
        "t",
        "d",
        effects=3,
        placebo=2,
        bandwidth="ce-dpi",
        kernel=kernel,
    ).detail
    for column, name in {
        "bandwidth": "bw",
        "estimate": "estimate",
        "se": "se",
        "ci_lower": "ci_lo",
        "ci_upper": "ci_hi",
        "n_in_bw": "n_in_bw",
    }.items():
        np.testing.assert_allclose(ours[column], ref[name], rtol=1e-6)


def test_did_had_with_the_bandwidth_passed_by_hand(panel):
    """R's bandwidths given as numbers lead to R's estimates and to the ones
    the selector leads to."""
    ref = pd.DataFrame(R_FITS["did_had"]["epanechnikov"]).T.loc[HORIZONS]
    call = dict(effects=3, placebo=2)
    by_hand = sp.did_had(
        panel, "y", "g", "t", "d", bandwidth=ref["bw"].tolist(), **call
    ).detail
    by_name = sp.did_had(panel, "y", "g", "t", "d", bandwidth="ce-dpi", **call).detail
    for column in ("estimate", "se", "ci_lower", "ci_upper"):
        np.testing.assert_allclose(by_name[column], by_hand[column], rtol=1e-6)
    np.testing.assert_allclose(by_hand["estimate"], ref["estimate"], rtol=1e-9)
    np.testing.assert_allclose(by_hand["se"], ref["se"], rtol=1e-9)


# ----------------------------------------------------------------------
# The formula, without a reference
# ----------------------------------------------------------------------


def _double_sums(u, eps, p, deriv, kernel, h):
    """``q1`` with every average and U-statistic written out, term by term as
    in the supplement of Calonico, Cattaneo and Farrell (2018, S.II.2.2)."""
    n, q, z = u.size, p + 1, ce.Z95
    k = bw.kernel_weights(u, kernel)
    rq, rp = (np.vander(u, d + 1, increasing=True) for d in (q, p))
    gq = np.linalg.inv(rq.T @ (rq * k[:, None]) / (n * h))
    gp = np.linalg.inv(rp.T @ (rp * k[:, None]) / (n * h))
    nu = factorial(deriv)
    l0 = nu * (rq @ gq[deriv]) * k
    a = (rq @ gq @ rq.T) * k[None, :]  # r_i' G^-1 r_j K_j
    l1 = h * l0[:, None] - l0[None, :] * a.T
    w = (rq @ gq[q]) * k
    g = nu * (rp @ gp[deriv]) * k
    up = u ** (p + 1)
    off = ~np.eye(n, dtype=bool)
    mean_off = np.outer(g, up)[off].mean()
    printed = (
        l1
        + np.outer(w, g * up - np.mean(g * up))
        - np.outer(w * up, g)
        + np.outer(w, np.full(n, mean_off))
    )
    e2 = eps**2
    s2 = np.mean(l0**2 * e2) / h
    m3 = np.mean(l0**3 * eps**3) / h
    m2 = l0**2 * e2
    c = m2 - m2.mean()
    left = np.mean((l0**3 * e2)[:, None] * rq, axis=0) / h
    right = np.mean((k * l0 * e2)[:, None] * rq, axis=0) / h
    middle = (rq * (l0**2)[:, None]).T @ rq / (n * h)
    pairs = np.outer(l0**2, e2) * a**2
    return (
        m3**2 / s2**3 * (z**3 / 3 + 7 * z / 4 + s2 * z * (z**2 - 3) / 4)
        - np.mean(l0 * np.diag(l1) * e2) / h / s2 * z * (z**2 - 3) / 2
        - np.mean(m2 * np.diag(a)) / h / s2 * z * (z**2 - 1) / 2
        - left @ gq @ right / s2**2 * z * (z**2 - 1)
        + pairs[off].mean() / h**2 / s2 * z * (z**2 - 1) / 4
        + right @ gq @ middle @ gq @ right / s2**2 * z * (z**2 - 1) / 2
        - np.mean(m2**2) / h / s2**2 * z * (z**2 - 3) / 24
        + np.mean(c * m2) / h / s2**2 * z * (z**2 - 1) / 4
        + (printed * np.outer(l0 * e2, m2))[off].mean() / (h * s2) ** 2 * z * (z**2 - 3)
        - (printed * np.outer(l0 * e2, c))[off].mean() / (h * s2) ** 2 * z
        - np.mean(c**2) / h / s2**2 * z * (z**2 + 1) / 8
    )


@pytest.mark.parametrize("kernel", list(bw.KERNELS))
@pytest.mark.parametrize("p, deriv", [(1, 0), (2, 1), (3, 0)])
def test_linear_cost_sums_equal_the_double_sums(kernel, p, deriv):
    rng = np.random.default_rng(5)
    u = np.sort(rng.uniform(-0.3, 0.99, 70))
    eps = rng.chisquare(3, 70) - 3
    got = ce.edgeworth_terms(u, eps, p=p, deriv=deriv, kernel=kernel, h=0.7)["q1"]
    np.testing.assert_allclose(
        got, _double_sums(u, eps, p, deriv, kernel, 0.7), rtol=1e-9
    )


@pytest.mark.parametrize("p, deriv, x0", [(2, 1, 0.0), (3, 2, 0.4), (1, 0, 0.0)])
def test_derivative_weights_give_the_bias_of_the_estimate(p, deriv, x0):
    """``B1`` times ``h^(p+2-deriv)`` is the bias of the bias-corrected
    estimate when the regression function is ``(x - x0)^(p+2)``. With
    ``bias_weights='derivative'`` that holds for the derivative estimated;
    with ``'intercept'`` it holds for the fitted value."""
    x, y = DATA["x"].to_numpy(), DATA["y"].to_numpy()
    half = np.ptp(x) / 2
    mid = x.min() + half
    coef = np.polynomial.polynomial.polyfit((x - mid) / half, y, p + 4)
    leading = np.polynomial.polynomial.polyval(
        (x0 - mid) / half, np.polynomial.polynomial.polyder(coef, p + 2)
    ) / (half ** (p + 2) * factorial(p + 2))
    for weights, order, nu in [("derivative", p, deriv), ("intercept", p, 0)]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", StatsPAIWarning)
            sel = sp.lpbwselect_ce_dpi(x, y, x0, p=p, deriv=deriv, bias_weights=weights)
        fit = sp.lprobust_at_point(
            x, (x - x0) ** (p + 2), x0, h=sel["h_mse"], p=order, deriv=nu
        )
        np.testing.assert_allclose(
            sel["B1"] * sel["h_mse"] ** (p + 2 - nu), leading * fit.tau_bc, rtol=1e-6
        )


def test_bias_weights_agree_without_a_derivative():
    x, y = DATA["x"].to_numpy(), DATA["y"].to_numpy()
    a, b = (
        sp.lpbwselect_ce_dpi(x, y, 0.7, bias_weights=w)
        for w in ("intercept", "derivative")
    )
    assert a == pytest.approx(b, rel=1e-12)


@pytest.mark.parametrize("interior", [False, True])
def test_the_result_minimizes_the_coverage_error(interior):
    """No bandwidth close by has a smaller coverage error."""
    x, y = DATA["x"].to_numpy(), DATA["y"].to_numpy()
    out = sp.lpbwselect_ce_dpi(x, y, 0.7, interior=interior)
    pair = ce.coverage_objective(out, out["B1"], out["B2"], x.size, 1, out["h_mse"])
    objective = pair[int(interior)]
    at = out["h"] * (x.size ** (1 / 5) if interior else 1.0)
    around = at + np.linspace(-0.05, 0.05, 201)
    assert objective(at) <= min(objective(v) for v in around) * (1 + 1e-6)


def test_the_line_search_at_a_zero_of_the_objective():
    """The objective is an absolute value. Where it reaches zero the search
    stops within its tolerance, on a side that rounding decides: R returns two
    bandwidths for these data, 7e-6 apart, according to the origin of x. Ours
    is one of the two, and both are that close to the zero."""
    x, y = DATA["x"].to_numpy(), DATA["y"].to_numpy()
    ours = _select(*KINK)
    ref = R[R["case"].str.startswith("kink")]["h"].to_numpy()
    assert ref.size == 2 and abs(ref[0] / ref[1] - 1) > 5e-6
    nearest = ref[np.argmin(np.abs(ref - ours["h"]))]
    np.testing.assert_allclose(ours["h"], nearest, rtol=1e-8)
    scale = x.size ** (1 / 7)
    pair = ce.coverage_objective(ours, ours["B1"], ours["B2"], y.size, 3, ours["h_mse"])
    grid = np.linspace(ours["h"] - 2e-5, ours["h"] + 2e-5, 40001)
    value = [pair[1](h * scale) for h in grid]
    zero = grid[int(np.argmin(value))]
    assert min(value) < 1e-3 * pair[1](ours["h"] * scale)
    assert np.all(np.abs(ref - zero) < ce.LINE_TOL)


def test_the_origin_of_x_does_not_matter_here_and_does_in_r():
    """The programs fit raw powers of x to the whole sample. With x between 30
    and 32 their polynomial is collinear and the bandwidth changes; ours is
    fitted on centred x."""
    x, y = DATA["x"].to_numpy(), DATA["y"].to_numpy()
    ref = R.set_index(["case", "eval"])["h"]
    here = sp.lpbwselect_ce_dpi(x, y, 0.7)["h"]
    assert sp.lpbwselect_ce_dpi(x + 30, y, 30.7)["h"] == pytest.approx(here, rel=1e-6)
    assert here == pytest.approx(ref["origin 0 1", 0.7], rel=1e-6)
    assert abs(ref["origin 30 1", 30.7] / ref["origin 0 1", 0.7] - 1) > 0.01


# ----------------------------------------------------------------------
# Input handling
# ----------------------------------------------------------------------


def test_rows_labels_and_missing_values():
    x, y = DATA["x"].to_numpy(), DATA["y"].to_numpy()
    g = DATA["g"].to_numpy()
    base = sp.lpbwselect_ce_dpi(x, y, 0.0, vce="cr1", cluster=g)
    order = np.random.default_rng(0).permutation(x.size)
    codes = pd.factorize(g)[0] * 7 + 3
    for other in (
        sp.lpbwselect_ce_dpi(x[order], y[order], 0.0, vce="cr1", cluster=g[order]),
        sp.lpbwselect_ce_dpi(x, y, 0.0, cluster=codes),
        sp.lpbwselect_ce_dpi(x, y, 0.0, vce="hc1", cluster=pd.Categorical(g)),
        sp.lpbwselect_ce_dpi(
            np.append(x, [np.nan, 0.1]),
            np.append(y, [1.0, 50.0]),
            0.0,
            vce="cr1",
            cluster=np.append(g, ["c01", None]),
        ),
    ):
        assert other == pytest.approx(base, rel=1e-9)


def test_the_units_of_y_are_reported_when_they_matter():
    """One term of the published q1 multiplies the squared skewness by the
    variance, so it grows with the square of the units of y."""
    x, y = DATA["x"].to_numpy(), DATA["y"].to_numpy()
    with pytest.warns(StatsPAIWarning, match="units of y") as seen:
        large = sp.lpbwselect_ce_dpi(x, 1000 * y, 0.0)["h"]
    note = next(w.message for w in seen if "units of y" in str(w.message))
    small = sp.lpbwselect_ce_dpi(x, y / 1000, 0.0)["h"]
    assert note.diagnostics["h"] == large
    assert note.diagnostics["h_without_unit_term"] == pytest.approx(small, rel=1e-4)


@pytest.mark.parametrize(
    "options, error, message",
    [
        (dict(p=2), MethodIncompatibility, "odd"),
        (dict(p=1, deriv=1), MethodIncompatibility, "odd"),
        (dict(vce="cr1"), MethodIncompatibility, "needs cluster"),
        (dict(vce="robust"), MethodIncompatibility, "vce must be one of"),
        (dict(kernel="epa"), MethodIncompatibility, "kernel must be one of"),
        (dict(bias_weights="paper"), MethodIncompatibility, "bias_weights"),
        (dict(n_neighbors=0), MethodIncompatibility, "n_neighbors"),
        (dict(cluster=["a", "b"]), MethodIncompatibility, "one value per row"),
        (dict(cluster=np.ones(500)), DataInsufficient, "one cluster"),
        (dict(bwcheck=501), DataInsufficient, "bwcheck"),
    ],
)
def test_refusals(options, error, message):
    x, y = DATA["x"].to_numpy(), DATA["y"].to_numpy()
    with pytest.raises(error, match=message):
        sp.lpbwselect_ce_dpi(x, y, 0.5, **options)


def test_degenerate_data_is_refused():
    x = DATA["x"].to_numpy()
    with pytest.raises(NumericalInstability, match="no residual variation"):
        sp.lpbwselect_ce_dpi(x, 1.0 + 2.0 * x, 0.5, vce="hc0")
    with pytest.raises(NumericalInstability, match="no residual variation"):
        sp.lpbwselect_ce_dpi(x, np.full(x.size, 3.0), 0.5)
    with pytest.raises(DataInsufficient, match="distinct"):
        sp.lpbwselect_ce_dpi(np.round(2 * x), DATA["y"].to_numpy(), 0.5)
