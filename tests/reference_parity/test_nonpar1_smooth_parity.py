"""``sp.lowess``, ``sp.histogram`` and ``sp.lprobust`` (grid) against R and
Stata on the same bytes.

Data: ``_fixtures/nonpar1_smooth.csv`` (400 rows, written once by
``_generate_nonpar1_data.py``). References, frozen at 17 significant
digits:

* ``_fixtures/nonpar1_R.json`` from ``_generate_nonpar1_R.R``:
  ``stats::lowess``, ``graphics::hist`` and ``nprobust::lprobust``
  (R 4.5.2, nprobust 1.0.0).
* ``_fixtures/nonpar1_Stata.csv`` from ``_generate_nonpar1_Stata.do``:
  ``lowess``, ``twoway__histogram_gen`` (the engine of ``histogram``) and
  nprobust's ``lprobust`` (Stata 18 MP).

Conventions the numbers depend on
---------------------------------
* Stata ``lowess`` with tied ``x``: tied rows get different smoothed
  values by their position after the sort. The do-file sorts by ``x`` and
  then by row, the order ``sp.lowess`` uses (ties in the order of the
  data).
* Stata ``lowess, bwidth(1)`` does not use the whole sample: the output
  equals the default ``bwidth(0.8)`` to the last digit (``bwidth(0.99)``
  is honoured). ``sp.lowess(bwidth=1.0)`` uses every observation. The
  fixture keeps Stata's ``bwidth(1) adjust`` run and the test pins it to
  ``sp.lowess(bwidth=0.8, adjust=True)``.
* R ``lowess`` on a binary outcome with robustness iterations: after two
  passes more than half of the residuals are rounding error (median
  2.7e-8), and the scale 6 * median that sets the third pass's weights is
  built from them, so the third pass amplifies rounding error by about
  1e7. Compared at 1e-7 absolute (observed 1.4e-9); the same data with
  ``iter = 0`` agree to 1e-13.
* ``twoway__histogram_gen`` writes one row per bin holding at least one
  observation; ``sp.histogram`` keeps empty bins, so its non-empty bins
  are compared.
* R ``hist(breaks = <vector>)`` keeps its 1e-7 tolerance at the breaks;
  ``sp.histogram`` applies that tolerance only under ``bins='sturges'``.
  The explicit-break cases here have values exactly on the breaks (which
  both treat alike) and none within the tolerance of one.
* ``lprobust`` with ``p - deriv`` even and a data-driven bandwidth is
  refused by ``sp.lprobust`` (R returns a bandwidth); not compared.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "nonpar1_R.json").read_text(encoding="utf-8"))

# Both programs run the same arithmetic on the same doubles. 1e-11 leaves
# room for another BLAS / libm (observed at most 2e-14, and 1.5e-13 after
# the logit transform, which divides by fitted values near 0 and 1).
LOWESS_ATOL = 1e-11
# One division per bin.
HIST_RTOL = 1e-12
# Estimates at given bandwidths agree to 1e-14. A selected bandwidth goes
# through a pilot fit and a ratio of estimated constants (observed 3e-11
# with p = 3); 1e-8 allows for that chain on other BLAS builds. The
# absolute term covers conventional estimates that happen to be near zero
# (sin crosses zero inside the grid).
LP_RTOL, LP_ATOL = 1e-8, 1e-10


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "nonpar1_smooth.csv", float_precision="round_trip")


@pytest.fixture(scope="module")
def stata() -> pd.DataFrame:
    return pd.read_csv(FIX / "nonpar1_Stata.csv", float_precision="round_trip")


def _stata_rows(stata: pd.DataFrame, family: str, case: str) -> pd.DataFrame:
    out = stata[(stata["family"] == family) & (stata["case"] == case)]
    assert len(out), f"no fixture rows for {family}/{case}"
    return out


# --------------------------------------------------------------------------
# lowess
# --------------------------------------------------------------------------
_LOWESS_STATA = {
    # case: (y, x, options)                       Stata command
    "default": ("y", "x2", {}),  # lowess y x2
    "bw03": ("y", "x2", {"bwidth": 0.3}),  # , bwidth(0.3)
    "bw099": ("y", "x2", {"bwidth": 0.99}),  # , bwidth(0.99)
    "mean": ("y", "x2", {"mean": True}),  # , mean
    "noweight_bw04": ("y", "x2", {"noweight": True, "bwidth": 0.4}),
    "mean_noweight_bw01": (
        "y",
        "x2",
        {"mean": True, "noweight": True, "bwidth": 0.1},
    ),
    "logit_bw05": ("b", "x2", {"logit": True, "bwidth": 0.5}),
    "adjust_bw05": ("b", "x2", {"adjust": True, "bwidth": 0.5}),
    # Stata was run with bwidth(1), which it replaces by 0.8 (see the
    # module docstring).
    "adjust_bw1": ("y", "x2", {"adjust": True, "bwidth": 0.8}),
    "ties_bw03": ("y", "x", {"bwidth": 0.3}),
    "ties_mean_bw02": ("y", "x", {"mean": True, "bwidth": 0.2}),
}


@pytest.mark.parametrize("case", sorted(_LOWESS_STATA))
def test_lowess_matches_stata(data, stata, case):
    y, x, options = _LOWESS_STATA[case]
    ref = _stata_rows(stata, "lowess", case).sort_values("row")
    assert len(ref) == len(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = sp.lowess(data, y, x, **options).fitted.to_numpy()
    np.testing.assert_allclose(
        got, ref["value"].to_numpy(dtype=float), rtol=0, atol=LOWESS_ATOL
    )


_LOWESS_R = {
    # case: (y, x, options, atol)                 R call
    "default": ("y", "x2", {}, LOWESS_ATOL),  # lowess(x2, y)
    "f03_iter0": ("y", "x2", {"bwidth": 0.3, "iter": 0}, LOWESS_ATOL),
    "f05_iter5_d1": (
        "y",
        "x2",
        {"bwidth": 0.5, "iter": 5, "delta": 1.0},
        LOWESS_ATOL,
    ),
    "f02_delta0": ("y", "x2", {"bwidth": 0.2, "delta": 0.0}, LOWESS_ATOL),
    "ties_default": ("y", "x", {}, LOWESS_ATOL),
    "ties_f04": ("y", "x", {"bwidth": 0.4, "iter": 2, "delta": 0.0}, LOWESS_ATOL),
    "binary_iter0": ("b", "x2", {"bwidth": 0.5, "iter": 0}, LOWESS_ATOL),
    # Robustness weights built from rounding error: see the docstring.
    "binary": ("b", "x2", {"bwidth": 0.5}, 1e-7),
}


@pytest.mark.parametrize("case", sorted(_LOWESS_R))
def test_lowess_matches_r(data, case):
    y, x, options, atol = _LOWESS_R[case]
    ref = R["lowess"][case]
    res = sp.lowess(data, y, x, convention="r", **options)
    want = np.asarray(ref["fitted"], dtype=float)
    # R returns the values in the order of sort(x)...
    np.testing.assert_allclose(res.table["fitted"].to_numpy(), want, rtol=0, atol=atol)
    # ... and .fitted puts them back on the rows.
    np.testing.assert_allclose(
        res.fitted.to_numpy()[np.asarray(ref["order"])], want, rtol=0, atol=atol
    )


def test_lowess_full_width_is_not_stata_reset(data):
    """``bwidth=1`` takes ``k = floor((N - 0.5) / 2)`` rows a side, not the
    159 of Stata's silent reset to 0.8: the running mean at the 200th
    sorted row is the mean of sorted rows 1 to 399."""
    n = len(data)
    k = int(np.floor((n * 1.0 - 0.5) / 2))
    assert k == 199
    res = sp.lowess(data, "y", "x2", bwidth=1.0, mean=True, noweight=True)
    table = res.table  # sorted by x
    i = 199  # 200th row, zero-based
    want = table["y"].to_numpy()[i - k : i + k + 1].mean()
    np.testing.assert_allclose(table["fitted"].to_numpy()[i], want, rtol=1e-13)


# --------------------------------------------------------------------------
# histogram
# --------------------------------------------------------------------------
_SMALL = [0, 1, 2, 2, 3, 5, 6, 6, 8, 9.5]
_EDGES_X = [0, 1, 2.5, 5, 7.5, 10]
_EDGES_G = np.arange(0.0, 35.01, 3.5)


def _hist_input(data: pd.DataFrame, case: str):
    """The variable and the options of each R case."""
    return {
        "g_sturges": (data["g"], {}),
        "y_sturges": (data["y"], {}),
        "x_sturges": (data["x"], {}),
        "x2_sturges": (data["x2"], {}),
        "b_sturges": (data["b"], {}),
        "g100_sturges": (data["g"].iloc[:100], {}),
        "g17_sturges": (data["g"].iloc[:17], {}),
        "ymilli_sturges": (data["y"] / 1000, {}),
        "gbig_sturges": (data["g"] * 1e6, {}),
        "small_sturges": (_SMALL, {}),
        "x_edges_right": (data["x"], {"bins": _EDGES_X, "closed": "right"}),
        "x_edges_left": (data["x"], {"bins": _EDGES_X}),
        "g_edges_left": (data["g"], {"bins": _EDGES_G}),
        "g_edges_right": (data["g"], {"bins": _EDGES_G, "closed": "right"}),
    }[case]


@pytest.mark.parametrize("case", sorted(R["hist"]))
def test_histogram_matches_r_hist(data, case):
    x, options = _hist_input(data, case)
    ref = R["hist"][case]
    h = sp.histogram(x, **options)
    breaks = np.asarray(ref["breaks"], dtype=float)
    assert len(h.edges) == len(breaks)
    scale = float(np.max(np.abs(breaks)))
    # pretty() breaks are small integers times a power of ten
    np.testing.assert_allclose(h.edges, breaks, rtol=0, atol=1e-13 * scale)
    assert h.counts.tolist() == list(ref["counts"])
    np.testing.assert_allclose(h.density, ref["density"], rtol=HIST_RTOL, atol=0)
    np.testing.assert_allclose(h.mid, ref["mids"], rtol=0, atol=1e-13 * scale)


_HIST_STATA = {
    # case: (column, rows, bins, what)            twoway__histogram_gen ...
    "c1": ("g", None, "stata", "density"),  # g, density
    "c2": ("g", None, "stata", "count"),  # g, frequency
    "c3": ("y", None, "stata", "density"),
    "c4": ("x", None, "stata", "density"),
    "c5": ("g", None, 12, "density"),  # g, density bin(12)
    "c6": ("g", None, 12, "count"),
    "c7": ("g", None, _EDGES_G, "density"),  # g, density width(3.5) start(0)
    "c8": ("x", None, [0, 2.5, 5, 7.5, 10], "count"),  # x, width(2.5) start(0)
    "c9": ("y", 100, "stata", "density"),  # y in 1/100, density
    "c10": ("x2", None, 7, "count"),  # x2, frequency bin(7)
}


@pytest.mark.parametrize("case", sorted(_HIST_STATA))
def test_histogram_matches_stata(data, stata, case):
    column, rows, bins, what = _HIST_STATA[case]
    ref = _stata_rows(stata, "histogram", case)
    one = {
        name: float(ref.loc[ref["name"] == name, "value"].iloc[0])
        for name in ("n", "bin", "width", "start")
    }
    height = ref[ref["name"] == "height"].sort_values("row")["value"].to_numpy(float)
    mid = ref[ref["name"] == "mid"].sort_values("row")["value"].to_numpy(float)
    x = data[column] if rows is None else data[column].iloc[:rows]
    h = sp.histogram(x, bins=bins)
    assert h.n == int(one["n"])
    assert h.closed == "left"
    if isinstance(bins, (str, int)):  # Stata chose the bins
        assert len(h.counts) == int(one["bin"])
        np.testing.assert_allclose(h.width, one["width"], rtol=1e-12)
        np.testing.assert_allclose(h.edges[0], one["start"], rtol=0, atol=1e-13)
    kept = h.counts > 0  # Stata leaves empty bins out
    assert int(kept.sum()) == len(height)
    value = h.density if what == "density" else h.counts
    np.testing.assert_allclose(value[kept], height, rtol=HIST_RTOL, atol=0)
    np.testing.assert_allclose(h.mid[kept], mid, rtol=1e-12, atol=1e-13)


def test_histogram_area_is_one(data):
    """Identity behind the density heights, on every rule."""
    for bins in ("sturges", "stata", 9, _EDGES_G):
        h = sp.histogram(data["g"], bins=bins)
        assert h.counts.sum() == len(data)
        np.testing.assert_allclose(np.sum(h.density * h.width), 1.0, rtol=1e-13)


# --------------------------------------------------------------------------
# lprobust on a grid
# --------------------------------------------------------------------------
_EVAL = [1.0, 2.5, 5.0, 7.5, 9.0]
_LP_R = {
    "imse_dpi": {},
    "mse_dpi": {"bwselect": "mse-dpi"},
    "mse_rot": {"bwselect": "mse-rot"},
    "imse_rot": {"bwselect": "imse-rot"},
    "ce_rot": {"bwselect": "ce-rot"},
    "h_fixed": {"h": 1.2},
    "h_b": {"h": 1.2, "b": 1.9},
    "h_rho": {"h": 1.2, "rho": 0.6},
    "h_vector": {"h": [0.8, 1.0, 1.2, 1.4, 1.6]},
    "p2_deriv1": {"h": 1.5, "p": 2, "deriv": 1},
    "p3_deriv2_dpi": {"p": 3, "deriv": 2, "bwselect": "mse-dpi"},
    "tri": {"kernel": "triangular"},
    "uni": {"kernel": "uniform", "h": 1.1},
    "gau": {"kernel": "gaussian", "h": 0.5},
    "nn5": {"h": 1.2, "n_neighbors": 5},
    "level90": {"h": 1.2, "level": 90},
    "one_point": {"eval_points": 4.2},
    "neval7": {"eval_points": None, "neval": 7},
    "bwcheck150": {"bwselect": "mse-dpi", "bwcheck": 150},
}
_LP_COLS = ["eval", "h", "b", "N", "tau_us", "tau_bc", "se_us", "se_rb"]


def _lprobust(data: pd.DataFrame, options: dict):
    options = dict(options)
    points = options.pop("eval_points", _EVAL)
    return sp.lprobust(data, "y", "x2", points, covgrid=True, **options)


@pytest.mark.parametrize("case", sorted(_LP_R))
def test_lprobust_grid_matches_r(data, case):
    ref = R["lprobust"][case]
    res = _lprobust(data, _LP_R[case])
    for col in _LP_COLS:
        np.testing.assert_allclose(
            res.table[col].to_numpy(dtype=float),
            np.atleast_1d(np.asarray(ref[col], dtype=float)),
            rtol=LP_RTOL,
            atol=LP_ATOL,
            err_msg=col,
        )
    for name, got in (("cov_us", res.cov_us), ("cov_rb", res.cov_rb)):
        np.testing.assert_allclose(
            got.to_numpy(),
            np.atleast_2d(np.asarray(ref[name], dtype=float)),
            rtol=LP_RTOL,
            atol=LP_ATOL * 1e-2,
            err_msg=name,
        )
    expected = {"Manual": "manual"}.get(ref["bwselect"], ref["bwselect"])
    assert res.bwselect == expected


def test_lprobust_bwcheck_widens_the_bandwidth():
    """The bwcheck case differs from the plain selector at a point, so it
    exercises the widening and not only the selector."""
    plain = np.asarray(R["lprobust"]["mse_dpi"]["h"])
    wide = np.asarray(R["lprobust"]["bwcheck150"]["h"])
    assert np.all(wide >= plain)
    assert np.max(wide - plain) > 0.1


_LP_STATA = {
    # case: options                               lprobust y x2, covgrid ...
    "c1": {},  # eval(c)
    "c2": {"bwselect": "mse-dpi"},
    "c3": {"bwselect": "mse-rot"},
    "c4": {"bwselect": "imse-rot"},
    "c5": {"bwselect": "ce-rot"},
    "c6": {"h": 1.2},
    "c7": {"h": 1.2, "b": 1.9},
    "c8": {"h": 1.2, "rho": 0.6},
    "c9": {"h": 1.5, "p": 2, "deriv": 1},
    "c10": {"kernel": "triangular"},
    "c11": {"kernel": "uniform", "h": 1.1},
    "c12": {"h": 1.2, "n_neighbors": 5},  # vce(nn 5)
    "c13": {"h": 1.2, "level": 90},
    "c14": {"eval_points": None, "neval": 7},  # neval(7)
    "c15": {"bwselect": "mse-dpi", "bwcheck": 150},
}
_LP_STATA_COLS = _LP_COLS + ["ci_l_rb", "ci_r_rb"]  # columns of e(Result)


def _stata_matrix(rows: pd.DataFrame, name: str) -> np.ndarray:
    part = rows[rows["name"].str.startswith(name + "_")].copy()
    part["col"] = part["name"].str.rsplit("_", n=1).str[1].astype(int)
    wide = part.pivot(index="row", columns="col", values="value")
    return wide.to_numpy(dtype=float)


@pytest.mark.parametrize("case", sorted(_LP_STATA))
def test_lprobust_grid_matches_stata(data, stata, case):
    rows = _stata_rows(stata, "lprobust", case)
    res = _lprobust(data, _LP_STATA[case])
    result = _stata_matrix(rows, "result")
    assert result.shape == (len(res.table), len(_LP_STATA_COLS))
    for j, col in enumerate(_LP_STATA_COLS):
        np.testing.assert_allclose(
            res.table[col].to_numpy(dtype=float),
            result[:, j],
            rtol=LP_RTOL,
            atol=LP_ATOL,
            err_msg=col,
        )
    for name, got in (("cov_us", res.cov_us), ("cov_rb", res.cov_rb)):
        np.testing.assert_allclose(
            got.to_numpy(),
            _stata_matrix(rows, name),
            rtol=LP_RTOL,
            atol=LP_ATOL * 1e-2,
            err_msg=name,
        )


def test_lprobust_refuses_even_order_selector(data):
    """R returns a bandwidth for p - deriv even; here the branch is not
    implemented and says so."""
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        sp.lprobust(data, "y", "x2", _EVAL, p=2)
