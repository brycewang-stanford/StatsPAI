"""``sp.single_index(method="klein-spady")`` finds the highest likelihood.

Twelve simulated samples (``a`` normal, ``b`` exponential, ``c`` an integer,
logistic errors) on which the leave-one-out likelihood has many local maxima.
R ran on the same bytes three times: the search of np 0.70-5 itself,
``npindexbw(method = "kleinspady", nmulti = 10)``; one np search from near our
optimum; and ``optim()`` on the leave-one-out likelihood written out in R, from
the same place. ``_fixtures/_generate_klein_spady_search.R``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(HERE / "klein_spady_search.csv")
R = pd.read_csv(HERE / "klein_spady_search_R.csv").set_index(["sample", "run"])
SAMPLES = sorted(DATA["sample"].unique())
COLS = ["a", "b", "c"]


def _fit(sample: int, **kw):
    d = DATA[DATA["sample"] == sample].reset_index(drop=True)
    return d, sp.single_index(d, "p", COLS, method="klein-spady", **kw)


def _agrees(r, ref, value: float, skip=()) -> None:
    np.testing.assert_allclose(r.diagnostics["Criterion"], ref["value"], rtol=value)
    np.testing.assert_allclose(r.bandwidth, ref["h"], rtol=1e-6)
    for v in {"b", "c"} - set(skip):
        # atol: one coefficient is -0.017 and the search of np stops 1.5e-8 away
        np.testing.assert_allclose(r.params[v], ref[v], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("sample", SAMPLES)
def test_the_optimum_is_that_of_the_likelihood_written_in_r(sample: int) -> None:
    _, r = _fit(sample)
    # In sample 9 the values of the integer regressor are more than thirty
    # bandwidths apart, so its coefficient does not move the likelihood.
    _agrees(r, R.loc[(sample, "optim")], 1e-9, skip=("c",) if sample == 9 else ())
    assert r.model_info["converged"]


@pytest.mark.parametrize("sample", [s for s in SAMPLES if s not in (9, 29)])
def test_np_reports_the_same_optimum_from_there(sample: int) -> None:
    # In 9 and 29 the first steps of np leave the narrow maximum. The value
    # that np prints is off its own formula by up to 1e-8.
    _agrees(_fit(sample)[1], R.loc[(sample, "from")], 2e-8)


@pytest.mark.parametrize("sample", SAMPLES)
def test_no_search_of_np_ends_lower(sample: int) -> None:
    value = _fit(sample)[1].diagnostics["Criterion"]
    for run in ("search", "from"):
        assert value <= R.loc[(sample, run), "value"] * (1 + 1e-9)


@pytest.mark.parametrize("sample", [6, 25, 29])
def test_the_value_is_the_leave_one_out_likelihood(sample: int) -> None:
    d, r = _fit(sample)
    v = d[COLS].to_numpy(float) @ np.append(1.0, r.params.to_numpy())
    K = np.exp(-0.5 * ((v[:, None] - v) / r.bandwidth) ** 2)
    np.fill_diagonal(K, 0.0)
    y = d["p"].to_numpy(float)
    P = K @ y / K.sum(axis=1)
    want = -np.mean(np.log(np.where(y > 0, P, 1 - P)))
    np.testing.assert_allclose(r.diagnostics["Criterion"], want, rtol=1e-9)


def test_units_row_order_and_base_do_not_matter() -> None:
    d, r = _fit(25)
    mixed = d.sample(frac=1, random_state=3).assign(b=lambda q: 1e4 * q.b + 7)
    s = sp.single_index(mixed, "p", COLS, method="klein-spady")
    np.testing.assert_allclose(s.params["b"] * 1e4, r.params["b"], rtol=1e-6)
    np.testing.assert_allclose(s.params["c"], r.params["c"], rtol=1e-6)
    t = sp.single_index(d, "p", COLS, method="klein-spady", base="b")
    np.testing.assert_allclose(t.params["a"], 1 / r.params["b"], rtol=1e-6)
    np.testing.assert_allclose(
        t.diagnostics["Criterion"], r.diagnostics["Criterion"], rtol=1e-10
    )


def test_a_given_bandwidth_is_searched_over_all_directions() -> None:
    d, r = _fit(25)
    fixed = sp.single_index(d, "p", COLS, method="klein-spady", bandwidth=r.bandwidth)
    np.testing.assert_allclose(fixed.params, r.params, rtol=1e-5)
    np.testing.assert_allclose(
        fixed.diagnostics["Criterion"], r.diagnostics["Criterion"], rtol=1e-10
    )


def test_one_search_from_given_values_stays_at_the_lower_maximum() -> None:
    # the optimum of np's own search, which 1.67 reported too
    ref = R.loc[(25, "search")]
    _, r = _fit(25, start=[ref["b"], ref["c"]], bandwidth=ref["h"], n_starts=1)
    np.testing.assert_allclose(r.params.to_numpy(), ref[["b", "c"]], rtol=1e-6)
    np.testing.assert_allclose(r.diagnostics["Criterion"], ref["value"], rtol=2e-8)


def test_more_starts_never_need_the_global_random_state() -> None:
    np.random.seed(5)
    before = np.random.get_state()[1].copy()
    _, a = _fit(6)
    np.testing.assert_array_equal(np.random.get_state()[1], before)
    _, b = _fit(6, n_starts=8)
    np.testing.assert_allclose(
        b.diagnostics["Criterion"], a.diagnostics["Criterion"], rtol=1e-10
    )
