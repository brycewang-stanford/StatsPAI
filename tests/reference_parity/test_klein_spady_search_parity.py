"""``sp.single_index(method="klein-spady", search="global")`` finds the highest
likelihood; ``search="local"``, the default, a maximum of the same likelihood.

Twelve simulated samples (``a`` normal, ``b`` exponential, ``c`` an integer,
logistic errors) on which the leave-one-out likelihood has many local maxima.
R ran on the same bytes three times: the search of np 0.70-5 itself,
``npindexbw(method = "kleinspady", nmulti = 10)``; one np search from near our
optimum; and ``optim()`` on the leave-one-out likelihood written out in R, from
the same place. ``_fixtures/_generate_klein_spady_search.R``.
"""

import warnings
from functools import lru_cache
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


@lru_cache(maxsize=None)
def _fit(sample: int, **kw):
    d = DATA[DATA["sample"] == sample].reset_index(drop=True)
    kw = {"search": "global", **kw}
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


@pytest.mark.parametrize("sample", [s for s in SAMPLES if s not in (9, 13, 29)])
def test_np_reports_the_same_optimum_from_there(sample: int) -> None:
    # In 9 and 29 the first steps of np leave the narrow maximum. The value
    # that np prints is off its own formula by up to 1e-8.
    _agrees(_fit(sample)[1], R.loc[(sample, "from")], 2e-8)


def test_np_stops_just_short_of_the_optimum_in_sample_13() -> None:
    """There the coefficient of ``c`` is -0.017 and the search of np ends
    1.7e-8 from it, 1.01e-6 in relative terms. ``optim()`` on the likelihood
    written in R, which goes on, has our number."""
    _, r = _fit(13)
    _agrees(r, R.loc[(13, "from")], 2e-8)
    ours, np_, best = r.params["c"], *R.loc[[(13, "from"), (13, "optim")], "c"]
    assert abs(ours / best - 1) < 0.5 * abs(np_ / best - 1)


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
    s = sp.single_index(mixed, "p", COLS, method="klein-spady", search="global")
    np.testing.assert_allclose(s.params["b"] * 1e4, r.params["b"], rtol=1e-6)
    np.testing.assert_allclose(s.params["c"], r.params["c"], rtol=1e-6)
    t = sp.single_index(d, "p", COLS, method="klein-spady", base="b", search="global")
    np.testing.assert_allclose(t.params["a"], 1 / r.params["b"], rtol=1e-6)
    np.testing.assert_allclose(
        t.diagnostics["Criterion"], r.diagnostics["Criterion"], rtol=1e-10
    )


def test_a_given_bandwidth_is_searched_over_all_directions() -> None:
    d, r = _fit(25)
    fixed = sp.single_index(
        d, "p", COLS, method="klein-spady", bandwidth=r.bandwidth, search="global"
    )
    np.testing.assert_allclose(fixed.params, r.params, rtol=1e-5)
    np.testing.assert_allclose(
        fixed.diagnostics["Criterion"], r.diagnostics["Criterion"], rtol=1e-10
    )


def test_one_search_from_given_values_stays_at_the_lower_maximum() -> None:
    # the optimum of np's own search, which 1.67 reported too
    ref = R.loc[(25, "search")]
    _, r = _fit(25, start=(ref["b"], ref["c"]), bandwidth=ref["h"], n_starts=1)
    np.testing.assert_allclose(r.params.to_numpy(), ref[["b", "c"]], rtol=1e-6)
    np.testing.assert_allclose(r.diagnostics["Criterion"], ref["value"], rtol=2e-8)


def test_the_global_random_state_is_not_used() -> None:
    np.random.seed(5)
    before = np.random.get_state()[1].copy()
    _fit.__wrapped__(6)
    np.testing.assert_array_equal(np.random.get_state()[1], before)


def _normal(k: int, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k))
    b = np.append(1.0, rng.normal(size=k - 1))
    v = X @ b
    y = (v - np.median(v) + rng.logistic(size=n) > 0).astype(int)
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(k)]).assign(y=y)


def test_a_larger_search_never_ends_higher() -> None:
    # 1.67 made the first four searches only; it ended at 0.471395 here,
    # below the best point of the screen alone (0.476068)
    d = _normal(5, 300, 701)
    x = list(d.columns[:-1])
    few, many = (
        sp.single_index(d, "y", x, method="klein-spady", n_starts=m, search="global")
        for m in (4, 8)
    )
    assert few.diagnostics["Criterion"] <= 0.471395 * (1 + 1e-5)
    assert many.diagnostics["Criterion"] <= few.diagnostics["Criterion"] * (1 + 1e-9)
    _, a = _fit(6)
    _, b = _fit(6, n_starts=8)
    np.testing.assert_allclose(
        b.diagnostics["Criterion"], a.diagnostics["Criterion"], rtol=1e-10
    )


def test_a_narrow_maximum_gives_a_warning_with_the_wider_bandwidth() -> None:
    """Below half of 1.06 s n^(-1/5): their 95% intervals covered 25%."""
    with pytest.warns(sp.AssumptionWarning, match="follows the noise") as caught:
        d, r = _fit.__wrapped__(25)
    v = r.index
    s = min(v.std(ddof=1), np.subtract(*np.quantile(v, [0.75, 0.25])) / 1.349)
    rule = 1.06 * s * len(d) ** -0.2
    assert r.bandwidth < 0.5 * rule
    share = r.diagnostics["Bandwidth / rule of thumb"]
    np.testing.assert_allclose(share, r.bandwidth / rule, rtol=1e-12)
    note = [w.message for w in caught if w.category is sp.AssumptionWarning][0]
    np.testing.assert_allclose(note.diagnostics["rule_of_thumb"], rule, rtol=1e-12)
    # neither a given bandwidth nor a wide optimum is commented on
    with warnings.catch_warnings():
        warnings.simplefilter("error", sp.AssumptionWarning)
        _fit.__wrapped__(25, bandwidth=float(rule))
        wide = sp.single_index(
            _normal(2, 400, 3),
            "y",
            ["x0", "x1"],
            method="klein-spady",
            search="global",
        )
    assert wide.diagnostics["Bandwidth / rule of thumb"] > 0.5


HEAVY = pd.read_csv(HERE / "klein_spady_heavy_tails.csv")
HEAVY_R = pd.read_csv(HERE / "klein_spady_heavy_tails_R.csv").set_index(
    ["sample", "run"]
)


@pytest.mark.parametrize("sample", list(HEAVY["sample"].unique()))
def test_heavy_tailed_regressors(sample: str) -> None:
    """Rows more than 37 bandwidths from every other row are part of the fit.

    The kernel underflows there, and a search that took this for an infinite
    criterion returned its own failure value of 1000 as a converged optimum.
    The reference is the likelihood in R with each row relative to its largest
    weight, minimised by ``optim()``; np's own search ends above it.
    ``_generate_klein_spady_heavy_tails.R``.
    """
    d = HEAVY[HEAVY["sample"] == sample].reset_index(drop=True)
    r = sp.single_index(d, "p", COLS, method="klein-spady", search="global")
    _agrees(r, HEAVY_R.loc[(sample, "optim")], 1e-9)
    assert r.model_info["converged"]
    assert np.isfinite(r.std_errors).all() and np.isfinite(r.predict()).all()
    ref = HEAVY_R.loc[(sample, "search")]
    assert r.diagnostics["Criterion"] < ref["value"]
    # np's end point, evaluated here: isolated rows included
    b = ref[["b", "c"]].to_numpy(float)
    from statspai.nonparametric.single_index import _Index

    e = _Index(d["p"].to_numpy(float), d[COLS].to_numpy(float), "gaussian", True)
    value, slope = e.criterion(b, float(np.log(ref["h"])))
    np.testing.assert_allclose(value, ref["likelihood"], rtol=1e-10)
    # and the gradient of that criterion, by central differences
    p = np.append(b, np.log(ref["h"]))
    for j in range(3):
        step = np.zeros(3)
        step[j] = 1e-5 * max(abs(p[j]), 0.1)
        up, down = p + step, p - step
        diff = e.criterion(up[:2], up[2])[0] - e.criterion(down[:2], down[2])[0]
        np.testing.assert_allclose(slope[j], diff / (2 * step[j]), rtol=1e-4, atol=1e-8)


def test_a_flat_maximum_at_bandwidth_zero_is_passed_over() -> None:
    """Every outcome agrees with that of the nearest row: criterion zero."""
    rng = np.random.default_rng(6)
    n = 80
    X = rng.normal(size=(n, 5))
    v = X @ np.array([1.0, 1.3, -0.4, 0.2, 0.9])
    d = pd.DataFrame(X, columns=list("abcde"))
    d["y"] = (v + 0.3 * rng.logistic(size=n) > 0).astype(int)
    with pytest.warns(sp.AssumptionWarning, match="bandwidth goes to zero"):
        r = sp.single_index(
            d, "y", list("abcde"), method="klein-spady", search="global"
        )
    assert r.diagnostics["Criterion"] > 1e-6
    assert (r.std_errors > 0).all() and (r.std_errors < 10).all()
    # the outcome jumps in a gap of the index: no maximum has a slope
    d = d[(d["a"] + d["b"]).abs() > 0.3].reset_index(drop=True)
    d["y"] = (d["a"] + d["b"] > 0).astype(int)
    with pytest.warns(sp.AssumptionWarning, match="standard errors are NaN"):
        r = sp.single_index(d, "y", ["a", "b"], method="klein-spady", search="global")
    assert r.std_errors.isna().all()


# (coefficient of b, of c, bandwidth, criterion) printed by StatsPAI 1.67.0
LOCAL_167 = {
    0: (0.831439695, -0.318197569, 0.506969972, 0.533499651),
    6: (0.611045978, -0.328818922, 0.316114684, 0.410752841),
    9: (0.483204152, -0.310652627, 0.278090337, 0.413980342),
    10: (1.28037929, -0.280192955, 0.203179421, 0.456127088),
    13: (0.463885573, -0.0168663685, 0.279628037, 0.52906175),
    14: (0.749618016, -0.343199304, 0.138441332, 0.44903094),
    20: (1.07926729, -0.256729013, 0.522256565, 0.428249508),
    21: (0.921044181, -0.0954770784, 0.394969459, 0.455398495),
    25: (0.527657753, -0.284873866, 0.743899276, 0.536919989),
    27: (1.66398342, -1.23572695, 0.393966342, 0.555199969),
    28: (1.18585351, -0.766565425, 0.521728711, 0.419773061),
    29: (0.728906179, -0.197344265, 0.660989502, 0.493233757),
}


@pytest.mark.parametrize("sample", SAMPLES)
def test_the_local_search_is_that_of_1_67(sample: int) -> None:
    d, r = _fit(sample, search="local")
    np.testing.assert_allclose(
        [*r.params, r.bandwidth, r.diagnostics["Criterion"]],
        LOCAL_167[sample],
        rtol=1e-6,
        atol=1e-8,
    )
    # a stationary point of the likelihood, no higher than the global one
    default = sp.single_index(d, "p", COLS, method="klein-spady")
    np.testing.assert_array_equal(default.params, r.params)
    found = _fit(sample)[1].diagnostics["Criterion"]
    assert found <= r.diagnostics["Criterion"] * (1 + 1e-9)


def test_the_local_search_starts_from_the_given_values() -> None:
    ref = R.loc[(25, "from")]
    start = (ref["b"], ref["c"])
    _, r = _fit(25, search="local", start=start, bandwidth=float(ref["h"]))
    np.testing.assert_allclose(r.diagnostics["Criterion"], ref["value"], rtol=2e-8)


@pytest.mark.parametrize(
    "kw", [{"method": "ichimura"}, {"method": "klein-spady", "kernel": "epanechnikov"}]
)
def test_the_global_search_is_refused_elsewhere(kw) -> None:
    d = _normal(2, 60, 1)
    with pytest.raises(sp.MethodIncompatibility, match="search='global'"):
        sp.single_index(d, "y", ["x0", "x1"], search="global", **kw)


SML = pd.read_csv(HERE / "klein_spady_sml_Stata.csv").set_index("sample")


@pytest.mark.parametrize("search", ["local", "global"])
@pytest.mark.parametrize("sample", SAMPLES)
def test_stata_sml_at_the_same_bandwidth(sample: int, search: str) -> None:
    """Stata ``sml`` (De Luca 2008, st0144) maximises the same leave-one-out
    likelihood once its bandwidth is ours. Its standard errors come from the
    observed Hessian, ours from the outer product of np, so they are not
    compared."""
    ref = SML.loc[sample]
    assert ref["converged"] == 1
    _, r = _fit(sample, bandwidth=0.5, search=search)
    np.testing.assert_allclose(
        [r.params["b"], r.params["c"]], [ref["b"], ref["c"]], rtol=1e-6
    )
    # Criterion is minus the mean log likelihood
    n = int((DATA["sample"] == sample).sum())
    ll = r.diagnostics["Criterion"]
    assert min(abs(-ll * n / ref["ll"] - 1), abs(ll / ref["ll"] - 1)) < 1e-9
