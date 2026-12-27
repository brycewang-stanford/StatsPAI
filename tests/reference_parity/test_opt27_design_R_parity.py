"""Options of the design, power and design-of-experiments functions against R.

Reference numbers: ``_fixtures/_generate_opt27_design.R`` (estimatr, FrF2,
DoE.base, MaxPro, pwr) on the data of ``_generate_opt27_design_data.py``.
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "opt27_design_R.json").read_text(encoding="utf-8"))
RTOL = 1e-9  # least squares and sums on both sides


def close(ours, ref, rtol=RTOL, atol=1e-12):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


# -------------------------------------------------------- declare_design
def _declared(**kw):
    pop = pd.read_csv(FIX / "opt27_design_population.csv")
    options = dict(
        sampling=lambda data: data["sampled"],
        assignment=lambda data: data,
        measurement=lambda data: data[data["answered"] == 1].assign(
            Y=lambda d: np.where(d["Z"] == 1, d["Y1"], d["Y0"])
        ),
    )
    options.update(kw)
    return sp.declare_design(
        lambda rng: pop.copy(),
        {"ATE": "Y1 - Y0", "ATT": lambda d: (d["Y1"] - d["Y0"])[d["Z"] == 1].mean()},
        {"ols": "Y ~ x + Z"},
        **options,
    )


@pytest.mark.parametrize("stage", ["population", "sample", "assigned", "measured"])
def test_inquiry_stage(stage):
    run = _declared(inquiry_stage=stage).run(seed=0).set_index("inquiry")
    ref = REF["declare"]
    want = {"assigned": ref["sample"]}.get(stage, ref[stage])
    close(run.loc["ATE", "estimand"], want)
    if stage in ("assigned", "measured"):
        key = "assigned" if stage == "assigned" else "measured_treated"
        close(run.loc["ATT", "estimand"], ref[key])


@pytest.mark.parametrize("term", ["Z", {"ols": "Z"}, "x", None])
def test_term_reads_the_coefficient_of_lm_robust(term):
    fit = REF["declare"]["fit"]
    row = _declared(term=term).run(seed=0).iloc[0]
    # without term= the first slope, here x
    k = fit["term"].index("Z" if term in ("Z", {"ols": "Z"}) else "x")
    for ours, theirs in (
        ("estimate", "estimate"),
        ("std_error", "se"),
        ("pvalue", "p"),
        ("ci_lower", "low"),
        ("ci_upper", "high"),
    ):
        close(row[ours], fit[theirs][k])


def test_targets_pairs_estimators_with_inquiries():
    run = _declared(targets={"ols": "ATT"}, term="Z").run(seed=0)
    assert run["inquiry"].tolist() == ["ATT"]
    both = _declared(term="Z").run(seed=0).set_index("inquiry")
    close(run["estimand"].iloc[0], both.loc["ATT", "estimand"])
    with pytest.raises(MethodIncompatibility, match="unknown estimators"):
        _declared(term={"ols2": "Z"})


def test_diagnosands_and_failed_simulations():
    sims = pd.read_csv(FIX / "design_diagnosis_sims.csv").dropna(subset=["estimate"])
    sims = sims.rename(columns={"std.error": "std_error", "p.value": "pvalue"})
    own = {
        "mae": lambda s: (s["estimate"] - s["estimand"]).abs().mean(),
        "q90": lambda s: s["estimate"].quantile(0.9),
        "median_se": lambda s: s["std_error"].median(),
    }
    table = sp.diagnose_design(sims, diagnosands=own).table
    assert len(table) == len(REF["diagnosands"]) == 4
    for row in table.itertuples():
        want = REF["diagnosands"][f"{row.design}|{row.estimator}"]
        close([getattr(row, k) for k in own], [want[k] for k in own])

    # an estimator that fails in the simulations whose first draw is negative
    def model(rng):
        return pd.DataFrame({"y": rng.normal(size=8)})

    def fragile(data):
        if data["y"].iloc[0] < 0:
            raise ValueError("no fit")
        return {"estimate": data["y"].mean()}

    frail = sp.declare_design(model, 0.0, fragile)
    solid = sp.declare_design(
        model, 0.0, lambda d: d["y"].mean() + 1e6 * (d["y"].iloc[0] < 0)
    )
    with pytest.raises(ValueError, match="no fit"):
        sp.diagnose_design(frail, sims=40, seed=2)
    with pytest.warns(UserWarning, match="simulations failed"):
        got = sp.diagnose_design(frail, sims=40, seed=2, on_error="skip")
    kept = sp.diagnose_design(solid, sims=40, seed=2).simulations
    kept = kept[kept["estimate"] < 1e5]
    assert 0 < got.n_failed == 40 - len(kept)
    close(got.table["mean_estimate"].iloc[0], kept["estimate"].mean())


# ----------------------------------------------------------------- cuped
@pytest.mark.parametrize("cluster", [None, "g"])
def test_cupac_with_a_linear_learner(cluster):
    d = pd.read_csv(FIX / "opt27_design_ab.csv")
    fit = sp.cuped(
        d,
        "y",
        "d",
        ["x1", "x2"],
        method="cupac",
        learner=LinearRegression(),
        n_folds=4,
        seed=1,
        cluster=cluster,
    )
    ref = REF["cupac"]["cluster" if cluster else "plain"]
    close(fit.model_info["theta"]["cupac_prediction"], REF["cupac"]["theta"])
    close([fit.estimate, fit.se, *fit.ci], [ref[k] for k in ("estimate", "se", "low", "high")])  # fmt: skip
    close(fit.pvalue, ref["p"], rtol=1e-8)
    other = sp.cuped(
        d, "y", "d", ["x1", "x2"], method="cupac", n_folds=6, seed=1,
        learner=LinearRegression(),
    )  # fmt: skip
    assert other.se != fit.se


# ----------------------------------------------------- adaptive designs
def test_time_sorts_the_periods_before_the_running_means():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.read_csv(FIX / "dec20_design1_adaptive.csv")
    d["period"] = np.arange(len(d)) * 3 + 10
    kw = dict(probs=["prob_0", "prob_1", "prob_2"], method="aipw")
    want = sp.adaptive_inference(d, "reward", "arm", **kw).estimates
    mixed = d.sample(frac=1, random_state=1)
    got = sp.adaptive_inference(mixed, "reward", "arm", time="period", **kw).estimates
    close(got[["estimate", "se"]], want[["estimate", "se"]])
    unsorted = sp.adaptive_inference(mixed, "reward", "arm", **kw).estimates
    assert not np.allclose(unsorted["estimate"], want["estimate"], rtol=1e-6)


def test_uniform_allocation():
    d = pd.DataFrame({"y": [1.0, 2, 3, 4, 9, 9], "arm": list("aabbcc")})
    p = sp.bandit_allocate(d, "y", "arm", algorithm="uniform")
    close(p, [1 / 3] * 3)
    # equal shares by definition, so the short arms get no head start
    p = sp.bandit_allocate(d, "y", "arm", arms=list("abcd"), algorithm="uniform")
    close(p, [0.25] * 4)


# ----------------------------------------------------------------- power
@pytest.mark.parametrize("ref", REF["power"], ids=lambda r: f"n{r['n']}")
def test_power_ols_z_is_pwr_norm_test(ref):
    got = sp.power_ols(
        ref["n"],
        ref["effect"],
        n_covariates=ref["k"],
        r2_other=ref["r2"],
        sigma=ref["sigma"],
        test="z",
    )
    close(got.power, ref["power"])


# ------------------------------------------------- design of experiments
@pytest.mark.parametrize(
    "ref", REF["alias"], ids=lambda r: f"{r['runs']}x{r['k']}o{r['order']}"
)
def test_alias_order_lists_the_sets_of_frf2(ref):
    d = sp.factorial_design(ref["k"], n_runs=ref["runs"], alias_order=ref["order"])
    ours = [
        [w for w in [k, *v] if len(w) <= ref["order"]] for k, v in d.aliases.items()
    ]

    def shape(sets):
        """Sets of aliased words up to a relabelling of the factors: how many
        sets, and how many words of each length in each."""
        return sorted(tuple(sorted(map(len, s))) for s in sets if len(s) > 1)

    theirs = [s.split("=") for s in ref["sets"]]
    assert shape(ours) == shape(theirs)
    if ref["runs"] in (8, 16):  # the same generators, so the same words
        assert {frozenset(s) for s in ours if len(s) > 1} == {
            frozenset(s) for s in theirs
        }


@pytest.mark.parametrize("ref", REF["gwlp"], ids=lambda r: str(len(r["columns"])))
def test_aberration_of_some_columns(ref):
    frame = pd.DataFrame(np.array(REF["l18"]), columns=[f"f{i}" for i in range(8)])
    got = sp.design_aberration(frame, factors=[f"f{i}" for i in ref["columns"]])
    want = ref["pattern"][1:]
    close(got[: len(want)], want)


@pytest.mark.parametrize("ref", REF["factorial"], ids=lambda r: f"order{r['order']}")
def test_factorial_effects_up_to_an_order(ref):
    d = pd.read_csv(FIX / "opt27_design_factorial.csv")
    factors = ["temp", "time", "p", "op"]
    fit = sp.factorial_effects(d, "y", factors=factors, order=ref["order"])
    assert fit.effects.index.tolist() == ref["term"][1:]
    close(fit.effects["coef"], ref["coef"][1:])
    close(fit.effects["effect"], 2 * np.array(ref["coef"][1:]))
    close(fit.effects["se"], 2 * np.array(ref["se"][1:]))
    close(fit.effects["t"], ref["t"][1:], rtol=1e-8)
    close(fit.effects["p"], ref["p"][1:], rtol=1e-8)


def test_factorial_effects_of_two_columns():
    d = pd.read_csv(FIX / "opt27_design_factorial.csv")
    ref = REF["factorial_two"]
    fit = sp.factorial_effects(d, "y", factors=["temp", "p"])
    assert fit.effects.index.tolist() == ref["term"][1:]
    close(fit.effects["coef"], ref["coef"][1:])
    close(fit.effects["se"], 2 * np.array(ref["se"][1:]))


def test_design_augment_in_the_units_of_the_factors():
    ref = REF["augment"]
    names = ["a", "b", "c"]
    bounds = {n: (lo, hi) for n, lo, hi in zip(names, ref["low"], ref["high"])}  # noqa
    out = sp.design_augment(
        pd.DataFrame(ref["design"], columns=names),
        5,
        candidates=pd.DataFrame(ref["candidates"], columns=names),
        bounds=bounds,
    )
    close(out.design.iloc[8:], ref["new"], rtol=1e-12)


def test_design_augment_delta_constraint_and_candidate_count():
    """Every run added is the best candidate by ``sp.design_criteria`` with
    the same ``delta`` (compared with R in ``test_joseph_doe_parity.py``)."""
    from statspai.doe._common import to_unit

    U = np.array([[0.1, 0.2], [0.5, 0.9], [0.8, 0.4]])
    grid = np.array(list(itertools.product(np.linspace(0, 1, 6), repeat=2)))
    delta = 0.05
    out = sp.design_augment(U, 3, candidates=grid, delta=delta).unit
    have = U
    for row in out[3:]:
        scores = [
            sp.design_criteria(np.vstack([have, c]), delta=delta)["maxpro"]
            for c in grid
        ]
        chosen = sp.design_criteria(np.vstack([have, row]), delta=delta)["maxpro"]
        assert chosen == pytest.approx(min(scores), rel=1e-9)
        have = np.vstack([have, row])

    def below(d):
        return d["x1"] + d["x2"] < 0.8

    kw = dict(seed=5, n_candidates=500)
    names = to_unit(U, None)[1]
    frame = pd.DataFrame(U, columns=["x1", "x2"])
    got = sp.design_augment(frame, 4, constraint=below, **kw).design
    assert names and below(got.iloc[3:]).all()
    free = sp.design_augment(frame, 4, **kw)
    from statspai.doe.spacefill import _sobol

    pool = pd.DataFrame(_sobol(512, 2, 5), columns=["x1", "x2"])
    close(got, sp.design_augment(frame, 4, candidates=pool[below(pool)]).design)
    close(free.design, sp.design_augment(frame, 4, candidates=pool).design)


@pytest.mark.parametrize("jump, levels", [(1, 6), (3, 6), (2, 5)])
def test_morris_grid_jump_is_the_step_of_every_effect(jump, levels):
    def curve(d):
        return 4 * d["a"] - 2 * d["b"] + d["a"] * d["b"]

    res = sp.morris_screening(
        curve, ["a", "b"], r=5, levels=levels, grid_jump=jump, seed=1
    )
    X = res.design.to_numpy()
    y = curve(res.design).to_numpy()
    step = np.diff(X, axis=0).reshape(-1, 2)
    inside = np.array([(i + 1) % 3 != 0 for i in range(len(step))])
    size = np.abs(step[inside]).max(axis=1)
    close(size, np.full(10, jump / (levels - 1)))
    slope = np.diff(y)[inside] / step[inside].sum(axis=1)
    moved = np.abs(step[inside]).argmax(axis=1)
    for j, name in enumerate("ab"):
        close(res.effects.loc[name, "mu"], slope[moved == j].mean())
        close(res.effects.loc[name, "sigma"], slope[moved == j].std(ddof=1))


def test_a_function_of_one_run_gives_the_same_statistics():
    kw = dict(seed=3)
    arr = sp.morris_screening(lambda X: X[:, 0] ** 2 + X[:, 1], 2, pass_as="array", **kw)  # fmt: skip
    row = sp.morris_screening(lambda x: x[0] ** 2 + x[1], 2, pass_as="rows", **kw)
    close(row.effects, arr.effects)
    kw = dict(seed=3, n=64, n_boot=20)
    arr = sp.sobol_indices(lambda X: X[:, 0] ** 2 + X[:, 1], 2, pass_as="array", **kw)
    row = sp.sobol_indices(lambda x: x[0] ** 2 + x[1], 2, pass_as="rows", **kw)
    close(row.indices, arr.indices)
    with pytest.raises(MethodIncompatibility, match="pass_as"):
        sp.morris_screening(lambda X: X[:, 0], 1, pass_as="row")


@pytest.mark.parametrize("n_starts", [1, None, 30])
def test_exchange_reaches_the_best_of_all_designs(n_starts):
    """Seven runs of a quadratic in two factors at three levels: all 6,435
    multisets of the nine candidates are enumerated."""

    def expand(g):
        a, b = g[:, 0], g[:, 1]
        return np.column_stack([np.ones(len(g)), a, b, a * b, a**2, b**2])

    grid = np.array(list(itertools.product([-1.0, 0, 1], repeat=2)))
    rows = np.array(list(itertools.combinations_with_replacement(range(9), 7)))
    X = expand(grid)[rows]
    best = np.linalg.slogdet(np.einsum("rij,rik->rjk", X, X))[1].max()
    got = sp.doe_optimal(
        "x1 + x2 + x1:x2 + I(x1**2) + I(x2**2)",
        candidates=pd.DataFrame(grid, columns=["x1", "x2"]),
        n=7,
        n_starts=n_starts,
        seed=1,
    ).design
    M = expand(got[["x1", "x2"]].to_numpy(float))
    assert len(M) == 7
    close(np.linalg.slogdet(M.T @ M)[1], best)


def test_prior_draws_approach_the_exact_pseudo_bayesian_design():
    """``E log`` information of ``exp(-b x)`` is ``2 log x - 2 x E(b)``, with
    its maximum at ``1 / E(b)``, here 1."""
    gap = []
    for n_prior in (4, 32, 512):
        got = sp.doe_optimal(
            "exp(-{b} * x)",
            factors={"x": (0, 5)},
            prior={"b": (0.5, 1.5)},
            n_prior=n_prior,
            seed=1,
        ).design
        assert len(got) == 1
        gap.append(abs(got["x"].iloc[0] - 1))
    assert gap[0] > gap[1] > gap[2]
    assert gap[2] < 1e-4


def test_factor_importance_at_a_subset_of_the_observations():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(150, 3)), columns=list("abc"))
    d["y"] = d["a"] + 0.5 * d["b"] ** 2 + rng.normal(scale=0.3, size=150)
    full = sp.factor_importance(d, "y").importance
    every = sp.factor_importance(d, "y", n_mc=150, seed=4).importance
    close(every, full[every.index], rtol=1e-12)


def test_columns_of_split_data():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(120, 3)), columns=list("aby"))
    got = sp.split_data(d, 0.25, method="twinning", columns=["a", "y"], start=3)
    alone = sp.split_data(d[["a", "y"]], 0.25, method="twinning", start=3)
    assert got.test.index.tolist() == alone.test.index.tolist()
    assert list(got.test) == ["a", "b", "y"]
    every = sp.split_data(d, 0.25, method="twinning", start=3)
    assert every.test.index.tolist() != got.test.index.tolist()
