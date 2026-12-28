"""Options of the forest family against grf 2.6.1, without a random part.

Two forests never draw the same subsamples, so the options of the tree search
were only screened before. With ``sample.fraction = 1``, ``honesty = FALSE``
and more candidate variables than covariates nothing in a tree is random: every
option of the split search then has one right answer, and grf and StatsPAI must
print the same predictions. The other options are compared with the random draw
of grf held fixed: honest trees on the rows grf drew, little-bag variances on
grf's trees, averages on grf's scores
(``_fixtures/_generate_opt27_forest_R.R``).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient
from statspai.forest import _grf_engine as eng
from statspai.forest._grf_family import observation_weights, score_average, score_blp
from statspai.forest._grf_inference import dr_scores

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_forest_R.json").read_text(encoding="utf-8"))
D = pd.read_csv(FX / "opt27_forest.csv")
COPIES = np.tile(np.arange(2, 6), 30)
G = D.iloc[:120].loc[np.repeat(np.arange(120), COPIES)].reset_index(drop=True)
G["c"] = np.repeat(np.arange(120), COPIES)
X = ["x1", "x2", "x3", "x4"]
KINDS = ["causal", "iv", "arms", "lm", "one", "reg", "multi", "prob", "quant", "surv"]
HONEST = [k for k in KINDS if k != "one"]
MAIN = dict(causal=1, iv=3, arms=4, lm=4, one=4, reg=0, multi=5, prob=5, quant=6)
MAIN["surv"] = 7
PENALTY = dict(causal=10, iv=10, arms=0.05, lm=0.03, one=0.05, reg=500, multi=100)
PENALTY |= dict(prob=30, quant=100, surv=1)
QUANTILES = np.array([0.137, 0.5317, 0.9113])
SHOWN = np.r_[0:60, 340:400]


def expit(x):
    return 1 / (1 + np.exp(-x))


def call(kind, d, **o):
    """The public function of ``kind`` with the nuisances of the generator."""
    n = len(d)
    y, w = 0.8 * d.x1.to_numpy(), expit(0.3 * d.x2.to_numpy())
    if kind == "causal":
        o = {{"split_alpha": "alpha"}.get(k, k): v for k, v in o.items()}
        names = dict(y="y", d="w", x=X, Y_hat=y, W_hat=w)
        return sp.causal_forest(data=d, n_jobs=1, **names, **o)
    if kind == "iv":
        hat = dict(Y_hat=y, W_hat=w, Z_hat=np.full(n, 0.5))
        o.setdefault("compliance_score", np.ones(n))
        return sp.iv_forest(d, "y", "w", "z", X, **hat, **o)
    if kind == "arms":
        hat = dict(Y_hat=0.7 * d.x4.to_numpy(), W_hat=np.tile([0.5, 0.3, 0.2], (n, 1)))
        return sp.multi_arm_forest(d, "ya", "a", X, **hat, **o)
    if kind == "lm":
        means = np.column_stack([0.5 * d.x4, 0.2 * d.x4])
        hat = dict(Y_hat=0.5 * d.x1.to_numpy(), W_hat=means)
        return sp.lm_forest(d, "yl", ["r1", "r2"], X, **hat, **o)
    if kind == "one":
        hat = dict(Y_hat=0.5 * d.x1.to_numpy(), W_hat=0.5 * d.x4.to_numpy())
        o.setdefault("stabilize_splits", True)
        return sp.lm_forest(d, "yl", ["r1"], X, **hat, **o)
    if kind == "surv":
        return sp.survival_forest(d, "t", "e", X, **o)
    f = {
        "reg": (sp.regression_forest, "y"),
        "multi": (sp.multi_regression_forest, ["y", "y2"]),
        "prob": (sp.probability_forest, "k"),
        "quant": (sp.quantile_forest, "y"),
    }[kind]
    return f[0](d, f[1], X, **o)


@pytest.fixture
def grown(monkeypatch):
    """``grown(kind, data, **options)``: the engine forest a call trains.

    Trees that use every row leave no out-of-bag prediction, and some
    functions refuse to go on after growing them; the forest is kept.
    """
    kept = []
    train = eng.train_forest

    def spy(*args, **kwargs):
        forest = train(*args, **kwargs)
        kept.append((int(kwargs["kind"]), forest))
        return forest

    monkeypatch.setattr(eng, "train_forest", spy)

    def run(kind, d, **options):
        kept.clear()
        try:
            call(kind, d, **options)
        except DataInsufficient as err:
            assert "out-of-bag" in str(err)
        return next(f for k, f in kept if k == MAIN[kind])

    return run


def predict(kind, forest, d, nelson_aalen=False):
    x = np.ascontiguousarray(d[X].to_numpy(float))
    if kind == "surv":
        return forest.predict_survival(x, nelson_aalen=nelson_aalen)
    if kind == "quant":
        return forest.predict_quantiles(x, QUANTILES)
    p = forest.predict(x)[0]
    return p[:, 0] if p.ndim == 2 and p.shape[1] == 1 else p


def close(got, want, rtol=1e-9, atol=1e-10):
    got, want = np.asarray(got, float), np.array(want, dtype=float)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)


# --------------------------------------------------------------------------- #
#  1. The split search: nothing random
# --------------------------------------------------------------------------- #

PLAIN = dict(n_estimators=1, max_samples=1.0, honest=False, mtry=1000)


def size(kind, k):
    if kind in ("prob", "quant"):
        return (50, 60, 90)[k]
    return ((12, 20, 40) if kind in ("surv", "iv") else (3, 5, 25))[k]


def options(kind):
    big = size(kind, 0) > 12
    no_bags = {} if kind in ("quant", "surv") else {"ci_group_size": 1}
    raw = dict(stabilize_splits=False, split_alpha=0.2, min_samples_leaf=15)
    mix = dict(weights="v", min_samples_leaf=70 if big else 13, split_alpha=0.11)
    mix["imbalance_penalty"] = PENALTY[kind] / 3
    out = {
        "base": {},
        "small": dict(min_samples_leaf=size(kind, 0)),
        "large": dict(min_samples_leaf=size(kind, 2)),
        "alpha0": dict(split_alpha=0.0),
        "alpha20": dict(split_alpha=0.2),
        "penalty": dict(imbalance_penalty=PENALTY[kind]),
        "weights": dict(weights="v"),
        "mix": mix,
        "clusters": dict(clusters="c"),
        "equal": dict(
            clusters="c",
            equalize_cluster_weights=True,
            min_samples_leaf=60 if big else 20,
        ),
        "raw": {**raw, "min_samples_leaf": 40} if kind == "arms" else raw,
        "raww": {**raw, "min_samples_leaf": 40, "weights": "v"},
        "form3": dict(reduced_form_weight=0.3),
        "form1": dict(reduced_form_weight=1.0),
        "formw": {**raw, "reduced_form_weight": 0.6, "weights": "v"},
        "stable": dict(stabilize_splits=True),
        "stablew": dict(stabilize_splits=True, weights="v", imbalance_penalty=0.01),
        "plain": dict(regression_splitting=True),
        "nelson": {},
        "nelsonw": dict(weights="v"),
    }
    if kind == "surv":
        mix.pop("imbalance_penalty")
    out["raww"]["imbalance_penalty"] = 0.01
    if kind in ("quant", "prob"):
        # quantile_forest of grf has no sample.weights; for probability_forest
        # see test_weighted_class_probabilities
        mix.pop("weights")
    if kind == "causal":  # weights are an option of the family, not of this one
        out = {k: v for k, v in out.items() if "weights" not in v}
    start = dict(PLAIN, min_samples_leaf=size(kind, 1), **no_bags)
    return {k: {**start, **v} for k, v in out.items()}


CASES = [(k, o) for k in KINDS for o in R["tree"][k] if o in options(k)]


def test_every_case_of_the_fixture_is_deterministic_in_grf():
    assert all(R["tree"][k][o]["deterministic"] for k, o in CASES)
    left_out = {(k, o) for k in KINDS for o in R["tree"][k]} - set(CASES)
    assert left_out == {("causal", "weights"), ("causal", "mix")}
    # the penalty removes some of the splits, not all and not none
    for kind in set(KINDS) - {"surv"}:
        leaves = {o: R["tree"][kind][o]["leaves"] for o in ("base", "penalty")}
        assert 1 < leaves["penalty"] < leaves["base"], kind


@pytest.mark.parametrize("kind, option", CASES)
def test_a_full_sample_tree_is_the_tree_of_grf(grown, kind, option):
    """Predictions, hence the partition of the rows. Two covariates that cut
    off the same rows are the same split; grf takes either, by its seed."""
    ref = R["tree"][kind][option]
    d = G if option == "equal" else D
    forest = grown(kind, d, **options(kind)[option])
    assert int(np.sum(forest.left == -1)) == ref["leaves"] > 1
    p = predict(kind, forest, d, option.startswith("nelson"))
    if kind == "surv":
        close(p[SHOWN[::6]], ref["pred"])
        return
    rows = SHOWN[SHOWN < len(d)]
    # an unstabilised tree may end in one-row leaves, which leave two
    # coefficients at 0 / 0 (any number is printed there)
    x = np.ascontiguousarray(d[X].to_numpy(float))[rows]
    ok = solvable(kind, forest, x) if kind == "lm" else np.ones(len(rows), dtype=bool)
    assert ok.sum() >= 30
    close(p[rows][ok], np.array(ref["pred"], dtype=float)[ok])


@pytest.mark.parametrize("kind", KINDS)
def test_max_depth_cuts_the_tree_of_grf(grown, kind):
    # grf has no depth limit. A node of the search does not look at the nodes
    # below it, so a cap keeps the first levels and changes nothing in them.
    full = grown(kind, D, **options(kind)["base"])
    for cap in (1, 2):
        cut = grown(kind, D, **options(kind)["base"], max_depth=cap)
        frequencies = full.split_frequencies(8)
        np.testing.assert_array_equal(cut.split_frequencies(8)[:cap], frequencies[:cap])
        assert cut.split_frequencies(8)[cap:].sum() == 0 < frequencies[cap:].sum()


@pytest.mark.parametrize("option", ["weights", "mix"])
def test_weighted_class_probabilities(grown, option):
    """A weight of two is two copies of the row. grf's regression forests keep
    that rule, its probability_forest does not (next test), so the weighted
    reference is its multi_regression_forest on the class indicators."""
    chosen = options("prob")[option] | {"weights": "v"}
    p = predict("prob", grown("prob", D, **chosen), D)
    close(p[SHOWN], R["onehot"][option]["pred"])


def test_weights_and_copies_give_the_same_first_class_split(monkeypatch):
    weighted, copies, indicators = np.split(np.array(R["root_weights"]), 3, axis=1)
    np.testing.assert_array_equal(copies, indicators)
    assert (weighted != copies).any(axis=1).sum() == 5  # of 25, in grf itself
    x = D[X].to_numpy(float)
    for case, root in zip(R["root_data"], copies):
        hot = np.column_stack([np.array(case["k"]) == j for j in range(3)])
        f = eng.train_forest(
            *(x, np.zeros(400)),
            kind=eng.KIND_MULTI_REG,
            M=hot.astype(float),
            params=np.r_[3.0],
            sample_weight=np.array(case["w"], dtype=float),
            **dict(num_trees=1, sample_fraction=1.0, honesty=False, mtry=1000),
            **dict(ci_group_size=1, min_node_size=399, alpha=0.0),
        )
        assert int(f.split_var[0]) + 1 == root[0]
        assert float(f.split_val[0]) == pytest.approx(root[1], abs=1e-9)


def grow(kind, x, inputs, rows, weight, **o):
    """``eng._grow_tree`` on given rows with every covariate a candidate."""
    Y, W, M, params = inputs
    n, none = len(x), np.zeros(1, dtype=np.int64)
    width = int(eng.rho_dim(kind, params)) if kind >= eng.KIND_INSTRUMENTAL else 1
    o = dict(node=5, alpha=0.05, penalty=0.0, stabilize=True) | o
    return eng._grow_tree(
        *(x, Y, W, weight, kind, rows, o["node"], 1000.0, o["alpha"], o["penalty"]),
        *(o["stabilize"], 0, np.zeros(n), none, none, (np.zeros(1),) * 4),
        *(np.zeros(1), np.zeros(1), 1, 1.0, False, np.ascontiguousarray(M), params),
        np.zeros((n, width)),
    )


@pytest.mark.parametrize("case", R["csf"], ids=lambda c: str(c["penalty"]))
def test_causal_survival_trees_on_the_rows_and_scores_of_grf(case):
    x = np.ascontiguousarray(D[X].to_numpy(float))
    M = [case["A"], case["B"], D.w - expit(0.3 * D.x2), D.e]
    zero, weight = np.zeros(400), np.ones(400)
    inputs = (zero, zero, np.column_stack(M).astype(float), np.zeros(1))
    _, value, left, *_ = grow(
        *(eng.KIND_CAUSAL_SURV, x, inputs, np.array(case["drawn"]) - 1),
        D.v.to_numpy(float) if case["weighted"] else weight,
        node=15,
        alpha=0.05 if case["stable"] else 0.2,
        penalty=case["penalty"],
        stabilize=case["stable"],
    )
    close(np.sort(value[left != -1]), np.atleast_1d(case["split"]))


# --------------------------------------------------------------------------- #
#  2. Honest trees on the rows that grf drew
# --------------------------------------------------------------------------- #


def moments(kind, d):
    """Engine inputs ``(Y, W, M, params)`` of ``kind`` on ``d``."""
    y, one = d.y.to_numpy(float), np.zeros((1, 1))
    zero, none = np.zeros(len(d)), np.zeros(1)
    yc = y - 0.8 * d.x1.to_numpy()
    wc = d.w.to_numpy() - expit(0.3 * d.x2.to_numpy())
    if kind == "causal":
        return yc, wc, one, none
    if kind == "reg":
        return y, zero, one, none
    if kind == "iv":
        return zero, zero, np.column_stack([yc, wc, d.z - 0.5]), none
    if kind == "arms":
        arms = [(d.a == 1) - 0.3, (d.a == 2) - 0.2]
        return zero, zero, np.column_stack([d.ya - 0.7 * d.x4, *arms]), np.r_[1.0, 2]
    if kind == "lm":
        M = [d.yl - 0.5 * d.x1, d.r1 - 0.5 * d.x4, d.r2 - 0.2 * d.x4]
        return zero, zero, np.column_stack(M), np.r_[1.0, 2]
    if kind == "multi":
        return zero, zero, d[["y", "y2"]].to_numpy(float), np.r_[2.0]
    if kind == "prob":
        M = np.column_stack([(d.k == j).astype(float) for j in range(3)])
        return zero, zero, M, np.r_[3.0]
    if kind == "quant":
        return zero, zero, y[:, None], np.r_[0.0, 0.1, 0.5, 0.9]
    grid = np.unique(d.t[d.e == 1])
    index = np.searchsorted(grid, d.t, side="right").astype(float)
    return zero, zero, np.column_stack([index, d.e]), none


def leaf_stats(kind, d, weight, offsets, members):
    Y, W, M, params = moments(kind, d)
    if MAIN[kind] >= eng.KIND_INSTRUMENTAL:
        return eng.leaf_values_ext(MAIN[kind], offsets, members, M, weight, params)
    none, scratch = np.zeros(1, dtype=np.int64), (np.zeros(1),) * 4
    args = (none, none, scratch, np.zeros(1), np.zeros(1), 1, 1.0)
    return eng._leaf_values(MAIN[kind], offsets, members, Y, W, weight, *args)


def as_forest(kind, d, weight, trees, bag, codes=None):
    """grf trees (root, children, splits, leaf samples) in our containers."""
    parts = []
    for t in trees:
        left = np.array(t["left"], dtype=np.int64).ravel()
        right = np.array(t["right"], dtype=np.int64).ravel()
        leaf = left == 0
        left[leaf], right[leaf] = -1, -1
        rows = [np.atleast_1d(np.array(v, dtype=np.int64)) for v in t["leaf"]]
        offsets = np.r_[0, np.cumsum([r.size for r in rows])].astype(np.int64)
        members = np.concatenate(rows).astype(np.int64)
        stats, filled = leaf_stats(kind, d, weight, offsets, members)
        var = np.array(t["var"], dtype=np.int64).ravel()
        # the split values are data values: lifted by far less than the gap
        # between two of them, x <= value does not hang on the last digit
        value = np.array(t["value"], dtype=float).ravel() + 1e-9
        drawn = np.array(t["drawn"], dtype=np.int64)
        parts.append(
            (int(t["root"]), var, value, left, right)
            + (offsets, members, stats, filled, drawn)
        )
    n = len(d)
    codes = np.arange(n) if codes is None else codes
    forest = eng._assemble(parts, MAIN[kind], n, len(X), bag, codes, {})
    forest.params = moments(kind, d)[3]
    return forest


def set_aux(kind, forest, d, weight):
    y = d.y.to_numpy(float)
    grid = np.unique(d.t[d.e == 1])
    forest.aux = dict(y=y, sample_weight=weight, y_order=np.argsort(y, kind="stable"))
    if kind == "surv":
        forest.aux |= dict(
            time_index=np.searchsorted(grid, d.t, side="right").astype(np.int64),
            event=d.e.to_numpy(float),
            failure_times=grid,
        )
    return forest


def split_table(forest, node=None):
    """The tree as nested tuples, whatever the numbering of its nodes."""
    node = int(forest.roots[0]) if node is None else node
    if forest.left[node] == -1:
        a, b = forest.leaf_offsets[node : node + 2]
        return tuple(sorted(forest.leaf_members[a:b].tolist()))
    children = (split_table(forest, int(c[node])) for c in (forest.left, forest.right))
    value = round(float(forest.split_val[node]), 6)
    return (int(forest.split_var[node]), value, *children)


NODE = dict(lm=20, reg=20, multi=20, prob=40, quant=40, surv=15)


def solvable(kind, forest, x):
    """Rows whose leaf identifies its coefficients. In the others, e.g. a leaf
    with one row, the local solve is 0 / 0 and either program prints rounding
    error (a forest averages the leaves first, so it never meets this)."""
    if kind not in ("causal", "iv", "arms", "lm"):
        return np.ones(len(x), dtype=bool)
    _, W, M, _ = moments(kind, D if forest.n_train == len(D) else G)
    left = {"causal": W[:, None], "iv": M[:, 1:2]}.get(kind, M[:, 1:])
    right = M[:, 2:3] if kind == "iv" else left
    out = []
    for a in forest.forest_weights(x):
        m = a > 0
        u, v = (z[m] - z[m].mean(axis=0) for z in (left, right))
        low = np.linalg.svd(u.T @ v, compute_uv=False).min() if m.any() else 1.0
        out.append(low > 1e-9)
    return np.array(out)


@pytest.mark.parametrize("option", ["prune", "keep", "third"])
@pytest.mark.parametrize("kind", HONEST)
def test_an_honest_tree_on_the_rows_of_grf(kind, option):
    """Growing half, estimation half, empty leaves and pruning."""
    ref = R["honest"][kind][option]
    weight = np.ones(400) if kind == "quant" else D.v.to_numpy(float)
    theirs = as_forest(kind, D, weight, [ref["tree"]], 1)
    drawn = np.array(ref["tree"]["drawn"], dtype=np.int64)
    est = theirs.leaf_members
    growing = np.setdiff1d(drawn, est)
    # grf cuts the number of growing rows upwards, as StatsPAI does
    share = 0.7 if option == "third" else 0.5
    assert (drawn.size, growing.size) == (320, int(np.ceil(320 * share)))
    x = np.ascontiguousarray(D[X].to_numpy(float))
    inputs = moments(kind, D)
    keep = option == "keep"
    var, val, left, right, *_ = grow(
        *(MAIN[kind], x, inputs, growing, weight),
        node=2 if keep else NODE.get(kind, 2),
        stabilize=kind != "lm",
    )
    offsets, members = eng._assign_leaves(x, est, var, val, left, right)
    root = 0
    if not keep:
        root, left, right = eng._prune_empty_leaves(left, right, offsets)
    stats, filled = leaf_stats(kind, D, weight, offsets, members)
    tree = (root, var, val, left, right, offsets, members, stats, filled, drawn)
    ours = eng._assemble([tree], MAIN[kind], 400, 4, 1, np.arange(400), {})
    ours.params = inputs[3]
    want = np.array(ref["pred"], dtype=float)
    rows = np.array(ref["rows"]) - 1
    ok = solvable(kind, theirs, x[rows])
    assert ok.sum() >= (16 if kind == "surv" else 30)
    # an unpruned leaf may be empty: no value, in grf and here
    empty = theirs.left[~theirs.leaf_nonempty] == -1
    assert empty.any() or not keep or kind in ("causal", "arms")
    # weighted class counts split differently, see above; and at two rows per
    # node only the kinds without ties have one tree
    unique = kind in ("causal", "iv", "arms") or not (keep or kind == "prob")
    for forest in (theirs, ours) if unique else (theirs,):
        got = predict(kind, set_aux(kind, forest, D, weight), D.iloc[rows])
        close(got[ok], want[ok])
    if kind in ("causal", "iv", "arms"):  # no ties
        assert split_table(ours) == split_table(theirs)


# --------------------------------------------------------------------------- #
#  3. Little bags
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bag", [2, 3, 5])
@pytest.mark.parametrize("kind", ["causal", "iv", "arms", "lm", "reg", "prob"])
def test_little_bag_variance_of_grf_trees(kind, bag):
    ref = R["bags"][kind][f"L{bag}"]
    d = D.iloc[:120].reset_index(drop=True)
    forest = as_forest(kind, d, d.v.to_numpy(float), ref["trees"], bag)
    pred, var = forest.predict_oob(d[X].to_numpy(float), estimate_variance=True)
    close(pred.reshape(120, -1), ref["pred"])
    close(var.reshape(120, -1), ref["var"], rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("kind", ["multi", "quant", "surv"])
def test_many_weighted_trees_of_grf(kind):
    ref = R["bags"][kind]["L1"]
    d = D.iloc[:120].reset_index(drop=True)
    weight = np.ones(120) if kind == "quant" else d.v.to_numpy(float)
    forest = set_aux(kind, as_forest(kind, d, weight, ref["trees"], 1), d, weight)
    x = d[X].to_numpy(float)
    if kind == "multi":
        got = forest.predict_oob(x)[0]
    elif kind == "quant":
        got = forest.predict_quantiles(x, QUANTILES, oob=True)
    else:
        got = forest.predict_survival(x, oob=True)
    close(got, ref["pred"])


def test_multi_regression_bags_agree_with_a_single_outcome():
    # grf prints no variance for multi_regression_forest
    one = dict(n_estimators=60, ci_group_size=3, max_samples=0.4, weights="v")
    a = sp.multi_regression_forest(D, ["y"], X, **one)
    b = sp.regression_forest(D, "y", X, **one)
    close(np.ravel(a.predictions), b.predictions)
    close(np.ravel(a.variance), b.variance, rtol=1e-8)


# --------------------------------------------------------------------------- #
#  4. Averages of the scores
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("case", ["weights", "clusters", "both", "equal"])
@pytest.mark.parametrize("kind", ["iv", "arms", "causal"])
def test_average_effects_under_weights_and_clusters(kind, case):
    ref = R["mean"][kind][case]
    weights = D.v.to_numpy(float) if case in ("weights", "both") else None
    clusters = D.c.to_numpy() if case != "weights" else None
    w = observation_weights(clusters, case == "equal", weights, 400)
    s = np.array(ref["scores"], dtype=float).reshape(400, -1)
    for j in range(s.shape[1]):
        out = score_average(s[:, j], w, clusters, 0.05)
        close([out["estimate"]], np.atleast_1d(ref["estimate"])[[j]])
        close([out["se"]], np.atleast_1d(ref["se"])[[j]])
    if kind != "arms":
        A = D[["x1", "x4"]].to_numpy(float)
        blp = score_blp(s[:, 0], A, ["I", "x1", "x4"], w, clusters, "HC3", 0.05, "")
        close(blp["coef"], ref["blp"]["coef"])
        close(blp["se"], ref["blp"]["se"])


@pytest.mark.parametrize("case", ["weights", "clusters", "both", "equal"])
def test_iv_average_from_the_public_result(case):
    """compliance_score, weights and clusters through ``sp.iv_forest``."""
    ref = R["mean"]["iv"][case]
    o = dict(n_estimators=60, compliance_score=0.4 + 0.1 * D.x4.to_numpy())
    if case in ("weights", "both"):
        o["weights"] = "v"
    if case != "weights":
        o["clusters"] = "c"
    o["equalize_cluster_weights"] = case == "equal"
    fit = call("iv", D, **o)
    fit.cate = np.array(ref["cate"], dtype=float)  # the only random input
    close(fit.get_scores(), ref["scores"])
    out = fit.average_treatment_effect()
    close([out["estimate"], out["se"]], [ref["estimate"], ref["se"]])


# --------------------------------------------------------------------------- #
#  5. The random draw itself
# --------------------------------------------------------------------------- #


def test_subsample_and_growing_half_have_the_sizes_of_grf():
    x, y = D[X].to_numpy(float), D.y.to_numpy(float)
    for n, frac, honest, bag, drawn, leaf in R["count"]:
        n, bag = int(n), int(bag)
        forest = eng.train_forest(
            *(x[:n], y[:n]),
            kind=eng.KIND_REGRESSION,
            num_trees=bag,
            sample_fraction=frac,
            honesty_fraction=honest,
            ci_group_size=bag,
            honesty_prune_leaves=False,
        )
        got = int(np.unpackbits(forest.drawn_bitmap[0]).sum())
        assert (
            got,
            int(
                forest.leaf_offsets[forest.leaf_offset_base[0] :][
                    (
                        forest.split_val.size // bag
                        if bag == 1
                        else np.diff(np.r_[forest.node_offsets, forest.left.size])[0]
                    )
                ]
            ),
        ) == (drawn, leaf)


def test_mtry_is_the_mean_number_of_candidates():
    """The root takes the one useful covariate whenever it is drawn, which has
    probability E[min(max(Poisson(mtry), 1), 6)] / 6. grf shows the same share."""
    from scipy.stats import poisson

    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 6))
    y = 3 * x[:, 0] + rng.normal(size=300) / 4
    k = np.arange(80)
    for mtry in (1, 2, 4, 6, 30):
        p = float(np.clip(k, 1, 6) @ poisson.pmf(k, mtry)) / 6
        fit = sp.regression_forest(covariates=x, y=y, n_estimators=2000, mtry=mtry)
        ours = fit._engine.split_frequencies(1)[0, 0] / 2000
        assert abs(ours - p) < 4 * np.sqrt(p * (1 - p) / 2000) + 1e-9
        if mtry <= 6:
            theirs = R["root"][mtry - 1]
            assert abs(theirs - p) < 4 * np.sqrt(p * (1 - p) / 4000)


def test_auxiliary_forests_take_the_options_that_grf_gives_them(monkeypatch):
    """The nuisance forests stay honest, with one half, whatever the main
    forest does; the forests behind the average effect take grf's defaults."""
    ref = R["auxiliary"]
    assert all(ref["honest"]) and not any(ref["as_given"])
    assert ref["compliance"] and ref["variance"]
    assert ref["iv_trees"] == [120, 500]  # of 120 and 800 in the forest itself
    calls = []
    train = eng.train_forest

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return train(*args, **kwargs)

    monkeypatch.setattr(eng, "train_forest", spy)
    given = dict(max_samples=0.4, mtry=2, split_alpha=0.1, imbalance_penalty=0.4)
    given |= dict(honesty_prune_leaves=False, honest=False, honesty_fraction=0.7)
    given |= dict(min_samples_leaf=30, n_estimators=80, clusters="c", weights="v")
    passed = dict(sample_fraction=0.4, mtry=2, alpha=0.1, imbalance_penalty=0.4)
    passed |= dict(honesty_prune_leaves=False, min_node_size=5)
    passed |= dict(honesty=True, honesty_fraction=0.5)
    causal = {k: v for k, v in given.items() if k not in ("weights", "split_alpha")}
    fits = [
        (1, lambda: sp.iv_forest(D, "y", "w", "z", X, **given)),
        (0, lambda: sp.multi_arm_forest(D, "ya", "a", X, **given)),
        (0, lambda: sp.lm_forest(D, "yl", ["r1", "r2"], X, **given)),
        (0, lambda: sp.causal_forest(data=D, y="y", d="w", x=X, alpha=0.1, **causal)),
    ]
    for n_after, fit in fits:
        calls.clear()
        fit()
        main = next(i for i, k in enumerate(calls) if k["min_node_size"] == 30)
        assert calls[main]["honesty"] is False
        assert calls[main]["honesty_fraction"] == 0.7
        assert main >= 2 and len(calls) == main + 1 + n_after
        for nuisance in calls[:main]:
            assert nuisance["num_trees"] == (80 if n_after else 50)
            assert {k: nuisance[k] for k in passed} == passed
        for score in calls[main + 1 :]:  # the compliance score
            assert not set(passed) - {"min_node_size"} & set(score)
            np.testing.assert_array_equal(score["sample_weight"], D.v)
            assert score["num_trees"] == 500 and score["clusters"] is not None


def test_causal_scores_are_those_of_grf():
    ref = R["mean"]["causal"]["clusters"]
    fit = call("causal", D, n_estimators=60, clusters="c")
    scores = dr_scores(fit, np.array(ref["cate"], dtype=float))[0]
    close(scores, ref["scores"])
