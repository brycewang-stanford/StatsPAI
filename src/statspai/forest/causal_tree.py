"""``sp.causal_tree``: one honest tree of treatment effects."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._frame_input import accepts_frames
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..ml._cart import _TIE, Node, leaf_of, prune
from ..ml._frame import Predictors, read_training
from ..ml.cart import _describe
from ._causal_tree_grow import RULES, CausalGrower, arms, held_out_score, moments

__all__ = ["causal_tree", "CausalTreeResult"]


def _estimates(s: np.ndarray) -> Tuple[float, float, int, int]:
    """Effect, standard error and counts from the sums of one leaf."""
    m1, v1, n1, m0, v0, n0 = (float(v) for v in arms(s))
    if min(n1, n0) < 2:
        return m1 - m0 if min(n1, n0) > 0 else np.nan, np.nan, int(n1), int(n0)
    var = v1 * n1 / (n1 - 1) + v0 * n0 / (n0 - 1)
    return m1 - m0, float(np.sqrt(var)), int(n1), int(n0)


@dataclass(repr=False)
class CausalTreeResult(ResultProtocolMixin):
    """Tree returned by :func:`statspai.causal_tree`.

    Attributes
    ----------
    leaves : pandas.DataFrame
        One row per leaf: ``rule``, ``effect``, ``se``, ``ci_lower``,
        ``ci_upper``, ``n_treated``, ``n_control`` (estimation sample),
        ``share`` of the sample, and ``effect_train``, the effect in the
        sample that grew the tree.
    nodes : pandas.DataFrame
        All nodes of the tree with the same estimates, ``variable``, and the
        ``penalty`` at which the split is cut away.
    estimate, se : float
        Average effect in the estimation sample, the leaf effects weighted by
        the size of the leaves.
    heterogeneity : dict
        Wald test that all leaf effects are equal: ``statistic``, ``df``,
        ``p_value``.
    penalty_table : pandas.DataFrame
        The nested subtrees: ``penalty``, ``n_leaves``, ``criterion`` in the
        training sample and ``cv_criterion`` with ``cv_se``; larger is
        better.
    honest : bool

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame(rng.normal(size=(1000, 2)), columns=["a", "b"])
    >>> d["w"] = rng.integers(0, 2, 1000)
    >>> d["y"] = d.w * 2 * (d.a > 0) + rng.normal(size=1000)
    >>> fit = sp.causal_tree(d, "y", "w", ["a", "b"], seed=0)
    >>> fit.nodes.loc[1, "variable"]
    'a'
    >>> fit.heterogeneity["p_value"] < 0.001
    True
    """

    _citation_keys = ("athey2016recursive",)

    leaves: pd.DataFrame
    nodes: pd.DataFrame
    estimate: float
    se: float
    heterogeneity: Dict[str, float]
    penalty_table: pd.DataFrame
    honest: bool
    split_rule: str
    y: str
    treat: str
    covariates: List[str]
    n_obs: int
    n_train: int
    n_estimation: int
    alpha: float = 0.05
    model_info: Dict[str, Any] = field(default_factory=dict)
    _tree: List[Node] = field(default_factory=list, repr=False)
    _full: List[Node] = field(default_factory=list, repr=False)
    _predictors: Optional[Predictors] = field(default=None, repr=False)
    _sample: Any = field(default=None, repr=False)

    method = "honest causal tree"
    estimand = "conditional average treatment effects"

    @property
    def n_leaves(self) -> int:
        return len(self.leaves)

    @property
    def params(self) -> pd.Series:
        """Effect of each leaf."""
        return self.leaves["effect"]

    @property
    def std_errors(self) -> pd.Series:
        return self.leaves["se"]

    @property
    def ci(self) -> Tuple[float, float]:
        z = stats.norm.ppf(1 - self.alpha / 2)
        return self.estimate - z * self.se, self.estimate + z * self.se

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The leaf table, with intervals at ``conf_level`` when given."""
        if conf_level is None:
            return self.leaves
        z = stats.norm.ppf(0.5 + conf_level / 2)
        half = z * self.leaves["se"]
        return self.leaves.assign(
            ci_lower=self.leaves["effect"] - half,
            ci_upper=self.leaves["effect"] + half,
        )

    @accepts_frames
    def predict(self, data: Any, se: bool = False) -> Any:
        """Effect of the leaf each row falls in; with ``se=True`` a DataFrame
        that adds the standard error, the interval and the leaf."""
        assert self._predictors is not None
        X = self._predictors.codes(self._predictors.raw(data))
        missing = np.isnan(X).any(axis=1)
        at = leaf_of(self._tree, X[~missing])
        number = np.array([d.number for d in self._tree])[at]
        cols = ["effect", "se", "ci_lower", "ci_upper"]
        out = pd.DataFrame(np.nan, index=data.index, columns=cols)
        out.loc[~missing] = self.leaves.loc[number, cols].to_numpy()
        if not se:
            return out["effect"]
        leaf = np.full(len(out), np.nan)
        leaf[~missing] = number.astype(float)
        return out.assign(leaf=leaf)

    def prune(
        self,
        penalty: Optional[float] = None,
        *,
        n_leaves: Optional[int] = None,
        rule: Optional[str] = None,
    ) -> "CausalTreeResult":
        """The subtree at a penalty, the largest with at most ``n_leaves``
        leaves, the one with the best cross-validated criterion
        (``rule='min'``), the smallest within a standard error of it
        (``'1se'``), or everything grown (``'none'``). The choice never uses
        the outcomes of the estimation sample."""
        if sum(a is not None for a in (penalty, n_leaves, rule)) != 1:
            raise MethodIncompatibility(
                "causal_tree: prune() takes one of penalty=, n_leaves= and rule=."
            )
        table = self.penalty_table
        if rule is not None:
            penalty = _choose(table, rule)
        elif n_leaves is not None:
            if n_leaves < 1:
                raise MethodIncompatibility("causal_tree: n_leaves must be positive.")
            penalty = float(
                table.loc[table["n_leaves"] <= n_leaves, "penalty"].iloc[-1]
            )
        assert penalty is not None
        part = prune(self._full, float(penalty) * self.n_train)
        shown = _tables(part, self._predictors, self._sample, self.alpha)
        info = {**self.model_info, "penalty": float(penalty)}
        return replace(self, **shown, _tree=part, model_info=info)

    def summary(self) -> str:
        low, high = self.ci
        lines = [
            "Causal tree" + (" (honest)" if self.honest else " (adaptive)"),
            "-" * 64,
            f"Outcome / treatment : {self.y} / {self.treat}",
            f"Observations        : {self.n_obs}"
            + (
                f"  ({self.n_train} to grow the tree, {self.n_estimation} to "
                "estimate)"
                if self.honest
                else ""
            ),
            f"Splitting rule      : {self.split_rule}",
            f"Average effect      : {self.estimate:.5g}  (se {self.se:.4g}, "
            f"[{low:.4g}, {high:.4g}])",
        ]
        h = self.heterogeneity
        if self.n_leaves > 1:
            lines.append(
                f"Equal leaf effects  : chi2({int(h['df'])}) = {h['statistic']:.4g}, "
                f"p = {h['p_value']:.4g}"
            )
        if not self.honest:
            lines.append(
                "The same rows chose the leaves and estimate the effects: the "
                "intervals are too narrow."
            )
        cols = ["effect", "se", "ci_lower", "ci_upper", "n_treated", "n_control"]
        body = self.leaves[cols].to_string(float_format=lambda v: f"{v:.4g}")
        rules = [f"  {k}: {r}" for k, r in self.leaves["rule"].items()]
        return "\n".join([*lines, "", body, "", "Leaves", *rules])

    def __repr__(self) -> str:
        return self.summary()

    def plot(self, ax: Any = None) -> Any:
        """Effects of the leaves with their intervals; returns the axes."""
        import matplotlib.pyplot as plt

        t = self.leaves.sort_values("effect")
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 0.5 * len(t) + 1.5))
        at = np.arange(len(t))
        gap = np.array([t["effect"] - t["ci_lower"], t["ci_upper"] - t["effect"]])
        ax.errorbar(t["effect"], at, xerr=gap, fmt="o", color="black", capsize=3)
        ax.axvline(self.estimate, color="0.5", ls="--", lw=1)
        ax.set_yticks(at, t["rule"], fontsize=8)
        ax.set_xlabel("treatment effect")
        return ax


def _choose(table: pd.DataFrame, rule: str) -> float:
    if rule not in ("min", "1se", "none"):
        raise MethodIncompatibility(
            f"causal_tree: the pruning rule must be 'min', '1se' or 'none', got "
            f"{rule!r}."
        )
    if rule == "none":
        return float(table["penalty"].iloc[-1])
    if "cv_criterion" not in table:
        raise MethodIncompatibility(
            "causal_tree: this tree was not cross-validated.",
            recovery_hint="Fit it with n_folds=10, or use rule='none'.",
        )
    score = table["cv_criterion"].to_numpy()
    i = int(np.argmax(score))
    if rule == "1se":
        i = int(np.argmax(score >= score[i] - table["cv_se"].to_numpy()[i]))
    return float(table["penalty"].iloc[i])


def _tables(
    nodes: List[Node], predictors: Any, sample: Any, level: float
) -> Dict[str, Any]:
    """Leaf and node estimates on the estimation sample."""
    X, S = sample
    z = stats.norm.ppf(1 - level / 2)
    leaf = leaf_of(nodes, X)
    sums = np.zeros((len(nodes), S.shape[1]))
    np.add.at(sums, leaf, S)
    by_number = {d.number: i for i, d in enumerate(nodes)}
    for d in sorted(nodes, key=lambda d: -d.number):
        if d.number > 1:
            sums[by_number[d.number // 2]] += sums[by_number[d.number]]
    where = {1: ""}
    rows = []
    for d in sorted(nodes, key=lambda d: d.number):
        s = sums[by_number[d.number]]
        effect, se, n1, n0 = _estimates(s)
        path = where[d.number]
        rows.append(
            {
                "node": d.number,
                "rule": path or "(all)",
                "effect": effect,
                "se": se,
                "ci_lower": effect - z * se,
                "ci_upper": effect + z * se,
                "n_treated": n1,
                "n_control": n0,
                "share": float(s[0]) / len(X),
                "effect_train": d.value,
                "variable": None if d.left < 0 else predictors.names[d.variable],
                "penalty": d.complexity / nodes[0].n,
                "leaf": d.left < 0,
            }
        )
        if d.left >= 0:
            yes, no = _describe(d, predictors)
            join = f"{path} & " if path else ""
            where[2 * d.number] = join + yes
            where[2 * d.number + 1] = join + no
    table = pd.DataFrame(rows).set_index("node")
    leaves = table[table["leaf"]].drop(columns=["variable", "penalty", "leaf"])
    e, v = leaves["effect"].to_numpy(), leaves["se"].to_numpy() ** 2
    share = leaves["share"].to_numpy()
    test = {"statistic": np.nan, "df": float(len(leaves) - 1), "p_value": np.nan}
    if len(leaves) > 1 and (v > 0).all():
        centre = float((e / v).sum() / (1 / v).sum())
        q = float(((e - centre) ** 2 / v).sum())
        test["statistic"] = q
        test["p_value"] = float(stats.chi2.sf(q, len(leaves) - 1))
    return {
        "leaves": leaves,
        "nodes": table,
        "estimate": float(share @ e),
        "se": float(np.sqrt(share**2 @ v)),
        "heterogeneity": test,
    }


def causal_tree(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: Sequence[str],
    *,
    honest: bool = True,
    est_sample: Union[None, float, str, Sequence[Any]] = None,
    split_rule: str = "ct",
    split_alpha: float = 0.5,
    min_leaf: int = 10,
    max_depth: int = 10,
    prune: str = "min",
    n_folds: int = 10,
    foldid: Union[None, str, Sequence[Any]] = None,
    propensity: Optional[str] = None,
    alpha: float = 0.05,
    seed: Optional[int] = None,
) -> CausalTreeResult:
    """Honest causal tree: subgroups with different treatment effects.

    Splits the covariate space into leaves whose treatment effects differ,
    with one part of the sample, and estimates the effect in every leaf with
    the other part [@athey2016recursive]. Because the rows that estimate an
    effect had no say in the choice of its leaf, the usual confidence
    interval of a difference of means is valid for it. R equivalent:
    ``causalTree::honest.causalTree``.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        Outcome.
    treat : str
        Treatment, coded 0/1. Random, or random given ``propensity``.
    covariates : sequence of str
        Variables to split on: numbers or categories.
    honest : bool, default True
        Split the sample in two and use the honest criterion. ``False`` uses
        all rows for both steps; the intervals are then too narrow.
    est_sample : float, str or sequence, optional
        The estimation sample: a share drawn at random within each arm
        (default 0.5), or a column or mask that is true for its rows.
    split_rule : {'ct', 'fit', 'tstat'}, default 'ct'
        What a split should achieve: effects that differ, less their
        sampling variance (causal tree); a better fit of the outcome in both
        arms; the largest squared t statistic of the difference of the two
        effects.
    split_alpha : float, default 0.5
        Weight of the differences against the variance in the honest
        criterion. One half is the criterion of the paper, 1 ignores the
        variance.
    min_leaf : int, default 10
        Smallest number of treated and of control rows in a leaf of the
        training sample. The estimation sample keeps at least two of each.
    max_depth : int, default 10
    prune : {'min', '1se', 'none'}, default 'min'
        Size of the tree: the best cross-validated criterion, the smallest
        tree within a standard error of it, or everything grown.
    n_folds : int, default 10
    foldid : str or sequence, optional
        Fold of each row for the cross-validation in the training sample.
    propensity : str, optional
        Column with the probability of treatment. Rows are then weighted by
        its inverse within every leaf. Without it the treatment is taken to
        be random.
    alpha : float, default 0.05
        One minus the level of the intervals.
    seed : int, optional

    Returns
    -------
    CausalTreeResult

    Notes
    -----
    With ``tau_l``, ``S2_1l`` and ``S2_0l`` the effect and the variances of
    the outcome of the treated and the controls in leaf ``l`` of the training
    sample, and ``p_l`` its share of treated, the honest criterion is

    ``sum_l n_l tau_l^2 - (1 + N_train / N_est) sum_l (S2_1l / p_l +
    S2_0l / (1 - p_l))``

    over ``N_train``: an estimate of minus the expected squared error of the
    effects that the estimation sample will give. The adaptive criterion is
    its first term. Variances divide by the number of rows, as in
    ``causalTree``; on the held-out rows of the cross-validation, where leaves
    are small, by one less. Every cut between two values is tried (``split.Bucket =
    FALSE`` there); a category is divided in all possible ways up to ten
    levels.

    With ``propensity`` the effects and variances are those of weighted means
    and ``n_l`` stays the number of rows; ``causalTree`` with case weights
    counts the weights instead and can choose other leaves.

    A node stays whole when its best split lowers the criterion, as in
    ``causalTree`` (until 1.66 it was divided, and pruning took back the whole
    branch when that did not pay). The tree is cut back by cost-complexity
    pruning on the same criterion.
    The cross-validated criterion is computed with the effects and variances
    of the held-out rows, for the honest version without reference to the
    training effects; a leaf that has not two treated and two control rows
    among them is judged together with its sibling.

    Standard errors are those of a difference of two (weighted) means with
    unequal variances. With an estimated propensity score they leave out its
    estimation, which makes them too large rather than too small.

    Predictions are constant within leaves. For a smooth effect function with
    intervals use :func:`statspai.causal_forest`; the meta-learners
    (:func:`statspai.metalearner`) work with any prediction method.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 1200
    >>> d = pd.DataFrame({"age": rng.uniform(20, 60, n),
    ...                   "area": rng.choice(["north", "south"], n)})
    >>> d["w"] = rng.integers(0, 2, n)
    >>> d["y"] = d.w * np.where(d.age > 40, 1.5, 0.0) + rng.normal(size=n)
    >>> fit = sp.causal_tree(d, "y", "w", ["age", "area"], prune="1se", seed=2)
    >>> fit.n_leaves
    2
    >>> fit.predict(pd.DataFrame({"age": [55], "area": ["north"]})).round(0)[0]
    np.float64(1.0)

    References
    ----------
    [@athey2016recursive]
    """
    if split_rule not in RULES:
        raise MethodIncompatibility(
            f"causal_tree: split_rule must be one of {list(RULES)}, got "
            f"{split_rule!r}."
        )
    if not 0.0 < split_alpha <= 1.0 or not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(
            "causal_tree: split_alpha must lie in (0, 1] and alpha in (0, 1)."
        )
    if prune not in ("min", "1se", "none"):
        raise MethodIncompatibility(
            f"causal_tree: prune must be 'min', '1se' or 'none', got {prune!r}."
        )
    if min_leaf < 2:
        raise MethodIncompatibility("causal_tree: min_leaf must be at least 2.")
    names = [covariates] if isinstance(covariates, str) else list(covariates)
    check_columns(
        data,
        {"y": y, "treat": treat, "covariates": names, "propensity": propensity},
        function="causal_tree",
    )
    both = [c for c in (treat, propensity) if c in names]
    if both:
        raise MethodIncompatibility(f"causal_tree: {both} cannot be covariates.")
    need = data[[c for c in (treat, propensity) if c is not None]]
    ready = need.notna().all(axis=1).to_numpy()
    t = read_training(
        data.loc[ready], y, names, None, "regression", None, "causal_tree"
    )
    used = np.flatnonzero(ready)[t.keep]
    rows = data.iloc[used]
    d = rows[treat].to_numpy(dtype=float)
    if not np.isin(d, (0.0, 1.0)).all():
        raise MethodIncompatibility(
            f"causal_tree: {treat!r} must be coded 0/1.",
            recovery_hint="Use sp.causal_forest for a continuous treatment.",
        )
    w: np.ndarray = np.ones(t.n)
    if propensity is not None:
        e = rows[propensity].to_numpy(dtype=float)
        if not ((e > 0) & (e < 1)).all():
            raise MethodIncompatibility(
                "causal_tree: the propensity must lie strictly between 0 and 1.",
                recovery_hint="Trim the sample with sp.trimming first.",
            )
        w = np.where(d == 1, 1.0 / e, 1.0 / (1.0 - e))
        w = w / w.mean()
    rng = np.random.default_rng(seed)
    X = t.predictors.codes(t.frame)
    S = moments(t.y - t.y.mean(), d, w)
    est = _estimation_rows(honest, est_sample, data, used, d, rng)
    grow_on = np.flatnonzero(~est) if honest else np.arange(t.n)
    judge = np.flatnonzero(est) if honest else np.arange(t.n)
    for part, label in ((grow_on, "training"), (judge, "estimation")):
        arm = [int((d[part] == k).sum()) for k in (0, 1)]
        if min(arm) < 2:
            raise DataInsufficient(
                f"causal_tree: the {label} sample has {arm[1]} treated and "
                f"{arm[0]} control rows.",
                recovery_hint="Check est_sample, or set honest=False.",
            )
    factor = 1.0 + len(grow_on) / len(judge) if honest else 0.0
    unordered = [
        j
        for j, c in enumerate(t.predictors.names)
        if c in t.predictors.levels and c not in t.predictors.ordered
    ]
    other = (X[judge], d[judge]) if honest else None

    def grow(part: np.ndarray) -> List[Node]:
        return CausalGrower(
            X[part],
            S[part],
            unordered,
            split_rule,
            factor,
            split_alpha,
            int(min_leaf),
            int(max_depth),
            other,
        ).grow()

    n_train = len(grow_on)
    full = grow(grow_on)
    found = sorted((k.complexity for k in full if k.left >= 0), reverse=True)
    steps: List[float] = []
    for v in found:
        if v > 0 and (not steps or v < steps[-1] * (1 - _TIE)):
            steps.append(v)
    steps.append(0.0)
    cuts = np.array(steps)
    base = "fit" if split_rule == "fit" else "ct"
    total = [-sum(k.risk for k in _leaves(full, c)) / n_train for c in cuts]
    table = pd.DataFrame(
        {
            "penalty": cuts / n_train,
            "n_leaves": [len(_leaves(full, c)) for c in cuts],
            "criterion": total,
        }
    )
    if (n_folds or foldid is not None) and prune != "none":
        folds = _tree_folds(foldid, data, used, grow_on, d[grow_on], n_folds, rng)
        mid = np.r_[np.inf, np.sqrt(cuts[1:] * cuts[:-1])]
        score = np.empty((folds.max() + 1, len(cuts)))
        size = np.bincount(folds).astype(float)
        for f in range(folds.max() + 1):
            sub = grow(grow_on[folds != f])
            test = grow_on[folds == f]
            share = 1.0 - size[f] / n_train
            # the variance term of the held-out rows: 1 / N_cv + 1 / N_est
            noise = 1.0 + len(test) / len(judge) if honest else 0.0
            for i, c in enumerate(mid):
                score[f, i] = (
                    held_out_score(
                        sub, X[test], S[test], c * share, base, noise, split_alpha
                    )
                    / size[f]
                )
        table["cv_criterion"] = size @ score / n_train
        table["cv_se"] = score.std(axis=0, ddof=1) / np.sqrt(len(size))
    elif prune != "none":
        raise MethodIncompatibility(
            f"causal_tree: prune={prune!r} needs cross-validation.",
            recovery_hint="Set n_folds=10, or prune='none'.",
        )
    sample = (X[judge], S[judge])
    result = CausalTreeResult(
        **_tables(full, t.predictors, sample, alpha),
        penalty_table=table,
        honest=bool(honest),
        split_rule=split_rule,
        y=y,
        treat=treat,
        covariates=names,
        n_obs=t.n,
        n_train=n_train,
        n_estimation=len(judge),
        alpha=alpha,
        model_info={
            "min_leaf": int(min_leaf),
            "split_alpha": float(split_alpha),
            "propensity": propensity,
            "seed": seed,
            "prune": prune,
            "rows_dropped": int(len(data) - t.n),
            "estimation_rows": rows.index.to_numpy()[judge].tolist(),
        },
        _tree=full,
        _full=full,
        _predictors=t.predictors,
        _sample=sample,
    ).prune(rule=prune)
    if not honest:
        warnings.warn(
            "causal_tree: with honest=False the rows that chose the leaves also "
            "estimate their effects; the standard errors ignore that.",
            UserWarning,
            stacklevel=2,
        )
    from ..output._lineage import attach_provenance

    attach_provenance(
        result,
        function="sp.forest.causal_tree",
        params={"y": y, "treat": treat, "covariates": names, "seed": seed},
        data=data,
    )
    return result


def _leaves(nodes: List[Node], alpha: float) -> List[Node]:
    return [k for k in prune(nodes, alpha) if k.left < 0]


def _estimation_rows(
    honest: bool,
    est_sample: Any,
    data: pd.DataFrame,
    used: np.ndarray,
    d: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(used)
    if not honest:
        if est_sample is not None:
            raise MethodIncompatibility("causal_tree: est_sample needs honest=True.")
        return np.ones(n, dtype=bool)
    if est_sample is None or isinstance(est_sample, (int, float)):
        share = 0.5 if est_sample is None else float(est_sample)
        if not 0.0 < share < 1.0:
            raise MethodIncompatibility(
                "causal_tree: est_sample must be a share between 0 and 1, a "
                "column or a mask."
            )
        est = np.zeros(n, dtype=bool)
        for arm in (0.0, 1.0):
            at = rng.permutation(np.flatnonzero(d == arm))
            est[at[: int(round(share * len(at)))]] = True
        return est
    if isinstance(est_sample, str):
        check_columns(data, {"est_sample": est_sample}, function="causal_tree")
        raw = data[est_sample].to_numpy()
    else:
        raw = np.asarray(est_sample)
        if len(raw) != len(data):
            raise MethodIncompatibility(
                f"causal_tree: est_sample has {len(raw)} values for {len(data)} rows."
            )
    raw = raw[used]
    if pd.isna(raw).any() or not np.isin(raw.astype(float), (0.0, 1.0)).all():
        raise MethodIncompatibility("causal_tree: est_sample must hold true or false.")
    return np.asarray(raw.astype(bool))


def _tree_folds(
    foldid: Any,
    data: pd.DataFrame,
    used: np.ndarray,
    grow_on: np.ndarray,
    d: np.ndarray,
    n_folds: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Folds of the training sample, balanced within the two arms."""
    if foldid is not None:
        if isinstance(foldid, str):
            check_columns(data, {"foldid": foldid}, function="causal_tree")
            foldid = data[foldid].to_numpy()
        raw = np.asarray(foldid)
        if len(raw) != len(data):
            raise MethodIncompatibility(
                f"causal_tree: foldid has {len(raw)} values for {len(data)} rows."
            )
        codes = np.asarray(pd.factorize(raw[used][grow_on], sort=True)[0])
        if codes.min() < 0 or codes.max() < 1:
            raise MethodIncompatibility(
                "causal_tree: foldid needs two folds and no missing values."
            )
        return codes
    if int(n_folds) < 2:
        raise MethodIncompatibility("causal_tree: n_folds must be at least 2.")
    out = np.empty(len(d), dtype=int)
    for arm in (0.0, 1.0):
        at = rng.permutation(np.flatnonzero(d == arm))
        out[at] = np.arange(len(at)) % int(n_folds)
    return out
