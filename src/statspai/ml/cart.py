"""``sp.tree``: classification and regression trees with cost-complexity
pruning and cross-validation, in the conventions of R ``rpart``."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._frame_input import accepts_frames
from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility
from ._cart import Grower, Node, leaf_of, penalty_table, prune
from ._frame import Predictors, error_of, folds_of, read_training, wrap_prediction

__all__ = ["tree", "TreeResult"]


@dataclass(repr=False)
class TreeResult(ResultProtocolMixin):
    """Tree returned by :func:`statspai.tree`.

    Attributes
    ----------
    nodes : pandas.DataFrame
        One row per node, indexed by its number (root 1, children of ``k``
        ``2k`` and ``2k + 1``): ``variable``, ``rule`` (sends a row to the
        left child), ``n``, ``weight``, ``risk`` (sum of squares, or weight
        misclassified), ``prediction``, ``improve``, ``complexity``,
        ``leaf``, and for classes their shares.
    cp_table : pandas.DataFrame
        The nested subtrees: ``cp``, ``n_splits``, ``rel_error``, and after
        cross-validation ``cv_error`` and ``cv_se``, all relative to the
        root.
    importance : pandas.Series
        Decrease of impurity summed over the splits of each variable.
    task : {'regression', 'classification'}
    classes : list or None

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"a": rng.uniform(size=300), "b": rng.uniform(size=300)})
    >>> d["y"] = np.where(d.a > 0.5, 2.0, 0.0) + 0.3 * rng.normal(size=300)
    >>> fit = sp.tree(d, "y", ["a", "b"], seed=1)
    >>> small = fit.prune(rule="1se")
    >>> small.n_leaves
    2
    >>> small.importance.index[0]
    'a'
    """

    _citation_keys = ("breiman1984classification",)

    nodes: pd.DataFrame
    cp_table: pd.DataFrame
    importance: pd.Series
    task: str
    classes: Optional[List[Any]]
    y: str
    x: List[str]
    n_obs: int
    cp: float
    criterion: str
    model_info: Dict[str, Any] = field(default_factory=dict)
    _tree: List[Node] = field(default_factory=list, repr=False)
    _predictors: Optional[Predictors] = field(default=None, repr=False)

    @property
    def n_leaves(self) -> int:
        return int(self.nodes["leaf"].sum())

    @property
    def method(self) -> str:
        return f"{self.task} tree"

    def prune(
        self,
        cp: Optional[float] = None,
        *,
        n_leaves: Optional[int] = None,
        rule: Optional[str] = None,
    ) -> "TreeResult":
        """The subtree at a complexity parameter ``cp``, the largest one with
        at most ``n_leaves`` leaves, the one with the smallest
        cross-validated error (``rule='min'``), or the smallest tree within
        a standard error of it (``rule='1se'``)."""
        given = [a is not None for a in (cp, n_leaves, rule)]
        if sum(given) != 1:
            raise MethodIncompatibility(
                "tree: prune() takes one of cp=, n_leaves= and rule=.",
                recovery_hint="Use prune(rule='1se').",
            )
        table = self.cp_table
        if rule is not None:
            if rule not in ("min", "1se"):
                raise MethodIncompatibility(
                    f"tree: rule must be 'min' or '1se', got {rule!r}."
                )
            if "cv_error" not in table:
                raise MethodIncompatibility(
                    "tree: this tree was not cross-validated.",
                    recovery_hint="Fit it with n_folds=10.",
                )
            err = table["cv_error"].to_numpy()
            i = int(np.argmin(err))
            if rule == "1se":
                i = int(np.argmax(err <= err[i] + table["cv_se"].to_numpy()[i]))
            cp = float(table["cp"].iloc[i])
        elif n_leaves is not None:
            if n_leaves < 1:
                raise MethodIncompatibility("tree: n_leaves must be at least 1.")
            fits = table.loc[table["n_splits"] + 1 <= n_leaves, "cp"]
            cp = float(fits.iloc[-1])
        assert cp is not None
        cp = max(float(cp), self.cp)
        root = self._tree[0].risk
        part = prune(self._tree, cp * root)
        keep = table["cp"] > cp * (1 + 1e-10)
        rows = table[keep | (table.index == min(int(keep.sum()), len(table) - 1))]
        rows = rows.copy()
        rows.loc[rows.index[-1], "cp"] = cp
        return replace(
            self,
            nodes=_node_table(part, self._predictors, self.classes, root),
            cp_table=rows,
            importance=_importance(part, self.x),
            cp=cp,
            _tree=part,
        )

    @accepts_frames
    def predict(self, data: Any, type: str = "auto") -> Any:
        """Predictions for new rows: the mean of the leaf, or for classes the
        majority class (``type='class'``, the default) or the class shares
        (``'prob'``); ``'node'`` gives the number of the leaf. A row with a
        missing predictor gets a missing prediction."""
        assert self._predictors is not None
        if type not in ("auto", "response", "class", "prob", "node"):
            raise MethodIncompatibility(
                "tree: type must be 'class', 'prob', 'response' or 'node'."
            )
        if type in ("class", "prob") and self.classes is None:
            raise MethodIncompatibility(f"tree: type={type!r} needs classes.")
        X = self._predictors.codes(self._predictors.raw(data))
        missing = np.isnan(X).any(axis=1)
        leaf = leaf_of(self._tree, X[~missing])
        if type == "node":
            number = np.array([float(d.number) for d in self._tree])[leaf]
            return wrap_prediction(number, data, missing, None, "response")
        if type == "prob":
            share = np.array([np.asarray(d.shares) / d.weight for d in self._tree])
            return wrap_prediction(share[leaf], data, missing, self.classes, "prob")
        value = np.array([d.value for d in self._tree])[leaf]
        return wrap_prediction(value, data, missing, self.classes, "class")

    def rules(self) -> pd.DataFrame:
        """One row per leaf: the conditions that lead to it, its size and
        prediction."""
        where = {d.number: "" for d in self._tree[:1]}
        out = []
        for d in sorted(self._tree, key=lambda d: d.number):
            path = where[d.number]
            if d.left < 0:
                row = self.nodes.loc[d.number]
                out.append((d.number, path or "(all)", d.n, row["prediction"]))
                continue
            yes, no = _describe(d, self._predictors)
            join = f"{path} & " if path else ""
            where[2 * d.number] = join + yes
            where[2 * d.number + 1] = join + no
        table = pd.DataFrame(out, columns=["node", "rule", "n", "prediction"])
        return table.set_index("node")

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The node table."""
        return self.nodes

    def summary(self) -> str:
        head = [
            f"{self.task.capitalize()} tree",
            "-" * 60,
            f"Outcome           : {self.y}",
            f"Observations      : {self.n_obs}",
            f"Leaves            : {self.n_leaves}   (cp = {self.cp:.6g})",
            "",
        ]
        lines: List[str] = []

        def show(i: int, depth: int, text: str) -> None:
            d = self._tree[i]
            value = self.nodes.loc[d.number, "prediction"]
            shown = f"{value:.5g}" if self.classes is None else str(value)
            star = " *" if d.left < 0 else ""
            lines.append(
                f"{'  ' * depth}{d.number}) {text}  n={d.n}  "
                f"risk={d.risk:.5g}  {shown}{star}"
            )
            if d.left >= 0:
                yes, no = _describe(d, self._predictors)
                show(d.left, depth + 1, yes)
                show(d.right, depth + 1, no)

        show(0, 0, "root")
        tail = ["", "Complexity table"]
        tail.append(self.cp_table.to_string(float_format=lambda v: f"{v:.5g}"))
        return "\n".join(head + lines + tail)

    def __repr__(self) -> str:
        return self.summary()

    def plot(self, ax: Any = None) -> Any:
        """Draw the tree; returns the axes."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(1.6 * self.n_leaves + 2, 5))
        at: Dict[int, float] = {}
        step = iter(range(len(self._tree)))

        def place(i: int) -> float:
            d = self._tree[i]
            if d.left < 0:
                at[i] = float(next(step))
            else:
                at[i] = 0.5 * (place(d.left) + place(d.right))
            return at[i]

        place(0)
        for i, d in enumerate(self._tree):
            depth = d.number.bit_length() - 1
            value = self.nodes.loc[d.number, "prediction"]
            label = f"{value:.4g}" if self.classes is None else str(value)
            text = f"{label}\nn = {d.n}"
            if d.left >= 0:
                text = _describe(d, self._predictors)[0] + "\n" + text
                for child in (d.left, d.right):
                    ax.plot([at[i], at[child]], [-depth, -depth - 1], "k-", lw=0.8)
            box = {"boxstyle": "round", "fc": "white", "ec": "0.5"}
            ax.text(at[i], -depth, text, ha="center", va="center", bbox=box, fontsize=8)
        ax.set_axis_off()
        return ax


def _describe(d: Node, predictors: Optional[Predictors]) -> List[str]:
    """The conditions of the left and the right child."""
    assert predictors is not None
    name = predictors.names[d.variable]
    if name not in predictors.levels:
        return [f"{name} < {d.cut:.6g}", f"{name} >= {d.cut:.6g}"]
    levels = predictors.levels[name]
    if d.left_codes is None:
        k = int(np.ceil(d.cut))
        left, right = levels[:k], levels[k:]
    else:
        assert d.known_codes is not None
        left = [levels[int(c)] for c in d.left_codes]
        right = [levels[int(c)] for c in d.known_codes if c not in d.left_codes]
    return [f"{name} in {{{', '.join(map(str, part))}}}" for part in (left, right)]


def _node_table(
    nodes: List[Node],
    predictors: Optional[Predictors],
    classes: Optional[List[Any]],
    root: float,
) -> pd.DataFrame:
    assert predictors is not None
    rows = []
    for d in nodes:
        leaf = d.left < 0
        row: Dict[str, Any] = {
            "node": d.number,
            "variable": None if leaf else predictors.names[d.variable],
            "rule": None if leaf else _describe(d, predictors)[0],
            "n": d.n,
            "weight": d.weight,
            "risk": d.risk,
            "prediction": d.value if classes is None else classes[int(d.value)],
            "improve": d.improve,
            "complexity": d.complexity / root if root > 0 else 0.0,
            "leaf": leaf,
        }
        if classes is not None:
            assert d.shares is not None
            for k, c in enumerate(classes):
                row[f"share[{c}]"] = d.shares[k] / d.weight
        rows.append(row)
    return pd.DataFrame(rows).set_index("node").sort_index()


def _importance(nodes: List[Node], names: List[str]) -> pd.Series:
    total = np.zeros(len(names))
    for d in nodes:
        if d.left >= 0:
            total[d.variable] += d.improve
    s = pd.Series(total, index=names, name="importance")
    return s[s > 0].sort_values(ascending=False, kind="stable")


def tree(
    data: Any,
    y: Optional[str] = None,
    x: Union[None, str, Sequence[str]] = None,
    *,
    formula: Optional[str] = None,
    task: str = "auto",
    criterion: str = "gini",
    cp: float = 0.01,
    min_split: int = 20,
    min_leaf: Optional[int] = None,
    max_depth: int = 30,
    weights: Optional[str] = None,
    n_folds: int = 10,
    foldid: Union[None, str, Sequence[Any]] = None,
    seed: Optional[int] = None,
) -> TreeResult:
    """Classification or regression tree (CART) with pruning.

    Splits the sample again and again on the predictor and cut that separate
    the outcome best, then cuts the tree back: a split is kept only if it
    lowers the relative error by more than ``cp`` per leaf added
    [@breiman1984classification]. The table of nested subtrees comes with
    cross-validated errors, from which :meth:`TreeResult.prune` picks the
    size. R equivalents: ``rpart::rpart``, ``rpart::prune``, ``tree::tree``.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        Outcome column. Text, categorical and boolean outcomes are classes,
        numbers a regression; see ``task``.
    x : sequence of str
        Predictors: numbers, or categories (text, boolean, categorical),
        which are split into two sets of levels.
    formula : str, optional
        ``'y ~ a + b'``, ``'y ~ .'`` (all other columns), ``'y ~ . - id'``,
        with ``C(name)`` for a coded category and expressions such as
        ``log(a)``, in place of ``y`` and ``x``.
    task : {'auto', 'regression', 'classification'}, default 'auto'
    criterion : {'gini', 'information'}, default 'gini'
        Impurity of a node for classes: the Gini index or the entropy.
    cp : float, default 0.01
        Complexity parameter: the smallest decrease of the error, relative
        to the root, that pays for one more leaf. ``0`` keeps every split
        that lowers the error.
    min_split : int, default 20
        A node with fewer rows is not split.
    min_leaf : int, optional
        Smallest leaf; default a third of ``min_split``, rounded.
    max_depth : int, default 30
    weights : str, optional
        Column of case weights.
    n_folds : int, default 10
        Folds of the cross-validation; ``0`` leaves it out.
    foldid : str or sequence, optional
        Fold of each row, in place of random ones.
    seed : int, optional
        Seed of the random folds.

    Returns
    -------
    TreeResult

    Notes
    -----
    *Splits.* A cut lies halfway between two neighbouring values; rows below
    it go left. With a numeric or two-class outcome the levels of a category
    are ordered by the mean outcome, which is known to contain the best
    division; with more classes every division is tried up to 12 levels,
    and above that the levels are ordered along the first principal direction
    of their class shares. Equal improvements go to the predictor listed
    first.

    *Pruning.* ``complexity`` is the penalty per leaf at which a split is cut
    away. Cross-validation grows a tree on each training set and reads it at
    the geometric mean of neighbouring ``cp`` values; ``cv_error`` is the sum
    of squared errors, or the number misclassified, over that of the root,
    and ``cv_se`` its standard error.

    *Compared with rpart.* Same trees, tables and cross-validated errors for
    complete data and the same folds, with one exception: for classes, where a
    split can leave the number misclassified unchanged, ``rpart`` sometimes
    passes over a subtree that has the smallest penalised error at some
    ``cp``; the sequence here is the exact one. Rows with a missing value are dropped
    here, where ``rpart`` sends them down by surrogate splits, and
    ``importance`` counts the splits actually used (``rpart`` with
    ``maxsurrogate = 0``). Class priors are case weights: give class ``k``
    the weight ``prior_k / share_k``.

    A tree whose splits are significance tests, which needs no pruning, is
    :func:`statspai.ctree`; a tree for treatment effects is
    :func:`statspai.causal_tree`.

    Examples
    --------
    >>> import statspai as sp
    >>> d = sp.cps_wage()
    >>> fit = sp.tree(d, formula="log_wage ~ education + experience + female",
    ...               seed=0)
    >>> sorted(fit.importance.index)
    ['education', 'experience', 'female']
    >>> small = fit.prune(n_leaves=3)
    >>> bool(small.n_leaves <= 3)
    True
    >>> small.predict(d.head(2)).shape
    (2,)

    References
    ----------
    [@breiman1984classification]
    """
    if criterion not in ("gini", "information"):
        raise MethodIncompatibility(
            f"tree: criterion must be 'gini' or 'information', got {criterion!r}."
        )
    if min_leaf is None:
        min_leaf = max(int(np.round(min_split / 3)), 1)
    if min_leaf < 1 or max_depth < 0 or not np.isfinite(cp):
        raise MethodIncompatibility(
            "tree: min_leaf must be at least 1, max_depth at least 0 and cp finite."
        )
    t = read_training(data, y, x, formula, task, weights, "tree")
    p = t.predictors
    X = p.codes(t.frame)
    K = len(t.classes) if t.classes is not None else 0
    unordered = [
        j for j, c in enumerate(p.names) if c in p.levels and c not in p.ordered
    ]

    def grow(rows: np.ndarray, stop: float) -> List[Node]:
        return Grower(
            X[rows],
            t.y[rows],
            t.weights[rows],
            K,
            unordered,
            criterion,
            int(min_split),
            int(min_leaf),
            int(max_depth),
            stop,
        ).grow()

    every = np.arange(t.n)
    root = Grower(X, t.y, t.weights, K, [], criterion, 2, 1, 0).node(every, 1).risk
    full = grow(every, max(cp, 0.0) * root)
    cps, splits = penalty_table(full, cp)
    value = np.array([d.value for d in full])
    rel = []
    for c in cps:
        leaf = leaf_of(full, X, c * root)
        rel.append(
            float(t.weights @ error_of(t, every, value[leaf])) / max(root, 1e-300)
        )
    table = pd.DataFrame({"cp": cps, "n_splits": splits, "rel_error": rel})
    folds = None
    if n_folds or foldid is not None:
        folds = folds_of(t, data, foldid, n_folds, np.random.default_rng(seed), "tree")
        mid = np.r_[np.inf, np.sqrt(np.maximum(cps[1:], 0.0) * cps[:-1])]
        loss = np.zeros((t.n, len(cps)))
        for f in range(folds.max() + 1):
            train, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            share = t.weights[train].sum() / t.weights.sum()
            sub = grow(train, float(mid[-1]) * root * share if len(cps) > 1 else np.inf)
            guess = np.array([d.value for d in sub])
            for i, c in enumerate(mid):
                at = leaf_of(sub, X[test], c * root * share)
                loss[test, i] = error_of(t, test, guess[at])
        w = t.weights
        total = w @ loss
        mean = total / w.sum()
        table["cv_error"] = total / root
        table["cv_se"] = np.sqrt(w @ (loss - mean) ** 2) / root
    nodes = prune(full, cp * root)
    result = TreeResult(
        nodes=_node_table(nodes, p, t.classes, root),
        cp_table=table,
        importance=_importance(nodes, p.names),
        task="classification" if t.classification else "regression",
        classes=t.classes,
        y=t.outcome,
        x=list(p.names),
        n_obs=t.n,
        cp=float(cp),
        criterion=criterion if t.classification else "variance",
        model_info={
            "min_split": int(min_split),
            "min_leaf": int(min_leaf),
            "max_depth": int(max_depth),
            "weights": weights,
            "n_folds": 0 if folds is None else int(folds.max() + 1),
            "seed": seed,
            "root_risk": float(root),
            "rows_dropped": int(len(t.keep) - t.n),
        },
        _tree=nodes,
        _predictors=p,
    )
    from ..output._lineage import attach_provenance

    attach_provenance(
        result,
        function="sp.ml.tree",
        params={"y": t.outcome, "x": list(p.names), "cp": cp, "seed": seed},
        data=data,
    )
    return result
