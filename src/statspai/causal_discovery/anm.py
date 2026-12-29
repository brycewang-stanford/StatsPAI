"""Additive-noise models: the direction of one edge, and RESIT for a graph.

``y = f(x) + e`` with ``e`` independent of ``x`` has, outside a few special
cases (linear ``f`` with Gaussian ``x`` and ``e`` is the main one), no
backward counterpart ``x = g(y) + u`` with ``u`` independent of ``y``
([@hoyer2008nonlinear]). Fitting both regressions and testing each
residual against its regressor therefore tells cause from effect.

``anm``
    The pair of tests for two variables.
``resit``
    "Regression with subsequent independence test" of
    [@peters2014causal]: finds the sinks one by one, then removes the
    edges that the residuals do not need.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns, require_finite
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _kernels as _k
from ._data import check_alpha, check_gaussian_columns, numeric_columns

__all__ = ["anm", "resit", "ANMResult", "RESITResult"]

_REGRESSORS = ("gp", "spline", "linear")


# --------------------------------------------------------------------- #
#  Regression and independence steps
# --------------------------------------------------------------------- #


def _check_regressor(regressor: Any, function: str) -> None:
    if isinstance(regressor, str):
        if regressor in _REGRESSORS:
            return
    elif hasattr(regressor, "fit") and hasattr(regressor, "predict"):
        return
    raise MethodIncompatibility(
        f"{function}: regressor={regressor!r} is neither one of {_REGRESSORS} "
        "nor an object with fit and predict.",
        recovery_hint="Use regressor='gp', 'spline' or a scikit-learn regressor.",
    )


def _predict(
    regressor: Any, X: np.ndarray, y: np.ndarray, X_new: np.ndarray
) -> np.ndarray:
    """Fit ``E[y | X]`` and predict at ``X_new``. Inputs are standardised."""
    if not isinstance(regressor, str):
        from sklearn.base import clone

        model = clone(regressor) if hasattr(regressor, "get_params") else regressor
        model.fit(X, y)
        return np.asarray(model.predict(X_new), dtype=float).reshape(-1)
    if regressor == "gp":
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(
            0.1, (1e-10, 1e1)
        )
        with warnings.catch_warnings():
            # A hyperparameter at its bound is a flat or noise-free fit, not
            # a failure.
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp = GaussianProcessRegressor(kernel=kernel, random_state=0).fit(X, y)
        return np.asarray(gp.predict(X_new), dtype=float)
    if regressor == "linear":
        A, B = X, X_new
    else:
        from sklearn.preprocessing import SplineTransformer

        basis = SplineTransformer(
            n_knots=7, degree=3, knots="quantile", extrapolation="linear"
        ).fit(X)
        A, B = basis.transform(X), basis.transform(X_new)
    A = np.column_stack([np.ones(len(A)), A])
    B = np.column_stack([np.ones(len(B)), B])
    return np.asarray(B @ _lstsq(A, y, rcond=None)[0])


def _independence(
    u: np.ndarray, V: np.ndarray, test: str, hsic_rule: str = "dhsic"
) -> Tuple[float, float]:
    """Statistic and p-value of ``u`` independent of the columns of ``V``."""
    u = u.reshape(-1, 1)
    if test == "kci":
        return _k.kci_marginal(V, u)
    lingam = hsic_rule == "lingam"
    bandwidth = _k.median_bandwidth_lingam if lingam else _k.median_bandwidth
    kernels = []
    for M in (u, V):
        D2 = _k.squared_distances(M)
        kernels.append(np.exp(-D2 / (2.0 * bandwidth(D2) ** 2)))
    stat = len(u) * _k.hsic_statistic(kernels)
    moments = _k.hsic_gamma_moments_pairs if lingam else _k.hsic_gamma_moments
    return stat, _k.gamma_pvalue(stat, *moments(kernels))


def _complete(data: pd.DataFrame, names: Sequence[str], function: str) -> np.ndarray:
    frame = data[list(names)]
    text = [c for c in names if not pd.api.types.is_numeric_dtype(frame[c])]
    if text:
        raise MethodIncompatibility(
            f"{function}: an additive-noise model needs numeric columns; "
            f"{text} are not.",
            recovery_hint="Drop them, or recode them as numbers.",
            diagnostics={"non_numeric_columns": text},
        )
    require_finite(frame, list(names), function=f"sp.{function}")
    X = frame.dropna().to_numpy(dtype=float)
    if len(X) < 20:
        raise DataInsufficient(
            f"{function}: {len(X)} complete rows; at least 20 needed.",
            recovery_hint="Use more rows.",
            diagnostics={"n_rows": int(len(X))},
        )
    check_gaussian_columns(X, list(names), function)
    return _k.standardize(X)


# --------------------------------------------------------------------- #
#  Two variables
# --------------------------------------------------------------------- #


@dataclass
class ANMResult(ResultProtocolMixin):
    """Outcome of :func:`anm`.

    Attributes
    ----------
    x, y : str
        The two variables.
    direction : str
        ``"x -> y"`` or ``"y -> x"`` (with the names), ``"undecided"`` when
        neither direction is rejected, ``"neither"`` when both are.
    pvalue_forward, pvalue_backward : float
        Independence of residual and regressor in ``x -> y`` and in
        ``y -> x``. A small value speaks against that direction.
    statistic_forward, statistic_backward : float
    pvalue_independent : float
        Independence of ``x`` and ``y`` themselves. If it is large there is
        no edge to orient.
    alpha : float
    n_obs : int

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(-1, 1, size=200)
    >>> df = pd.DataFrame({"x": x, "y": x**3 + x + 0.2 * rng.uniform(-1, 1, 200)})
    >>> res = sp.anm(df, "x", "y", regressor="spline")
    >>> res.direction
    'x -> y'
    """

    _citation_keys = ("hoyer2008nonlinear",)

    x: str
    y: str
    direction: str
    pvalue_forward: float
    pvalue_backward: float
    statistic_forward: float
    statistic_backward: float
    pvalue_independent: float
    alpha: float
    n_obs: int
    model_info: Dict[str, Any] = field(default_factory=dict)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per direction."""
        return pd.DataFrame(
            {
                "direction": [f"{self.x} -> {self.y}", f"{self.y} -> {self.x}"],
                "statistic": [self.statistic_forward, self.statistic_backward],
                "pvalue": [self.pvalue_forward, self.pvalue_backward],
                "rejected": [
                    self.pvalue_forward <= self.alpha,
                    self.pvalue_backward <= self.alpha,
                ],
            }
        )

    def summary(self) -> str:
        """Printed form."""
        lines = [
            "Additive-noise model: cause or effect",
            "=" * 60,
            f"n = {self.n_obs}   independence of {self.x} and {self.y}: "
            f"p = {self.pvalue_independent:.4g}",
            "-" * 60,
            f"{'direction':<28}{'statistic':>12}{'p-value':>12}",
        ]
        for r in self.tidy().itertuples(index=False):
            lines.append(f"{r.direction:<28}{r.statistic:>12.4f}{r.pvalue:>12.4g}")
        lines += ["-" * 60, f"Direction at {self.alpha:g}: {self.direction}"]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def anm(
    data: pd.DataFrame,
    x: str,
    y: str,
    *,
    regressor: Union[Literal["gp", "spline", "linear"], Any] = "gp",
    test: Literal["hsic", "kci"] = "hsic",
    alpha: float = 0.05,
    split: bool = False,
    seed: int = 0,
) -> ANMResult:
    """
    Tell cause from effect between two variables with an additive-noise model.

    Fits ``y = f(x) + e`` and ``x = g(y) + u`` and tests each residual
    against its regressor. The direction whose residual is independent of
    the regressor is the causal one, if the effect is additive in an
    independent noise and no third variable drives both.

    Parameters
    ----------
    data : pd.DataFrame
        One row per observation; rows with a missing value are dropped.
    x, y : str
        The two numeric columns.
    regressor : {'gp', 'spline', 'linear'} or estimator, default 'gp'
        Regression used in both directions: a Gaussian process with its
        hyperparameters at the marginal-likelihood maximum, a cubic
        regression spline, a straight line, or any object with ``fit`` and
        ``predict``. ``'gp'`` takes seconds at 1,000 rows, ``'spline'``
        milliseconds.
    test : {'hsic', 'kci'}, default 'hsic'
        Independence test: :func:`sp.hsic_test` with the median bandwidth
        or the marginal :func:`sp.kci_test`.
    alpha : float, default 0.05
        Level at which a direction is rejected.
    split : bool, default False
        Fit on one random half of the rows and test on the other. The
        residuals are then not tied to the rows they were fitted on, at
        the price of half the sample.
    seed : int, default 0
        Seed of the split.

    Returns
    -------
    ANMResult

    Notes
    -----
    Both columns are standardised first. With ``test="kci"`` and the
    Gaussian process the two p-values are those of ``causal-learn``'s
    ``ANM().cause_or_effect`` on the standardised data.

    Not rejecting a direction is not evidence for it: small samples reject
    nothing, and linear Gaussian data reject neither direction at any
    sample size.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> x = rng.normal(size=200)
    >>> df = pd.DataFrame({"x": x, "y": np.tanh(2 * x) + 0.2 * rng.normal(size=200)})
    >>> sp.anm(df, "x", "y").direction
    'x -> y'

    Linear relations with Gaussian noise have no direction to find:

    >>> df["y"] = x + rng.normal(size=200)
    >>> sp.anm(df, "x", "y", regressor="linear").direction
    'undecided'

    References
    ----------
    [@hoyer2008nonlinear]
    """
    check_columns(data, {"x": x, "y": y}, function="sp.anm")
    if x == y:
        raise MethodIncompatibility(
            f"anm: x and y are both {x!r}.", recovery_hint="Name two columns."
        )
    check_alpha(alpha, "anm")
    _check_regressor(regressor, "anm")
    if test not in ("hsic", "kci"):
        raise MethodIncompatibility(
            f"anm: test={test!r} is not 'hsic' or 'kci'.",
            recovery_hint="Use test='hsic'.",
        )
    Z = _complete(data, [x, y], "anm")
    n = len(Z)
    fit_rows: np.ndarray
    test_rows: np.ndarray
    fit_rows = test_rows = np.arange(n)
    if split:
        order = np.random.default_rng(seed).permutation(n)
        fit_rows, test_rows = np.sort(order[: n // 2]), np.sort(order[n // 2 :])
    out = []
    for cause, effect in ((0, 1), (1, 0)):
        c, e = Z[:, [cause]], Z[:, effect]
        fitted = _predict(regressor, c[fit_rows], e[fit_rows], c[test_rows])
        out.append(_independence(e[test_rows] - fitted, c[test_rows], test))
    (s_f, p_f), (s_b, p_b) = out
    forward, backward = p_f > alpha, p_b > alpha
    if forward and backward:
        direction = "undecided"
    elif not forward and not backward:
        direction = "neither"
    else:
        direction = f"{x} -> {y}" if forward else f"{y} -> {x}"
    return ANMResult(
        x=x,
        y=y,
        direction=direction,
        pvalue_forward=p_f,
        pvalue_backward=p_b,
        statistic_forward=s_f,
        statistic_backward=s_b,
        pvalue_independent=_independence(Z[:, 1], Z[:, [0]], test)[1],
        alpha=float(alpha),
        n_obs=n,
        model_info={
            "regressor": regressor if isinstance(regressor, str) else repr(regressor),
            "test": test,
            "split": bool(split),
            "seed": int(seed) if split else None,
        },
    )


# --------------------------------------------------------------------- #
#  A graph
# --------------------------------------------------------------------- #


@dataclass
class RESITResult(ResultProtocolMixin):
    """Graph learned by :func:`resit`.

    Attributes
    ----------
    order : list of str
        Causal order, sources first.
    adjacency : pd.DataFrame
        ``adjacency.loc[a, b] == 1`` means ``a -> b``.
    edges : list of (str, str)
        ``(parent, child)`` pairs.
    tests : pd.DataFrame
        One row per edge examined in the pruning step: ``parent``,
        ``child``, ``statistic``, ``pvalue`` of the child's residual
        without that parent, and ``kept``.
    residual_tests : pd.DataFrame
        One row per variable with parents: independence of its final
        residual and the variables before it. Small p-values say that the
        additive-noise model does not fit there.
    alpha : float
    n_obs : int

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> a = rng.uniform(-2, 2, size=250)
    >>> b = a**2 + rng.uniform(-0.5, 0.5, size=250)
    >>> res = sp.resit(pd.DataFrame({"b": b, "a": a}), regressor="spline")
    >>> res.edges
    [('a', 'b')]
    """

    _citation_keys = ("peters2014causal",)

    order: List[str]
    adjacency: pd.DataFrame
    edges: List[Tuple[str, str]]
    tests: pd.DataFrame
    residual_tests: pd.DataFrame
    alpha: float
    n_obs: int
    model_info: Dict[str, Any] = field(default_factory=dict)

    @property
    def names(self) -> List[str]:
        """Variable names, in the order of ``adjacency``."""
        return [str(c) for c in self.adjacency.columns]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The pruning tests."""
        return self.tests.copy()

    def summary(self) -> str:
        """Printed form."""
        lines = [
            "RESIT: additive-noise model graph",
            "=" * 60,
            f"n = {self.n_obs}   alpha = {self.alpha:g}",
            "Causal order: " + " < ".join(self.order),
            "Edges:",
        ]
        lines += [f"  {a} -> {b}" for a, b in self.edges] or ["  (none)"]
        poor = self.residual_tests[self.residual_tests["pvalue"] <= self.alpha]
        if len(poor):
            lines.append(
                "Residual still depends on earlier variables for: "
                + ", ".join(poor["child"])
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def resit(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    alpha: float = 0.05,
    regressor: Union[Literal["gp", "spline", "linear"], Any] = "gp",
    test: Literal["hsic", "kci"] = "hsic",
    hsic_rule: Literal["dhsic", "lingam"] = "dhsic",
) -> RESITResult:
    """
    Learn a directed graph under a nonlinear additive-noise model (RESIT).

    Each variable is ``x_j = f_j(parents) + e_j`` with independent noises
    and no hidden common cause. The sink of such a graph is the variable
    whose residual, after regressing it on all the others, depends least
    on them; the algorithm removes sinks one at a time, which gives a
    causal order, and then drops every parent whose removal leaves the
    residual independent of the earlier variables.

    Unlike ``sp.pc_algorithm`` the result is one directed graph, not an
    equivalence class; the price is the additive-noise assumption. With
    linear relations use ``sp.lingam``.

    Parameters
    ----------
    data : pd.DataFrame
        One row per observation; rows with a missing value are dropped.
    variables : sequence of str, optional
        Columns to use. All numeric columns by default.
    alpha : float, default 0.05
        Level of the pruning tests. A higher level keeps more edges.
    regressor : {'gp', 'spline', 'linear'} or estimator, default 'gp'
        As in :func:`sp.anm`. With several parents ``'spline'`` is
        additive in them, ``'gp'`` is not restricted.
    test : {'hsic', 'kci'}, default 'hsic'
        Independence test of residual and regressors.
    hsic_rule : {'dhsic', 'lingam'}, default 'dhsic'
        Finite-sample details of ``test="hsic"``. ``'dhsic'`` is the test of
        :func:`sp.hsic_test` and R's ``dHSIC``. ``'lingam'`` is that of the
        Python package ``lingam``: the median distance behind the
        bandwidth comes from the first 100 rows with the two middle values
        averaged, and the null moments leave the kernel diagonals out.
        P-values differ by order ``1 / n``.

    Returns
    -------
    RESITResult

    Notes
    -----
    Algorithm 1 of [@peters2014causal]. There are ``d (d - 1)`` regressions
    for ``d`` variables. The columns are standardised first, so the order
    cannot come from their scales.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> a = rng.uniform(-2, 2, size=300)
    >>> b = np.sin(2 * a) + 0.3 * rng.uniform(-1, 1, size=300)
    >>> c = b**2 + 0.3 * rng.uniform(-1, 1, size=300)
    >>> res = sp.resit(pd.DataFrame({"c": c, "b": b, "a": a}), regressor="spline")
    >>> res.order
    ['a', 'b', 'c']
    >>> sorted(res.edges)
    [('a', 'b'), ('b', 'c')]

    References
    ----------
    [@peters2014causal]
    """
    check_alpha(alpha, "resit")
    _check_regressor(regressor, "resit")
    if test not in ("hsic", "kci"):
        raise MethodIncompatibility(
            f"resit: test={test!r} is not 'hsic' or 'kci'.",
            recovery_hint="Use test='hsic'.",
        )
    if hsic_rule not in ("dhsic", "lingam"):
        raise MethodIncompatibility(
            f"resit: hsic_rule={hsic_rule!r} is not 'dhsic' or 'lingam'.",
            recovery_hint="Use hsic_rule='dhsic'.",
        )
    names = list(variables) if variables is not None else numeric_columns(data)
    check_columns(data, {"variables": names}, function="sp.resit")
    if len(names) < 2 or len(set(names)) < len(names):
        raise MethodIncompatibility(
            f"resit: needs at least two distinct numeric columns, got {names}.",
            recovery_hint="Pass variables=[...] with two or more columns.",
        )
    Z = _complete(data, names, "resit")
    d = len(names)

    def residual(j: int, parents: Sequence[int]) -> np.ndarray:
        if not len(parents):
            return Z[:, j]
        P = Z[:, list(parents)]
        return np.asarray(Z[:, j] - _predict(regressor, P, Z[:, j], P))

    left = list(range(d))
    order: List[int] = []
    parents: Dict[int, List[int]] = {}
    while len(left) > 1:
        scores = []
        for j in left:
            rest = [i for i in left if i != j]
            stat, p = _independence(residual(j, rest), Z[:, rest], test, hsic_rule)
            scores.append((stat, p))
        sink = left[_least_dependent(scores, test)]
        left.remove(sink)
        parents[sink] = list(left)
        order.insert(0, sink)
    order.insert(0, left[0])
    parents[left[0]] = []

    tests, final = [], []
    for j in order[1:]:
        before = list(parents[j])
        for k in before:
            keep_out = [i for i in parents[j] if i != k]
            stat, p = _independence(
                residual(j, keep_out), Z[:, before], test, hsic_rule
            )
            if p > alpha:
                parents[j].remove(k)
            tests.append((names[k], names[j], stat, p, p <= alpha))
        stat, p = _independence(residual(j, parents[j]), Z[:, before], test, hsic_rule)
        final.append((names[j], stat, p))
    A = np.zeros((d, d), dtype=int)
    for j, ps in parents.items():
        A[ps, j] = 1
    return RESITResult(
        order=[names[j] for j in order],
        adjacency=pd.DataFrame(A, index=names, columns=names),
        edges=[(names[i], names[j]) for j in order for i in order if A[i, j]],
        tests=pd.DataFrame(
            tests, columns=["parent", "child", "statistic", "pvalue", "kept"]
        ),
        residual_tests=pd.DataFrame(final, columns=["child", "statistic", "pvalue"]),
        alpha=float(alpha),
        n_obs=len(Z),
        model_info={
            "regressor": regressor if isinstance(regressor, str) else repr(regressor),
            "test": test,
            "hsic_rule": hsic_rule if test == "hsic" else None,
        },
    )


def _least_dependent(scores: List[Tuple[float, float]], test: str) -> int:
    """Position of the candidate whose residual depends least on the rest.

    The statistics of one step are on one scale under the median bandwidth;
    the widths of the kernel CI test are not adapted to the data, so there
    the p-value decides, and the statistic among p-values of zero.
    """
    if test == "hsic":
        return int(np.argmin([s for s, _ in scores]))
    return min(range(len(scores)), key=lambda i: (-scores[i][1], scores[i][0]))
