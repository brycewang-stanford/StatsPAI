"""``sp.neural_net``: feed-forward networks fitted by a quasi-Newton method."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import product
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import ConvergenceWarning, MethodIncompatibility
from ._frame import folds_of, read_training
from ._model import PredictionModel, attach, common_fields

__all__ = ["neural_net", "NeuralNetResult"]

_ACTIVATIONS = ("logistic", "tanh", "relu")


class Network:
    """Layers, objective and gradient. Weights are one vector: for each layer
    and each of its units, the bias and then the incoming weights."""

    def __init__(self, sizes: Sequence[int], activation: str, output: str) -> None:
        self.sizes, self.activation, self.output = list(sizes), activation, output
        self.shapes = [
            (self.sizes[i + 1], self.sizes[i] + 1) for i in range(len(sizes) - 1)
        ]
        self.n_weights = int(sum(a * b for a, b in self.shapes))

    def layers(self, w: np.ndarray) -> List[np.ndarray]:
        out, at = [], 0
        for a, b in self.shapes:
            out.append(w[at : at + a * b].reshape(a, b))
            at += a * b
        return out

    def _hidden(self, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.activation == "logistic":
            from scipy.special import expit

            h = expit(s)
            return h, h * (1.0 - h)
        if self.activation == "tanh":
            h = np.tanh(s)
            return h, 1.0 - h**2
        return np.maximum(s, 0.0), (s > 0).astype(float)

    def index(self, w: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """Linear index of the output units."""
        a = Z
        layers = self.layers(w)
        for i, W in enumerate(layers):
            s = a @ W[:, 1:].T + W[:, 0]
            a = self._hidden(s)[0] if i < len(layers) - 1 else s
        return a

    def mean(self, w: np.ndarray, Z: np.ndarray) -> np.ndarray:
        from scipy.special import expit, softmax

        s = self.index(w, Z)
        if self.output == "identity":
            return s[:, 0]
        if self.output == "logistic":
            p = expit(s[:, 0])
            return np.column_stack([1.0 - p, p])
        return np.asarray(softmax(s, axis=1))

    def objective(
        self,
        w: np.ndarray,
        Z: np.ndarray,
        Y: np.ndarray,
        weights: np.ndarray,
        decay: float,
    ) -> Tuple[float, np.ndarray]:
        """Sum of squares, or minus the log likelihood, plus ``decay`` times
        the sum of all squared weights; and its gradient."""
        layers = self.layers(w)
        acts, slopes = [Z], []
        s = Z
        for i, W in enumerate(layers):
            s = acts[-1] @ W[:, 1:].T + W[:, 0]
            if i < len(layers) - 1:
                h, d = self._hidden(s)
                acts.append(h)
                slopes.append(d)
        if self.output == "identity":
            gap = s - Y
            value = float(weights @ (gap**2).sum(axis=1))
            back = 2.0 * gap * weights[:, None]
        elif self.output == "logistic":
            value = float(weights @ (np.logaddexp(0.0, s) - Y * s)[:, 0])
            back = (self._logistic(s) - Y) * weights[:, None]
        else:
            top = s.max(axis=1, keepdims=True)
            norm = top + np.log(np.exp(s - top).sum(axis=1, keepdims=True))
            value = float(weights @ (norm[:, 0] - (Y * s).sum(axis=1)))
            back = (np.exp(s - norm) - Y) * weights[:, None]
        grads: List[np.ndarray] = []
        for i in range(len(layers) - 1, -1, -1):
            G = np.column_stack([back.sum(axis=0), back.T @ acts[i]])
            grads.append(G.ravel())
            if i:
                back = (back @ layers[i][:, 1:]) * slopes[i - 1]
        grad = np.concatenate(grads[::-1]) + 2.0 * decay * w
        return value + decay * float(w @ w), grad

    @staticmethod
    def _logistic(s: np.ndarray) -> np.ndarray:
        from scipy.special import expit

        return np.asarray(expit(s))


@dataclass(repr=False)
class NeuralNetResult(PredictionModel):
    """Network returned by :func:`statspai.neural_net`.

    Attributes
    ----------
    hidden : tuple of int
        Units of each hidden layer.
    decay : float
    weights : list of numpy.ndarray
        One matrix per layer: a row for each unit, its bias first, then the
        weights of the units (or scaled columns) below.
    objective : float
        Fitting criterion at the solution, penalty included.
    starts : numpy.ndarray
        Criterion reached from each random start.
    cv : pandas.DataFrame or None
        Cross-validated error of every network tried.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"a": rng.uniform(-2, 2, 150)})
    >>> d["y"] = np.tanh(2 * d.a) + 0.05 * rng.normal(size=150)
    >>> fit = sp.neural_net(d, "y", ["a"], hidden=3, seed=0)
    >>> fit.test_error(d) < 0.01
    True
    >>> [W.shape for W in fit.weights]
    [(3, 2), (1, 4)]
    """

    _citation_keys = ("rumelhart1986learning",)
    _function = "neural_net"

    hidden: Tuple[int, ...] = (5,)
    activation: str = "logistic"
    decay: float = 0.0
    weights: List[np.ndarray] = field(default_factory=list)
    objective: float = float("nan")
    converged: bool = True
    starts: np.ndarray = field(default_factory=lambda: np.empty(0))
    cv: Optional[pd.DataFrame] = None
    scale: pd.DataFrame = field(default_factory=pd.DataFrame)
    _network: Any = field(default=None, repr=False)
    _outcome_scale: Tuple[float, float] = field(default=(0.0, 1.0), repr=False)

    @property
    def params(self) -> np.ndarray:
        """All weights as one vector, in the order of ``nnet``'s ``wts`` for
        a single hidden layer."""
        return np.concatenate([W.ravel() for W in self.weights])

    def _score(self, frame: pd.DataFrame) -> np.ndarray:
        assert self._predictors is not None
        M = self._predictors.dummies(frame, drop_first=True)[0]
        Z = (M - self.scale["mean"].to_numpy()) / self.scale["sd"].to_numpy()
        out = self._network.mean(self.params, Z)
        mean, sd = self._outcome_scale
        return np.asarray(out * sd + mean if self.classes is None else out)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per weight: ``layer``, ``unit``, ``source``, ``weight``."""
        rows = []
        below = ["bias", *map(str, self.scale.index)]
        for i, W in enumerate(self.weights):
            last = i == len(self.weights) - 1
            for u in range(W.shape[0]):
                name = f"output {u + 1}" if last else f"h{i + 1}.{u + 1}"
                rows += [(i + 1, name, s, v) for s, v in zip(below, W[u])]
            below = ["bias", *(f"h{i + 1}.{u + 1}" for u in range(W.shape[0]))]
        return pd.DataFrame(rows, columns=["layer", "unit", "source", "weight"])

    def summary(self) -> str:
        lines = self._head("Feed-forward neural network")
        sizes = "-".join(map(str, self._network.sizes))
        lines += [
            f"Layers            : {sizes} ({self.activation}), "
            f"{self._network.n_weights} weights",
            f"Weight decay      : {self.decay:g}",
            f"Criterion         : {self.objective:.6g} (best of {len(self.starts)} "
            f"starts, worst {np.max(self.starts):.6g})",
        ]
        if self.cv is not None:
            lines += [
                "",
                self.cv.to_string(index=False, float_format=lambda v: f"{v:.5g}"),
            ]
        return "\n".join(lines)


def _architectures(hidden: Any) -> List[Tuple[int, ...]]:
    many = isinstance(hidden, list)
    out = []
    for h in hidden if many else [hidden]:
        layer = (int(h),) if np.ndim(h) == 0 else tuple(int(v) for v in h)
        if not layer or min(layer) < 1:
            raise MethodIncompatibility(
                "neural_net: hidden must hold positive numbers of units.",
                recovery_hint="hidden=5, hidden=(10, 5), or a list to choose from.",
            )
        out.append(layer)
    return out


def neural_net(
    data: Any,
    y: Optional[str] = None,
    x: Union[None, str, Sequence[str]] = None,
    *,
    formula: Optional[str] = None,
    task: str = "auto",
    hidden: Union[int, Tuple[int, ...], List[Any]] = 5,
    decay: Union[float, Sequence[float]] = 0.01,
    activation: str = "logistic",
    scale: bool = True,
    weights: Optional[str] = None,
    n_starts: int = 5,
    start: Optional[Sequence[float]] = None,
    n_folds: int = 0,
    foldid: Union[None, str, Sequence[Any]] = None,
    seed: Optional[int] = None,
    max_iter: int = 1000,
    tol: float = 1e-8,
) -> NeuralNetResult:
    """Feed-forward neural network for a number or for classes.

    One or more hidden layers of logistic, tanh or rectified units and a
    linear, logistic or softmax output, fitted to all the data at once by a
    quasi-Newton method with gradients from back-propagation
    [@rumelhart1986learning] and a penalty on the squared weights. For the
    moderate samples of empirical work; R equivalent: ``nnet::nnet``.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        Outcome column. Text, categorical and boolean outcomes are classes.
    x : sequence of str
        Predictors. A category enters as indicators of all levels but the
        first.
    formula : str, optional
        ``'y ~ a + b'`` or ``'y ~ .'`` in place of ``y`` and ``x``.
    task : {'auto', 'regression', 'classification'}, default 'auto'
    hidden : int, tuple of int, or list of these, default 5
        Units of the hidden layer; a tuple for several layers; a list of
        networks to choose from by cross-validation.
    decay : float or sequence of float, default 0.01
        Penalty on the sum of squared weights, biases included. Several
        values are chosen from by cross-validation.
    activation : {'logistic', 'tanh', 'relu'}, default 'logistic'
    scale : bool, default True
        Centre the columns, and the outcome of a regression, and divide them
        by their standard deviation. ``nnet`` does not, and its objective is
        then that of ``scale=False``.
    weights : str, optional
        Column of case weights.
    n_starts : int, default 5
        Random starts; the best end point is kept. The criterion has local
        minima, so compare ``starts``.
    start : sequence of float, optional
        Starting weights in the order of ``params``, instead of random ones.
    n_folds : int, default 0
        Folds of the cross-validation over ``hidden`` and ``decay``.
    foldid : str or sequence, optional
        Fold of each row, in place of random ones.
    seed : int, optional
    max_iter : int, default 1000
    tol : float, default 1e-8
        Largest component of the gradient at the solution, relative to the
        criterion per observation.

    Returns
    -------
    NeuralNetResult

    Notes
    -----
    The criterion is ``sum_i w_i (y_i - f_i)^2`` for a regression and minus
    the log likelihood for classes, plus ``decay`` times the sum of squares
    of all weights: the one of ``nnet(linout = TRUE)``,
    ``nnet(entropy = TRUE)`` and ``nnet(softmax = TRUE)``. Two classes have a
    single logistic output. Starting weights are uniform on
    ``[-0.7, 0.7]``.

    Without ``decay`` the criterion often has no minimum at finite weights.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> d = pd.DataFrame(rng.normal(size=(150, 2)), columns=["a", "b"])
    >>> d["y"] = np.where(d.a**2 + d.b > 0.5, "in", "out")
    >>> fit = sp.neural_net(d, "y", ["a", "b"], hidden=4, seed=1)
    >>> bool(fit.test_error(d) < 0.1)
    True

    References
    ----------
    [@rumelhart1986learning]
    """
    if activation not in _ACTIVATIONS:
        raise MethodIncompatibility(
            f"neural_net: activation must be one of {list(_ACTIVATIONS)}, "
            f"got {activation!r}."
        )
    nets = _architectures(hidden)
    decays = [float(v) for v in np.atleast_1d(np.asarray(decay, dtype=float))]
    if min(decays) < 0:
        raise MethodIncompatibility("neural_net: decay must not be negative.")
    if n_starts < 1:
        raise MethodIncompatibility("neural_net: n_starts must be at least 1.")
    t = read_training(data, y, x, formula, task, weights, "neural_net")
    M, names, _ = t.predictors.dummies(t.frame, drop_first=True)
    K = len(t.classes) if t.classes is not None else 0
    output = "identity" if not K else "logistic" if K == 2 else "softmax"
    if K > 2:
        Y = np.eye(K)[t.y.astype(int)]
    else:
        Y = t.y[:, None]
    rng = np.random.default_rng(seed)
    if start is not None and (len(nets) > 1 or len(decays) > 1):
        raise MethodIncompatibility("neural_net: start= needs a single network.")

    def fit(rows: np.ndarray, layers: Tuple[int, ...], penalty: float) -> Any:
        from scipy.optimize import minimize

        mean, sd, out = np.zeros(M.shape[1]), np.ones(M.shape[1]), (0.0, 1.0)
        target = Y[rows]
        if scale:
            s = M[rows].std(axis=0, ddof=1)
            mean, sd = M[rows].mean(axis=0), np.where(s > 0, s, 1.0)
            if not K and target.std() > 0:
                out = (float(target.mean()), float(target.std(ddof=1)))
                target = (target - out[0]) / out[1]
        Z = (M[rows] - mean) / sd
        net = Network([M.shape[1], *layers, K if K > 2 else 1], activation, output)
        if start is not None:
            first: List[np.ndarray] = [np.asarray(start, dtype=float).ravel()]
            if len(first[0]) != net.n_weights:
                raise MethodIncompatibility(
                    f"neural_net: start has {len(first[0])} values, the network "
                    f"{net.n_weights} weights."
                )
        else:
            first = [rng.uniform(-0.7, 0.7, net.n_weights) for _ in range(n_starts)]
        runs = []
        for w0 in first:
            run = minimize(
                net.objective,
                w0,
                args=(Z, target, t.weights[rows], penalty),
                jac=True,
                method="L-BFGS-B",
                options={
                    "maxiter": int(max_iter),
                    "maxfun": 10 * int(max_iter),
                    "maxcor": 30,
                    "ftol": 1e-15,
                    "gtol": tol * len(rows),
                },
            )
            runs.append(run)
        best = min(runs, key=lambda r: float(r.fun))
        return net, best, np.array([float(r.fun) for r in runs]), (mean, sd), out

    grid = list(product(nets, decays))
    table = None
    if n_folds or foldid is not None:
        folds = folds_of(t, data, foldid, n_folds, rng, "neural_net")
        loss = np.zeros((t.n, len(grid)))
        for f in range(folds.max() + 1):
            rest, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            for i, (layers, penalty) in enumerate(grid):
                net, best, _, (mean, sd), out = fit(rest, layers, penalty)
                guess = net.mean(best.x, (M[test] - mean) / sd)
                if K:
                    own = guess[np.arange(len(test)), t.y[test].astype(int)]
                    loss[test, i] = -2.0 * np.log(np.maximum(own, 1e-300))
                else:
                    loss[test, i] = (guess * out[1] + out[0] - t.y[test]) ** 2
        total = t.weights @ loss / t.weights.sum()
        table = pd.DataFrame(
            {
                "hidden": [g[0] for g in grid],
                "decay": [g[1] for g in grid],
                "cv_error": total,
            }
        )
        layers, penalty = grid[int(np.argmin(total))]
    elif len(grid) > 1:
        raise MethodIncompatibility(
            "neural_net: several networks or decays need cross-validation.",
            recovery_hint="Pass n_folds=5.",
        )
    else:
        layers, penalty = grid[0]
    net, best, ends, (mean, sd), out = fit(np.arange(t.n), layers, penalty)
    slope = float(np.abs(best.jac).max()) / t.n
    converged = bool(slope <= 1e-4)
    if not converged:
        warnings.warn(
            f"neural_net: the best run stopped after {best.nit} iterations with a "
            f"gradient of {slope:.2g} per row; raise max_iter or decay.",
            ConvergenceWarning,
            stacklevel=2,
        )
    result = NeuralNetResult(
        **common_fields(t),
        hidden=layers,
        activation=activation,
        decay=penalty,
        weights=[W.copy() for W in net.layers(best.x)],
        objective=float(best.fun),
        converged=converged,
        starts=ends,
        cv=table,
        scale=pd.DataFrame({"mean": mean, "sd": sd}, index=names),
        model_info={
            "output": output,
            "seed": seed,
            "rows_dropped": int(len(t.keep) - t.n),
        },
        _network=net,
        _outcome_scale=out,
    )
    return attach(result, t, data, "neural_net", decay=penalty, seed=seed)
