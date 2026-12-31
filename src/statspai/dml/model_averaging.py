r"""Model-averaging double/debiased machine learning (Ahrens et al. 2025).

Standard DML picks a single nuisance learner for the outcome regression
:math:`\ell_0(X) = E[Y|X]` and the treatment conditional mean
:math:`m_0(X) = E[D|X]`. Getting that choice wrong degrades the
:math:`\sqrt n`-rate consistency of the target parameter
:math:`\theta_0`, so applied researchers commonly run DML under several
candidates and inspect agreement.

Ahrens, Hansen, Schaffer and Wiemann (2025, *JAE*) formalise this as
**stacking with cross-fitting**: combine candidate nuisance learners
via constrained least squares (CLS) on cross-fitted predictions, then
plug the stacked nuisance into the standard PLR moment equation.

This module implements three variants:

* ``weight_rule="short_stacking"`` — the paper's *short-stacking* recipe
  (default). For each nuisance, solve

  .. math::

     \min_{w_1,\dots,w_J}\; \sum_{i=1}^n
        \Bigl(Y_i - \sum_{j=1}^J w_j\,\hat\ell^{(j)}_{I^c_{k(i)}}(X_i)\Bigr)^2
        \quad\text{s.t.}\quad w_j\ge 0,\ \sum_j w_j = 1

  where :math:`\hat\ell^{(j)}_{I^c_k}` is the cross-fitted prediction
  from candidate ``j`` (Ahrens et al. 2025, eq. 7). The stacked
  out-of-fold prediction is :math:`\hat\ell^{\mathrm{stack}}_i =
  \sum_j \hat w_j \hat\ell^{(j)}_{I^c_{k(i)}}(X_i)`. Same for
  :math:`\hat m^{\mathrm{stack}}`. The PLR estimator is

  .. math::

     \hat\theta = \frac{\sum_i (Y_i - \hat\ell^{\mathrm{stack}}_i)
                              (D_i - \hat m^{\mathrm{stack}}_i)}
                       {\sum_i (D_i - \hat m^{\mathrm{stack}}_i)^2}

  with the standard PLR sandwich variance — the moment equation is
  Neyman-orthogonal so the variance does not require a between-candidate
  covariance correction.

* ``weight_rule="single_best"`` — :math:`w_j \in \{0,1\}` (Ahrens et al.
  2025, footnote 8): pick the candidate with the lowest cross-fitted
  nuisance MSE. Asymptotically equivalent to the best learner under
  van der Laan & Dudoit (2003) conditions.

* ``weight_rule="inverse_risk"`` / ``"equal"`` — convenience baselines
  that ARE NOT in Ahrens et al. (2025). They compute per-candidate
  :math:`\hat\theta_k` first, then weight by :math:`1/\mathrm{MSE}_k`
  (or uniformly), and report the influence-function-based variance of
  the weighted average. Use ``"short_stacking"`` if you want the paper's
  approach; ``"inverse_risk"`` is kept for backwards compatibility and
  as a quick check against more rigorous stacking.

Pooled stacking (eq. 8 of the paper) and conventional per-fold stacking
(eq. 6) are not yet implemented — short-stacking dominates on the small-
:math:`J` regime that fits ``sp.dml_model_averaging`` use cases (the
paper recommends short-stacking when :math:`J \ll n`, §3).

References
----------
Ahrens, A., Hansen, C.B., Schaffer, M.E. and Wiemann, T. (2025).
    "Model Averaging and Double Machine Learning."
    *Journal of Applied Econometrics*, 40(3), 249-269.
    DOI 10.1002/jae.3103. [@ahrens2025model]
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns, without_zero_weights
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._learners import learner_class_name
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.results import CausalResult
from ..exceptions import (
    ColumnNotFound,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
)
from ._base import _DoubleMLBase

__all__ = ["dml_model_averaging", "model_averaging_dml", "DMLAveragingResult"]


def _default_candidates() -> List[Tuple[Any, Any, str]]:
    """Return a reasonable default roster of (g, m, label) triples."""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LassoCV, RidgeCV

    from ..core._unit_learners import standardized, tree_units

    return [
        (
            # random_state=0: cyclic descent uses no randomness, but without
            # it scikit-learn draws a seed from NumPy's global generator
            standardized(LassoCV(cv=5, random_state=0)),
            standardized(LassoCV(cv=5, random_state=0)),
            "lasso",
        ),
        (standardized(RidgeCV()), standardized(RidgeCV()), "ridge"),
        (
            tree_units(
                RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
            ),
            tree_units(
                RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
            ),
            "rf",
        ),
        (
            tree_units(GradientBoostingRegressor(n_estimators=200, random_state=0)),
            tree_units(GradientBoostingRegressor(n_estimators=200, random_state=0)),
            "gbm",
        ),
    ]


def _require_dataframe(value: Any, name: str, context: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise MethodIncompatibility(
            f"{context}: `{name}` must be a pandas DataFrame.",
            diagnostics={"context": context, name: type(value).__name__},
        )
    if value.empty:
        raise DataInsufficient(
            f"{context}: `{name}` is empty.",
            diagnostics={"context": context, name: len(value)},
        )
    return value


def _require_column_name(value: Any, name: str, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise MethodIncompatibility(
            f"{context}: `{name}` must be a non-empty column name.",
            diagnostics={"context": context, name: repr(value)},
        )
    return value


def _coerce_column_list(value: Any, name: str, context: str) -> List[str]:
    if isinstance(value, str):
        out = [value]
    else:
        try:
            out = list(value)
        except TypeError as exc:
            raise MethodIncompatibility(
                f"{context}: `{name}` must be a column name or list of columns.",
                diagnostics={"context": context, name: repr(value)},
            ) from exc
    if not out:
        raise MethodIncompatibility(
            "At least one covariate required",
            diagnostics={"context": context, name: out},
        )
    bad = [col for col in out if not isinstance(col, str) or not col]
    if bad:
        raise MethodIncompatibility(
            f"{context}: `{name}` must contain only non-empty column names.",
            diagnostics={"context": context, name: out, "invalid_columns": bad},
        )
    return out


def _require_columns(
    data: pd.DataFrame,
    columns: Union[Mapping[str, Any], Sequence[str]],
    context: str,
) -> None:
    check_columns(
        data,
        columns,
        function=context,
        extra_diagnostics={"context": context},
    )


def _require_string_option(value: Any, name: str, context: str) -> str:
    if not isinstance(value, str):
        raise MethodIncompatibility(
            f"{context}: `{name}` must be a string option.",
            diagnostics={"context": context, name: repr(value)},
        )
    out = value.lower().strip()
    if not out:
        raise MethodIncompatibility(
            f"{context}: `{name}` must be a non-empty string option.",
            diagnostics={"context": context, name: repr(value)},
        )
    return out


def _require_int_at_least(
    value: Any,
    name: str,
    context: str,
    minimum: int,
) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"{context}: `{name}` must be an integer >= {minimum}.",
            diagnostics={"context": context, name: repr(value), "minimum": minimum},
        )
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{context}: `{name}` must be an integer >= {minimum}.",
            diagnostics={"context": context, name: repr(value), "minimum": minimum},
        ) from exc
    if out < minimum:
        raise MethodIncompatibility(
            f"{context}: `{name}` must be >= {minimum}.",
            diagnostics={"context": context, name: out, "minimum": minimum},
        )
    return out


def _require_open_unit_float(value: Any, name: str, context: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"{context}: `{name}` must be a number in (0, 1).",
            diagnostics={"context": context, name: repr(value)},
        )
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{context}: `{name}` must be a number in (0, 1).",
            diagnostics={"context": context, name: repr(value)},
        ) from exc
    if not np.isfinite(out) or not 0.0 < out < 1.0:
        raise MethodIncompatibility(
            f"{context}: `{name}` must be in (0, 1).",
            diagnostics={"context": context, name: out},
        )
    return out


def _finite_array(
    value: Any, name: str, context: str, ndim: int, nan_ok: bool = False
) -> np.ndarray:
    try:
        out = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{context}: `{name}` must be numeric.",
            diagnostics={"context": context, name: repr(value)},
        ) from exc
    if out.ndim != ndim:
        raise MethodIncompatibility(
            f"{context}: `{name}` must be {ndim}-D.",
            diagnostics={"context": context, name: repr(value), "shape": out.shape},
        )
    if not np.all(np.isfinite(out) | (nan_ok & np.isnan(out))):
        raise MethodIncompatibility(
            f"{context}: `{name}` contains non-finite values.",
            diagnostics={"context": context, name: out.shape},
        )
    return out


def _validate_candidates(
    candidates: Optional[List[Tuple[Any, Any, str]]],
    context: str,
) -> List[Tuple[Any, Any, str]]:
    cand = list(candidates) if candidates is not None else _default_candidates()
    if len(cand) == 0:
        raise MethodIncompatibility(
            "No candidate nuisance models supplied",
            diagnostics={"context": context},
        )
    labels: List[str] = []
    out: List[Tuple[Any, Any, str]] = []
    for idx, item in enumerate(cand):
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise MethodIncompatibility(
                "Each candidate must be a (ml_g, ml_m, label) triple.",
                diagnostics={"context": context, "candidate_index": idx},
            )
        ml_g, ml_m, label = item
        label = _require_column_name(label, "candidate_label", context)
        labels.append(label)
        out.append((ml_g, ml_m, label))
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise MethodIncompatibility(
            "Candidate labels must be unique.",
            diagnostics={"context": context, "duplicate_labels": duplicates},
        )
    return out


class DMLAveragingResult(CausalResult):
    """CausalResult extended with per-candidate and weight details.

    Attributes stored in ``model_info``:

    * ``candidates``  — list of candidate labels.
    * ``theta_k``     — per-candidate :math:`\\hat\\theta` (only meaningful
      for the non-stacking weight rules).
    * ``se_k``        — per-candidate SE.
    * ``mse_k``       — per-candidate nuisance risk (g + m).
    * ``weights``     — averaging or stacking weights.
    * ``weights_g`` / ``weights_m`` — separate stacking weights per
      nuisance under ``weight_rule="short_stacking"``.
    * ``weight_rule`` — how the weights were computed.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> from sklearn.linear_model import LassoCV, RidgeCV
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> X = rng.normal(size=(n, 5))
    >>> d = X[:, 0] + rng.normal(size=n)
    >>> y = 1.0 * d + X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d,
    ...                    **{f"x{j}": X[:, j] for j in range(5)}})
    >>> candidates = [(LassoCV(), LassoCV(), "lasso"),
    ...               (RidgeCV(), RidgeCV(), "ridge")]
    >>> r = sp.dml_model_averaging(df, y="y", treat="d",
    ...                            covariates=[f"x{j}" for j in range(5)],
    ...                            candidates=candidates, n_folds=3)
    >>> isinstance(r, sp.DMLAveragingResult)
    True
    >>> sorted(r.model_info["weights_m"])  # CLS stacking weights
    ['lasso', 'ridge']
    """


def _fit_candidate_plr(
    Y: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    ml_g: Any,
    ml_m: Any,
    n_folds: int,
    seed: int,
    sample_weight: Optional[np.ndarray] = None,
    splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit one PLR candidate; return (yhat, dhat, y_resid, d_resid, mse_g, mse_m).

    Both the cross-fitted predictions ``yhat / dhat`` AND the residuals
    are needed: residuals feed into the per-candidate ``θ̂_k`` for the
    inverse-risk / equal / single_best weight rules; predictions feed
    into the CLS short-stacking weight rule.

    When ``sample_weight`` is supplied the nuisance learners are fit
    with ``sample_weight=`` (falling back to unweighted fit if the
    learner doesn't accept it) and the reported MSE is the weighted MSE.
    """
    from sklearn.base import clone
    from sklearn.model_selection import KFold

    if splits is None:
        splits = list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X))
    n = len(Y)
    yhat = np.zeros(n)
    dhat = np.zeros(n)

    def _fit(
        learner: Any,
        Xfit: np.ndarray,
        yfit: np.ndarray,
        wfit: Optional[np.ndarray],
    ) -> Any:
        clf = clone(learner)
        if wfit is None:
            clf.fit(Xfit, yfit)
            return clf
        try:
            clf.fit(Xfit, yfit, sample_weight=wfit)
        except TypeError:  # pragma: no cover
            import warnings  # pragma: no cover

            warnings.warn(  # pragma: no cover
                f"{learner_class_name(learner)}.fit does not accept "
                f"sample_weight; falling back to unweighted nuisance fit.",
                RuntimeWarning,
                stacklevel=4,
            )
            clf.fit(Xfit, yfit)
        return clf

    for tr, te in splits:
        wtr = sample_weight[tr] if sample_weight is not None else None
        g = _fit(ml_g, X[tr], Y[tr], wtr)
        yhat[te] = _DoubleMLBase._predict_nuisance(g, X[te], Y, "ml_g")

        m = _fit(ml_m, X[tr], D[tr], wtr)
        dhat[te] = _DoubleMLBase._predict_nuisance(m, X[te], D, "ml_m")

    y_resid = Y - yhat
    d_resid = D - dhat
    if sample_weight is None:
        mse_g = float(np.mean(y_resid**2))
        mse_m = float(np.mean(d_resid**2))
    else:
        W = float(np.sum(sample_weight))
        mse_g = float(np.sum(sample_weight * y_resid**2) / W)
        mse_m = float(np.sum(sample_weight * d_resid**2) / W)
    return yhat, dhat, y_resid, d_resid, mse_g, mse_m


def _solve_cls_weights(
    target: np.ndarray,
    predictions: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve constrained least squares for stacking weights.

    minimise ``Σ w_obs · (target - predictions @ w)²`` s.t. ``w_j ≥ 0,
    Σ w_j = 1`` — where ``w_obs`` defaults to 1 (unweighted CLS).

    Exact for ``K <= 12`` candidates (support enumeration, see
    :func:`_cls_exact`); otherwise SLSQP, falling back -- with a warning --
    to the single best candidate if it fails to converge.
    """
    from scipy.optimize import minimize

    target = _finite_array(target, "target", "_solve_cls_weights", ndim=1)
    predictions = _finite_array(
        predictions,
        "predictions",
        "_solve_cls_weights",
        ndim=2,
    )
    if predictions.shape[0] != len(target) or predictions.shape[1] == 0:
        raise MethodIncompatibility(
            "_solve_cls_weights: predictions must have shape (n, K) with K > 0.",
            diagnostics={
                "context": "_solve_cls_weights",
                "target_length": len(target),
                "prediction_shape": predictions.shape,
            },
        )
    K = predictions.shape[1]
    sw = (
        np.ones(len(target))
        if sample_weight is None
        else _finite_array(sample_weight, "sample_weight", "_solve_cls_weights", 1)
    )
    if len(sw) != len(target):
        raise MethodIncompatibility(
            "_solve_cls_weights: sample_weight must match target length.",
            diagnostics={
                "context": "_solve_cls_weights",
                "target_length": len(target),
                "weight_length": len(sw),
            },
        )
    if np.any(sw < 0) or sw.sum() <= 0:
        raise MethodIncompatibility(
            "_solve_cls_weights: sample_weight must be non-negative with "
            "positive total mass.",
            diagnostics={
                "context": "_solve_cls_weights",
                "weight_sum": float(sw.sum()),
            },
        )

    from ..core._units import binary_scale

    size = float(binary_scale(np.std(target)))  # SLSQP's ftol is absolute
    target, predictions = target / size, predictions / size
    exact = _cls_exact(target, predictions, sw)
    if exact is not None:
        return exact

    def loss(w: np.ndarray) -> float:
        r = target - predictions @ w
        return float(np.sum(sw * r * r))

    def grad(w: np.ndarray) -> np.ndarray:
        r = target - predictions @ w
        return np.asarray(-2.0 * predictions.T @ (sw * r), dtype=float)

    w0 = np.full(K, 1.0 / K)
    bounds = [(0.0, 1.0)] * K
    constraints = [
        {
            "type": "eq",
            "fun": lambda w: float(np.sum(w) - 1.0),
            "jac": lambda w: np.ones(K),
        }
    ]
    res = minimize(
        loss,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-10},
    )
    if not res.success:
        import warnings

        warnings.warn(
            "short_stacking: the constrained least-squares solver did not "
            f"converge ({res.message}); using the single best candidate.",
            RuntimeWarning,
            stacklevel=3,
        )
        weighted_sse = np.sum(
            sw[:, None] * (target[:, None] - predictions) ** 2,
            axis=0,
        )
        w = np.zeros(K)
        w[int(np.argmin(weighted_sse))] = 1.0
        return w
    w = np.clip(res.x, 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.full(K, 1.0 / K)


_CLS_EXACT_MAX_K = 12


def _cls_exact(
    target: np.ndarray, predictions: np.ndarray, sw: np.ndarray
) -> Optional[np.ndarray]:
    """Exact solution of ``min ||y - F w||_W^2`` s.t. ``w >= 0, sum w = 1``.

    The problem is a convex QP; its optimum is the equality-constrained
    least-squares solution on its own support. For ``K <= 12`` candidates
    every support is enumerated (at most 4095 tiny KKT solves) and the
    best non-negative solution is returned, so the weights are exact rather
    than an optimiser's approximation (``ddml``'s ``nnls1`` solves the same
    QP with ``quadprog``). Returns None for larger ``K`` or a singular
    Gram matrix.
    """
    from itertools import combinations

    n, K = predictions.shape
    if K > _CLS_EXACT_MAX_K:
        return None
    sq = np.sqrt(sw)
    E = (target[:, None] - predictions) * sq[:, None]  # residual of each candidate
    G = E.T @ E  # ||y - F w||^2 = w' G w when sum w = 1
    if _matrix_rank(G) < K:
        return None
    best, best_val = None, np.inf
    for size in range(1, K + 1):
        for S in combinations(range(K), size):
            idx = list(S)
            GS = G[np.ix_(idx, idx)]
            u = np.linalg.solve(GS, np.ones(size))
            wS = u / u.sum()
            if np.any(wS < -1e-14):
                continue
            w = np.zeros(K)
            w[idx] = np.clip(wS, 0.0, None)
            val = float(w @ G @ w)
            if val < best_val - 1e-15 * abs(val):
                best, best_val = w, val
    return best


def _cluster_plr_score(
    y_resid: np.ndarray,
    d_resid: np.ndarray,
    codes: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    sizes: List[int],
    sample_weight: Optional[np.ndarray],
) -> Tuple[float, np.ndarray, float]:
    """Cluster-weighted PLR solution, its score and Jacobian.

    The one-way case of Chiang, Kato, Ma and Sasaki (2022) as ``sp.dml``
    computes it (``_DoubleMLBase._cluster_theta_se``), so that one candidate
    under ``cluster=`` returns the numbers of ``sp.dml(cluster=)``: with
    ``psi = psi_a * theta + psi_b``, ``psi_a = -d_resid**2`` and
    ``psi_b = d_resid * y_resid``, each fold's sums are divided by the
    number of clusters in its test set.
    """
    psi_a = -(d_resid**2)
    psi_b = d_resid * y_resid
    if sample_weight is not None:
        w = sample_weight * (len(sample_weight) / float(np.sum(sample_weight)))
        psi_a, psi_b = w * psi_a, w * psi_b
    num = sum(np.sum(psi_b[test]) / m for (_, test), m in zip(splits, sizes))
    den = sum(np.sum(psi_a[test]) / m for (_, test), m in zip(splits, sizes))
    if abs(den) < 1e-12:
        raise ConvergenceFailure(  # pragma: no cover
            "dml_model_averaging cluster=: score denominator is ~0.",
            diagnostics={"context": "dml_model_averaging"},
        )
    theta = float(-num / den)
    return theta, psi_a * theta + psi_b, float(den / len(splits))


def _cluster_score_cov(
    psi_k: np.ndarray,
    psi_l: np.ndarray,
    codes: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    sizes: List[int],
) -> float:
    """``K^-1 sum_k |I_k|^-1 sum_{g in I_k} S_kg S_lg`` of within-cluster
    score sums ``S``; with ``psi_k is psi_l`` this is ``Gamma`` of the
    one-way cluster variance ``Gamma / (J^2 G)``."""
    total = 0.0
    for (_, test), m in zip(splits, sizes):
        s_k = np.bincount(codes[test], weights=psi_k[test])
        s_l = s_k if psi_l is psi_k else np.bincount(codes[test], weights=psi_l[test])
        total += float(np.sum(s_k * s_l)) / m
    return total / len(splits)


def _aggregate_reps(
    reps: List["DMLAveragingResult"], alpha: float, n_rep: int
) -> "DMLAveragingResult":
    """Median over repeated cross-fitting, as ``sp.dml(n_rep=)`` reports it:
    ``theta = median_r theta_r`` and
    ``se^2 = median_r (se_r^2 + (theta_r - theta)^2)``."""
    from .._deferred import stats as sp_stats

    thetas = np.array([float(r.estimate) for r in reps])
    ses = np.array([float(r.se) for r in reps])
    theta = float(np.median(thetas))
    se = float(np.sqrt(np.median(ses**2 + (thetas - theta) ** 2)))
    z = sp_stats.norm.ppf(1 - alpha / 2)
    info: Dict[str, Any] = dict(reps[0].model_info)
    # Rep-specific arrays do not describe the aggregate.
    info.pop("_y_resid", None)
    info.pop("_d_resid", None)
    labels = info["candidates"]
    complete = [r for r in reps if r.model_info["candidates"] == labels]
    for key in ("weights", "weights_g", "weights_m", "mse_k"):
        if key in info:
            info[key] = {
                lab: float(np.mean([r.model_info[key][lab] for r in complete]))
                for lab in labels
            }
    for key in ("theta_k", "se_k"):
        info[key] = {
            lab: float(np.median([r.model_info[key][lab] for r in complete]))
            for lab in labels
        }
    info["n_rep"] = int(n_rep)
    info["theta_reps"] = thetas.tolist()
    info["se_reps"] = ses.tolist()
    return DMLAveragingResult(
        method=reps[0].method,
        estimand="theta",
        estimate=theta,
        se=se,
        pvalue=float(2 * sp_stats.norm.sf(abs(theta / se))) if se > 0 else float("nan"),
        ci=(theta - z * se, theta + z * se),
        alpha=alpha,
        n_obs=int(reps[0].n_obs),
        model_info=info,
    )


@accepts_aliases(weights="sample_weight")
@_expands_categorical("covariates")
def dml_model_averaging(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: Sequence[str],
    candidates: Optional[List[Tuple[Any, Any, str]]] = None,
    n_folds: int = 5,
    seed: int = 0,
    weight_rule: str = "short_stacking",
    alpha: float = 0.05,
    sample_weight: Optional[Any] = None,
    fold_indices: Optional[Any] = None,
    n_rep: int = 1,
    *,
    cluster: Optional[str] = None,
) -> DMLAveragingResult:
    """Model-averaging / stacking DML-PLR estimator.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome column.
    treat : str
        Continuous-or-binary treatment column.
    covariates : list of str
        Covariate columns ``X``.
    candidates : list of (ml_g, ml_m, label), optional
        Candidate nuisance learners.  ``ml_g`` regresses ``y`` on ``X``;
        ``ml_m`` regresses ``treat`` on ``X``.  Defaults to a Lasso/Ridge/
        RandomForest/GradientBoosting roster.
    n_folds : int, default 5
        Cross-fitting folds per candidate.
    seed : int, default 0
    weight_rule : {"short_stacking", "single_best", "inverse_risk", "equal"}
        How to combine candidate nuisance predictions or estimates.

        * ``"short_stacking"`` *(default; Ahrens et al. 2025 eq. 7)*  —
          solve constrained least squares on cross-fitted predictions
          for each nuisance separately (``ŷ`` and ``D̂``), produce
          stacked nuisances, plug into the PLR moment equation.
        * ``"single_best"`` — Ahrens et al. (2025, fn. 8): pick the
          candidate with lowest joint nuisance MSE.
        * ``"inverse_risk"`` — :math:`w_k \\propto 1/(\\text{MSE}_g +
          \\text{MSE}_m)`. Convenience baseline; **not** in the paper.
        * ``"equal"`` — :math:`w_k = 1/K`. Convenience baseline; **not**
          in the paper.

        For the non-stacking rules (``inverse_risk`` / ``equal`` /
        ``single_best``) the function computes per-candidate
        :math:`\\hat\\theta_k` and reports the weighted average with a
        between-candidate-covariance-corrected SE; for
        ``"short_stacking"`` it reports the standard PLR sandwich SE on
        the stacked-nuisance score (Neyman orthogonality is preserved).
    alpha : float, default 0.05
        Two-sided CI level.
    sample_weight : np.ndarray | pd.Series | str, optional
        Per-observation weights. If supplied, every nuisance fit uses
        ``sample_weight=`` (with a graceful fallback warning if the
        learner does not accept it), the CLS stacking objective becomes
        weighted least squares, and the PLR moment + sandwich variance
        use weighted sums. The MSE used for ``inverse_risk`` /
        ``single_best`` weighting is also the weighted MSE.
    fold_indices : array-like or str, optional
        Explicit cross-fitting fold per row (column name or array of length
        ``len(data)``). Overrides ``n_folds`` / ``seed``; every candidate
        uses the same partition. Requires ``n_rep=1``.
    n_rep : int, default 1
        Repetitions of the cross-fitting, with seeds ``seed, seed + 1, ...``.
        With ``n_rep > 1`` the estimate is the median over repetitions and
        ``se**2 = median(se_r**2 + (theta_r - theta)**2)``, the aggregation
        of ``sp.dml(n_rep=)``. ``model_info`` then holds ``theta_reps`` and
        ``se_reps``; the reported weights are means over repetitions.
    cluster : str, optional
        Column of cluster identifiers for one-way cluster-robust inference
        (Chiang, Kato, Ma and Sasaki 2022, as ``sp.dml(cluster=)``). Folds
        are formed over whole clusters, the estimate is the cluster-weighted
        solution of the score, and the standard error is built from
        within-cluster score sums. One candidate with ``cluster=`` returns
        the estimate and standard error of ``sp.dml(cluster=)`` with that
        learner. Two-way clustering, the IV-type score and survey designs
        are in ``sp.dml``, which short-stacks a roster passed as
        ``ml_g=[...]``, ``ml_m=[...]``.

    Returns
    -------
    DMLAveragingResult
        With the weighted :math:`\\hat\\theta`, SE, CI, and per-candidate
        diagnostics under ``result.model_info``.

    Notes
    -----
    .. versionchanged:: 1.62.0
        The default lasso and ridge candidates are fitted on standardised
        covariates, and the trees on covariates of order one, so the estimate
        does not depend on their units. Candidates passed in are fitted as they
        are.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> from sklearn.linear_model import LassoCV, RidgeCV
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> X = rng.normal(size=(n, 5))
    >>> d = X[:, 0] + rng.normal(size=n)
    >>> y = 1.0 * d + X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d,
    ...                    **{f"x{j}": X[:, j] for j in range(5)}})
    >>> candidates = [(LassoCV(), LassoCV(), "lasso"),
    ...               (RidgeCV(), RidgeCV(), "ridge")]
    >>> r = sp.dml_model_averaging(df, y="y", treat="d",
    ...                            covariates=[f"x{j}" for j in range(5)],
    ...                            candidates=candidates, n_folds=3)
    >>> type(r).__name__
    'DMLAveragingResult'
    >>> sorted(r.model_info["weights_g"])  # CLS stacking weights for E[Y|X]
    ['lasso', 'ridge']
    >>> sorted(r.model_info["weights_m"])  # CLS stacking weights for E[D|X]
    ['lasso', 'ridge']
    >>> print(r.summary())  # doctest: +SKIP
    """
    from .._deferred import stats as sp_stats

    context = "dml_model_averaging"
    data = _require_dataframe(data, "data", context)
    y = _require_column_name(y, "y", context)
    treat = _require_column_name(treat, "treat", context)
    covariates = _coerce_column_list(covariates, "covariates", context)
    _require_columns(
        data, {"y": y, "treat": treat, "covariates": list(covariates)}, context
    )
    valid_rules = {"short_stacking", "single_best", "inverse_risk", "equal"}
    weight_rule = _require_string_option(weight_rule, "weight_rule", context)
    if weight_rule not in valid_rules:
        raise MethodIncompatibility(
            f"weight_rule must be one of {sorted(valid_rules)}, "
            f"got {weight_rule!r}",
            diagnostics={
                "context": context,
                "weight_rule": weight_rule,
                "valid_rules": sorted(valid_rules),
            },
        )
    n_folds = _require_int_at_least(n_folds, "n_folds", context, 2)
    seed = _require_int_at_least(seed, "seed", context, 0)
    alpha = _require_open_unit_float(alpha, "alpha", context)
    n_rep = _require_int_at_least(n_rep, "n_rep", context, 1)
    if cluster is not None and not isinstance(cluster, str):
        raise MethodIncompatibility(
            f"{context}: cluster must name one column; two-way clustering "
            "is available in sp.dml(cluster=[c1, c2]) only.",
            recovery_hint="Pass cluster='col' for one-way clustering, or "
            "short-stack in sp.dml: ml_g=[...], ml_m=[...], cluster=[c1, c2].",
            diagnostics={"context": context, "cluster": repr(cluster)},
        )
    if cluster is not None:
        _require_columns(data, {"cluster": cluster}, context)
    if n_rep > 1:
        if fold_indices is not None:
            raise MethodIncompatibility(
                f"{context}: explicit fold_indices require n_rep=1; pass one "
                "partition, or drop fold_indices to repeat the cross-fitting.",
                diagnostics={"context": context, "n_rep": n_rep},
            )
        reps = [
            dml_model_averaging(
                data,
                y=y,
                treat=treat,
                covariates=covariates,
                candidates=candidates,
                n_folds=n_folds,
                seed=seed + rep,
                weight_rule=weight_rule,
                alpha=alpha,
                sample_weight=sample_weight,
                n_rep=1,
                cluster=cluster,
            )
            for rep in range(n_rep)
        ]
        return _aggregate_reps(reps, alpha, n_rep)

    cand = _validate_candidates(candidates, context)

    # Drop rows with any missing value in y, treat, covariates *and*
    # sample_weight so the dropna mask aligns. NaNs would otherwise
    # silently poison the cross-fitted residuals (sklearn learners would
    # either raise or produce NaN predictions, after which
    # ``denom < 1e-12`` cannot detect the problem).
    cols = [y, treat] + list(covariates)
    work = data[cols].copy()
    if cluster is not None:
        work["__cl__"] = data[cluster].to_numpy()
    if fold_indices is not None:
        if isinstance(fold_indices, str):
            _require_columns(data, {"fold_indices": fold_indices}, context)
            work["__fold__"] = data[fold_indices].to_numpy()
        else:
            fi_arr = np.asarray(fold_indices)
            if fi_arr.ndim != 1 or len(fi_arr) != len(data):
                raise MethodIncompatibility(
                    f"fold_indices must be 1-D of length {len(data)}.",
                    diagnostics={"context": context},
                )
            work["__fold__"] = fi_arr
    if sample_weight is not None:
        if isinstance(sample_weight, str):
            if sample_weight not in data.columns:
                raise ColumnNotFound.from_missing(
                    {"sample_weight": sample_weight},
                    data.columns,
                    context=context,
                    extra_diagnostics={
                        "context": context,
                        "sample_weight": sample_weight,
                    },
                )
            work["__sw__"] = _finite_array(
                data[sample_weight],
                "sample_weight",
                context,
                1,
                nan_ok=True,
            )
        else:
            arr = _finite_array(sample_weight, "sample_weight", context, 1, nan_ok=True)
            if arr.ndim != 1 or len(arr) != len(data):
                raise MethodIncompatibility(  # pragma: no cover
                    f"sample_weight must be 1-D of length {len(data)}; "
                    f"got shape {arr.shape}",
                    diagnostics={
                        "context": context,
                        "expected_length": len(data),
                        "shape": arr.shape,
                    },
                )
            work["__sw__"] = arr
        work["__sw__"] = without_zero_weights(
            work["__sw__"],
            function="dml_model_averaging",
            label="sample_weight",
            say_missing=True,
        )
    clean = work.dropna()
    n_dropped = len(data) - len(clean)
    Y = clean[y].to_numpy(dtype=float)
    D = clean[treat].to_numpy(dtype=float)
    X = clean[list(covariates)].to_numpy(dtype=float)
    if not np.isfinite(Y).all() or not np.isfinite(D).all() or not np.isfinite(X).all():
        raise MethodIncompatibility(
            "dml_model_averaging: y, treat, and covariates must be finite "
            "after dropping missing values.",
            diagnostics={"context": context},
        )
    if "__sw__" in clean.columns:
        sw = clean["__sw__"].to_numpy(dtype=float)
        if np.any(sw < 0):
            raise MethodIncompatibility(  # pragma: no cover
                "sample_weight must be non-negative",
                diagnostics={"context": context},
            )
        if not np.isfinite(sw).all():
            raise MethodIncompatibility(  # pragma: no cover
                "sample_weight contains non-finite values",
                diagnostics={"context": context},
            )
        if sw.sum() <= 0:
            raise MethodIncompatibility(
                "sp.dml_model_averaging: sample_weight has zero total mass",
                diagnostics={"context": context},
            )
        sw = sw * (len(sw) / sw.sum())  # w and c * w are the same penalised fit
    else:
        sw = None
    n = len(Y)
    if n == 0:
        raise DataInsufficient(  # pragma: no cover
            "No rows remain after dropping missing values in y / treat / "
            "covariates. Check the input data.",
            diagnostics={"context": context, "n_dropped_missing": int(n_dropped)},
        )
    if n < n_folds:
        raise DataInsufficient(
            f"n_folds={n_folds} exceeds the usable sample size n={n}.",
            diagnostics={"context": context, "n_obs": int(n), "n_folds": n_folds},
        )
    if n != len(D) or n != X.shape[0]:  # pragma: no cover — defensive
        raise MethodIncompatibility(
            "Inconsistent row counts between y, treat, covariates",
            diagnostics={
                "context": context,
                "n_y": len(Y),
                "n_d": len(D),
                "n_x": X.shape[0],
            },
        )

    splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
    if "__fold__" in clean.columns:
        fold_codes = clean["__fold__"].to_numpy()
        labels_f = np.unique(fold_codes)
        if len(labels_f) < 2:
            raise MethodIncompatibility(
                "sp.dml_model_averaging: fold_indices must define at least two folds.",
                diagnostics={"context": context},
            )
        idx_all = np.arange(len(clean))
        splits = [
            (idx_all[fold_codes != k], idx_all[fold_codes == k]) for k in labels_f
        ]
        n_folds = len(splits)

    # One-way clustering: folds over whole clusters (the resampling of
    # sp.dml(cluster=), down to the factorize order and the KFold seed).
    codes: Optional[np.ndarray] = None
    sizes: List[int] = []
    n_clusters = 0
    if cluster is not None:
        codes = pd.factorize(clean["__cl__"])[0]
        n_clusters = int(codes.max()) + 1
        if n_clusters < n_folds:
            raise DataInsufficient(
                f"{context} cluster=: {n_clusters} clusters cannot fill "
                f"n_folds={n_folds} cluster-level folds.",
                diagnostics={
                    "context": context,
                    "n_clusters": n_clusters,
                    "n_folds": n_folds,
                },
            )
        if splits is not None:
            per_cluster = pd.Series(fold_codes).groupby(codes).nunique()
            if (per_cluster > 1).any():
                raise MethodIncompatibility(
                    f"{context} cluster=: the supplied fold_indices split a "
                    "cluster across folds; every cluster must lie in one fold.",
                    diagnostics={
                        "context": context,
                        "n_split_clusters": int((per_cluster > 1).sum()),
                    },
                )
        else:
            from sklearn.model_selection import KFold

            kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = [
                (
                    np.flatnonzero(~np.isin(codes, test_cl)),
                    np.flatnonzero(np.isin(codes, test_cl)),
                )
                for _, test_cl in kf.split(np.zeros(n_clusters))
            ]
        sizes = [len(np.unique(codes[test])) for _, test in splits]

    # --- Stage 1: fit every candidate, collect cross-fitted predictions and
    # per-candidate diagnostics. We need both predictions (for stacking)
    # and residuals (for per-candidate θ̂_k under non-stacking rules).
    yhat_mat: List[np.ndarray] = []
    dhat_mat: List[np.ndarray] = []
    thetas: List[float] = []
    ses: List[float] = []
    mses: List[float] = []
    labels: List[str] = []
    resids: List[Tuple[np.ndarray, np.ndarray, float]] = []

    for ml_g, ml_m, label in cand:
        yhat, dhat, y_r, d_r, mse_g, mse_m = _fit_candidate_plr(
            Y,
            D,
            X,
            ml_g,
            ml_m,
            n_folds,
            seed,
            sample_weight=sw,
            splits=splits,
        )
        if sw is None:
            denom = float(np.sum(d_r**2))
        else:
            denom = float(np.sum(sw * d_r**2))
        if denom < 1e-12:
            # Candidate produced a degenerate first stage (m̂ ≈ D in
            # mean square). Skip it so it does not poison the stacking
            # design matrix.
            continue  # pragma: no cover
        if codes is not None:
            assert splits is not None
            theta_k, psi, J = _cluster_plr_score(y_r, d_r, codes, splits, sizes, sw)
            gamma = _cluster_score_cov(psi, psi, codes, splits, sizes)
            var_k = gamma / (J**2 * n_clusters)
        elif sw is None:
            theta_k = float(np.sum(d_r * y_r) / denom)
            psi = (y_r - theta_k * d_r) * d_r
            J = -np.mean(d_r**2)
            var_k = float(np.mean(psi**2) / (J**2) / n)
        else:
            theta_k = float(np.sum(sw * d_r * y_r) / denom)
            psi = (y_r - theta_k * d_r) * d_r
            # Weighted Z-estimator variance (sandwich) for candidate k.
            num = float(np.sum((sw**2) * (psi**2)))
            var_k = num / (denom**2)
        ses.append(np.sqrt(max(var_k, 0.0)))
        thetas.append(theta_k)
        mses.append(mse_g + mse_m)
        labels.append(label)
        resids.append((y_r, d_r, theta_k))
        yhat_mat.append(yhat)
        dhat_mat.append(dhat)

    if not labels:
        raise ConvergenceFailure(  # pragma: no cover
            "No candidate produced a finite estimate",
            diagnostics={"context": context, "n_candidates": len(cand)},
        )

    thetas_arr = np.array(thetas)
    ses_arr = np.array(ses)
    mses_arr = np.array(mses)
    yhat_arr = np.column_stack(yhat_mat)  # n × K
    dhat_arr = np.column_stack(dhat_mat)  # n × K

    z = sp_stats.norm.ppf(1 - alpha / 2)
    weights_g: Optional[np.ndarray] = None
    weights_m: Optional[np.ndarray] = None

    # --- Stage 2: combine. Two paths.
    if weight_rule == "short_stacking":
        # Solve CLS for each nuisance independently (paper §3, eq. 7).
        weights_g = _solve_cls_weights(Y, yhat_arr, sample_weight=sw)
        weights_m = _solve_cls_weights(D, dhat_arr, sample_weight=sw)
        y_resid_stack = Y - yhat_arr @ weights_g
        d_resid_stack = D - dhat_arr @ weights_m
        if sw is None:
            denom = float(np.sum(d_resid_stack**2))
        else:
            denom = float(np.sum(sw * d_resid_stack**2))
        if denom < 1e-12:
            raise ConvergenceFailure(  # pragma: no cover
                "short_stacking: stacked first stage is degenerate "
                f"(Σ d_resid² ≈ {denom:.2e}). All candidate m̂ predict D "
                "near-perfectly; consider richer covariates or a "
                "different roster.",
                diagnostics={"context": context, "denom": denom},
            )
        if codes is not None:
            assert splits is not None
            theta_avg, psi_stack, J_stack = _cluster_plr_score(
                y_resid_stack, d_resid_stack, codes, splits, sizes, sw
            )
            gamma = _cluster_score_cov(psi_stack, psi_stack, codes, splits, sizes)
            var_avg = gamma / (J_stack**2 * n_clusters)
        elif sw is None:
            theta_avg = float(np.sum(y_resid_stack * d_resid_stack) / denom)
            psi_stack = (y_resid_stack - theta_avg * d_resid_stack) * d_resid_stack
            J_stack = -float(np.mean(d_resid_stack**2))
            var_avg = (
                float(np.mean(psi_stack**2) / (J_stack**2) / n)
                if abs(J_stack) > 1e-10
                else float("nan")
            )
        else:
            theta_avg = float(np.sum(sw * y_resid_stack * d_resid_stack) / denom)
            psi_stack = (y_resid_stack - theta_avg * d_resid_stack) * d_resid_stack
            # Weighted Z-estimator variance (sandwich): same recipe as
            # weighted PLR — Σ w² ψ² / (Σ w d²)².
            num = float(np.sum((sw**2) * (psi_stack**2)))
            var_avg = num / (denom**2)
        se_avg = float(np.sqrt(max(var_avg, 0.0)))
        # Reported "weights" = stacking weights for m (the moment-equation
        # denominator's nuisance) — the more identification-relevant set.
        # Keep both ``weights_g``/``weights_m`` for transparency.
        w = weights_m
    else:
        # Per-candidate-θ̂ averaging (legacy / convenience).
        if weight_rule == "equal":
            w = np.ones_like(thetas_arr) / len(thetas_arr)
        elif weight_rule == "single_best":
            w = np.zeros_like(thetas_arr)
            w[int(np.argmin(mses_arr))] = 1.0
        else:  # inverse_risk
            inv = 1.0 / np.clip(mses_arr, 1e-12, None)
            w = inv / inv.sum()

        theta_avg = float(np.sum(w * thetas_arr))

        # Variance: cross-candidate influence-function covariance.
        # Unweighted: each candidate k's IF is φ_k,i = ψ_k,i / J_k where
        # J_k = -E[d_resid_k²] and ψ_k,i = (y_resid_k,i - θ̂_k d_resid_k,i)
        # · d_resid_k,i. Storing φ/√n in ``phi_matrix`` makes
        # ``phi_matrix.T @ phi_matrix`` ≈ (1/n) Σ φ_k φ_l, then dividing
        # by n gives Var(θ̂_avg).
        # Weighted: per-candidate weighted Z-estimator gives
        # Var(θ̂_k) = Σ w_i² ψ_k,i² / (Σ w_i d_resid_k,i²)². For the
        # cross-product we use Σ_kl = Σ w_i² ψ_k,i ψ_l,i / (denom_k · denom_l).
        K_cand = len(thetas_arr)
        if codes is not None:
            # Cluster covariance of the candidates' estimates:
            # Sigma_kl = Gamma_kl / (J_k J_l G), Gamma_kl from the
            # within-cluster sums of the two candidates' scores.
            assert splits is not None
            scores = [
                _cluster_plr_score(y_r, d_r, codes, splits, sizes, sw)
                for y_r, d_r, _ in resids
            ]
            sigma_kl = np.zeros((K_cand, K_cand))
            for k in range(K_cand):
                for l_ in range(k, K_cand):
                    gamma_kl = _cluster_score_cov(
                        scores[k][1], scores[l_][1], codes, splits, sizes
                    )
                    sigma_kl[k, l_] = sigma_kl[l_, k] = gamma_kl / (
                        scores[k][2] * scores[l_][2] * n_clusters
                    )
            var_avg = float(w @ sigma_kl @ w)
        elif sw is None:
            phi_matrix = np.zeros((n, K_cand))
            for k, (y_r, d_r, theta_k) in enumerate(resids):
                J_k = -np.mean(d_r**2)
                phi_matrix[:, k] = (y_r - theta_k * d_r) * d_r / (J_k * np.sqrt(n))
            cov_scaled = phi_matrix.T @ phi_matrix
            var_avg = float(w @ cov_scaled @ w) / n
        else:
            psi_matrix = np.zeros((n, K_cand))
            denoms = np.zeros(K_cand)
            for k, (y_r, d_r, theta_k) in enumerate(resids):
                psi_matrix[:, k] = (y_r - theta_k * d_r) * d_r
                denoms[k] = float(np.sum(sw * d_r**2))
            # Σ_kl = Σ_i sw_i² ψ_k,i ψ_l,i  /  (denom_k · denom_l)
            scaled_psi = (sw[:, None]) * psi_matrix
            sigma_kl = scaled_psi.T @ scaled_psi  # = Σ_i sw_i² ψ_k,i ψ_l,i
            sigma_kl = sigma_kl / np.outer(denoms, denoms)
            var_avg = float(w @ sigma_kl @ w)
        se_avg = float(np.sqrt(max(var_avg, 0.0)))

    ci = (theta_avg - z * se_avg, theta_avg + z * se_avg)
    pvalue = (
        float(2 * sp_stats.norm.sf(abs(theta_avg / se_avg)))
        if se_avg > 0
        else float("nan")
    )

    model_info: Dict[str, Any] = {
        "method": "Model-averaging DML (PLR)",
        "candidates": labels,
        "theta_k": dict(zip(labels, thetas_arr.tolist())),
        "se_k": dict(zip(labels, ses_arr.tolist())),
        "mse_k": dict(zip(labels, mses_arr.tolist())),
        "weights": dict(zip(labels, w.tolist())),
        "weight_rule": weight_rule,
        "n_folds": n_folds,
        "n_rep": 1,
        "n_obs": int(n),
        "n_dropped_missing": int(n_dropped),
        "alpha": alpha,
        "citation": (
            "Ahrens, A., Hansen, C.B., Schaffer, M.E. and Wiemann, T. (2025). "
            "Model Averaging and Double Machine Learning. "
            "Journal of Applied Econometrics 40(3):249-269. DOI 10.1002/jae.3103."
        ),
    }
    if codes is not None:
        model_info["cluster"] = cluster
        model_info["n_clusters"] = n_clusters
        model_info["fold_source"] = (
            "user_fold_indices" if fold_indices is not None else "cluster_kfold"
        )
    if weights_g is not None and weights_m is not None:
        model_info["weights_g"] = dict(zip(labels, weights_g.tolist()))
        model_info["weights_m"] = dict(zip(labels, weights_m.tolist()))
        # Stacked cross-fitted residuals, so conventions that differ only in
        # the final regression (e.g. ddml's OLS of y_r on d_r with an
        # intercept) can be reproduced from the same nuisances.
        model_info["_y_resid"] = y_resid_stack
        model_info["_d_resid"] = d_resid_stack

    return DMLAveragingResult(
        method="DML (PLR) with model averaging",
        estimand="theta",
        estimate=theta_avg,
        se=se_avg,
        pvalue=pvalue,
        ci=ci,
        alpha=alpha,
        n_obs=int(n),
        model_info=model_info,
    )


# R-style alias
model_averaging_dml = dml_model_averaging
