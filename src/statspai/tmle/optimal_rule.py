"""Optimal individualised treatment rule and the mean outcome under it.

The rule sends everyone to the arm with the best predicted outcome given the
rule covariates. Its value ``E[Y(d)]`` is estimated by cross-validated TMLE:
the rule and the nuisances are learnt on the training folds and the value is
targeted and averaged on the rows left out, so the rule is never judged on
the rows that chose it [@vanderlaan2015targeted; @luedtke2016super].

With a budget the rule treats those with the largest positive gains until the
treated share reaches it, and the influence function of the value has the
extra term ``-tau {d(V) - kappa}``, ``tau`` the gain at the margin
[@luedtke2016optimal].
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns, weight_rule
from ..core._covariates import _expand_test_frame, expand_covariate_list
from ..core.results import CausalResult
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from . import _fluctuation as fl
from ._targeting import cluster_se

__all__ = ["optimal_rule", "OptimalRuleResult"]

_FN = "optimal_rule"


class OptimalRuleResult(CausalResult):
    """Value of the estimated rule, with the rule itself.

    Returned by :func:`optimal_rule`. ``detail`` has the value of the rule,
    the value of every fixed arm and the differences; ``assignment`` the
    cross-fitted choice for every row; :meth:`predict` the choice for new
    units by the rule refitted on all rows.

    Parameters
    ----------
    assignment : DataFrame, optional
        One row per observation: the chosen arm, the treatment probabilities
        of the rule and the predicted gains.
    rule : callable, optional
        ``DataFrame -> (probabilities, gains)`` of the full-sample rule.
    **kwargs
        Passed to :class:`~statspai.core.results.CausalResult`.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=400), "a": rng.integers(0, 2, 400)})
    >>> d["y"] = d["a"] * d["x"] + rng.normal(size=400)
    >>> r = sp.optimal_rule(d, "y", "a", ["x"], outcome_learner="linear",
    ...                     propensity_learner="linear", blip_learner="linear")
    >>> r.predict(pd.DataFrame({"x": [-2.0, 2.0]})).tolist()
    [0, 1]
    """

    def __init__(
        self,
        *args: Any,
        assignment: Optional[pd.DataFrame] = None,
        rule: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.assignment = assignment
        self._rule = rule

    def predict(self, newdata: pd.DataFrame, type: str = "arm") -> Any:
        """The rule for new units.

        ``type='arm'`` gives the arm, ``'prob'`` the probability of each arm
        (fractional only where a budget splits ties), ``'gain'`` the predicted
        gain of each arm over the reference arm.
        """
        prob, gain, index, levels = self._rule(newdata)
        if type == "arm":
            return pd.Series(
                np.asarray(levels, dtype=object)[prob.argmax(axis=1)], index=index
            ).infer_objects()
        if type not in ("prob", "gain"):
            raise MethodIncompatibility(
                f"optimal_rule: predict(type={type!r}) is unknown.",
                recovery_hint="Use 'arm', 'prob' or 'gain'.",
            )
        return pd.DataFrame(prob if type == "prob" else gain, index, columns=levels)


class _Rule:
    """Nuisances, gains and the decision threshold learnt on one sample."""

    def __init__(self, s: "_Settings", rows: np.ndarray, seed: int) -> None:
        self.s = s
        self.q, self.g = _nuisances(s, rows, seed)
        pseudo = np.empty((len(rows), s.K))
        inner = fl.draw_folds(len(rows), s.inner_folds, seed, s.code[rows], None, _FN)
        if inner is None:
            pseudo[:] = _scores(s, rows, self.q, self.g)
        else:
            for tr, te in fl.fold_splits(inner, len(rows)):
                q, g = _nuisances(s, rows[tr], seed)
                pseudo[te] = _scores(s, rows[te], q, g)
        w = None if s.weighted is False else s.w[rows]
        self.gain_of = [
            (
                None
                if k == s.ref
                else fl.fit_learner(
                    s.blip_learner,
                    s.V[rows],
                    s.sign * (pseudo[:, k] - pseudo[:, s.ref]),
                    w,
                    "regression",
                    seed,
                    s.sl_folds,
                    _FN,
                )
            )
            for k in range(s.K)
        ]
        self.tau, self.share = 0.0, 0.0
        if s.budget is not None:
            self._set_threshold(rows)

    def gains(self, V: np.ndarray) -> np.ndarray:
        """Predicted gain over the reference arm, larger is better."""
        return np.column_stack(
            [np.zeros(len(V)) if f is None else f(V) for f in self.gain_of]
        )

    def _best(self, V: np.ndarray, W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Best arm other than the reference and its gain."""
        G = self.gains(V)
        s = self.s
        if s.min_propensity is not None:
            g = self.g(W)
            shut = g < s.min_propensity
            # nobody is left without an arm: the likeliest one is always open,
            # and under a budget the free arm is
            shut[np.arange(len(V)), g.argmax(axis=1)] = False
            if s.budget is not None:
                shut[:, s.ref] = False
            G = np.where(shut, -np.inf, G)
        base = G[:, s.ref].copy()
        G[:, s.ref] = -np.inf
        arm = G.argmax(axis=1)
        return arm, G[np.arange(len(V)), arm] - np.where(np.isinf(base), -1e300, base)

    def _set_threshold(self, rows: np.ndarray) -> None:
        s = self.s
        _, b = self._best(s.V[rows], s.W[rows])
        w = s.w[rows] / s.w[rows].sum()
        kappa = float(s.budget or 0.0)
        # shares of a sample are compared up to rounding: 90 of 360 is 0.25
        eps = 1e-10
        if w[b > 0].sum() <= kappa + eps:
            return
        # tau = inf{t: P(gain > t) <= kappa}
        order = np.argsort(-b, kind="stable")
        cum = np.cumsum(w[order])
        at = min(int(np.searchsorted(cum, kappa + eps, side="right")), len(b) - 1)
        self.tau = float(b[order][at])
        tied = self._tied(b)
        left = kappa - w[(b > self.tau) & ~tied].sum()
        self.share = 0.0 if left <= eps else float(left / w[tied].sum())

    def _tied(self, b: np.ndarray) -> np.ndarray:
        """Gains at the threshold; equal covariates may differ by rounding."""
        return np.asarray(np.abs(b - self.tau) <= 1e-12 * abs(self.tau))

    def probabilities(self, V: np.ndarray, W: np.ndarray) -> np.ndarray:
        """``P(arm | V)``: zero or one, or a share at a budget's margin."""
        arm, b = self._best(V, W)
        take = (b > self.tau).astype(float)
        if self.s.budget is not None and self.tau > 0:
            take[self._tied(b)] = self.share
        P = np.zeros((len(V), self.s.K))
        P[np.arange(len(V)), arm] = take
        P[:, self.s.ref] += 1 - take
        return P


class _Settings:
    """The sample and the options, as every step needs them."""

    K: int
    ref: int
    Y: np.ndarray
    code: np.ndarray
    W: np.ndarray
    V: np.ndarray
    w: np.ndarray
    weighted: bool
    scale: fl.OutcomeScale
    bounds: Tuple[float, float]
    sign: float
    budget: Optional[float]
    min_propensity: Optional[float]
    inner_folds: int
    sl_folds: int
    outcome_learner: Any
    propensity_learner: Any
    blip_learner: Any
    known: Optional[np.ndarray]


def _nuisances(s: _Settings, rows: np.ndarray, seed: int) -> Tuple[Any, Any]:
    """``W -> n x K`` outcome regressions and treatment probabilities."""
    task = "classification" if s.scale.binary else "regression"
    fits = []
    for k in range(s.K):
        at = rows[s.code[rows] == k]
        if len(at) < 5:
            raise DataInsufficient(
                f"{_FN}: an arm has {len(at)} rows in a training fold.",
                recovery_hint="Use fewer folds, or merge sparse arms.",
            )
        y = s.Y[at]
        if task == "classification" and np.ptp(y) == 0:
            fits.append(lambda Z, c=float(y[0]): np.full(len(Z), c))
            continue
        w = s.w[at] if s.weighted else None
        fits.append(
            fl.fit_learner(
                s.outcome_learner, s.W[at], y, w, task, seed, s.sl_folds, _FN
            )
        )

    def q(W: np.ndarray) -> np.ndarray:
        return np.column_stack([f(W) for f in fits])

    if s.known is not None:
        return q, None
    w = s.w[rows] if s.weighted else None
    ps = [
        fl.fit_learner(
            s.propensity_learner,
            s.W[rows],
            (s.code[rows] == k).astype(float),
            w,
            "classification",
            seed,
            s.sl_folds,
            _FN,
        )
        for k in range(1 if s.K == 2 else 0, s.K)
    ]

    def g(W: np.ndarray) -> np.ndarray:
        P = np.column_stack([np.clip(f(W), 1e-12, 1.0) for f in ps])
        if s.K == 2:
            return np.column_stack([1 - P, P])
        return np.asarray(P / P.sum(axis=1, keepdims=True))

    return q, g


def _propensity(s: _Settings, rows: np.ndarray, g: Any) -> np.ndarray:
    raw = s.known[rows] if s.known is not None else g(s.W[rows])
    return np.asarray(np.clip(raw, *s.bounds))


def _scores(s: _Settings, rows: np.ndarray, q: Any, g: Any) -> np.ndarray:
    """Doubly robust scores of ``E[Y(k) | W]``, one column per arm."""
    Q = q(s.W[rows])
    P = _propensity(s, rows, g)
    hit = s.code[rows][:, None] == np.arange(s.K)
    return np.asarray(Q + hit / P * (s.Y[rows][:, None] - Q))


@accepts_aliases(seed="random_state")
@weight_rule("optimal_rule", rows=("fold_indices", "propensity"))
def optimal_rule(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: Sequence[str],
    *,
    rule_covariates: Optional[Sequence[str]] = None,
    maximize: bool = True,
    budget: Optional[float] = None,
    min_propensity: Optional[float] = None,
    reference: Any = None,
    outcome_learner: Any = None,
    propensity_learner: Any = None,
    blip_learner: Any = None,
    propensity: Optional[Any] = None,
    estimator: Literal["tmle", "onestep"] = "tmle",
    n_folds: int = 5,
    inner_folds: int = 3,
    fold_indices: Optional[Any] = None,
    propensity_bounds: Tuple[float, float] = (0.01, 0.99),
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    random_state: int = 42,
) -> OptimalRuleResult:
    """Learn who should get which treatment, and what the rule is worth.

    For every arm a regression of doubly robust scores on ``rule_covariates``
    predicts the gain over the reference arm (the blip); the rule picks the
    arm with the best prediction. The mean outcome under the rule is estimated
    by cross-validated TMLE. Counterpart of R ``tmle3mopttx``
    (``tmle3_mopttx_blip_revere``) and of ``polle::policy_learn(type =
    "blip" / "drql")`` with ``policy_eval``.

    Parameters
    ----------
    data : pandas.DataFrame
    y : str
        Outcome, continuous or 0/1.
    treat : str
        Treatment with two or more levels.
    covariates : sequence of str
        Confounders ``W`` of the outcome and the treatment.
    rule_covariates : sequence of str, optional
        The covariates ``V`` that the rule may use. Default: all covariates.
        A shorter list gives a simpler rule and its value, adjusted for all
        of ``covariates``.
    maximize : bool, default True
        ``False`` when a smaller outcome is better.
    budget : float, optional
        Largest share of units that may get an arm other than ``reference``.
        If more units would gain, the ones with the largest gain are treated.
    min_propensity : float, optional
        Realistic rules: an arm is open to a unit only if its estimated
        probability is at least this (or no other arm's is larger). With
        ``budget`` the reference arm is always open.
    reference : level of ``treat``, optional
        The arm that gains are measured against and that costs no budget.
        Default: the smallest level.
    outcome_learner, propensity_learner, blip_learner : optional
        Learners of ``E[Y | A, W]`` (fitted arm by arm), ``P(A | W)`` and the
        gains given ``V``: ``'linear'`` (OLS or logit), a scikit-learn
        estimator, a list of estimators (a Super Learner over them) or
        ``None`` for a Super Learner over a linear model, boosted trees and
        the mean.
    propensity : array-like, optional
        Known treatment probabilities, as in an experiment: one column per
        sorted level, or the probability of level 2 of a two-level treatment.
    estimator : {'tmle', 'onestep'}, default 'tmle'
        Targeted estimator, or the average of the doubly robust scores at the
        chosen arms (the estimator of ``polle::policy_eval``).
    n_folds : int, default 5
        Folds of the evaluation. ``1`` learns and evaluates on the same rows:
        only for simple learners, and the value is then optimistic.
    inner_folds : int, default 3
        Folds for the nuisances behind the scores that train the rule; ``1``
        predicts in sample.
    fold_indices : array-like of int, optional
        Evaluation fold of every row of ``data``, instead of random folds.
    propensity_bounds : tuple of float, default (0.01, 0.99)
        Truncation of the treatment probabilities.
    weights : str, optional
        Sampling weights.
    cluster : str, optional
        Clusters, kept together in the folds and in the standard errors.
    alpha : float, default 0.05
    random_state : int, default 42

    Returns
    -------
    OptimalRuleResult
        ``estimate`` is the value of the rule. ``detail`` adds the value of
        every fixed arm, the gain of the rule over each, and its gain over the
        observed mean. ``assignment`` holds the cross-fitted choices and
        ``predict(newdata)`` applies the rule fitted on all rows.

    Notes
    -----
    If treating costs ``c`` in the units of the outcome, pass ``y - c * treat``
    as the outcome. The normal interval needs that few units are indifferent:
    if the gain is exactly zero for a positive share, the value of the best
    rule is not a smooth parameter, and the interval then covers the value of
    the estimated rule.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 600
    >>> d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    >>> d["a"] = rng.integers(0, 2, n)
    >>> d["y"] = d["z"] + d["a"] * d["x"] + rng.normal(size=n)
    >>> r = sp.optimal_rule(d, "y", "a", ["x", "z"], outcome_learner="linear",
    ...                     propensity_learner="linear", blip_learner="linear")
    >>> 0.2 < r.estimate < 0.6      # E max(x, 0) = 0.399
    True
    >>> round(float(r.assignment["arm"].mean()), 1)
    0.5

    References
    ----------
    Luedtke, A. R. & van der Laan, M. J. (2016). Super-Learning of an Optimal
    Dynamic Treatment Rule. *International Journal of Biostatistics*, 12(1),
    305-332. [@luedtke2016super]

    Luedtke, A. R. & van der Laan, M. J. (2016). Optimal Individualized
    Treatments in Resource-Limited Settings. *International Journal of
    Biostatistics*, 12(1), 283-303. [@luedtke2016optimal]

    van der Laan, M. J. & Luedtke, A. R. (2015). Targeted Learning of the Mean
    Outcome under an Optimal Dynamic Treatment Rule. *Journal of Causal
    Inference*, 3(1), 61-95. [@vanderlaan2015targeted]
    """
    covariates = [covariates] if isinstance(covariates, str) else list(covariates)
    rule_cols = covariates if rule_covariates is None else list(rule_covariates)
    given = [list(covariates), list(rule_cols)]
    data, covariates, info_w = expand_covariate_list(
        data, covariates, function=_FN, treat=treat
    )
    data, rule_cols, info_v = expand_covariate_list(
        data, rule_cols, function=_FN, treat=treat
    )
    _check_options(
        estimator, budget, min_propensity, propensity_bounds, alpha, rule_cols
    )
    check_columns(
        data,
        {
            "y": y,
            "treat": treat,
            "covariates": covariates,
            "rule_covariates": rule_cols,
            "weights": weights,
            "cluster": cluster,
        },
        function=f"sp.{_FN}",
    )
    used = [y, treat, *covariates, *rule_cols] + [c for c in (weights, cluster) if c]
    used = list(dict.fromkeys(used))
    keep = data[used].notna().all(axis=1).to_numpy()
    df = data.loc[keep, used]
    n = len(df)
    s = _Settings()
    levels = sorted(df[treat].unique().tolist())
    s.K = len(levels)
    if not 2 <= s.K <= 20:
        raise MethodIncompatibility(
            f"{_FN}: {treat!r} takes {s.K} values; the rule chooses among 2 to "
            "20 arms.",
            recovery_hint="Use a discrete treatment.",
        )
    if reference is not None and reference not in levels:
        raise MethodIncompatibility(
            f"{_FN}: reference={reference!r} is not a level of {treat!r}.",
            recovery_hint=f"Use one of {levels}.",
        )
    s.ref = 0 if reference is None else levels.index(reference)
    s.code = np.asarray(pd.Categorical(df[treat], categories=levels).codes)
    y_raw = df[y].to_numpy(dtype=float)
    s.scale = fl.OutcomeScale(y_raw, 1e-5)
    s.Y = y_raw
    s.W = df[covariates].to_numpy(dtype=float)
    s.V = df[rule_cols].to_numpy(dtype=float)
    s.weighted = weights is not None
    s.w = np.ones(n)
    if weights is not None:
        s.w = df[weights].to_numpy(dtype=float)
        if not np.isfinite(s.w).all() or (s.w <= 0).any():
            raise MethodIncompatibility(
                f"{_FN}: weights must be finite and positive.",
                recovery_hint="Drop rows of weight zero.",
            )
        s.w = s.w / s.w.mean()
    s.bounds = (float(propensity_bounds[0]), float(propensity_bounds[1]))
    s.sign = 1.0 if maximize else -1.0
    s.budget, s.min_propensity = budget, min_propensity
    s.inner_folds, s.sl_folds = int(inner_folds), 5
    s.outcome_learner = outcome_learner
    s.propensity_learner = propensity_learner
    s.blip_learner = blip_learner
    s.known = _known(propensity, len(data), s.K, keep)
    if min_propensity is not None and s.known is not None:
        raise MethodIncompatibility(
            f"{_FN}: min_propensity restricts estimated probabilities; "
            "propensity was given.",
            recovery_hint="Drop one of the two.",
        )
    cl = pd.factorize(df[cluster])[0] if cluster else None
    folds: Optional[np.ndarray]
    if fold_indices is not None:
        from ..core._validate import validate_fold_indices

        folds = validate_fold_indices(
            fold_indices, len(data), context=f"sp.{_FN}", keep=keep
        )
    else:
        folds = fl.draw_folds(n, int(n_folds), random_state, s.code, cl, _FN)

    P, gain = np.empty((n, s.K)), np.empty((n, s.K))
    Q, g, tau = np.empty((n, s.K)), np.empty((n, s.K)), np.empty(n)
    full: Any = None
    for tr, te in fl.fold_splits(folds, n):
        fit = _Rule(s, tr, random_state)
        P[te] = fit.probabilities(s.V[te], s.W[te])
        gain[te] = fit.gains(s.V[te])
        Q[te] = fit.q(s.W[te])
        g[te] = _propensity(s, te, fit.g)
        tau[te] = fit.tau
        full = fit
    if folds is not None:
        full = _Rule(s, np.arange(n), random_state)

    share = float(np.average(1 - P[:, s.ref], weights=s.w))
    value, ic = _value(s, Q, g, P, estimator)
    if budget is not None:
        ic = ic - s.sign * tau * s.w * ((1 - P[:, s.ref]) - budget)
        # out of fold the treated share is not exactly the budget; clusters of
        # unequal size need a mean of zero
        ic = ic - ic.mean()
    fixed = [_value(s, Q, g, np.eye(s.K)[np.full(n, k)], estimator) for k in range(s.K)]
    mean = float(np.average(y_raw, weights=s.w))
    rows = [("E[Y(rule)]", value, ic)]
    rows += [(f"E[Y({a})]", *fixed[k]) for k, a in enumerate(levels)]
    rows += [
        (f"rule - {a}", value - fixed[k][0], ic - fixed[k][1])
        for k, a in enumerate(levels)
    ]
    rows.append(("rule - observed", value - mean, ic - s.w * (y_raw - mean)))
    se_of = cluster_se(cl, n)
    z = float(stats.norm.ppf(1 - alpha / 2))
    detail = pd.DataFrame(
        [
            {
                "parameter": name,
                "estimate": est,
                "se": (se := float(se_of(f))),
                "pvalue": float(2 * stats.norm.sf(abs(est / se))) if se > 0 else np.nan,
                "ci_lower": est - z * se,
                "ci_upper": est + z * se,
            }
            for name, est, f in rows
        ]
    )
    _warn(g, s.bounds, n)
    head = detail.iloc[0]
    chosen = np.asarray(levels, dtype=object)[P.argmax(axis=1)]
    assignment = pd.DataFrame({"arm": chosen}, index=df.index).infer_objects()
    for k, a in enumerate(levels):
        assignment[f"prob_{a}"] = P[:, k]
    for k, a in enumerate(levels):
        if k != s.ref:
            assignment[f"gain_{a}"] = s.sign * gain[:, k]

    def rule(new: pd.DataFrame) -> Any:
        def columns(which: int, names: List[str], info: Any) -> np.ndarray:
            frame = _expand_test_frame(
                new, given[which], names, info, "OptimalRuleResult.predict"
            )
            if frame[names].isna().any(axis=None):
                raise MethodIncompatibility(
                    "optimal_rule: newdata has missing covariates.",
                    recovery_hint="Drop or impute those rows.",
                )
            return np.asarray(frame[names].to_numpy(dtype=float))

        V = columns(1, rule_cols, info_v)
        W = columns(0, covariates, info_w) if min_propensity else V
        return full.probabilities(V, W), s.sign * full.gains(V), new.index, levels

    info: Dict[str, Any] = {
        "levels": levels,
        "reference": levels[s.ref],
        "rule_covariates": rule_cols,
        "share_by_arm": dict(
            zip(levels, np.average(P, axis=0, weights=s.w).astype(float).tolist())
        ),
        "share_treated": share,
        "budget": budget,
        "threshold": full.tau,
        "estimator": estimator,
        "maximize": maximize,
        "n_folds": 1 if folds is None else int(np.unique(folds).size),
        "influence_functions": pd.DataFrame(
            np.column_stack([f for _, _, f in rows]),
            index=df.index,
            columns=[name for name, _, _ in rows],
        ),
        "propensity_min": float(g.min()),
        "weights": weights,
        "cluster": cluster,
        "se_method": "efficient_influence_function",
    }
    result = OptimalRuleResult(
        method="Optimal treatment rule, "
        + ("cross-validated TMLE" if folds is not None else "TMLE in sample"),
        estimand="E[Y(rule)]",
        estimate=float(head["estimate"]),
        se=float(head["se"]),
        pvalue=float(head["pvalue"]),
        ci=(float(head["ci_lower"]), float(head["ci_upper"])),
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=info,
        _citation_key="optimal_rule",
        assignment=assignment,
        rule=rule,
    )
    from ..output._lineage import attach_provenance

    attach_provenance(
        result,
        function=f"sp.{_FN}",
        params={"y": y, "treat": treat, "covariates": covariates, "budget": budget},
        data=data,
        overwrite=False,
    )
    return result


def _value(
    s: _Settings, Q: np.ndarray, g: np.ndarray, P: np.ndarray, estimator: str
) -> Tuple[float, np.ndarray]:
    """Mean outcome when arm ``k`` is taken with probability ``P[:, k]``."""
    at = np.arange(len(Q))
    H = P[at, s.code] / g[at, s.code]
    if estimator == "onestep":
        score = (P * Q).sum(axis=1) + H * (s.Y - Q[at, s.code])
        psi = float(np.mean(s.w * score))
        return psi, s.w * (score - psi)
    Y, q = s.scale.down(s.Y), s.scale.clip(s.scale.down(Q))
    eps = fl.solve_epsilon(Y, q[at, s.code], H, s.w, _FN)
    moved = s.scale.up(fl.move(q, eps, P / g))
    mean = (P * moved).sum(axis=1)
    psi = float(np.mean(s.w * mean))
    return psi, s.w * (H * (s.Y - moved[at, s.code]) + mean - psi)


def _known(value: Any, n: int, K: int, keep: np.ndarray) -> Optional[np.ndarray]:
    if value is None:
        return None
    p = np.asarray(value, dtype=float)
    if p.ndim == 0:
        p = np.full(n, float(p))
    if p.ndim == 1 and K == 2:
        p = np.column_stack([1 - p, p])
    if p.shape != (n, K) or not np.isfinite(p).all() or (p <= 0).any():
        raise MethodIncompatibility(
            f"{_FN}: propensity must hold positive probabilities, one row per "
            f"row of data and one column per arm ({n}, {K}); got {p.shape}.",
            recovery_hint="Order the columns by the sorted treatment levels.",
        )
    if np.abs(p.sum(axis=1) - 1).max() > 1e-6:
        raise MethodIncompatibility(
            f"{_FN}: the known probabilities do not add up to one in each row.",
            recovery_hint="Give the probability of every arm.",
        )
    return np.asarray(p[keep])


def _check_options(
    estimator: str,
    budget: Optional[float],
    min_propensity: Optional[float],
    bounds: Any,
    alpha: float,
    rule_cols: List[str],
) -> None:
    if estimator not in ("tmle", "onestep"):
        raise MethodIncompatibility(
            f"{_FN}: estimator must be 'tmle' or 'onestep', got {estimator!r}.",
            recovery_hint="Use 'tmle'.",
        )
    shares = {"budget": budget, "min_propensity": min_propensity, "alpha": alpha}
    for name, v in shares.items():
        if v is not None and not 0 < v < 1:
            raise MethodIncompatibility(
                f"{_FN}: {name} must be inside (0, 1), got {v!r}.",
                recovery_hint=f"Leave {name} out, or pass a share such as 0.2.",
            )
    if len(bounds) != 2 or not 0 <= bounds[0] < bounds[1] <= 1:
        raise MethodIncompatibility(
            f"{_FN}: propensity_bounds must be two increasing numbers in [0, 1].",
            recovery_hint="The default is (0.01, 0.99).",
        )
    if not rule_cols:
        raise MethodIncompatibility(
            f"{_FN}: the rule needs at least one covariate.",
            recovery_hint="Without covariates compare the arms with "
            "sp.tmle(estimand='TSM').",
        )


def _warn(g: np.ndarray, bounds: Tuple[float, float], n: int) -> None:
    low = int((g <= bounds[0]).any(axis=1).sum())
    if low > 0.05 * n:
        warnings.warn(
            AssumptionWarning(
                f"{_FN}: {low} of {n} rows have an arm with probability at or "
                f"below {bounds[0]:g}; the value of rules that use it rests on "
                "the outcome model.",
                recovery_hint="Set min_propensity for a realistic rule.",
                diagnostics={"n_low": low},
            ),
            stacklevel=3,
        )


CausalResult._CITATIONS["optimal_rule"] = (
    "@article{luedtke2016super,\n"
    "  title={Super-Learning of an Optimal Dynamic Treatment Rule},\n"
    "  author={Luedtke, Alexander R. and van der Laan, Mark J.},\n"
    "  journal={The International Journal of Biostatistics},\n"
    "  volume={12},\n"
    "  number={1},\n"
    "  pages={305--332},\n"
    "  year={2016},\n"
    "  doi={10.1515/ijb-2015-0052},\n"
    "}"
)
