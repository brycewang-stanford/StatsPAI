"""
Off-Policy Evaluation (OPE) estimators for contextual bandits.

Given logged data :math:`(X_i, A_i, R_i, \\pi_b(A_i | X_i))` collected
under a behaviour policy :math:`\\pi_b`, estimate the value
:math:`V(\\pi_e) = \\mathbb{E}[R | A \\sim \\pi_e]` of an evaluation
policy :math:`\\pi_e`.

Implemented estimators
----------------------
* Direct Method (DM)
* Inverse Propensity Scoring (IPS)
* Self-Normalized IPS (SNIPS) — Swaminathan & Joachims 2015
* Doubly Robust (DR) — Dudík, Langford, Li 2011
* Switch-DR / CAB — Wang, Agarwal, Dudík 2017

References
----------
Dudik, Langford, Li (2011). Doubly robust policy evaluation and
learning. ICML.
Swaminathan & Joachims (2015). The self-normalized estimator for
counterfactual learning. NeurIPS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, TypeVar

import numpy as np

from .._result_serialize import ResultProtocolMixin
from ..core._critical import Z95, level_label
from ..exceptions import MethodIncompatibility

RewardModel = Callable[[np.ndarray, Any], Any]
_T = TypeVar("_T")
_OPE_METHODS = ("DM", "IPS", "SNIPS", "DR", "SWITCH-DR")


def _ope_error(
    message: str,
    *,
    method: str | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> MethodIncompatibility:
    payload = dict(diagnostics or {})
    if method is not None:
        payload.setdefault("method", method)
    return MethodIncompatibility(
        message,
        recovery_hint=(
            "Use one of DM, IPS, SNIPS, DR, or Switch-DR and provide the "
            "required logged-policy arrays."
        ),
        diagnostics=payload,
        alternative_functions=[
            "sp.ope.evaluate",
            "sp.ope.ips",
            "sp.ope.snips",
            "sp.ope.doubly_robust",
        ],
    )


def _require(value: _T | None, name: str, method: str) -> _T:
    if value is None:
        raise _ope_error(
            f"OPE method {method} requires {name}.",
            method=method,
            diagnostics={"missing_argument": name},
        )
    return value


@dataclass
class OPEResult(ResultProtocolMixin):
    """Canonical Off-Policy Evaluation result.

    All `sp.ope.*` and `sp.direct_method/ips/snips/doubly_robust` estimators
    return this class (the policy_learning OPEResult subclass is a thin alias
    that adds an ``estimator`` attribute for back-compat). ``isinstance(res,
    sp.OPEResult)`` therefore holds for results from either entry point.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n, K = 500, 3
    >>> pi_b = np.full((n, K), 1.0 / K)          # uniform behaviour policy
    >>> pi_e = np.tile([0.6, 0.3, 0.1], (n, 1))  # evaluation policy to score
    >>> actions = np.array([rng.choice(K, p=pi_b[i]) for i in range(n)])
    >>> rewards = (actions == 0).astype(float) + rng.normal(0, 0.1, n)
    >>> res = sp.ope.ips(actions, rewards, pi_b, pi_e)
    >>> type(res).__name__
    'OPEResult'
    >>> res.method
    'IPS'
    >>> bool(isinstance(res, sp.OPEResult))
    True
    """

    method: str
    value: float
    se: float
    ci: tuple[float, float]
    diagnostics: dict[str, Any]
    #: ``ci`` has level ``1 - alpha``
    alpha: float = 0.05

    @property
    def estimator(self) -> str:
        """Backwards-compatible alias for :attr:`method`."""
        return self.method

    @property
    def n_obs(self) -> int:
        """Return ``diagnostics['n']`` or ``diagnostics['n_obs']`` if present."""
        return int(self.diagnostics.get("n_obs", self.diagnostics.get("n", 0)))

    def summary(self) -> str:
        lo, hi = self.ci
        return (
            f"OPE({self.method}): V(pi_e) = {self.value:.4f} "
            f"(SE {self.se:.4f}, {level_label(self.alpha)} CI [{lo:.4f}, {hi:.4f}])"
        )


#: This module's name and the top-level name of each estimator.
_API_NAMES = {"ips": ("sp.ope.ips", "sp.ips"), "snips": ("sp.ope.snips", "sp.snips")}


def _policy_matrices(
    actions: np.ndarray, pi_b: Any, pi_e: Any, function: str
) -> tuple[np.ndarray, np.ndarray]:
    """Both policies as ``(n, K)`` arrays, or a typed error.

    ``sp.ope.ips(actions, rewards, pi_b, pi_e)`` takes the logging policy
    first; ``sp.ips(X, A, R, pi_target, pi_behavior)`` takes the
    evaluation policy first, with one logging propensity per row. Only the
    shapes are read: an ``(n, K)`` ``pi_b`` next to a 1-D ``pi_e`` is the
    pattern the other order produces. Values are never inspected.
    """
    n = len(actions)
    pb = np.asarray(pi_b)
    pe = np.asarray(pi_e)
    ok = all(arr.ndim == 2 and arr.shape[0] == n for arr in (pb, pe))
    if ok:
        return pb, pe
    swapped = pb.ndim == 2 and pb.shape[0] == n and pe.ndim == 1
    own, other = _API_NAMES[function]
    shapes = {
        "pi_b_shape": tuple(pb.shape),
        "pi_e_shape": tuple(pe.shape),
        "n": n,
        "function": function,
    }
    if swapped:
        message = (
            f"{own}: pi_b is an {pb.shape} matrix and pi_e is "
            "one number per row, which is what the two arrays look like "
            "when they are passed in the other order."
        )
    else:
        message = (
            f"{own}: pi_b and pi_e must both be (n, K) = "
            f"({n}, K) probability matrices; got {pb.shape} and {pe.shape}."
        )
    hint = (
        f"{own}(actions, rewards, pi_b, pi_e) takes the logging policy "
        "first and both policies as (n, K) matrices of action "
        f"probabilities. {other}(X, A, R, pi_target, pi_behavior) takes "
        "the evaluation policy first and one logging propensity per row. "
        "Swap the two arguments or pass them by keyword."
    )
    raise MethodIncompatibility(
        message,
        recovery_hint=hint,
        diagnostics=shapes,
        alternative_functions=[other],
    )


def direct_method(
    reward_model: RewardModel,
    X: np.ndarray,
    pi_e: np.ndarray,
) -> OPEResult:
    """Plug-in estimator using a fitted reward model ``Q(x, a)``.

    Parameters
    ----------
    reward_model : callable
        ``reward_model(X, a)`` returns the predicted reward
        :math:`E[R \\mid X, A = a]` for every row of ``X`` as a length-``n``
        array. ``a`` is either one action index (an ``int``; the same
        action for every row) or a length-``n`` integer array giving a
        different action per row, and the callable must accept both. A
        fitted regressor is not a ``reward_model``; wrap it, for example
        ``lambda X, a: model.predict(np.column_stack([X, np.broadcast_to(a,
        len(X))]))``. For a valid standard error fit it on data other than
        the rows being evaluated.
    X : array, shape (n, d)
        Contexts, passed to ``reward_model`` unchanged.
    pi_e : array, shape (n, K)
        Evaluation policy: probability of each action at each row.

    Returns
    -------
    OPEResult
        ``value``, ``se``, a normal 95% ``ci`` and ``diagnostics``.
    """
    n, K = pi_e.shape
    V = np.zeros(n)
    for a in range(K):
        V += pi_e[:, a] * reward_model(X, a)
    val = float(V.mean())
    se = float(V.std(ddof=1) / np.sqrt(max(n, 1)))
    _result = OPEResult(
        method="DM",
        value=val,
        se=se,
        ci=(val - Z95 * se, val + Z95 * se),
        diagnostics={"n": int(n)},
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.ope.direct_method",
            params={"n_actions": int(K), "n_obs": int(n)},
            data=None,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


def ips(
    actions: np.ndarray,
    rewards: np.ndarray,
    pi_b: np.ndarray,
    pi_e: np.ndarray,
    clip: float | None = 1000.0,
) -> OPEResult:
    """Inverse Propensity Scoring (aka IPS / Horvitz-Thompson).

    ``V = mean_i rho_i r_i`` with ``rho_i = pi_e(a_i | x_i) / pi_b(a_i |
    x_i)`` capped at ``clip``.

    Argument order: the logging (behaviour) policy ``pi_b`` comes first,
    then the evaluation policy ``pi_e``, both as ``(n, K)`` matrices of
    action probabilities indexed by ``actions`` coded ``0..K-1``.
    :func:`statspai.ips` is the other off-policy API:
    ``sp.ips(X, A, R, pi_target, pi_behavior)`` takes the evaluation policy
    first and one logging propensity per row. An ``(n, K)`` ``pi_b`` next
    to a 1-D ``pi_e`` is refused as a likely swap (shapes only; values are
    not inspected). Needs no ``reward_model``.

    Parameters
    ----------
    actions : array of int, shape (n,)
        Logged action of each row, coded ``0, ..., K - 1``.
    rewards : array of float, shape (n,)
        Observed reward of each row.
    pi_b : array, shape (n, K)
        Behaviour (logging) policy: probability of each action at each row.
    pi_e : array, shape (n, K)
        Evaluation policy: probability of each action at each row.
    clip : float or None, default 1000.0
        Upper bound on the importance ratio ``pi_e / pi_b``; ``None`` for
        no clipping.

    Returns
    -------
    OPEResult
        ``value``, ``se``, a normal 95% ``ci`` and ``diagnostics``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n, K = 200, 3
    >>> pi_b = np.full((n, K), 1.0 / K)
    >>> pi_e = np.tile([0.6, 0.3, 0.1], (n, 1))
    >>> actions = rng.integers(0, K, size=n)
    >>> rewards = (actions == 0).astype(float)
    >>> res = sp.ope.ips(actions, rewards, pi_b, pi_e)
    >>> res.method
    'IPS'
    """
    a = np.asarray(actions, dtype=int)
    r = np.asarray(rewards, dtype=float)
    pi_b, pi_e = _policy_matrices(a, pi_b, pi_e, "ips")
    pe_at_a = pi_e[np.arange(len(a)), a]
    pb_at_a = pi_b[np.arange(len(a)), a]
    rho = pe_at_a / np.clip(pb_at_a, 1e-6, None)
    if clip is not None:
        rho = np.clip(rho, 0, clip)
    val_per = rho * r
    val = float(val_per.mean())
    se = float(val_per.std(ddof=1) / np.sqrt(max(len(a), 1)))
    return OPEResult(
        method="IPS",
        value=val,
        se=se,
        ci=(val - Z95 * se, val + Z95 * se),
        diagnostics={
            "ess_rho": float(rho.sum() ** 2 / (rho**2).sum()),
            "max_rho": float(rho.max()),
        },
    )


def snips(
    actions: np.ndarray,
    rewards: np.ndarray,
    pi_b: np.ndarray,
    pi_e: np.ndarray,
    clip: float | None = 1000.0,
) -> OPEResult:
    """Self-Normalized IPS -- reduces variance at small bias cost.

    Argument order as in :func:`ips`: the logging policy ``pi_b`` first,
    then the evaluation policy ``pi_e``, both ``(n, K)`` matrices.
    ``sp.snips(X, A, R, pi_target, pi_behavior)`` takes them the other way
    round, with one logging propensity per row. Needs no
    ``reward_model``.

    Parameters
    ----------
    actions : array of int, shape (n,)
        Logged action of each row, coded ``0, ..., K - 1``.
    rewards : array of float, shape (n,)
        Observed reward of each row.
    pi_b : array, shape (n, K)
        Behaviour (logging) policy: probability of each action at each row.
    pi_e : array, shape (n, K)
        Evaluation policy: probability of each action at each row.
    clip : float or None, default 1000.0
        Upper bound on the importance ratio ``pi_e / pi_b``; ``None`` for
        no clipping.

    Returns
    -------
    OPEResult
        ``value``, ``se``, a normal 95% ``ci`` and ``diagnostics``.
    """
    a = np.asarray(actions, dtype=int)
    r = np.asarray(rewards, dtype=float)
    pi_b, pi_e = _policy_matrices(a, pi_b, pi_e, "snips")
    rho = pi_e[np.arange(len(a)), a] / np.clip(pi_b[np.arange(len(a)), a], 1e-6, None)
    if clip is not None:
        rho = np.clip(rho, 0, clip)
    val = float((rho * r).sum() / max(rho.sum(), 1e-12))
    # Delta-method SE for self-normalized estimator
    m2 = rho.mean()
    n = len(a)
    var = (1.0 / m2**2) * (rho * r - val * rho).var(ddof=1) / n
    se = float(np.sqrt(var))
    return OPEResult(
        method="SNIPS",
        value=val,
        se=se,
        ci=(val - Z95 * se, val + Z95 * se),
        diagnostics={"ess_rho": float(rho.sum() ** 2 / (rho**2).sum())},
    )


def doubly_robust(
    X: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    pi_b: np.ndarray,
    pi_e: np.ndarray,
    reward_model: RewardModel,
    clip: float | None = 1000.0,
) -> OPEResult:
    """Doubly Robust estimator (Dudik, Langford, Li 2011).

    The direct-method value of ``reward_model`` plus an importance-weighted
    correction on its residuals at the logged actions.

    Parameters
    ----------
    X : array, shape (n, d)
        Contexts, passed to ``reward_model`` unchanged.
    actions : array of int, shape (n,)
        Logged action of each row, coded ``0, ..., K - 1``.
    rewards : array of float, shape (n,)
        Observed reward of each row.
    pi_b : array, shape (n, K)
        Behaviour (logging) policy: probability of each action at each row.
    pi_e : array, shape (n, K)
        Evaluation policy: probability of each action at each row.
    reward_model : callable
        ``reward_model(X, a)`` returns the predicted reward
        :math:`E[R \\mid X, A = a]` for every row of ``X`` as a length-``n``
        array. ``a`` is either one action index (an ``int``; the same
        action for every row) or a length-``n`` integer array giving a
        different action per row, and the callable must accept both. A
        fitted regressor is not a ``reward_model``; wrap it, for example
        ``lambda X, a: model.predict(np.column_stack([X, np.broadcast_to(a,
        len(X))]))``. For a valid standard error fit it on data other than
        the rows being evaluated.
        It is called once per action with an ``int`` and once with the
        array of logged ``actions``.
    clip : float or None, default 1000.0
        Upper bound on the importance ratio ``pi_e / pi_b``; ``None`` for
        no clipping.

    Returns
    -------
    OPEResult
        ``value``, ``se``, a normal 95% ``ci`` and ``diagnostics``.
    """
    a = np.asarray(actions, dtype=int)
    r = np.asarray(rewards, dtype=float)
    n, K = pi_e.shape

    # Direct-method baseline
    V_dm = np.zeros(n)
    for k in range(K):
        V_dm += pi_e[:, k] * reward_model(X, k)

    # IPS correction on residuals
    q_at_a = reward_model(X, a)
    rho = pi_e[np.arange(n), a] / np.clip(pi_b[np.arange(n), a], 1e-6, None)
    if clip is not None:
        rho = np.clip(rho, 0, clip)
    correction = rho * (r - q_at_a)
    per_sample = V_dm + correction
    val = float(per_sample.mean())
    se = float(per_sample.std(ddof=1) / np.sqrt(max(n, 1)))
    return OPEResult(
        method="DR",
        value=val,
        se=se,
        ci=(val - Z95 * se, val + Z95 * se),
        diagnostics={
            "max_rho": float(rho.max()),
            "ess_rho": float(rho.sum() ** 2 / (rho**2).sum()),
        },
    )


def switch_dr(
    X: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    pi_b: np.ndarray,
    pi_e: np.ndarray,
    reward_model: RewardModel,
    tau: float = 10.0,
) -> OPEResult:
    """Switch-DR (Wang, Agarwal, Dudík 2017).

    Falls back to the direct method whenever the importance ratio exceeds
    ``tau``.

    Parameters
    ----------
    X : array, shape (n, d)
        Contexts, passed to ``reward_model`` unchanged.
    actions : array of int, shape (n,)
        Logged action of each row, coded ``0, ..., K - 1``.
    rewards : array of float, shape (n,)
        Observed reward of each row.
    pi_b : array, shape (n, K)
        Behaviour (logging) policy: probability of each action at each row.
    pi_e : array, shape (n, K)
        Evaluation policy: probability of each action at each row.
    reward_model : callable
        ``reward_model(X, a)`` returns the predicted reward
        :math:`E[R \\mid X, A = a]` for every row of ``X`` as a length-``n``
        array. ``a`` is either one action index (an ``int``; the same
        action for every row) or a length-``n`` integer array giving a
        different action per row, and the callable must accept both. A
        fitted regressor is not a ``reward_model``; wrap it, for example
        ``lambda X, a: model.predict(np.column_stack([X, np.broadcast_to(a,
        len(X))]))``. For a valid standard error fit it on data other than
        the rows being evaluated.
        It is called once per action with an ``int`` and once with the
        array of logged ``actions``.
    tau : float, default 10.0
        Importance ratios above this value drop the correction term.

    Returns
    -------
    OPEResult
        ``value``, ``se``, a normal 95% ``ci`` and ``diagnostics``.
    """
    a = np.asarray(actions, dtype=int)
    r = np.asarray(rewards, dtype=float)
    n, K = pi_e.shape
    V_dm = np.zeros(n)
    for k in range(K):
        V_dm += pi_e[:, k] * reward_model(X, k)

    q_at_a = reward_model(X, a)
    rho = pi_e[np.arange(n), a] / np.clip(pi_b[np.arange(n), a], 1e-6, None)
    mask = rho <= tau
    correction = np.where(mask, rho * (r - q_at_a), 0.0)
    per_sample = V_dm + correction
    val = float(per_sample.mean())
    se = float(per_sample.std(ddof=1) / np.sqrt(max(n, 1)))
    return OPEResult(
        method="Switch-DR",
        value=val,
        se=se,
        ci=(val - Z95 * se, val + Z95 * se),
        diagnostics={"tau": float(tau), "switched_frac": float((~mask).mean())},
    )


def evaluate(
    method: str,
    *,
    X: np.ndarray | None = None,
    actions: np.ndarray | None = None,
    rewards: np.ndarray | None = None,
    pi_b: np.ndarray | None = None,
    pi_e: np.ndarray | None = None,
    reward_model: RewardModel | None = None,
    **kw: Any,
) -> OPEResult:
    """Dispatch-by-name for OPE methods.

    Parameters
    ----------
    method : {"DM", "IPS", "SNIPS", "DR", "Switch-DR"}
        Estimator. ``DM``, ``DR`` and ``Switch-DR`` need ``reward_model``
        and ``X``; ``IPS`` and ``SNIPS`` do not.
    X, actions, rewards, pi_b, pi_e : array, optional
        As in the estimator named by ``method``.
    reward_model : callable, optional
        ``reward_model(X, a)`` returning the predicted reward for every
        row, with ``a`` an action index or a per-row array of actions. See
        :func:`doubly_robust`.
    **kw
        Passed to the estimator (``clip=``, ``tau=``).

    Returns
    -------
    OPEResult
    """
    if not isinstance(method, str) or not method:
        raise _ope_error(
            "OPE method must be a non-empty string.",
            diagnostics={"method": repr(method)},
        )
    method_upper = method.upper().replace("_", "-")
    if method_upper == "DM":
        return direct_method(
            _require(reward_model, "reward_model", method_upper),
            _require(X, "X", method_upper),
            _require(pi_e, "pi_e", method_upper),
        )
    if method_upper == "IPS":
        return ips(
            _require(actions, "actions", method_upper),
            _require(rewards, "rewards", method_upper),
            _require(pi_b, "pi_b", method_upper),
            _require(pi_e, "pi_e", method_upper),
            **kw,
        )
    if method_upper == "SNIPS":
        return snips(
            _require(actions, "actions", method_upper),
            _require(rewards, "rewards", method_upper),
            _require(pi_b, "pi_b", method_upper),
            _require(pi_e, "pi_e", method_upper),
            **kw,
        )
    if method_upper == "DR":
        return doubly_robust(
            _require(X, "X", method_upper),
            _require(actions, "actions", method_upper),
            _require(rewards, "rewards", method_upper),
            _require(pi_b, "pi_b", method_upper),
            _require(pi_e, "pi_e", method_upper),
            _require(reward_model, "reward_model", method_upper),
            **kw,
        )
    if method_upper == "SWITCH-DR":
        return switch_dr(
            _require(X, "X", method_upper),
            _require(actions, "actions", method_upper),
            _require(rewards, "rewards", method_upper),
            _require(pi_b, "pi_b", method_upper),
            _require(pi_e, "pi_e", method_upper),
            _require(reward_model, "reward_model", method_upper),
            **kw,
        )
    raise _ope_error(
        f"Unknown OPE method: {method!r}",
        method=method_upper,
        diagnostics={"valid_methods": list(_OPE_METHODS)},
    )
