"""Expected returns and scenario probabilities that combine data with views:
Black-Litterman, copula opinion pooling and entropy pooling."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import (
    ConvergenceFailure,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from ._inputs import as_vector, read_assets, return_matrix


class BlackLittermanResult(DictResult):
    """Result of :func:`black_litterman`: ``mean`` and ``cov`` (posterior
    predictive moments of the returns), ``prior_mean``, ``mean_cov``
    (posterior covariance of the expected returns) and ``views``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> S = np.array([[0.04, 0.006], [0.006, 0.01]])
    >>> bl = sp.black_litterman(S, market_weights=[0.6, 0.4], risk_aversion=2.5)
    >>> bl.mean.round(4).tolist()
    [0.066, 0.019]
    """

    _title = "Black-Litterman expected returns"


def _pick_matrix(P: Any, names: List[Any], fn: str) -> np.ndarray:
    if isinstance(P, pd.DataFrame):
        unknown = [c for c in P.columns if c not in names]
        if unknown:
            raise MethodIncompatibility(
                f"{fn}: P has column(s) {unknown} that are not assets.",
                recovery_hint=f"The assets are {names}.",
            )
        P = P.reindex(columns=names, fill_value=0.0).fillna(0.0)
    M = np.atleast_2d(np.asarray(P, dtype=float))
    if M.shape[1] != len(names) or not np.isfinite(M).all():
        raise MethodIncompatibility(
            f"{fn}: P has shape {M.shape}; one row per view and one column per "
            f"asset ({len(names)}) are needed.",
            recovery_hint="A view 'A beats B by 2%' is the row (1, -1, 0, ...).",
        )
    if np.any(np.abs(M).sum(axis=1) == 0):
        raise MethodIncompatibility(
            f"{fn}: a row of P is zero.",
            recovery_hint="Every view must involve an asset.",
        )
    return M


def black_litterman(
    cov: Any,
    P: Any = None,
    q: Any = None,
    *,
    mean: Any = None,
    market_weights: Any = None,
    risk_aversion: Optional[float] = None,
    tau: float = 0.05,
    view_cov: Any = None,
) -> BlackLittermanResult:
    """Expected returns from a prior and views (Black and Litterman).

    The prior of the expected returns is ``N(mean, tau * cov)`` and a view
    says ``P @ mu = q + e`` with ``e ~ N(0, view_cov)``.

    Parameters
    ----------
    cov : DataFrame or array
        Covariance matrix of the returns.
    P : DataFrame or array, optional
        One row per view, one column per asset. ``(1, 0, 0)`` is a view on
        the first asset, ``(1, -1, 0)`` on the difference of the first two. A
        DataFrame is matched by asset name, absent assets get zero.
    q : array-like, optional
        Expected return of each view.
    mean : array-like, optional
        Prior expected returns. Without it they are implied by the market
        portfolio: ``risk_aversion * cov @ market_weights``.
    market_weights : array-like, optional
        Weights of the reference portfolio.
    risk_aversion : float, optional
        Risk aversion of the market, for the implied returns.
    tau : float, default 0.05
        Uncertainty of the prior mean relative to ``cov``; about ``1 / T``
        when the mean comes from ``T`` periods.
    view_cov : array-like, optional
        Variances of the view errors (a vector) or their covariance matrix.
        Default ``diag(tau * P cov P')``, as uncertain as the prior itself
        [@he2002intuition]. Zeros state a view with certainty.

    Returns
    -------
    BlackLittermanResult
        ``mean`` (posterior expected returns), ``cov`` (``cov +
        mean_cov``, the covariance of the next returns), ``mean_cov``,
        ``prior_mean`` and ``views`` (per view the prior, stated and
        posterior value).

    Notes
    -----
    ``mean = m + tau C P' (tau P C P' + Psi)^-1 (q - P m)`` and ``mean_cov =
    tau C - tau^2 C P' (tau P C P' + Psi)^-1 P C``. R ``BLCOP`` calls the
    inverse of a view's variance its confidence. Feed ``mean`` and ``cov`` to
    :func:`portfolio_optimize`.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> S = np.array([[0.04, 0.006], [0.006, 0.01]])
    >>> bl = sp.black_litterman(S, P=[[1, -1]], q=[0.08], mean=[0.06, 0.02])
    >>> bl.views["posterior"].round(6).tolist()
    [0.06]
    >>> w = sp.portfolio_optimize(mean=bl.mean, cov=bl["cov"],
    ...                           objective="max_utility", risk_aversion=3).weights

    References
    ----------
    [@black1992global], [@he2002intuition]
    """
    fn = "black_litterman"
    assets = read_assets(None, mean, cov, fn)
    names, C = assets.names, assets.cov
    assert C is not None
    if not (np.isfinite(float(tau)) and float(tau) > 0):
        raise MethodIncompatibility(
            f"{fn}: tau={tau} must be positive.",
            recovery_hint="Common choices are 0.025 to 0.05, or 1 / T.",
        )
    if assets.mean is not None:
        if market_weights is not None or risk_aversion is not None:
            raise MethodIncompatibility(
                f"{fn}: give mean= or the pair market_weights=, risk_aversion=.",
                recovery_hint="They are two ways to state the prior.",
            )
        m = assets.mean
    else:
        if market_weights is None or risk_aversion is None:
            raise MethodIncompatibility(
                f"{fn}: the prior needs mean=, or market_weights= together with "
                "risk_aversion=.",
                recovery_hint="E.g. market_weights=caps / caps.sum(), "
                "risk_aversion=2.5.",
            )
        m = (
            float(risk_aversion)
            * C
            @ as_vector(market_weights, names, "market_weights", fn)
        )
    if (P is None) != (q is None):
        raise MethodIncompatibility(
            f"{fn}: P= and q= go together.",
            recovery_hint="Give the pick matrix and the expected returns.",
        )
    tC = float(tau) * C
    post, V = m.copy(), tC.copy()
    views = pd.DataFrame({"prior": [], "view": [], "posterior": []})
    if P is not None:
        M = _pick_matrix(P, names, fn)
        target = np.atleast_1d(np.asarray(q, dtype=float)).reshape(-1)
        k = M.shape[0]
        if target.size != k or not np.isfinite(target).all():
            raise MethodIncompatibility(
                f"{fn}: q has {target.size} value(s) for {k} view(s).",
                recovery_hint="One expected return per row of P.",
            )
        PCP = M @ tC @ M.T
        if view_cov is None:
            Psi = np.diag(np.diag(PCP))
        else:
            Psi = np.asarray(view_cov, dtype=float)
            Psi = np.diag(np.full(k, float(Psi))) if Psi.ndim == 0 else Psi
            Psi = np.diag(Psi) if Psi.ndim == 1 else Psi
            if (
                Psi.shape != (k, k)
                or not np.isfinite(Psi).all()
                or np.any(np.diag(Psi) < 0)
            ):
                raise MethodIncompatibility(
                    f"{fn}: view_cov must hold {k} variance(s) or a {k} x {k} "
                    "covariance matrix.",
                    recovery_hint="Variances of the view errors, not standard "
                    "deviations or confidences.",
                )
        middle = PCP + Psi
        if np.linalg.matrix_rank(middle, hermitian=True) < k:
            raise IdentificationFailure(
                f"{fn}: the views repeat or contradict each other with certainty.",
                recovery_hint="Drop a redundant view or give view_cov > 0.",
            )
        gain = np.linalg.solve(middle, M @ tC).T
        post = m + gain @ (target - M @ m)
        V = tC - gain @ M @ tC
        V = 0.5 * (V + V.T)
        views = pd.DataFrame(
            {"prior": M @ m, "view": target, "posterior": M @ post},
            index=P.index if isinstance(P, pd.DataFrame) else None,
        )
    index = pd.Index(names, name="asset")
    return BlackLittermanResult(
        mean=pd.Series(post, index=index, name="mean"),
        cov=pd.DataFrame(C + V, index=names, columns=names),
        mean_cov=pd.DataFrame(V, index=names, columns=names),
        prior_mean=pd.Series(m, index=index, name="prior_mean"),
        views=views,
        tau=float(tau),
    )


# ---------------------------------------------------------------------------
# Entropy pooling
# ---------------------------------------------------------------------------


class EntropyPoolingResult(DictResult):
    """Result of :func:`entropy_pooling`: ``probabilities`` (one per
    scenario), the posterior ``mean`` and ``cov`` of the columns, ``views``,
    ``relative_entropy`` and ``effective_scenarios``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"a": np.linspace(-1, 1, 101)})
    >>> r = sp.entropy_pooling(df, ["a == 0.1"])
    >>> round(float(r.mean["a"]), 8)
    0.1
    """

    _title = "Entropy pooling"


_RELATION = re.compile(r"(<=|>=|==|=|<|>)")


def _read_view(view: Any, frame: pd.DataFrame, fn: str) -> Tuple[np.ndarray, str]:
    """Scenario values of ``left - right`` and the relation to zero."""
    parts = _RELATION.split(view) if isinstance(view, str) else []
    if len(parts) != 3:
        raise MethodIncompatibility(
            f"{fn}: the view {view!r} is not 'expression relation value'.",
            recovery_hint="E.g. 'A == 0.01', 'A - B >= 0', 'A**2 <= 0.0004'; "
            "expressions are averaged over the scenarios.",
        )
    left, rel, right = (p.strip() for p in parts)
    sides = []
    for text in (left, right):
        try:
            val = frame.eval(text, engine="python")
        except (SyntaxError, NameError, KeyError, TypeError, ValueError) as exc:
            # pandas.eval: parse errors, unknown names (UndefinedVariableError
            # is a NameError), and bad operand types
            raise MethodIncompatibility(
                f"{fn}: cannot evaluate {text!r} in the view {view!r}: {exc}",
                recovery_hint="Use the column names of data, in backticks when "
                "they contain spaces.",
            ) from exc
        sides.append(np.broadcast_to(np.asarray(val, dtype=float), (len(frame),)))
    g = sides[0] - sides[1]
    if not np.isfinite(g).all():
        raise MethodIncompatibility(
            f"{fn}: the view {view!r} is not finite in every scenario.",
            recovery_hint="Check for logarithms or ratios of non-positive values.",
        )
    return g, {"=": "==", "<": "<=", ">": ">="}.get(rel, rel)


def _min_entropy(
    prior: np.ndarray, G: np.ndarray, n_eq: int, fn: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Probabilities closest to ``prior`` with ``G'p = 0`` for the first
    ``n_eq`` columns and ``G'p <= 0`` for the others, through the dual."""
    from scipy.optimize import linprog, minimize

    J, K = G.shape
    size = np.abs(G).max(axis=0)
    if np.any(size == 0):
        keep = size > 0
        n_eq = int(keep[:n_eq].sum())
        full = np.zeros(K)
        if not keep.any():
            return prior, full
        p, full[keep] = _min_entropy(prior, G[:, keep], n_eq, fn)
        return p, full
    Z = G / size
    # How far inside the feasible set can every probability stay?
    c = np.zeros(J + 1)
    c[-1] = -1.0
    res = linprog(
        c,
        A_ub=np.hstack([Z[:, n_eq:].T, (prior @ Z[:, n_eq:])[:, None]]),
        b_ub=np.zeros(K - n_eq),
        A_eq=np.vstack(
            [
                np.hstack([Z[:, :n_eq].T, (prior @ Z[:, :n_eq])[:, None]]),
                np.ones((1, J + 1)),
            ]
        ),
        b_eq=np.concatenate([np.zeros(n_eq), [1.0]]),
        bounds=[(0, None)] * J + [(0, 1)],
        method="highs",
    )
    if res.status != 0 or not res.x[-1] > 1e-12:
        raise IdentificationFailure(
            f"{fn}: no reweighting of the scenarios satisfies all views.",
            recovery_hint="A view must lie inside the range of the scenarios, and "
            "the views must not contradict each other.",
        )

    def dual(lam: np.ndarray) -> Tuple[float, np.ndarray]:
        e = np.log(prior) - Z @ lam
        top = float(e.max())
        v = np.exp(e - top)
        s = float(v.sum())
        return top + float(np.log(s)), -(v / s) @ Z

    bounds = [(None, None)] * n_eq + [(0.0, None)] * (K - n_eq)
    lam = np.asarray(
        minimize(
            dual,
            np.zeros(K),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-10},
        ).x
    )
    for _ in range(100):  # projected Newton
        e = np.log(prior) - Z @ lam
        p = np.exp(e - e.max())
        p /= p.sum()
        g = -p @ Z
        free = np.ones(K, dtype=bool)
        free[n_eq:] = ~((lam[n_eq:] <= 1e-12) & (g[n_eq:] >= 0))
        if not free.any() or float(np.abs(g[free]).max()) < 1e-14:
            break
        W = Z[:, free] - p @ Z[:, free]
        H = (W * p[:, None]).T @ W
        step = np.zeros(K)
        step[free] = -np.linalg.lstsq(H, g[free], rcond=1e-13)[0]
        f0, t = dual(lam)[0], 1.0
        while t > 1e-10:
            new = lam + t * step
            new[n_eq:] = np.maximum(new[n_eq:], 0.0)
            if dual(new)[0] <= f0 + 1e-15 * (1 + abs(f0)):
                break
            t *= 0.5
        if t <= 1e-10:
            break
        lam = new
    gap = p @ Z
    worst = max(
        float(np.abs(gap[:n_eq]).max(initial=0.0)), float(gap[n_eq:].max(initial=0.0))
    )
    if worst > 1e-8:
        raise ConvergenceFailure(
            f"{fn}: the views are met only up to {worst:.2g} (relative).",
            recovery_hint="The views sit at the edge of what the scenarios allow; "
            "relax them or supply more scenarios.",
            diagnostics={"max_violation": worst},
        )
    return p, lam / size


def entropy_pooling(
    data: Any,
    views: Sequence[str],
    *,
    prior: Any = None,
    confidence: float = 1.0,
) -> EntropyPoolingResult:
    """Scenario probabilities that satisfy views and stay closest to a prior.

    Meucci's entropy pooling: among all probabilities of the given scenarios
    under which the views hold, take the one with the smallest relative
    entropy to the prior probabilities. The scenarios themselves do not
    change.

    Parameters
    ----------
    data : DataFrame or array
        Scenarios (historical or simulated), one column per variable. Array
        columns are called ``asset1``, ``asset2``, ...
    views : list of str
        Each ``"expression relation expression"`` with ``==``, ``<=`` or
        ``>=``; both sides are expressions in the columns whose scenario
        averages are compared. ``"A == 0.01"`` is a view on a mean, ``"A -
        B >= 0.002"`` a relative one, ``"A >= B"`` a ranking, ``"(A -
        0.01)**2 <= 0.0004"`` a view on a variance. For a view on a
        probability add an indicator column to ``data`` and state its mean.
    prior : array-like, optional
        Prior probabilities of the scenarios; equal by default.
    confidence : float, default 1
        Weight of the posterior in the final mixture ``(1 - confidence) *
        prior + confidence * posterior``.

    Returns
    -------
    EntropyPoolingResult
        ``probabilities``, ``mean`` and ``cov`` of the columns under them,
        ``views`` (prior and posterior gap between the two sides of each view
        and its multiplier), ``relative_entropy`` and
        ``effective_scenarios`` (the exponential of the entropy of the
        probabilities).

    Notes
    -----
    The solution is an exponential tilting of the prior, found from its
    convex dual in as many variables as there are views.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> z = np.random.default_rng(0).normal(size=(4000, 2))
    >>> df = pd.DataFrame({"A": z[:, 0], "B": 0.5 * z[:, 0] + z[:, 1]})
    >>> r = sp.entropy_pooling(df, ["A == 0.3"])
    >>> round(float(r.mean["A"]), 6), bool(abs(r.mean["B"] - 0.15) < 0.05)
    (0.3, True)

    References
    ----------
    [@meucci2008fully]
    """
    fn = "entropy_pooling"
    X, names, index = return_matrix(data, fn)
    frame = pd.DataFrame(X, columns=names)
    J = X.shape[0]
    if isinstance(views, str):
        views = [views]
    if not len(views):
        raise MethodIncompatibility(
            f"{fn}: no views were given.",
            recovery_hint="E.g. views=['A == 0.01'].",
        )
    if prior is None:
        p0 = np.full(J, 1.0 / J)
    else:
        p0 = np.asarray(prior, dtype=float).reshape(-1)
        if p0.size != J or not np.all(p0 > 0) or not np.isfinite(p0).all():
            raise MethodIncompatibility(
                f"{fn}: prior needs one positive probability per scenario ({J}).",
                recovery_hint="Drop scenarios that have probability zero.",
            )
        p0 = p0 / p0.sum()
    if not 0.0 <= float(confidence) <= 1.0:
        raise MethodIncompatibility(
            f"{fn}: confidence={confidence} must lie in [0, 1].",
            recovery_hint="1 imposes the views in full.",
        )
    read = [_read_view(v, frame, fn) for v in views]
    order = sorted(range(len(read)), key=lambda i: read[i][1] != "==")
    n_eq = sum(rel == "==" for _, rel in read)
    G = np.column_stack(
        [read[i][0] * (-1.0 if read[i][1] == ">=" else 1.0) for i in order]
    )
    p, lam = _min_entropy(p0, G, n_eq, fn)
    pooled = (1.0 - float(confidence)) * p0 + float(confidence) * p
    mult = np.empty(len(read))
    mult[order] = lam
    values = np.column_stack([g for g, _ in read])
    m = pooled @ X
    C = (X - m).T @ ((X - m) * pooled[:, None])
    pos = pooled > 0
    cols = pd.Index(names)
    return EntropyPoolingResult(
        probabilities=pd.Series(pooled, index=index, name="probability"),
        mean=pd.Series(m, index=cols, name="mean"),
        cov=pd.DataFrame(C, index=cols, columns=cols),
        views=pd.DataFrame(
            {
                "view": list(views),
                "prior_gap": p0 @ values,
                "posterior_gap": pooled @ values,
                "multiplier": mult,
            }
        ),
        relative_entropy=float(np.sum(pooled[pos] * np.log(pooled[pos] / p0[pos]))),
        effective_scenarios=float(np.exp(-np.sum(pooled[pos] * np.log(pooled[pos])))),
        n_scenarios=int(J),
        confidence=float(confidence),
    )


# ---------------------------------------------------------------------------
# Copula opinion pooling
# ---------------------------------------------------------------------------


class OpinionPoolingResult(DictResult):
    """Result of :func:`copula_opinion_pooling`: posterior ``scenarios``,
    their ``mean`` and ``cov``, and ``views``.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy import stats
    >>> import statspai as sp
    >>> z = np.random.default_rng(0).normal(size=(500, 2))
    >>> r = sp.copula_opinion_pooling(z, [[1, 0]], [stats.norm(0.5, 1)])
    >>> r.scenarios.shape
    (500, 2)
    """

    _title = "Copula opinion pooling"


def copula_opinion_pooling(
    data: Any,
    P: Any,
    views: Sequence[Any],
    *,
    confidence: Any = 1.0,
) -> OpinionPoolingResult:
    """Combine market scenarios with views of any shape (Meucci 2006).

    Each view is a whole distribution for a portfolio of the assets. The
    distribution function of that portfolio becomes ``(1 - c) * market + c *
    view``, the copula that ties the portfolios together stays that of the
    market, and the scenarios are mapped back to the assets.

    Parameters
    ----------
    data : DataFrame or array
        Scenarios of the market distribution, one column per asset: history,
        or draws from a fitted model such as :func:`skew_t_fit`.
    P : DataFrame or array
        One row per view, as in :func:`black_litterman`.
    views : list
        One distribution per view with ``cdf`` and ``ppf`` methods: a frozen
        scipy distribution such as ``scipy.stats.norm(0.02, 0.05)`` or
        ``scipy.stats.uniform(-0.02, 0.04)``, or the ``distribution`` of
        :func:`fit_distribution`.
    confidence : float or array-like, default 1
        Weight ``c`` in [0, 1] of each view.

    Returns
    -------
    OpinionPoolingResult
        ``scenarios`` (same shape as ``data``, equally likely), ``mean``,
        ``cov`` and ``views`` with the prior and posterior mean and standard
        deviation of every view portfolio.

    Notes
    -----
    Directions orthogonal to the views keep their scenario values, so the
    market's dependence between them and the view portfolios is preserved
    through the ranks. Ranks are turned into probabilities with ``(rank -
    0.5) / T``.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy import stats
    >>> import statspai as sp
    >>> z = np.random.default_rng(0).normal(size=(5000, 2)) * [0.04, 0.03]
    >>> r = sp.copula_opinion_pooling(z, [[1, -1]], [stats.norm(0.02, 0.05)],
    ...                               confidence=0.5)
    >>> bool(abs((r.mean.iloc[0] - r.mean.iloc[1]) - 0.01) < 0.002)
    True

    References
    ----------
    [@meucci2005beyond]
    """
    from scipy.linalg import null_space
    from scipy.stats import rankdata

    fn = "copula_opinion_pooling"
    X, names, index = return_matrix(data, fn)
    T, n = X.shape
    M = _pick_matrix(P, names, fn)
    K = M.shape[0]
    if len(views) != K:
        raise MethodIncompatibility(
            f"{fn}: {len(views)} view distribution(s) for {K} row(s) of P.",
            recovery_hint="Give one distribution per view.",
        )
    for v in views:
        if not (
            callable(getattr(v, "cdf", None)) and callable(getattr(v, "ppf", None))
        ):
            raise MethodIncompatibility(
                f"{fn}: a view has no cdf / ppf methods: {v!r}.",
                recovery_hint="E.g. scipy.stats.norm(loc=0.02, scale=0.05).",
            )
    conf = np.broadcast_to(np.asarray(confidence, dtype=float), (K,)).copy()
    if np.any(~((conf >= 0) & (conf <= 1))):
        raise MethodIncompatibility(
            f"{fn}: confidence must lie in [0, 1].",
            recovery_hint="It is the weight of the view against the market.",
        )
    if _matrix_rank(M) < K:
        raise IdentificationFailure(
            f"{fn}: the rows of P are linearly dependent.",
            recovery_hint="Drop a view that repeats the others.",
        )
    if T < 20:
        raise DataInsufficient(
            f"{fn}: {T} scenarios are too few to describe a distribution.",
            recovery_hint="Simulate from a fitted market model.",
        )
    full = np.vstack([M, null_space(M).T])
    V = X @ full.T
    rows = []
    for k in range(K):
        prior = V[:, k].copy()
        u = (rankdata(prior, method="ordinal") - 0.5) / T
        new = _pooled_quantiles(prior, u, views[k], float(conf[k]))
        if not np.isfinite(new).all():
            raise MethodIncompatibility(
                f"{fn}: view {k + 1} has no finite quantiles.",
                recovery_hint="Check the parameters of the distribution.",
            )
        V[:, k] = new
        rows.append(
            {
                "prior_mean": prior.mean(),
                "prior_sd": prior.std(ddof=1),
                "posterior_mean": new.mean(),
                "posterior_sd": new.std(ddof=1),
                "confidence": conf[k],
            }
        )
    Y = np.linalg.solve(full, V.T).T
    cols = pd.Index(names)
    return OpinionPoolingResult(
        scenarios=pd.DataFrame(Y, columns=cols, index=index),
        mean=pd.Series(Y.mean(axis=0), index=cols, name="mean"),
        cov=pd.DataFrame(np.cov(Y, rowvar=False), index=cols, columns=cols),
        views=pd.DataFrame(
            rows, index=P.index if isinstance(P, pd.DataFrame) else None
        ),
        n_scenarios=int(T),
    )


def _pooled_quantiles(
    prior: np.ndarray, u: np.ndarray, view: Any, c: float
) -> np.ndarray:
    """Quantiles at ``u`` of ``(1 - c) * empirical + c * view``."""
    if c == 0.0:
        return np.asarray(prior.copy())
    if c == 1.0:
        return np.asarray(view.ppf(u), dtype=float)
    order = np.sort(prior)
    grid = (np.arange(order.size) + 0.5) / order.size

    def cdf(x: np.ndarray) -> np.ndarray:
        market = np.interp(x, order, grid, left=0.0, right=1.0)
        return np.asarray((1.0 - c) * market + c * view.cdf(x))

    extra: Dict[str, float] = {
        "low": float(view.ppf(0.1 / order.size)),
        "high": float(view.ppf(1.0 - 0.1 / order.size)),
    }
    lo: np.ndarray = np.full(u.size, min(order[0], extra["low"]) - 1e-12)
    hi: np.ndarray = np.full(u.size, max(order[-1], extra["high"]) + 1e-12)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        below = cdf(mid) < u
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.asarray(0.5 * (lo + hi))


__all__ = [
    "black_litterman",
    "entropy_pooling",
    "copula_opinion_pooling",
    "BlackLittermanResult",
    "EntropyPoolingResult",
    "OpinionPoolingResult",
]
