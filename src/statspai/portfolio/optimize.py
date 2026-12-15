"""Optimal portfolios under a budget, bounds and linear constraints."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import IdentificationFailure, MethodIncompatibility
from ._inputs import Assets, Constraints, as_vector, build_constraints, read_assets
from ._mean_variance import es_parity, max_ratio, min_variance, risk_parity
from ._scenario_lp import cumulative, drawdowns, solve_scenarios, tail_average
from .risk import concentration

Objective = Literal[
    "min_variance",
    "tangency",
    "max_utility",
    "max_diversification",
    "risk_parity",
    "min_tail_dependence",
    "min_cvar",
    "min_cdar",
    "max_return",
]
_OBJECTIVES = (
    "min_variance",
    "tangency",
    "max_utility",
    "max_diversification",
    "risk_parity",
    "min_tail_dependence",
    "min_cvar",
    "min_cdar",
    "max_return",
)
_LP = ("min_cvar", "min_cdar", "max_return")
Wealth = Literal["compound", "additive"]


class PortfolioResult(DictResult):
    """Result of :func:`portfolio_optimize`.

    ``weights`` is a Series over the assets. ``volatility``,
    ``expected_return`` and ``sharpe_ratio`` describe the portfolio,
    ``risk_contributions`` is each asset's share of its variance, and the
    scenario-based problems add ``cvar``, ``max_drawdown``,
    ``average_drawdown`` and ``cdar``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> S = np.array([[0.04, 0.006], [0.006, 0.01]])
    >>> p = sp.portfolio_optimize(cov=S, objective="risk_parity")
    >>> p.risk_contributions.round(6).tolist()
    [0.5, 0.5]
    """

    _title = "Optimal portfolio"

    def summary(self) -> str:
        """Settings and portfolio figures, then the weights."""
        lines = [self._title, "=" * 50]
        for key, val in self.items():
            if isinstance(val, str):
                lines.append(f"{key:<26} {val}")
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                lines.append(f"{key:<26} {float(val):.6g}")
        frame = pd.DataFrame({"weight": self["weights"]})
        if self.get("risk_contributions") is not None:
            frame["risk share"] = self["risk_contributions"]
        lines += ["", frame.round(6).to_string()]
        return "\n".join(lines)


def _refuse(fn: str, objective: str, given: Dict[str, Any], allowed: str) -> None:
    wrong = [k for k, v in given.items() if v]
    if wrong:
        raise MethodIncompatibility(
            f"{fn}: {', '.join(wrong)} does not apply to objective={objective!r}.",
            recovery_hint=allowed,
        )


def _check_options(fn: str, objective: str, opt: Dict[str, Any]) -> None:
    """Refuse an option the chosen objective would ignore."""
    _refuse(
        fn,
        objective,
        {
            "target_return=": opt["target_return"] is not None
            and objective not in ("min_variance", "min_cvar", "min_cdar")
        },
        "target_return= goes with 'min_variance', 'min_cvar' and 'min_cdar'.",
    )
    _refuse(
        fn,
        objective,
        {
            "risk_aversion=": opt["risk_aversion"] is not None
            and objective != "max_utility",
            "mean_uncertainty=": bool(opt["mean_uncertainty"])
            and objective != "max_utility",
        },
        "They go with objective='max_utility'.",
    )
    _refuse(
        fn,
        objective,
        {
            "risk_budgets=": opt["risk_budgets"] is not None
            and objective != "risk_parity",
            "risk_measure=": opt["risk_measure"] != "sd" and objective != "risk_parity",
        },
        "risk_budgets= and risk_measure= go with objective='risk_parity'.",
    )
    limits = {
        k + "=": opt[k] is not None
        for k in ("max_cvar", "max_drawdown", "max_average_drawdown", "max_cdar")
    }
    if objective not in _LP:
        _refuse(
            fn,
            objective,
            limits,
            "Risk limits go with 'max_return', 'min_cvar' and 'min_cdar'.",
        )
    _refuse(
        fn,
        objective,
        {
            "fully_invested=False": not opt["fully_invested"]
            and objective not in ("max_return", "max_utility")
        },
        "Holding cash only matters for 'max_return' and 'max_utility'.",
    )


def _utility(
    assets: Assets,
    con: Constraints,
    fn: str,
    gamma: float,
    penalty: float,
) -> np.ndarray:
    """``max mean'w - gamma/2 w'Cw - penalty * sd(w)``. At the solution the
    penalty acts like extra risk aversion ``penalty / sd(w)``."""
    from scipy.optimize import brentq

    S, mu = assets.cov, assets.mean
    assert S is not None and mu is not None

    def solve(g: float) -> np.ndarray:
        return min_variance(S, con, fn, linear=mu / g)

    if not penalty:
        return solve(gamma)

    def gap(log_g: float) -> float:
        g = float(np.exp(log_g))
        w = solve(g)
        sd = float(np.sqrt(w @ S @ w))
        return gamma + penalty / max(sd, 1e-300) - g

    base = min_variance(S, con, fn)
    top = gamma + penalty / max(float(np.sqrt(base @ S @ base)), 1e-300)
    low = max(gamma, 1e-8 * top)
    if gap(np.log(low)) <= 0:
        return solve(low)
    root = brentq(gap, np.log(low), np.log(top * (1 + 1e-9)), xtol=1e-13)
    return solve(float(np.exp(root)))


def portfolio_optimize(
    data: Any = None,
    objective: Objective = "min_variance",
    *,
    mean: Any = None,
    cov: Any = None,
    target_return: Optional[float] = None,
    rf: float = 0.0,
    risk_aversion: Optional[float] = None,
    mean_uncertainty: float = 0.0,
    shorts: bool = False,
    lower: Any = None,
    upper: Any = None,
    A_ub: Any = None,
    b_ub: Any = None,
    A_eq: Any = None,
    b_eq: Any = None,
    budget: float = 1.0,
    fully_invested: bool = True,
    risk_budgets: Any = None,
    risk_measure: Literal["sd", "es"] = "sd",
    alpha: float = 0.05,
    max_cvar: Optional[float] = None,
    max_drawdown: Optional[float] = None,
    max_average_drawdown: Optional[float] = None,
    max_cdar: Optional[float] = None,
    wealth: Wealth = "compound",
    tail_k: Optional[int] = None,
) -> PortfolioResult:
    """Optimal portfolio weights.

    Parameters
    ----------
    data : DataFrame or array, optional
        Returns in decimals, one column per asset and one row per period.
        Needed by the scenario-based objectives; the variance-based ones also
        take ``mean`` and ``cov`` directly.
    objective : str, default "min_variance"
        ``"min_variance"``: global minimum variance, or with
        ``target_return`` the efficient portfolio of [@markowitz1952portfolio].
        ``"tangency"``: highest Sharpe ratio over ``rf``.
        ``"max_utility"``: ``mean'w - risk_aversion / 2 * variance``.
        ``"max_diversification"``: largest ratio of the weighted average
        volatility to the portfolio volatility [@choueifaty2008toward].
        ``"risk_parity"``: every asset contributes the same share of the
        variance [@maillard2010properties], or the shares in
        ``risk_budgets``.
        ``"min_tail_dependence"``: minimum-variance weights with the matrix
        of lower tail-dependence coefficients in place of the correlation
        matrix, divided by the volatilities and rescaled (R
        ``FRAPO::PMTD``).
        ``"min_cvar"``: smallest mean loss of the worst ``alpha`` share of
        the periods, a linear programme [@rockafellar2000optimization].
        ``"min_cdar"``: the same for the drawdowns of the cumulative return
        [@chekhlov2005drawdown].
        ``"max_return"``: highest return subject to the limits below.
    mean, cov : array-like, optional
        Expected returns and covariance matrix; they replace the sample
        moments of ``data`` (divisor ``T - 1``).
    target_return : float, optional
        Required expected return per period (an equality).
    rf : float, default 0
        Riskless return per period, for ``"tangency"`` and the reported
        Sharpe ratio.
    risk_aversion : float, optional
        Coefficient of ``"max_utility"``.
    mean_uncertainty : float, default 0
        ``"max_utility"`` against the worst expected returns in an ellipsoid
        around ``mean`` with shape ``cov``: subtracts ``mean_uncertainty *
        sd(w)``. For the confidence region of a sample mean use
        ``sqrt(chi2_quantile / T)``.
    shorts : bool, default False
        Allow negative weights. ``False`` gives long-only portfolios.
    lower, upper : float or array-like, optional
        Bounds on the weights, one number or one per asset.
    A_ub, b_ub, A_eq, b_eq : array-like, optional
        Linear constraints ``A_ub @ w <= b_ub`` and ``A_eq @ w == b_eq`` (group
        limits, factor neutrality).
    budget : float, default 1
        Sum of the weights.
    fully_invested : bool, default True
        ``False``: the weights may sum to less than ``budget``
        (``"max_return"`` and ``"max_utility"`` only).
    risk_budgets : array-like, optional
        Positive shares of the variance per asset for ``"risk_parity"``;
        rescaled to sum to one.
    risk_measure : {"sd", "es"}, default "sd"
        Risk that ``"risk_parity"`` splits: the standard deviation (the shares
        of the variance are the same) or the expected shortfall at ``alpha``
        under normal returns, ``phi(z) / alpha * sd(w) - mean'w``.
    alpha : float, default 0.05
        Tail probability of CVaR, CDaR and ``risk_measure="es"``.
    max_cvar, max_drawdown, max_average_drawdown, max_cdar : float, optional
        Upper limits, as positive fractions, on the CVaR of the period
        return and on the maximum, average and conditional drawdown.
    wealth : {"compound", "additive"}, default "compound"
        Cumulative return behind the drawdowns. ``"compound"``: buy and hold,
        ``w' (P_t / P_0 - 1)``, as R ``FRAPO``. ``"additive"``: the running
        sum of ``r_t'w``, a portfolio rebalanced every period and not
        compounded. Drawdowns are in units of the initial wealth. With
        drawdown limits ``"max_return"`` maximises the last value of this
        cumulative return.
    tail_k : int, optional
        Number of observations in the tail for ``"min_tail_dependence"``;
        default ``floor(sqrt(T))``.

    Returns
    -------
    PortfolioResult
        ``weights`` (Series), ``objective``, ``volatility``,
        ``expected_return``, ``sharpe_ratio``, ``risk_contributions``
        (variance shares), ``diversification_ratio``, and for the
        scenario-based objectives ``cvar``, ``max_drawdown``,
        ``average_drawdown``, ``cdar`` and ``final_return``.

    Notes
    -----
    Quadratic problems are solved exactly by a dual active-set method
    (Goldfarb and Idnani), linear ones by HiGHS. With short sales and no
    other constraint the minimum-variance and tangency weights are the
    closed forms ``C^-1 1`` and ``C^-1 (mean - rf)``, rescaled. A linear
    programme can have several solutions with the same optimal value; one is
    returned.

    Sample means are poor forecasts of expected returns, and portfolios that
    use them (``"tangency"``, ``target_return``, ``"max_return"``) inherit
    the error; see :func:`black_litterman`.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> S = np.array([[0.10, 0.018, 0.0106], [0.018, 0.1044, 0.026],
    ...               [0.0106, 0.026, 0.1411]])
    >>> mu = [0.0427, 0.0015, 0.0285]
    >>> p = sp.portfolio_optimize(mean=mu, cov=S, shorts=True)
    >>> round(float(p.weights.sum()), 12)
    1.0
    >>> e = sp.portfolio_optimize(mean=mu, cov=S, target_return=0.03)
    >>> round(e.expected_return, 10)
    0.03

    References
    ----------
    [@markowitz1952portfolio], [@goldfarb1983numerically],
    [@rockafellar2000optimization], [@chekhlov2005drawdown],
    [@choueifaty2008toward], [@maillard2010properties]
    """
    from ..risk._common import check_alpha

    fn = "portfolio_optimize"
    if objective not in _OBJECTIVES:
        raise MethodIncompatibility(
            f"{fn}: objective={objective!r} is not supported.",
            recovery_hint="Use one of " + ", ".join(map(repr, _OBJECTIVES)) + ".",
            diagnostics={"objective": repr(objective)},
        )
    if risk_measure not in ("sd", "es"):
        raise MethodIncompatibility(
            f"{fn}: risk_measure={risk_measure!r} is not supported.",
            recovery_hint="Use 'sd' or 'es'.",
        )
    if wealth not in ("compound", "additive"):
        raise MethodIncompatibility(
            f"{fn}: wealth={wealth!r} is not supported.",
            recovery_hint="Use 'compound' or 'additive'.",
        )
    a = check_alpha(alpha, fn)
    _check_options(
        fn,
        objective,
        {
            "target_return": target_return,
            "risk_aversion": risk_aversion,
            "mean_uncertainty": mean_uncertainty,
            "risk_budgets": risk_budgets,
            "risk_measure": risk_measure,
            "max_cvar": max_cvar,
            "max_drawdown": max_drawdown,
            "max_average_drawdown": max_average_drawdown,
            "max_cdar": max_cdar,
            "fully_invested": fully_invested,
        },
    )
    assets = read_assets(data, mean, cov, fn)
    n = len(assets.names)
    if n < 2:
        raise MethodIncompatibility(
            f"{fn}: a portfolio needs at least two assets.",
            recovery_hint="Pass one column of returns per asset.",
        )
    con = build_constraints(
        assets.names,
        fn,
        shorts=bool(shorts),
        lower=lower,
        upper=upper,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        budget=budget,
    )
    needs_mean = (
        objective in ("tangency", "max_utility", "max_return")
        or target_return is not None
    )
    if needs_mean and assets.mean is None:
        raise MethodIncompatibility(
            f"{fn}: expected returns are needed here.",
            recovery_hint="Pass mean= or data=.",
        )
    needs_data = objective in ("min_cvar", "min_cdar", "min_tail_dependence") or any(
        v is not None for v in (max_cvar, max_drawdown, max_average_drawdown, max_cdar)
    )
    if needs_data and assets.returns is None:
        raise MethodIncompatibility(
            f"{fn}: objective={objective!r} with these options works on the "
            "periods themselves, not on mean and cov.",
            recovery_hint="Pass data=returns.",
        )
    S: Any = assets.cov
    mu: Any = assets.mean
    if S is None and objective not in _LP:  # pragma: no cover - read_assets
        raise MethodIncompatibility(f"{fn}: cov= is needed.", recovery_hint="")
    extra: Dict[str, Any] = {}
    uses_drawdown = objective == "min_cdar" or any(
        v is not None for v in (max_drawdown, max_average_drawdown, max_cdar)
    )
    if objective == "min_variance":
        w = min_variance(S, con, fn, mean=mu, target=target_return)
    elif objective == "tangency":
        w = max_ratio(S, mu - float(rf), con, fn, "expected excess return")
    elif objective == "max_diversification":
        w = max_ratio(S, np.sqrt(np.diag(S)), con, fn, "average volatility")
    elif objective == "max_utility":
        w = _max_utility(
            assets, con, fn, risk_aversion, mean_uncertainty, fully_invested
        )
    elif objective in ("risk_parity", "min_tail_dependence"):
        if (
            shorts
            or con.A_in.shape[0] > n
            or con.A_eq.shape[0] > 1
            or (lower is not None)
        ):
            raise MethodIncompatibility(
                f"{fn}: objective={objective!r} is defined for long-only weights "
                "without further constraints.",
                recovery_hint="Drop shorts=, lower=, upper= and the linear "
                "constraints.",
            )
        if objective == "risk_parity":
            b = (
                np.full(n, 1.0 / n)
                if risk_budgets is None
                else as_vector(risk_budgets, assets.names, "risk_budgets", fn)
            )
            if not np.all(b > 0):
                raise MethodIncompatibility(
                    f"{fn}: risk_budgets must be positive.",
                    recovery_hint="Drop an asset that should carry no risk.",
                )
            if risk_measure == "sd":
                w = risk_parity(S, b / b.sum(), con.budget, fn)
            else:
                w = _es_parity(assets, b / b.sum(), con.budget, a, fn)
        else:
            from ..copulas.tail import tail_dependence

            lam = tail_dependence(assets.returns, k=tail_k)
            y = min_variance(lam.to_numpy(), con, fn)
            w = y / np.sqrt(np.diag(S))
            w = w * (con.budget / w.sum())
            lam.index = lam.columns = assets.names
            extra["tail_dependence"] = lam
    else:
        X = assets.returns
        gain = np.asarray(mu)
        if uses_drawdown and X is not None:
            gain = cumulative(X, wealth)[-1] if objective == "max_return" else gain
        w = solve_scenarios(
            X if X is not None else np.zeros((1, n)),
            con,
            fn,
            objective=objective,
            gain=gain,
            target=target_return,
            alpha=a,
            wealth=wealth,
            max_cvar=max_cvar,
            max_drawdown=max_drawdown,
            max_average_drawdown=max_average_drawdown,
            max_cdar=max_cdar,
            fully_invested=bool(fully_invested),
        )
    by_scenario = needs_data or objective in _LP
    return _describe(assets, w, objective, float(rf), a, wealth, by_scenario, extra)


def _es_parity(
    assets: Assets, budgets: np.ndarray, total: float, alpha: float, fn: str
) -> np.ndarray:
    from scipy.stats import norm

    if assets.mean is None:
        raise MethodIncompatibility(
            f"{fn}: risk_measure='es' needs expected returns.",
            recovery_hint="Pass mean= or data=.",
        )
    multiple = float(norm.pdf(norm.ppf(alpha))) / alpha
    assert assets.cov is not None
    return es_parity(assets.cov, assets.mean, multiple, budgets, total, fn)


def _max_utility(
    assets: Assets,
    con: Constraints,
    fn: str,
    risk_aversion: Optional[float],
    mean_uncertainty: float,
    fully_invested: bool,
) -> np.ndarray:
    if risk_aversion is None or not float(risk_aversion) > 0:
        raise MethodIncompatibility(
            f"{fn}: objective='max_utility' needs risk_aversion > 0.",
            recovery_hint="Typical values lie between 1 and 10.",
        )
    if not float(mean_uncertainty) >= 0:
        raise MethodIncompatibility(
            f"{fn}: mean_uncertainty={mean_uncertainty} must not be negative.",
            recovery_hint="0 switches it off.",
        )
    if not fully_invested:
        con = Constraints(
            con.A_eq[1:],
            con.b_eq[1:],
            np.vstack([con.A_in, -con.A_eq[:1]]),
            np.append(con.b_in, -con.budget),
            con.lower,
            con.upper,
            con.budget,
        )
        if mean_uncertainty:
            raise MethodIncompatibility(
                f"{fn}: mean_uncertainty= needs fully_invested=True.",
                recovery_hint="Add a riskless asset to the menu instead.",
            )
    return _utility(assets, con, fn, float(risk_aversion), float(mean_uncertainty))


def _describe(
    assets: Assets,
    w: np.ndarray,
    objective: str,
    rf: float,
    alpha: float,
    wealth: str,
    scenario: bool,
    extra: Dict[str, Any],
) -> PortfolioResult:
    S, mu = assets.cov, assets.mean
    small = np.abs(w) <= 1e-12 * max(float(np.abs(w).max()), 1.0)
    w = np.where(small, 0.0, w)
    index = pd.Index(assets.names, name="asset")
    out: Dict[str, Any] = {
        "weights": pd.Series(w, index=index, name="weight"),
        "objective": objective,
        "n_assets": int(w.size),
    }
    if S is not None:
        var = float(w @ S @ w)
        sd = float(np.sqrt(max(var, 0.0)))
        out["volatility"] = sd
    if mu is not None:
        out["expected_return"] = float(w @ mu)
        if S is not None and sd > 0:
            out["sharpe_ratio"] = float((out["expected_return"] - rf * w.sum()) / sd)
        out["rf"] = rf
    if S is not None:
        out["diversification_ratio"] = concentration(w, S)[0]
        out["risk_contributions"] = pd.Series(
            w * (S @ w) / var if var > 0 else np.full(w.size, np.nan),
            index=index,
            name="risk_share",
        )
    if scenario and assets.returns is not None and objective != "min_tail_dependence":
        cvar, quantile = tail_average(-(assets.returns @ w), alpha)
        path = cumulative(assets.returns, wealth) @ w
        dd = drawdowns(path)
        cdar, _ = tail_average(dd, alpha)
        out.update(
            {
                "alpha": alpha,
                "cvar": cvar,
                "value_at_risk": quantile,
                "max_drawdown": float(dd.max()),
                "average_drawdown": float(dd.mean()),
                "cdar": cdar,
                "final_return": float(path[-1]),
                "wealth": wealth,
            }
        )
    out.update(extra)
    return PortfolioResult(**out)


# ---------------------------------------------------------------------------
# Efficient frontier
# ---------------------------------------------------------------------------


class PortfolioFrontierResult(DictResult):
    """Result of :func:`portfolio_frontier`: ``table`` (one row per
    portfolio: ``target_return``, ``volatility``, ``sharpe_ratio`` and for
    ``risk="cvar"`` ``cvar``) and ``weights`` (portfolios x assets).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> S = np.array([[0.04, 0.006], [0.006, 0.01]])
    >>> f = sp.portfolio_frontier(mean=[0.1, 0.05], cov=S, n_points=5)
    >>> bool(f.table["volatility"].is_monotonic_increasing)
    True
    """

    _title = "Efficient frontier"

    def plot(self, ax: Any = None, assets: bool = True) -> Any:
        """Expected return against risk.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Draw into these axes.
        assets : bool, default True
            Mark the single assets as points.

        Returns
        -------
        matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        col = self["risk"]
        tab = self["table"]
        ax.plot(tab[col], tab["target_return"], marker=".")
        if assets and col == "volatility":
            info = self["assets"]
            ax.scatter(info["volatility"], info["mean"], color="grey")
            for name, row in info.iterrows():
                ax.annotate(str(name), (row["volatility"], row["mean"]))
        ax.set_xlabel("CVaR" if col == "cvar" else "Standard deviation")
        ax.set_ylabel("Expected return")
        return ax


def portfolio_frontier(
    data: Any = None,
    *,
    mean: Any = None,
    cov: Any = None,
    n_points: int = 25,
    targets: Any = None,
    risk: Literal["volatility", "cvar"] = "volatility",
    rf: float = 0.0,
    shorts: bool = False,
    lower: Any = None,
    upper: Any = None,
    A_ub: Any = None,
    b_ub: Any = None,
    A_eq: Any = None,
    b_eq: Any = None,
    budget: float = 1.0,
    alpha: float = 0.05,
) -> PortfolioFrontierResult:
    """Efficient frontier: the least risky portfolio at each expected return.

    Parameters
    ----------
    data, mean, cov, rf, shorts, lower, upper : optional
        As in :func:`portfolio_optimize`.
    A_ub, b_ub, A_eq, b_eq, budget, alpha : optional
        As in :func:`portfolio_optimize`.
    n_points : int, default 25
        Number of portfolios, with returns equally spaced from that of the
        least risky portfolio to the highest attainable one (with unbounded
        short sales, the highest asset mean times ``budget``).
    targets : array-like, optional
        Expected returns to use instead.
    risk : {"volatility", "cvar"}, default "volatility"
        Risk that is minimised; ``"cvar"`` needs ``data``.

    Returns
    -------
    PortfolioFrontierResult
        ``table``, ``weights``, ``assets`` (mean and volatility of each
        asset) and ``plot()``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> S = np.array([[0.04, 0.006], [0.006, 0.01]])
    >>> f = sp.portfolio_frontier(mean=[0.1, 0.05], cov=S, n_points=3)
    >>> f.weights.iloc[-1].round(6).tolist()
    [1.0, 0.0]
    """
    fn = "portfolio_frontier"
    if risk not in ("volatility", "cvar"):
        raise MethodIncompatibility(
            f"{fn}: risk={risk!r} is not supported.",
            recovery_hint="Use 'volatility' or 'cvar'.",
        )
    assets = read_assets(data, mean, cov, fn)
    if assets.mean is None:
        raise MethodIncompatibility(
            f"{fn}: expected returns are needed.",
            recovery_hint="Pass mean= or data=.",
        )
    common: Dict[str, Any] = dict(
        data=data,
        mean=mean,
        cov=cov,
        rf=rf,
        shorts=shorts,
        lower=lower,
        upper=upper,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        budget=budget,
        alpha=alpha,
    )
    objective: Any = "min_variance" if risk == "volatility" else "min_cvar"
    if targets is None:
        if int(n_points) != n_points or n_points < 2:
            raise MethodIncompatibility(
                f"{fn}: n_points={n_points} must be an integer of at least 2.",
                recovery_hint="E.g. n_points=25.",
            )
        least = portfolio_optimize(objective=objective, **common)
        low = float(least.expected_return)
        try:
            top = float(
                portfolio_optimize(objective="max_return", **common)["expected_return"]
            )
        except MethodIncompatibility:
            top = float(assets.mean.max()) * float(budget)
        if not top > low:
            raise IdentificationFailure(
                f"{fn}: the least risky portfolio already has the highest "
                "attainable expected return, so the frontier is one point.",
                recovery_hint="Give targets=, or check the expected returns.",
            )
        goals = np.linspace(low, top, int(n_points))
        goals[0] = low
    else:
        goals = np.atleast_1d(np.asarray(targets, dtype=float)).reshape(-1)
    rows, weights = [], []
    for goal in goals:
        fit = portfolio_optimize(
            objective=objective, target_return=float(goal), **common
        )
        row = {
            "target_return": float(fit.expected_return),
            "volatility": float(fit.volatility),
            "sharpe_ratio": float(fit.get("sharpe_ratio", np.nan)),
        }
        if risk == "cvar":
            row["cvar"] = float(fit.cvar)
        rows.append(row)
        weights.append(fit.weights.to_numpy())
    S = assets.cov
    assert S is not None
    return PortfolioFrontierResult(
        table=pd.DataFrame(rows),
        weights=pd.DataFrame(weights, columns=assets.names),
        assets=pd.DataFrame(
            {"mean": assets.mean, "volatility": np.sqrt(np.diag(S))},
            index=pd.Index(assets.names, name="asset"),
        ),
        risk=risk,
        rf=float(rf),
    )


__all__ = [
    "portfolio_optimize",
    "portfolio_frontier",
    "PortfolioResult",
    "PortfolioFrontierResult",
]
