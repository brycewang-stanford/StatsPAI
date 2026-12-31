"""Marginal treatment effects by local instrumental variables.

``E(Y | X = x, P(Z) = p)`` differentiated in ``p`` is ``MTE(x, p)``
[@heckman1999local; @heckman2005structural]. With additively separable errors
it is ``x (b1 - b0) + k(p)``, and :func:`local_iv` fits ``k`` as the term of the
joint normal model, as a polynomial, or without a functional form (double
residual regression of [@robinson1988root], then a local polynomial slope).
``sp.mte`` fits the two treatment arms separately instead.

Output conventions were fixed against Stata ``mtefe`` [@andresen2018exploring],
used as a black box.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._covariates import expands_categorical_covariates
from ..core._joint_wald import wald_or_drop
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility
from . import _local_iv_core as core

__all__ = ["local_iv", "LocalIVResult"]

_TITLES = {
    "normal": "parametric normal",
    "polynomial": "parametric polynomial",
    "semiparametric": "semiparametric",
}


@dataclass
class LocalIVResult(ResultProtocolMixin):
    """Marginal treatment effects and the effects averaged from them.

    Attributes
    ----------
    effects : pd.DataFrame
        ``ATE``, ``ATT``, ``ATU``, ``LATE`` (the 2SLS weights), ``PRTE`` (with
        ``policy=``) and ``MPRTE1`` to ``MPRTE3``: estimate, se, interval.
    mte : pd.DataFrame
        The curve ``MTE(x, u)`` on ``u`` at the evaluation values of the
        covariates.
    coefficients : pd.DataFrame
        ``beta0`` (untreated outcome), ``beta1-beta0`` and the terms of
        ``k``.
    support : tuple of float
        Overlap of the propensity scores of treated and untreated rows.
    heterogeneity : dict
        P-values: ``observed`` (``beta1 = beta0`` for all covariates) and
        ``essential`` (``k`` is constant: no selection on gains).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z, v = rng.normal(size=3000), rng.normal(size=3000)
    >>> d = (z > v).astype(float)
    >>> y = 1 + d * (1 - 0.8 * v) + v + rng.normal(size=3000)
    >>> res = sp.local_iv(pd.DataFrame({'y': y, 'd': d, 'z': z}), 'y', 'd', 'z')
    >>> isinstance(res, sp.LocalIVResult)
    True
    >>> list(res.effects.index[:3])
    ['ATE', 'ATT', 'ATU']
    """

    _citation_keys = ("heckman2005structural", "andresen2018exploring")

    effects: pd.DataFrame
    mte: pd.DataFrame
    coefficients: pd.DataFrame
    support: Tuple[float, float]
    heterogeneity: Dict[str, float]
    n_obs: int
    model_info: Dict[str, Any] = field(default_factory=dict)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """Broom-style table of the effects, one row each."""
        info = self.model_info
        level = 1.0 - info["alpha"] if conf_level is None else float(conf_level)
        df = np.inf if info["df"] is None else info["df"]
        est, se = self.effects["estimate"], self.effects["se"]
        half = stats.t.ppf(0.5 + level / 2.0, df) * se
        out = pd.DataFrame(
            {
                "term": self.effects.index,
                "estimate": est,
                "std_error": se,
                "statistic": est / se,
                "p_value": 2.0 * stats.t.sf(np.abs(est / se), df),
                "conf_low": est - half,
                "conf_high": est + half,
            }
        )
        return out.reset_index(drop=True)

    def summary(self) -> str:
        """Text table."""
        info = self.model_info
        lo, hi = self.support
        lines = [
            f"Marginal treatment effects by local IV: {_TITLES[info['method']]} model",
            f"  N = {self.n_obs}, {info['propensity']} first stage, common support "
            f"[{lo:.3f}, {hi:.3f}]",
            f"  standard errors: {info['se_method']}",
            "-" * 66,
            f"{'':<10}{'Estimate':>12}{'SE':>11}{'CI':>25}",
        ]
        for name, r in self.effects.iterrows():
            ci = f"[{r['ci_lower']:.4g}, {r['ci_upper']:.4g}]"
            lines.append(f"{name:<10}{r['estimate']:>12.5g}{r['se']:>11.4g}{ci:>25}")
        lines.append("-" * 66)
        for key, label in (
            ("observed", "observed heterogeneity (beta1 = beta0)"),
            ("essential", "essential heterogeneity (k constant)"),
        ):
            value = self.heterogeneity.get(key, float("nan"))
            if np.isfinite(value):
                lines.append(f"  Test of {label}: p = {value:.4f}")
        lines += [f"  Note: {w}" for w in info.get("notes", [])]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """The MTE curve with its band and the ATE."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        m = self.mte
        ax.plot(m["u"], m["mte"], **{"color": "C0", **kwargs})
        if m["se"].notna().any():
            ax.fill_between(m["u"], m["ci_lower"], m["ci_upper"], alpha=0.2)
        ax.axhline(float(self.effects.loc["ATE", "estimate"]), ls="--", color="0.5")
        ax.set_xlabel("Unobserved resistance to treatment")
        ax.set_ylabel("Marginal treatment effect")
        return ax


@dataclass
class _Data:
    y: np.ndarray
    d: np.ndarray
    X: np.ndarray
    Z: np.ndarray
    policy: Optional[np.ndarray]

    def take(self, rows: np.ndarray) -> "_Data":
        return _Data(
            self.y[rows],
            self.d[rows],
            self.X[rows],
            self.Z[rows],
            None if self.policy is None else self.policy[rows],
        )


@dataclass
class _Spec:
    method: str
    family: core.KFamily
    link: str
    x: Optional[np.ndarray]
    bandwidth: float
    x_bandwidth: Optional[float]
    x_points: Optional[int]
    kernel: str
    local_degree: int
    stata: bool
    rescale: bool


def _parametric(
    data: _Data, spec: _Spec, u: np.ndarray, clusters: Optional[np.ndarray], vce: str
) -> Dict[str, Any]:
    """OLS of ``Y`` on ``X, p X, K(p)`` with the variance of every output."""
    n, kx = len(data.y), data.X.shape[1]
    X1 = np.column_stack([data.X, np.ones(n)])
    H = np.column_stack([X1, data.Z])
    stage = core.fit_propensity(data.d, H, spec.link)
    p, f = stage.p, stage.f
    family = spec.family
    W = np.column_stack([X1, X1 * p[:, None], family.K(p)])
    if _matrix_rank(W / np.linalg.norm(W, axis=0)) < W.shape[1]:
        raise IdentificationFailure(
            "local_iv: the outcome regression is collinear.",
            recovery_hint="The propensity score varies too little given the "
            "covariates; lower degree=, drop covariates, or use a stronger "
            "instrument.",
        )
    A = np.linalg.inv(W.T @ W)
    beta = A @ (W.T @ data.y)
    e = data.y - W @ beta
    k1 = kx + 1
    gain = beta[k1:]
    x_eval = data.X.mean(axis=0) if spec.x is None else spec.x
    at = np.append(x_eval, 1.0)
    curve = np.column_stack([np.tile(at, (len(u), 1)), family.k(u)])
    q, Zt, pi = core.instrument_residual(data.d, X1, data.Z)
    G = None if clusters is None else int(clusters.max()) + 1
    K = W.shape[1]

    def pick(L: np.ndarray) -> np.ndarray:
        # rows over (b1 - b0, k) as rows over all coefficients
        return np.column_stack([np.zeros((len(L), k1)), L])

    def summed(infl: np.ndarray) -> np.ndarray:
        if clusters is None:
            return infl
        out = np.zeros((int(clusters.max()) + 1, infl.shape[1]))
        np.add.at(out, clusters, infl)
        return out

    if spec.stata:
        # p, the covariate means and the weights taken as known
        if vce == "iid":
            V = A * (e @ e) / (n - K)
        else:
            s = summed(W * e[:, None])
            factor = n / (n - K)
            if G is not None:
                factor = G / (G - 1) * (n - 1) / (n - K)
            V = factor * A @ (s.T @ s) @ A
        weights = core.grid_weights(
            u, data.X, data.d, stage, q, data.policy, spec.link, True, False
        )
        names = list(weights)
        rows = []
        for name in names:
            w, xs = weights[name]
            if name == "ATE":
                xs = x_eval
            rows.append(np.concatenate([np.append(xs, 1.0) * w.sum(), w @ family.k(u)]))
        L = np.array(rows)
        effects = L @ gain
        V_eff = pick(L) @ V @ pick(L).T
        V_mte = pick(curve) @ V @ pick(curve).T
    else:
        # influence functions of the two stages together
        dW = np.column_stack(
            [np.zeros((n, k1)), X1 * f[:, None], family.k(p) * f[:, None]]
        )
        slope = dW @ beta
        J = (dW * e[:, None] - W * slope[:, None]).T @ H / n
        if_beta = (W * e[:, None] + stage.influence @ J.T) @ (A * n)
        if_gain = if_beta[:, k1:]
        dx = data.X - data.X.mean(axis=0)
        if_x = dx @ gain[:kx] if spec.x is None else np.zeros(n)
        rows_of = core.effect_rows(family, X1, stage, data.policy)
        if spec.x is not None:
            fixed = np.tile(np.append(spec.x, 1.0), (n, 1))
            C = np.column_stack([fixed, np.zeros((n, family.size))])
            rows_of["ATE"] = (C, np.ones(n), 0.0 * C, np.zeros(n))
        names, values, infl = [], [], []
        for name, (C, b, dC, db) in rows_of.items():
            names.append(name)
            est = C.mean(axis=0) @ gain / b.mean()
            chain = ((dC @ gain - est * db) @ H / n) @ stage.influence.T
            infl.append(
                (C @ gain - est * b + if_gain @ C.mean(axis=0) + chain) / b.mean()
            )
            values.append(est)
            if name == "ATU":
                # LATE: the ATT numerator and denominator weighted by q
                C, b, dC, db = rows_of["ATT"]
                a = C @ gain
                est = (q @ a) / (q @ b)
                v = a - est * b
                if_v = (
                    q * v
                    + if_gain @ (q @ C / n)
                    + ((q * (dC @ gain - est * db)) @ H / n) @ stage.influence.T
                )
                # partialling out X1 and the first-stage coefficients
                if_v -= q * (X1 @ np.linalg.solve(X1.T @ X1, X1.T @ v))
                dt = data.d - X1 @ _lstsq(X1, data.d, rcond=None)[0]
                B = np.linalg.solve(Zt.T @ Zt / n, (Zt * (dt - q)[:, None]).T).T
                if_v += B @ (Zt.T @ v / n)
                names.append("LATE")
                values.append(est)
                infl.append(if_v / (q @ b / n))
        effects = np.array(values)
        factor = n / (n - K) if G is None else G / (G - 1) * (n - 1) / (n - K)

        def cov(i: np.ndarray) -> np.ndarray:
            s = summed(i)
            return np.asarray(factor * s.T @ s / n**2)

        V_eff = cov(np.column_stack(infl))
        V = cov(if_beta)
        V_mte = cov(if_gain @ curve.T + if_x[:, None])
    df = (n - K if G is None else G - 1) if spec.stata else np.inf
    return {
        "effects": dict(zip(names, effects)),
        "effects_se": np.sqrt(np.diag(V_eff)),
        "mte": curve @ gain,
        "mte_se": np.sqrt(np.diag(V_mte)),
        "beta": beta,
        "V": V,
        "df": df,
        "stage": stage,
        "x": x_eval,
        "se_method": (
            f"{vce}, propensity score and weights taken as known"
            if spec.stata
            else f"{vce}, both stages"
        ),
    }


def _semiparametric(
    data: _Data, spec: _Spec, u: Optional[np.ndarray]
) -> Dict[str, Any]:
    """Robinson step for the covariates, then the slope of a local polynomial."""
    n, kx = len(data.y), data.X.shape[1]
    X1 = np.column_stack([data.X, np.ones(n)])
    stage = core.fit_propensity(data.d, np.column_stack([X1, data.Z]), spec.link)
    p = stage.p
    if u is None:
        u = _support_grid(p, data.d, spec.stata)
    R = np.column_stack([data.X, data.X * p[:, None]])
    delta = np.zeros(2 * kx)
    widths = np.empty(0)
    if kx:
        if spec.x_bandwidth is None:
            widths = core.rule_of_thumb(p, R, spec.kernel)
        else:
            widths = np.full(2 * kx, float(spec.x_bandwidth))
        both = np.column_stack([data.y, R])
        h = np.append(spec.bandwidth, widths)
        if spec.x_points is None:
            fit = core.local_polynomial(p, p, both, h, 1, spec.kernel)
        else:
            points = np.linspace(p.min(), p.max(), spec.x_points)
            on_grid = core.local_polynomial(points, p, both, h, 1, spec.kernel)
            fit = np.column_stack([np.interp(p, points, c) for c in on_grid.T])
        res = both - fit
        delta, _, rank, _ = _lstsq(res[:, 1:], res[:, 0], rcond=None)
        if rank < 2 * kx or not np.isfinite(delta).all():
            raise IdentificationFailure(
                "local_iv: the covariates are collinear given the propensity score.",
                recovery_hint="Drop covariates or widen x_bandwidth=.",
            )
    partial = data.y - R @ delta
    k = core.local_polynomial(
        u, p, partial, np.array([spec.bandwidth]), spec.local_degree, spec.kernel, 1
    )[:, 0]
    x_eval = data.X.mean(axis=0) if spec.x is None else spec.x
    q, _, _ = core.instrument_residual(data.d, X1, data.Z)
    weights = core.grid_weights(
        u,
        data.X,
        data.d,
        stage,
        q,
        data.policy,
        spec.link,
        spec.stata,
        spec.rescale,
    )
    effects = {}
    for name, (w, xs) in weights.items():
        if name == "ATE":
            xs = x_eval
        effects[name] = float(w @ (xs @ delta[kx:] + k))
    return {
        "effects": effects,
        "mte": x_eval @ delta[kx:] + k,
        "u": u,
        "beta": delta,
        "stage": stage,
        "x": x_eval,
        "x_bandwidths": widths,
    }


def _overlap(p: np.ndarray, d: np.ndarray) -> Tuple[float, float]:
    t, c = p[d == 1], p[d == 0]
    return float(max(t.min(), c.min())), float(min(t.max(), c.max()))


def _support_grid(p: np.ndarray, d: np.ndarray, stata: bool) -> np.ndarray:
    lo, hi = _overlap(p, d)
    if stata:
        lo, hi = float(p[d == 1].min()), float(p[d == 1].max())
    grid = np.arange(1, 100) / 100
    return np.asarray(grid[(grid >= lo) & (grid <= hi)])


@records_call("local_iv")
@expands_categorical_covariates("covariates")
def local_iv(
    data: pd.DataFrame,
    y: str,
    treat: str,
    instruments: Union[str, Sequence[str]],
    covariates: Optional[Union[str, Sequence[str]]] = None,
    *,
    method: Literal["normal", "polynomial", "semiparametric"] = "normal",
    degree: int = 2,
    propensity: Literal["probit", "logit", "linear"] = "probit",
    policy: Optional[str] = None,
    x: Optional[Dict[str, float]] = None,
    u_grid: Optional[Sequence[float]] = None,
    bandwidth: float = 0.2,
    x_bandwidth: Optional[float] = None,
    kernel: Literal["epanechnikov", "gaussian"] = "epanechnikov",
    local_degree: int = 2,
    x_points: Optional[int] = None,
    rescale: bool = True,
    vce: Optional[Literal["robust", "iid", "cluster"]] = None,
    cluster: Optional[str] = None,
    bootstrap: int = 0,
    alpha: float = 0.05,
    seed: Optional[int] = None,
    parity: Optional[Literal["stata"]] = None,
) -> LocalIVResult:
    """Marginal treatment effects by local instrumental variables.

    Fits ``E(Y | X, P(Z) = p) = X b0 + p X (b1 - b0) + K(p)`` and reports the
    derivative in ``p``, ``MTE(x, u) = x (b1 - b0) + k(u)``: the effect for
    people at the ``u``-th quantile of the resistance to treatment. The
    counterpart of Stata ``mtefe`` and of R ``localIV::mte``.

    Parameters
    ----------
    data : pd.DataFrame
        Estimation sample; rows with a missing value in a used column are
        dropped.
    y : str
        Outcome.
    treat : str
        Binary 0/1 treatment.
    instruments : str or sequence of str
        Instruments, excluded from the outcome equations.
    covariates : str or sequence of str, optional
        Covariates of the first stage and of both outcome equations.
        ``C(g)``, ``I(x**2)`` and text columns are expanded.
    method : {'normal', 'polynomial', 'semiparametric'}, default 'normal'
        Form of ``k(u)``: the joint normal selection model, a polynomial of
        degree ``degree``, or none. The last one identifies the curve only on
        the common support of the propensity scores.
    degree : int, default 2
        Degree of the MTE in ``u`` for ``method='polynomial'`` (``K`` has one
        degree more), as ``polynomial()`` of ``mtefe``.
    propensity : {'probit', 'logit', 'linear'}, default 'probit'
        First-stage model. Fitted values of ``'linear'`` outside [0, 1] are
        set to the bounds, with a warning; it is not available with
        ``method='normal'``.
    policy : str, optional
        Column with the propensity score under an alternative policy; adds
        the policy-relevant treatment effect ``PRTE``.
    x : dict, optional
        Covariate values at which the curve and the ATE are evaluated, for
        all covariates. Default the sample means.
    u_grid : sequence of float, optional
        Points of the curve in (0, 1). Default .01, .02, ..., .99, and for the
        semiparametric model the part of it on the common support.
    bandwidth : float, default 0.2
        Bandwidth of the regressions of the outcome on the propensity score
        (semiparametric), in standard deviations of the kernel.
    x_bandwidth : float, optional
        Bandwidth of the regressions of the covariates on the propensity
        score. Default the rule of thumb of Stata's ``lpoly``, one per
        covariate.
    kernel : {'epanechnikov', 'gaussian'}, default 'epanechnikov'
        Kernel of the local polynomials; the first scaled to unit variance as
        in Stata, so it reaches ``sqrt(5)`` bandwidths.
    local_degree : int, default 2
        Degree of the local polynomial whose slope is ``k``.
    x_points : int, optional
        Evaluate the covariate regressions at this many points and
        interpolate, for large samples. Default every row.
    rescale : bool, default True
        Scale the weights of the semiparametric effects to sum to one on the
        common support. Without it the part outside counts as zero.
    vce : {'robust', 'iid', 'cluster'}, optional
        Variance for the parametric models. Default ``'robust'``, or
        ``'iid'`` under ``parity='stata'``, the only setting in which it is
        available.
    cluster : str, optional
        Cluster variable, for the analytic variance or the bootstrap.
    bootstrap : int, default 0
        Number of pairs (or cluster) bootstrap draws for the standard errors.
        The semiparametric model has no other ones.
    alpha : float, default 0.05
        One minus the confidence level.
    seed : int, optional
        Seed of the bootstrap.
    parity : {'stata'}, optional
        Follow ``mtefe`` in the places listed under Notes.

    Returns
    -------
    LocalIVResult
        ``.effects``, ``.mte``, ``.coefficients``, ``.support``,
        ``.heterogeneity``, ``.summary()``, ``.plot()``.

    Raises
    ------
    IdentificationFailure
        No overlap, a first stage that separates the groups, or a collinear
        outcome regression.
    MethodIncompatibility
        An option that the chosen model does not support.

    Notes
    -----
    The effects average ``MTE`` with the weights of [@heckman2005structural].
    For the parametric models they are exact sample moments, for instance
    ``ATT = sum_i int_0^{p_i} MTE(x_i, u) du / sum_i p_i``, and need the
    functional form outside the common support. ``LATE`` uses the weights of
    2SLS with the same instruments. ``MPRTE1`` to ``MPRTE3`` are the marginal
    policies that shift the first-stage index, the propensity score, and the
    propensity score in proportion to its level [@carneiro2011estimating].

    Standard errors of the parametric models come from the influence
    functions of both stages, so they carry the estimation of the propensity
    score, of the covariate means and of the weights.

    ``parity='stata'`` does what ``mtefe`` does instead: (1) analytic
    standard errors take the propensity score and the weights as known; (2)
    the effects are sums over the points .01, ..., .99, and the weights of
    parametric models are not rescaled to one; (3) the semiparametric support
    is the range of the propensity score among the treated; (4) ``MPRTE3``
    is evaluated at the mean covariates and not at their weighted mean, and
    the 2SLS covariate weights carry a factor ``(n - 1) / n``. Two outputs of
    ``mtefe`` are not reproduced: ``MPRTE1`` with a logit or linear first
    stage, whose weights there do not follow the density of the index, and
    the three ``MPRTE`` of the semiparametric model, where it assigns the
    density of the propensity score at .01, .02, ... to the first, second,
    ... point of the support whatever its value.

    R ``localIV`` uses the same model with other smoothers (a loess line for
    the covariates, a binned local quadratic with a Gaussian kernel of
    bandwidth .25), so its curve is close but not equal.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z, v = rng.normal(size=3000), rng.normal(size=3000)
    >>> d = (z > v).astype(float)
    >>> y = 1 + d * (1 - 0.8 * v) + v + rng.normal(size=3000)
    >>> df = pd.DataFrame({'y': y, 'd': d, 'z': z})
    >>> res = sp.local_iv(df, 'y', 'd', 'z')      # true ATE is 1
    >>> bool(abs(res.effects.loc['ATE', 'estimate'] - 1) < 0.3)
    True
    >>> bool(res.effects.loc['ATT', 'estimate'] > res.effects.loc['ATU', 'estimate'])
    True

    References
    ----------
    [@heckman1999local]; [@heckman2005structural]; [@carneiro2011estimating];
    [@robinson1988root]; [@andresen2018exploring]
    """
    import warnings

    from .._input_validation import require_columns

    who = "local_iv"
    inst = [instruments] if isinstance(instruments, str) else list(instruments)
    covs = (
        []
        if covariates is None
        else [covariates] if isinstance(covariates, str) else list(covariates)
    )
    stata = parity == "stata"
    for name, value, allowed in (
        ("method", method, ("normal", "polynomial", "semiparametric")),
        ("propensity", propensity, ("probit", "logit", "linear")),
        ("kernel", kernel, tuple(core.KERNELS)),
        ("parity", parity, (None, "stata")),
        ("vce", vce, (None, "robust", "iid", "cluster")),
    ):
        if value not in allowed:
            raise MethodIncompatibility(
                f"{who}: {name}={value!r} is not one of {allowed}."
            )
    semi = method == "semiparametric"
    if vce is None:
        vce = "cluster" if cluster else ("iid" if stata else "robust")
    if (vce == "cluster") != (cluster is not None):
        raise MethodIncompatibility(
            f"{who}: vce='cluster' and cluster= go together; got vce={vce!r}, "
            f"cluster={cluster!r}."
        )
    if vce == "iid" and not stata:
        raise MethodIncompatibility(
            f"{who}: vce='iid' is the homoskedastic second-stage variance of "
            "Stata mtefe.",
            recovery_hint="Use vce='robust', or parity='stata'.",
        )
    if method == "normal" and propensity == "linear":
        raise MethodIncompatibility(
            f"{who}: the normal model needs propensity scores inside (0, 1).",
            recovery_hint="Use propensity='probit', or method='polynomial'.",
        )
    if int(degree) < 1 or int(local_degree) < 1 or not bandwidth > 0:
        raise MethodIncompatibility(
            f"{who}: degree and local_degree must be at least 1 and bandwidth "
            "positive."
        )
    if not inst:
        raise IdentificationFailure(
            f"{who}: no instrument given.",
            recovery_hint="Pass at least one excluded instrument.",
        )
    extra = [c for c in (policy, cluster) if c]
    used = list(dict.fromkeys([y, treat, *inst, *covs, *extra]))
    require_columns(data, used, function=who)
    frame = data[used].dropna()
    d = frame[treat].to_numpy(dtype=float)
    if not np.isin(d, (0.0, 1.0)).all() or d.min() == d.max():
        raise MethodIncompatibility(
            f"{who}: treat must be a 0/1 column with both values present."
        )
    n, kx = len(frame), len(covs)
    if n <= 2 * (kx + 1) + int(degree) + len(inst):
        raise DataInsufficient(f"{who}: {n} complete rows are too few.")
    if x is not None and set(x) != set(covs):
        raise MethodIncompatibility(
            f"{who}: x must give one value for each covariate {covs}; got "
            f"{sorted(x)}."
        )
    sample = _Data(
        frame[y].to_numpy(dtype=float),
        d,
        frame[covs].to_numpy(dtype=float).reshape(n, kx),
        frame[inst].to_numpy(dtype=float),
        None if policy is None else frame[policy].to_numpy(dtype=float),
    )
    if sample.policy is not None and (
        sample.policy.min() < 0 or sample.policy.max() > 1
    ):
        raise MethodIncompatibility(
            f"{who}: policy={policy!r} must hold propensity scores in [0, 1]."
        )
    first = np.column_stack([np.ones(n), sample.X, sample.Z])
    if _matrix_rank(first / np.linalg.norm(first, axis=0)) < first.shape[1]:
        raise IdentificationFailure(
            f"{who}: covariates and instruments are collinear.",
            recovery_hint="Drop the redundant columns; an instrument may not be a "
            "combination of the covariates.",
        )
    codes = None if cluster is None else pd.factorize(frame[cluster])[0]
    spec = _Spec(
        method,
        core.KFamily(method, int(degree)),
        propensity,
        None if x is None else np.array([float(x[c]) for c in covs]),
        float(bandwidth),
        x_bandwidth,
        x_points,
        kernel,
        int(local_degree),
        stata,
        bool(rescale),
    )
    grid = None if u_grid is None else np.sort(np.asarray(u_grid, dtype=float))
    if grid is not None and (grid.size == 0 or grid.min() <= 0 or grid.max() >= 1):
        raise MethodIncompatibility(f"{who}: u_grid must lie inside (0, 1).")
    if semi:
        fit = _semiparametric(sample, spec, grid)
        u = fit["u"]
    else:
        u = np.arange(1, 100) / 100 if grid is None else grid
        if stata and grid is not None:
            raise MethodIncompatibility(
                f"{who}: parity='stata' fixes the points of parametric models at "
                ".01, ..., .99; drop u_grid."
            )
        fit = _parametric(sample, spec, u, codes, vce)
    stage = fit["stage"]
    support = _overlap(stage.p, d)
    notes: List[str] = []
    if support[1] <= support[0] or (semi and len(u) < 2):
        raise IdentificationFailure(
            f"{who}: the propensity scores of treated and untreated rows do not "
            "overlap.",
            recovery_hint="The marginal treatment effect is identified only on "
            "the common support; check the instrument.",
            diagnostics={"support": support},
        )
    if stage.n_clipped:
        msg = f"{stage.n_clipped} linear fitted values outside [0, 1] set to the bounds"
        notes.append(msg)
        warnings.warn(f"{who}: {msg}.", UserWarning, stacklevel=2)
    if semi:
        notes.append(
            f"effects cover u in [{u[0]:.2f}, {u[-1]:.2f}]"
            + (", weights rescaled to one there" if rescale else "")
        )
    elif support[0] > 0.05 or support[1] < 0.95:
        notes.append(
            "effects extrapolate the functional form outside the common support"
        )
    names = list(fit["effects"])
    est = np.array([fit["effects"][k] for k in names])
    labels = [f"beta0:{c}" for c in covs] + ([] if semi else ["beta0:_cons"])
    labels += [f"beta1-beta0:{c}" for c in covs]
    labels += (
        [] if semi else ["beta1-beta0:_cons"] + [f"k:{k}" for k in spec.family.names]
    )
    point = np.concatenate([est, fit["mte"], fit["beta"]])
    crit = float(stats.norm.ppf(1 - alpha / 2))
    if bootstrap:
        V_all, done = _bootstrap(sample, spec, u, codes, int(bootstrap), seed, names)
        se = np.sqrt(np.diag(V_all))
        V_beta = V_all[len(est) + len(u) :, len(est) + len(u) :]
        how = f"{'cluster' if codes is not None else 'pairs'} bootstrap, {done} draws"
        df = np.inf
    elif semi:
        se = np.full(len(point), np.nan)
        V_beta = np.full((len(labels), len(labels)), np.nan)
        how, df = "none; set bootstrap=", np.inf
    else:
        V_beta, df, how = fit["V"], fit["df"], fit["se_method"]
        se = np.concatenate(
            [fit["effects_se"], fit["mte_se"], np.sqrt(np.diag(V_beta))]
        )
        if np.isfinite(df):
            crit = float(stats.t.ppf(1 - alpha / 2, df))

    def table(sl: slice, index: pd.Index) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "estimate": point[sl],
                "se": se[sl],
                "ci_lower": point[sl] - crit * se[sl],
                "ci_upper": point[sl] + crit * se[sl],
            },
            index=index,
        )

    a, b = len(est), len(est) + len(u)
    curve = table(slice(a, b), pd.RangeIndex(len(u))).rename(
        columns={"estimate": "mte"}
    )
    curve.insert(0, "u", u)
    coefs = table(slice(b, None), pd.Index(labels, name="term"))
    tests = {"observed": np.nan, "essential": np.nan}
    if np.isfinite(V_beta).all():
        prefix = {"observed": "beta1-beta0:", "essential": "k:"}
        for key, start in prefix.items():
            at = [
                i
                for i, t in enumerate(labels)
                if t.startswith(start) and not t.endswith(":_cons")
            ]
            if at:
                g = fit["beta"][at]
                wald, q, _ = wald_or_drop(
                    g,
                    V_beta[np.ix_(at, at)],
                    f"sp.local_iv: the test of {key} heterogeneity",
                    names=[labels[i] for i in at],
                )
                if q:
                    tests[key] = float(
                        stats.f.sf(wald / q, q, df)
                        if np.isfinite(df)
                        else stats.chi2.sf(wald, q)
                    )
    info: Dict[str, Any] = {
        "method": method,
        "propensity": propensity,
        "se_method": how,
        "degree": int(degree) if method == "polynomial" else None,
        "propensity_coefficients": dict(
            zip([*covs, "_cons", *inst], map(float, stage.coef))
        ),
        "x": dict(zip(covs, map(float, fit["x"]))),
        "parity": parity,
        "alpha": float(alpha),
        "df": float(df) if np.isfinite(df) else None,
        "notes": notes,
    }
    if semi:
        info["bandwidth"] = float(bandwidth)
        info["x_bandwidths"] = dict(
            zip(labels, (float(h) for h in fit["x_bandwidths"]))
        )
    return LocalIVResult(
        effects=table(slice(0, a), pd.Index(names, name="effect")),
        mte=curve,
        coefficients=coefs,
        support=support,
        heterogeneity=tests,
        n_obs=n,
        model_info=info,
    )


def _bootstrap(
    data: _Data,
    spec: _Spec,
    u: np.ndarray,
    codes: Optional[np.ndarray],
    reps: int,
    seed: Optional[int],
    names: List[str],
) -> Tuple[np.ndarray, int]:
    """Covariance of (effects, curve, coefficients) over pairs or cluster
    draws; every step, the propensity score included, is repeated."""
    import warnings

    rng = np.random.default_rng(seed)
    n = len(data.y)
    groups: Optional[List[np.ndarray]] = None
    if codes is not None:
        order = np.argsort(codes, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    draws = []
    for _ in range(reps):
        if groups is None:
            rows = rng.integers(0, n, n)
        else:
            rows = np.concatenate(
                [groups[g] for g in rng.integers(0, len(groups), len(groups))]
            )
        part = data.take(rows)
        try:
            if spec.method == "semiparametric":
                fit = _semiparametric(part, spec, u)
            else:
                fit = _parametric(part, spec, u, None, "robust")
        except (IdentificationFailure, np.linalg.LinAlgError):
            continue
        draws.append(
            np.concatenate(
                [[fit["effects"][k] for k in names], fit["mte"], fit["beta"]]
            )
        )
    kept = np.array([row for row in draws if np.isfinite(row).all()])
    if len(kept) < max(2, reps / 2):
        raise DataInsufficient(
            f"local_iv: only {len(kept)} of {reps} bootstrap draws could be fitted.",
            recovery_hint="Widen bandwidth=, or restrict u_grid to points with "
            "more observations.",
        )
    if len(kept) < reps:
        warnings.warn(
            f"local_iv: {reps - len(kept)} of {reps} bootstrap draws could not be "
            "fitted and were left out.",
            UserWarning,
            stacklevel=3,
        )
    return np.cov(kept.T), len(kept)
