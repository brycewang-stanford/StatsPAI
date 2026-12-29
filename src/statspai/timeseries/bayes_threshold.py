"""Bayesian threshold autoregression: ``sp.bayes_tar``.

With a natural conjugate prior in each regime the coefficients and the
variances integrate out, so the posterior of the delay and the thresholds is
computed at every point of their finite support. Nothing is iterated: the
draws are independent.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd
from scipy import special

from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..mcmc._assemble import assemble
from ..mcmc._chains import ChainRun
from ..mcmc._core import check_mcmc_args, spawn_rngs
from ..mcmc._ts_common import (
    BayesTimeSeriesResult,
    band,
    check_level,
    choice,
    read_series,
)
from ..output._lineage import records_provenance

FN = "sp.bayes_tar"


class _Segments:
    """Posterior quantities of every regime ``z in (z_i, z_j]``."""

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        z: np.ndarray,
        prior: Tuple[np.ndarray, np.ndarray, float, float],
    ) -> None:
        order = np.argsort(z, kind="stable")
        self.order, self.z = order, z[order]
        self.b0, self.P0, self.a0, self.d0 = prior  # P0: prior precision / s2
        ys, Xs = y[order], X[order]
        k = X.shape[1]
        zero = np.zeros((1, k, k))
        self.XX = np.vstack([zero, np.cumsum(Xs[:, :, None] * Xs[:, None, :], axis=0)])
        self.Xy = np.vstack([np.zeros((1, k)), np.cumsum(Xs * ys[:, None], axis=0)])
        self.yy = np.concatenate([[0.0], np.cumsum(ys * ys)])
        self.ld0 = float(np.sum(np.log(self.P0)))

    def stats(
        self, lo: np.ndarray, hi: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Size, log determinant ratio, quadratic form, posterior mean and
        precision of the regimes holding the sorted rows ``lo:hi``."""
        A = self.XX[hi] - self.XX[lo] + np.diag(self.P0)
        r = self.Xy[hi] - self.Xy[lo] + self.P0 * self.b0
        m = np.linalg.solve(A, r[:, :, None])[:, :, 0]
        q = (
            self.yy[hi]
            - self.yy[lo]
            + float(self.b0 @ (self.P0 * self.b0))
            - np.einsum("ij,ij->i", m, r)
        )
        ld = 0.5 * (self.ld0 - np.linalg.slogdet(A)[1])
        return hi - lo, ld, np.maximum(q, 0.0), m, A

    def log_ml(self, n: np.ndarray, ld: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Log marginal likelihood of the rows sharing one variance."""
        a = self.a0 + 0.5 * n
        out: np.ndarray = (
            -0.5 * n * np.log(2.0 * np.pi)
            + ld
            + self.a0 * np.log(self.d0)
            - special.gammaln(self.a0)
            + special.gammaln(a)
            - a * np.log(self.d0 + 0.5 * q)
        )
        return out


def _orders(ar_order: Any, regimes: int) -> List[int]:
    vals = [ar_order] * regimes if np.ndim(ar_order) == 0 else list(ar_order)
    if len(vals) != regimes or any(
        not isinstance(v, (int, np.integer)) or v < 0 for v in vals
    ):
        raise MethodIncompatibility(
            f"{FN}: ar_order must be a non-negative integer or one per regime "
            f"({regimes}); got {ar_order!r}.",
            recovery_hint="ar_order=2 puts two lags in every regime.",
        )
    return [int(v) for v in vals]


def _pair(value: Any, name: str, positive_first: bool) -> Tuple[float, float]:
    try:
        a, b = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{FN}: {name} must be two numbers; got {value!r}.",
            recovery_hint=f"For instance {name}=(1.0, 1.0).",
        ) from exc
    if not (np.isfinite(a) and np.isfinite(b) and b > 0 and (a > 0 or not positive_first)):  # fmt: skip # noqa: E501
        raise MethodIncompatibility(
            f"{FN}: {name}={value!r} is not valid.",
            recovery_hint=(
                "Shape and scale must be positive."
                if positive_first
                else "Give (mean, variance) with variance > 0."
            ),
        )
    return a, b


@records_provenance(FN, record_defaults=("seed",))
def bayes_tar(
    y: Union[str, np.ndarray, pd.Series],
    data: Optional[pd.DataFrame] = None,
    *,
    ar_order: Union[int, Sequence[int]] = 1,
    regimes: int = 2,
    delay: Union[int, Sequence[int]] = 1,
    threshold_var: Union[None, str, np.ndarray, pd.Series] = None,
    threshold: Union[None, float, Sequence[float]] = None,
    common_variance: bool = False,
    trim: float = 0.15,
    threshold_prior: str = "observed",
    coef_prior: Tuple[float, float] = (0.0, 10.0),
    sigma2_prior: Optional[Tuple[float, float]] = None,
    horizon: int = 0,
    draws: int = 10000,
    seed: Optional[int] = None,
    level: float = 0.95,
) -> BayesTimeSeriesResult:
    """Bayesian threshold autoregression with unknown threshold and delay.

    In regime ``j``, ``r_{j-1} < z_{t-d} <= r_j``,
    ``y_t = c_j + phi_j1 y_{t-1} + ... + e_t`` with ``e_t ~ N(0,
    sigma_j^2)``. The trigger ``z`` is the series itself unless
    ``threshold_var`` is given.

    Parameters
    ----------
    y : str or 1-d array
        The series in time order, or its column in ``data``.
    data : DataFrame, optional
        Needed when ``y`` or ``threshold_var`` is a column name.
    ar_order : int or sequence of int, default 1
        Lags in every regime, or one number per regime.
    regimes : {1, 2, 3}, default 2
        Number of regimes; 1 is the linear autoregression on the same
        sample, for the Bayes factor against it.
    delay : int or sequence of int, default 1
        Delay ``d`` of the trigger, or the candidate values, equally likely
        a priori.
    threshold_var : str or array, optional
        Another trigger variable, dated as ``y``; it enters with the lag
        ``delay`` (0 is allowed).
    threshold : float or sequence, optional
        Known threshold(s). Default: unknown.
    common_variance : bool, default False
        One error variance for all regimes.
    trim : float, default 0.15
        Smallest share of the sample in a regime; the thresholds are limited
        to the values that respect it.
    threshold_prior : {'observed', 'uniform'}, default 'observed'
        ``'observed'``: equal probability on every admissible observed value
        of the trigger. ``'uniform'``: continuous uniform between the
        smallest and the largest admissible value.
    coef_prior : (mean, variance), default (0, 10)
        ``b_j | sigma_j^2 ~ N(mean, variance sigma_j^2)`` for each
        coefficient. It must be proper: with a flat prior the posterior of
        the threshold is not defined. The probabilities of the threshold and
        the marginal likelihood depend on it.
    sigma2_prior : (shape, scale), optional
        Inverse gamma prior of each error variance. Default shape 2.5 and a
        scale that puts the prior mean at the residual variance of the
        linear autoregression.
    horizon : int, default 0
        Forecast this many periods from the posterior predictive
        distribution (``.forecasts``); not with ``threshold_var``.
    draws, seed, level
        Number of independent draws, the seed and the level of the
        intervals.

    Returns
    -------
    BayesTimeSeriesResult
        ``params`` has ``Intercept[j]``, ``L1[j]``, ..., ``sigma[j]``,
        ``threshold`` (``threshold[1]``, ``threshold[2]``) and ``delay``
        where unknown. ``states`` has the probability of each regime by
        date. ``model_info`` has ``log_marginal_likelihood`` (exact),
        ``log_ml_linear`` of the linear autoregression under the same prior
        and ``threshold_posterior``, the probability of every admissible
        value.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> y = np.zeros(400)
    >>> for t in range(1, 400):
    ...     phi, c = (0.6, -1.0) if y[t - 1] <= 0 else (0.3, 1.0)
    ...     y[t] = c + phi * y[t - 1] + rng.normal()
    >>> fit = sp.bayes_tar(y, ar_order=1, delay=[1, 2], draws=2000, seed=1)
    >>> bool(abs(fit.params["threshold"]) < 0.3)
    True
    >>> info = fit.model_info
    >>> bool(info["log_marginal_likelihood"] > info["log_ml_linear"])
    True

    References
    ----------
    [@geweke1993bayesianthreshold]
    """
    check_mcmc_args(draws, 0, 1, 1)
    check_level(level, FN)
    threshold_prior = choice(
        threshold_prior, ("observed", "uniform"), "threshold_prior", FN
    )
    if regimes not in (1, 2, 3):
        raise MethodIncompatibility(
            f"{FN}: regimes must be 1, 2 or 3; got {regimes!r}.",
            recovery_hint="Use regimes=2 for a single threshold.",
        )
    if not 0.0 <= trim < 1.0 / regimes:
        raise MethodIncompatibility(
            f"{FN}: trim must be in [0, {1 / regimes:.3g}); got {trim!r}.",
            recovery_hint="trim=0.15 keeps 15 percent of the sample per regime.",
        )
    orders = _orders(ar_order, int(regimes))
    delays = [int(d) for d in np.atleast_1d(np.asarray(delay))]
    least = 1 if threshold_var is None else 0
    if not delays or min(delays) < least or len(set(delays)) < len(delays):
        raise MethodIncompatibility(
            f"{FN}: delay must hold different integers >= {least}; got {delay!r}.",
            recovery_hint="delay=[1, 2, 3] lets the data choose among three.",
        )
    if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 0:
        raise MethodIncompatibility(
            f"{FN}: horizon must be a non-negative integer; got {horizon!r}.",
            recovery_hint="horizon=8 forecasts eight periods.",
        )
    p = max(orders)
    skip = max(p, max(delays))
    vals, index, name = read_series(y, data, FN, skip + 3 * regimes * (p + 1))
    trig, trig_name = vals, name
    if threshold_var is not None:
        if horizon:
            raise MethodIncompatibility(
                f"{FN}: horizon= needs the future values of threshold_var.",
                recovery_hint="Drop horizon=, or let the series be its own trigger.",
            )
        trig, _, trig_name = read_series(threshold_var, data, FN, 1)
        if trig.size != vals.size:
            raise MethodIncompatibility(
                f"{FN}: threshold_var has {trig.size} values and y {vals.size}.",
                recovery_hint="Give both on the same dates.",
            )
    n = vals.size - skip
    yt = vals[skip:]
    X = np.column_stack([np.ones(n)] + [vals[skip - j : -j] for j in range(1, p + 1)])
    Z = {d: trig[skip - d : trig.size - d] for d in delays}
    m0, v0 = _pair(coef_prior, "coef_prior", False)
    if sigma2_prior is None:
        e = yt - X @ _lstsq(X, yt, rcond=None)[0]
        sig_prior = (2.5, 1.5 * float(e @ e) / max(n - p - 1, 1))
    else:
        sig_prior = _pair(sigma2_prior, "sigma2_prior", True)

    def segs(z: np.ndarray) -> List[_Segments]:
        return [
            _Segments(
                yt,
                X[:, : q + 1],
                z,
                (np.full(q + 1, m0), np.full(q + 1, 1.0 / v0), *sig_prior),
            )
            for q in orders
        ]

    linear = _Segments(
        yt, X, np.zeros(n), (np.full(p + 1, m0), np.full(p + 1, 1 / v0), *sig_prior)
    )  # fmt: skip
    st = linear.stats(np.array([0]), np.array([n]))
    log_linear = float(linear.log_ml(*st[:3])[0])

    cells: List[Dict[str, Any]] = []
    for d in delays:
        sg = segs(Z[d])
        zs = sg[0].z
        cuts, weight = _admissible(
            zs, regimes, trim, threshold, threshold_prior, orders
        )
        if len(cuts) == 0:
            raise DataInsufficient(
                f"{FN}: no threshold leaves enough observations in every regime "
                f"(trigger {trig_name}, delay {d}).",
                recovery_hint="Lower trim, use fewer lags or fewer regimes.",
            )
        edges = np.column_stack(
            [np.zeros(len(cuts), int), cuts, np.full(len(cuts), n)]
        )  # fmt: skip
        parts = [sg[j].stats(edges[:, j], edges[:, j + 1]) for j in range(regimes)]
        if common_variance:
            lml = sg[0].log_ml(
                cast(np.ndarray, sum(s[0] for s in parts)),
                cast(np.ndarray, sum(s[1] for s in parts)),
                cast(np.ndarray, sum(s[2] for s in parts)),
            )  # fmt: skip
        else:
            lml = cast(
                np.ndarray, sum(sg[j].log_ml(*parts[j][:3]) for j in range(regimes))
            )
        cells.append(
            {"d": d, "seg": sg, "edges": edges, "lml": lml, "w": weight, "stats": parts}
        )
    logp = np.concatenate([c["lml"] + np.log(c["w"]) for c in cells]) - np.log(
        len(cells)
    )
    log_ml = float(special.logsumexp(logp))
    post = np.exp(logp - log_ml)
    where = np.concatenate(
        [np.column_stack([np.full(len(c["lml"]), i), np.arange(len(c["lml"]))]) for i, c in enumerate(cells)]  # noqa: E501
    )  # fmt: skip

    ctl = ChainRun("bayes_tar")
    ctl.setup(
        {"y": vals, "z": trig},
        chains=1,
        thin=1,
        burnin=0,
        draws=draws,
        seed=seed,
        default_burnin=0,
        make_rngs=lambda c: spawn_rngs(seed, c),
        exact=True,
    )
    ctl.begin(0)
    rng = ctl.rngs[0]
    names = []
    for j, q in enumerate(orders, 1):
        names += [f"Intercept[{j}]"] + [f"L{i}[{j}]" for i in range(1, q + 1)]
    names += ["sigma"] if common_variance else [f"sigma[{j + 1}]" for j in range(regimes)]  # fmt: skip # noqa: E501
    est_r = regimes > 1 and threshold is None
    if est_r:
        names += (
            ["threshold"]
            if regimes == 2
            else [f"threshold[{j}]" for j in range(1, regimes)]
        )  # fmt: skip
    if len(delays) > 1 and regimes > 1:
        names.append("delay")
    out = np.empty((draws, len(names)))
    pick = rng.choice(len(post), size=draws, p=post / post.sum())
    prob = np.zeros((n, regimes))
    sizes = [q + 1 for q in orders]
    known = None if threshold is None else np.atleast_1d(np.asarray(threshold, float))
    thresholds = np.empty((draws, regimes - 1))
    for g, cnt in zip(*np.unique(pick, return_counts=True)):
        ci, k = where[g]
        c = cells[ci]
        rows = np.flatnonzero(pick == g)
        s2 = np.empty((cnt, regimes))
        if common_variance:
            a = sig_prior[0] + 0.5 * n
            b = sig_prior[1] + 0.5 * sum(s[2][k] for s in c["stats"])
            s2[:] = (b / rng.gamma(a, size=cnt))[:, None]
        at = 0
        for j in range(regimes):
            nj, _, q, mean, A = (v[k] for v in c["stats"][j])
            if not common_variance:
                s2[:, j] = (sig_prior[1] + 0.5 * q) / rng.gamma(
                    sig_prior[0] + 0.5 * nj, size=cnt
                )
            root = np.linalg.inv(np.linalg.cholesky(A)).T
            e = rng.standard_normal((cnt, sizes[j])) @ root.T
            out[rows, at : at + sizes[j]] = mean + np.sqrt(s2[:, j : j + 1]) * e
            at += sizes[j]
            member = c["seg"][0].order[c["edges"][k, j] : c["edges"][k, j + 1]]
            prob[member, j] += cnt
        ns = 1 if common_variance else regimes
        out[rows, at : at + ns] = np.sqrt(s2[:, :ns])
        at += ns
        if regimes > 1:
            zs = c["seg"][0].z
            inner = c["edges"][k, 1:-1]
            thr = np.repeat(zs[inner - 1][None, :], cnt, axis=0)
            if known is not None:
                thr = np.repeat(known[None, :], cnt, axis=0)
            elif threshold_prior == "uniform":
                thr = thr + rng.random(thr.shape) * (zs[inner] - zs[inner - 1])
            thresholds[rows] = thr
            if est_r:
                out[rows, at : at + regimes - 1] = thr
                at += regimes - 1
        if at < len(names):
            out[rows, at] = c["d"]
    ctl.end(0, None)
    info: Dict[str, Any] = {
        "independent": True,
        "ar_order": orders,
        "regimes": regimes,
        "log_marginal_likelihood": log_ml,
        "log_ml_linear": log_linear,
        "n_effective": n,
        "trigger": trig_name,
    }
    if regimes > 1:
        info["threshold_posterior"] = _support_table(cells, post, regimes, known)
    res: BayesTimeSeriesResult = assemble(
        BayesTimeSeriesResult,
        ctl,
        [out],
        names,
        level=level,
        burnin=0,
        info=info,
        stacklevel=4,
        model="tar",
        formula=f"{name} ~ {'linear AR' if regimes == 1 else 'TAR'}"
        f"({', '.join(map(str, orders))}), trigger {trig_name}",
        n_obs=n,
        sampler="exact posterior, independent draws",
        acceptance_rate=None,
        prior={
            "coefficients": f"N({m0:g}, {v0:g} sigma^2) each",
            "sigma^2": f"IG({sig_prior[0]:g}, {sig_prior[1]:g})",
            "threshold": "known" if known is not None else threshold_prior,
        },
        _model=None,
    )
    if regimes > 1:
        res.states = pd.DataFrame(
            prob / draws,
            index=index[skip:],
            columns=[f"regime{j + 1}" for j in range(regimes)],
        )
    if horizon:
        res.forecasts = _forecast(
            rng, vals, out, thresholds, orders, delays, names, int(horizon), level,
            common_variance,
        )  # fmt: skip
    return res


def _admissible(
    zs: np.ndarray,
    regimes: int,
    trim: float,
    threshold: Any,
    kind: str,
    orders: List[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Positions ``i`` (a regime ends with the ``i`` smallest values) of the
    admissible thresholds and their prior probabilities."""
    n = zs.size
    if regimes == 1:
        return np.empty((1, 0), dtype=int), np.ones(1)
    if threshold is not None:
        r = np.atleast_1d(np.asarray(threshold, dtype=float))
        if r.size != regimes - 1 or not np.isfinite(r).all() or (np.diff(r) <= 0).any():
            raise MethodIncompatibility(
                f"{FN}: threshold must hold {regimes - 1} increasing value(s); "
                f"got {threshold!r}.",
                recovery_hint="One value separates two regimes.",
            )
        at = np.searchsorted(zs, r, side="right")
        if at[0] == 0 or at[-1] == n or (np.diff(at) == 0).any():
            raise DataInsufficient(
                f"{FN}: the given threshold leaves a regime without observations.",
                recovery_hint="Choose a value inside the range of the trigger.",
            )
        return at[None, :], np.ones(1)
    least = [max(int(np.ceil(trim * n)), q + 2) for q in orders]
    ends = np.flatnonzero(np.diff(zs) > 0) + 1  # never split tied values
    gap = np.ones(n + 1)
    if kind == "uniform":
        gap[1:n] = np.diff(zs)
    if regimes == 2:
        ends = ends[(ends >= least[0]) & (n - ends >= least[1])]
        cuts = ends[:, None]
    else:
        a, b = np.meshgrid(ends, ends, indexing="ij")
        ok = (a >= least[0]) & (b - a >= least[1]) & (n - b >= least[2])
        cuts = np.column_stack([a[ok], b[ok]])
        if len(cuts) > 200_000:
            raise MethodIncompatibility(
                f"{FN}: {len(cuts)} pairs of thresholds are too many to enumerate.",
                recovery_hint="Raise trim, or use a shorter sample.",
            )
    w = gap[cuts].prod(axis=1)
    return cuts, w / w.sum()


def _support_table(
    cells: List[Dict[str, Any]],
    post: np.ndarray,
    regimes: int,
    known: Optional[np.ndarray],
) -> pd.DataFrame:
    """One row per admissible (delay, thresholds) with its probability."""
    rows, at = [], 0
    cols = ["threshold"] if regimes == 2 else ["threshold1", "threshold2"]
    for c in cells:
        inner = c["edges"][:, 1:-1]
        vals = c["seg"][0].z[inner - 1] if known is None else known[None, :]
        part = pd.DataFrame(vals, columns=cols)
        part.insert(0, "delay", c["d"])
        part["probability"] = post[at : at + len(part)]
        at += len(part)
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def _forecast(
    rng: np.random.Generator,
    vals: np.ndarray,
    out: np.ndarray,
    thresholds: np.ndarray,
    orders: List[int],
    delays: List[int],
    names: List[str],
    horizon: int,
    level: float,
    common: bool,
) -> pd.DataFrame:
    """Posterior predictive paths, one per draw."""
    m, R = len(out), len(orders)
    back = max(max(orders), max(delays))
    path = np.empty((m, back + horizon))
    path[:, :back] = vals[-back:]
    d = (
        out[:, names.index("delay")].astype(int)
        if "delay" in names
        else np.full(m, delays[0])
    )
    k = sum(orders) + R
    starts = np.cumsum([0] + [q + 1 for q in orders])
    sig = out[:, k : k + (1 if common else R)]
    row = np.arange(m)
    for h in range(horizon):
        t = back + h
        reg = (path[row, t - d][:, None] > thresholds).sum(axis=1) if R > 1 else 0 * row
        val: np.ndarray = np.empty(m)
        for j in range(R):
            b = out[:, starts[j] : starts[j + 1]]
            mean = b[:, 0] + sum(
                b[:, i] * path[:, t - i] for i in range(1, orders[j] + 1)
            )
            val = np.where(reg == j, mean, val)
        s = sig[:, 0] if common else sig[row, reg]
        path[:, t] = val + s * rng.standard_normal(m)
    tab = band(path[:, back:], level, pd.RangeIndex(1, horizon + 1, name="step"))
    tab.insert(1, "sd", path[:, back:].std(axis=0, ddof=1))
    return tab


__all__ = ["bayes_tar"]
