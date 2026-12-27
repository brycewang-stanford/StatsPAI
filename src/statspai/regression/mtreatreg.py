"""Outcome regression with an endogenous multinomial treatment
(``mtreatreg`` of Deb and Trivedi)."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import stats

from .._input_validation import drops_zero_weights
from ..core._call_record import records_call
from ..core._units import column_scales, unscale_matrix
from ..exceptions import (
    ColumnNotFound,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)
from ._complex_special import expit
from ._erm_build import _covariance, _split, _vce, _words
from ._gsem_build import Response, _single_fit, make_response
from ._latent_ml import (
    Block,
    LatentFit,
    LatentModel,
    SimulatedModel,
    check_points,
    jacobian,
    maximise_latent,
)
from ._latent_result import LatentResult, effects_table, warn_boundary
from ._ml_engine import information_inverse
from ._optim_helpers import se_from_vcov

_FAMILIES = ("nbreg", "poisson", "gamma", "gaussian", "logit")


def halton_normal(clusters: int, draws: int, q: int, skip: int) -> np.ndarray:
    """``clusters x draws x q`` standard normal Halton draws: successive
    blocks of one sequence per dimension (bases 2, 3, 5, ...), started at
    element ``skip``."""
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    n = clusters * draws
    out = np.empty((n, q))
    for j in range(q):
        base, k = primes[j], np.arange(skip, skip + n)
        u, f = np.zeros(n), 1.0
        while np.any(k > 0):
            f /= base
            u += f * (k % base)
            k = k // base
        out[:, j] = stats.norm.ppf(u)
    return out.reshape(clusters, draws, q)


@records_call("mtreatreg")
@drops_zero_weights("mtreatreg", recorded=False)
def mtreatreg(
    formula: str,
    data: pd.DataFrame,
    *,
    mtreat: str,
    family: str = "nbreg",
    dispersion: str = "mean",
    base_value: Any = None,
    method: str = "quadrature",
    intpoints: int = 7,
    draws: int = 200,
    skip: int = 20,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 300,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> LatentResult:
    """
    Effect of an endogenous multinomial treatment on a count, positive,
    continuous or binary outcome (SSC ``mtreatreg``).

    The choice among ``J + 1`` treatments is a mixed multinomial logit and
    the latent factors of the choices enter the outcome::

        Pr(d_i = j | z_i, l_i)  proportional to  exp(z_i' a_j + l_ij)
        E(y_i | d_i, x_i, l_i) = g(x_i' b + sum_j gamma_j 1(d_i = j)
                                   + sum_j lambda_j l_ij)

    with ``l_ij`` independent standard normal. ``gamma_j`` is the effect of
    treatment ``j`` against the base; ``lambda_j`` differs from zero when
    unobserved determinants of choosing ``j`` also move the outcome.

    Parameters
    ----------
    formula : str
        Outcome equation without the treatment, ``"visits ~ x1 + x2"``. The
        indicators of the treatments are added.
    data : pd.DataFrame
        Rows with a missing value in a variable used are dropped.
    mtreat : str
        Treatment equation, ``"plan ~ x1 + x2 + z"``. It should contain
        covariates excluded from the outcome equation; identification rests
        on functional form otherwise.
    family : {"nbreg", "poisson", "gamma", "gaussian", "logit"}
        Outcome density given the latent factors. ``"nbreg"``, ``"poisson"``
        and ``"gamma"`` have a log link.
    dispersion : {"mean", "constant"}, default "mean"
        ``"nbreg"`` variance: NB2 (``density(negbin2)``) or NB1
        (``density(negbin1)``).
    base_value : optional
        Base treatment; the first category when omitted.
    method : {"quadrature", "simulated"}, default "quadrature"
        How the factors are integrated out: adaptive Gauss-Hermite
        quadrature, or the average over Halton draws (simulated maximum
        likelihood, as ``mtreatreg``), whose estimates depend on ``draws``.
    intpoints : int, default 7
        Quadrature points per factor.
    draws : int, default 200
        Halton draws per observation for ``method="simulated"``.
    skip : int, default 20
        First element of the Halton sequence used
        (``mtreatreg, startpoint()``).
    vce : {"oim", "robust", "cluster"}, optional
        Covariance of the estimates.
    cluster : str, optional
        Cluster identifier.
    weights : str, optional
        Column of non-negative weights.
    weights_as : {"frequency", "sampling"}, optional
        How to read ``weights``; ``"sampling"`` selects a robust covariance.
    maxiter : int, default 300
        Iterations.
    tol : float, default 1e-8
        Convergence criterion on ``g'(-H)^{-1}g``.
    alpha : float, default 0.05
        Level of the reported intervals.

    Returns
    -------
    LatentResult
        ``params`` has the treatment equations (``"plan[1]:z"``), the
        outcome equation with the effects ``"visits:plan[1]"``, the factor
        loadings ``"/lambda[1]"`` and the ancillary parameters.
        ``margins("plan")`` is the average treatment effect on the outcome
        scale, ``predict("po")`` the potential outcome means and
        ``predict("pr")`` the treatment probabilities.

    Notes
    -----
    The likelihood is that of Deb and Trivedi [@deb2006specification;
    @deb2006maximum]. Quadrature gives its maximum up to integration error,
    which the Stata command ``gsem`` confirms to seven digits; simulated
    estimates approach it as ``draws`` grows.

    .. versionchanged:: 1.62.0
        Estimates and standard errors no longer depend on the units of the
        covariates, which could decide the local maximum that was reached.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x, z, l = rng.normal(size=(3, 800))
    >>> v = np.column_stack([0 * x, 0.5 * x + z + l, 0.3 - 0.5 * x])
    >>> d = (v + rng.gumbel(size=v.shape)).argmax(axis=1)
    >>> y = rng.poisson(np.exp(0.5 + 0.2 * x + 0.5 * (d == 1) + 0.4 * l))
    >>> df = pd.DataFrame({"y": y, "d": d, "x": x, "z": z})
    >>> res = sp.mtreatreg("y ~ x", df, mtreat="d ~ x + z", family="poisson",
    ...                    intpoints=5)
    >>> bool(abs(res.params["y:d[1]"] - 0.5) < 0.4)
    True

    References
    ----------
    [@deb2006specification; @deb2006maximum]
    """
    who = "mtreatreg"
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(f"{who}: data must be a DataFrame.")
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(f"{who}: alpha must lie in (0, 1).")
    fam = {"normal": "gaussian"}.get(str(family).lower(), str(family).lower())
    if fam not in _FAMILIES or dispersion not in ("mean", "constant"):
        raise MethodIncompatibility(
            f"{who}: family must be one of {list(_FAMILIES)} and dispersion 'mean' "
            f"or 'constant'; got {family!r}, {dispersion!r}.",
            recovery_hint="Use family='nbreg' for an overdispersed count.",
        )
    if method not in ("quadrature", "simulated"):
        raise MethodIncompatibility(
            f"{who}: method must be 'quadrature' or 'simulated'; got {method!r}.",
            recovery_hint="Use 'quadrature' unless simulated draws are wanted.",
        )
    from ..core._agent_summary import resolve_weights_as

    sampling = (
        resolve_weights_as(
            weights_as,
            has_weights=weights is not None,
            native="frequency",
            entry="sp.mtreatreg",
        )
        == "sampling"
    )
    vce_key = _vce(who, vce, cluster, sampling)
    dep, rhs = _split(formula, who, "formula")
    trt, zrhs = _split(mtreat, who, "mtreat=")
    named = [dep, trt] + [c for c in (cluster, weights) if c is not None]
    lost = [c for c in named if c not in data.columns]
    if lost:
        raise ColumnNotFound(
            f"{who}: column(s) {lost} not in data.",
            recovery_hint="Check the spelling against data.columns.",
            diagnostics={"missing": lost},
        )
    if trt in _words(rhs):
        raise MethodIncompatibility(
            f"{who}: {trt!r} is in the outcome equation already.",
            recovery_hint="Leave the treatment out of formula=; its indicators "
            "are added.",
        )
    used = [c for c in _words(f"{rhs} + {zrhs}") if c in data.columns] + named
    frame = data.loc[data[used].notna().all(axis=1)]
    if frame[trt].nunique() < 3:
        raise DataInsufficient(
            f"{who}: the treatment {trt!r} has {frame[trt].nunique()} categories; "
            "three or more are needed.",
            recovery_hint="For a binary treatment use sp.eregress(entreat=), or "
            "sp.gsem with a shared latent variable.",
        )
    every = np.ones(len(frame), dtype=bool)
    options = {"dispersion": dispersion, "base_value": base_value}
    options.update({"ll": None, "ul": None})
    y = make_response(dep, fam, [(t, None) for t in [rhs]], frame, every, options, who)
    d = make_response(trt, "mlogit", [(zrhs, None)], frame, every, options, who)
    assert d.density is not None
    arms = [d.density.outcomes[j] for j in d.density.eqs]  # type: ignore[attr-defined]
    base = next(v for v in d.density.outcomes if v not in arms)
    J, n = len(arms), len(frame)
    D = np.column_stack([(frame[trt] == a).to_numpy(dtype=float) for a in arms])
    y.X = np.column_stack([y.X, D])
    y.terms = y.terms + [f"{trt}[{a}]" for a in arms]
    w = np.ones(n) if weights is None else frame[weights].to_numpy(dtype=float)
    if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise MethodIncompatibility(
            f"{who}: weights must be finite and non-negative with a positive sum.",
            recovery_hint="Drop or fix the rows with negative weights.",
        )
    p, q, a = y.X.shape[1], d.X.shape[1], len(y.aux)
    # Regressors near unit size for the search and the finite differences.
    raw_designs = (y.X, d.X)
    s_y, s_d = column_scales(y.X), column_scales(d.X)
    y.X, d.X = y.X / s_y, d.X / s_d
    size = J * q + p + J + a
    if n <= size:
        raise DataInsufficient(
            f"{who}: {n} rows for {size} parameters.",
            recovery_hint="Use fewer covariates.",
        )
    blocks = [
        Block(trt, np.arange(n), [d.X] * J, d.fn),
        Block(dep, np.arange(n), [y.X], y.fn, y.aux),
    ]
    codes = np.arange(n)
    engine: LatentModel
    if method == "simulated":
        if isinstance(draws, bool) or int(draws) < 2 or int(skip) < 1 or J > 10:
            raise MethodIncompatibility(
                f"{who}: draws must be at least 2 and skip at least 1.",
                recovery_hint="Use draws=200 or more.",
            )
        U = halton_normal(n, int(draws), J, int(skip))
        engine = SimulatedModel(blocks, J, codes, w, U)
    else:
        points = check_points(intpoints, J, who)
        engine = LatentModel(blocks, J, codes, w, points)

    def reduced(t: np.ndarray) -> np.ndarray:
        # treatment and outcome coefficients, loadings (identity for the
        # treatment indices, lambda for the outcome), ancillaries
        load = np.concatenate([np.eye(J).ravel(), t[J * q + p : J * q + p + J]])
        return np.concatenate([t[: J * q + p], load, t[J * q + p + J :]])

    g0 = _single_fit(d, w)[0]
    b0, aux0, _, _ = _single_fit(y, w)
    try:
        fit = maximise_latent(
            engine,
            reduced,
            np.concatenate([1.2 * g0, b0, np.zeros(J), aux0]),
            maxiter=int(maxiter),
            tol=float(tol),
            who=who,
        )
    except (ConvergenceFailure, NumericalInstability) as exc:
        last = (exc.diagnostics or {}).get("theta")
        if last is None or fam != "gaussian":
            raise
        left = float(np.exp(2.0 * last[-1])) / float(np.var(y.y))
        if left > 1e-2:
            raise
        raise ConvergenceFailure(
            f"{who}: the residual variance of {dep!r} is going to zero: the "
            "latent factors, whose variances are fixed at one, take up all of it.",
            recovery_hint="Independent factors for the choices against this "
            "base do not fit; try another base_value=. An ordered treatment can "
            "be modelled with sp.eregress(entreat=...).",
            diagnostics=exc.diagnostics,
        ) from exc
    bread = information_inverse(fit.hessian, who)
    groups = frame[cluster].to_numpy() if cluster is not None else None
    back = np.concatenate([np.tile(1.0 / s_d, J), 1.0 / s_y, np.ones(J + a)])
    V = _covariance(bread, fit.scores, w, vce_key, sampling, groups)
    V = unscale_matrix(V, back)
    fit = fit._replace(
        theta=back * fit.theta,
        scores=fit.scores / back,
        hessian=unscale_matrix(fit.hessian, 1.0 / back),
    )
    y.X, d.X = raw_designs
    names = [f"{trt}[{arm}]:{c}" for arm in arms for c in d.terms]
    names += [f"{dep}:{c}" for c in y.terms]
    names += [f"/lambda[{arm}]" for arm in arms]
    names += [f"/var(e.{dep})" if x == "var" else f"/{x}" for x in y.aux]
    scale = np.ones(size)
    est = fit.theta.copy()
    if fam == "gaussian":
        est[-1] = np.exp(2.0 * est[-1])
        scale[-1] = 2.0 * est[-1]
    Vr = V * np.outer(scale, scale)
    warn_boundary(who, names, est, float(np.var(y.y)))
    units = frame.index
    n_total = n if weights is None or sampling else int(round(w.sum()))
    return LatentResult(
        command=who,
        params=pd.Series(est, index=names),
        std_errors=pd.Series(se_from_vcov(Vr), index=names),
        vcov=pd.DataFrame(Vr, index=names, columns=names),
        loglik=fit.ll,
        n_obs=n_total,
        n_groups=n_total,
        equations=[trt, dep],
        vce=vce_key,
        alpha=float(alpha),
        converged=fit.converged,
        iterations=fit.n_iter,
        n_free=size,
        latent=effects_table(engine, fit, [f"l[{x}]" for x in arms], np.eye(J), units),
        model_info={
            "model_type": "Multinomial treatment-effects model",
            "formula": formula,
            "mtreat": mtreat,
            "family": fam,
            "dispersion": dispersion if fam == "nbreg" else None,
            "base": base,
            "method": method,
            "intpoints": intpoints if method == "quadrature" else f"{draws} draws",
            "cluster": cluster,
            "weights": weights,
        },
        _post=_Post(y, d, fit, V, w, frame.index, trt, arms, base, float(alpha)),
    )


class _Post:
    """Predictions and effects: the factors are integrated out."""

    def __init__(
        self,
        y: Response,
        d: Response,
        fit: LatentFit,
        V: np.ndarray,
        w: np.ndarray,
        index: pd.Index,
        trt: str,
        arms: List[Any],
        base: Any,
        alpha: float,
    ) -> None:
        self.y, self.d, self.fit, self.V, self.w = y, d, fit, V, w
        self.index, self.trt, self.arms, self.base = index, trt, arms, base
        self.alpha = alpha
        self.J, self.p, self.q = len(arms), y.X.shape[1], d.X.shape[1]
        z, v = np.polynomial.hermite_e.hermegauss(20)
        self._z, self._v = z, v / v.sum()

    def _mean(self, t: np.ndarray, X: np.ndarray, marginal: bool) -> np.ndarray:
        at = self.J * self.q
        xb = X @ t[at : at + self.p]
        lam = t[at + self.p : at + self.p + self.J]
        s2 = np.sum(lam * lam) if marginal else 0.0
        if self.y.family == "gaussian":
            return np.asarray(xb)
        if self.y.family == "logit":
            if not marginal:
                return np.asarray(expit(xb))
            eta = xb[:, None] + np.sqrt(s2) * self._z[None, :]
            return np.asarray(expit(eta) @ self._v)
        return np.asarray(np.exp(xb + 0.5 * s2))

    def _arm(self, j: int) -> np.ndarray:
        """Outcome design with everybody in arm ``j`` (0 is the base)."""
        X = self.y.X.copy()
        X[:, -self.J :] = 0.0
        if j:
            X[:, self.p - self.J + j - 1] = 1.0
        return np.asarray(X)

    def __call__(self, kind: str) -> pd.DataFrame:
        t = self.fit.theta
        if kind == "mu":
            out = {self.y.name: self._mean(t, self.y.X, True)}
        elif kind == "po":
            out = {
                f"{self.y.name}[{a}]": self._mean(t, self._arm(j), True)
                for j, a in enumerate([self.base] + self.arms)
            }
        elif kind == "xb":
            at = self.J * self.q
            out = {self.y.name: self.y.X @ t[at : at + self.p]}
            for j, a in enumerate(self.arms):
                zg = self.d.X @ t[j * self.q : (j + 1) * self.q]
                out[f"{self.trt}[{a}]"] = zg
        elif kind == "pr":
            return self._probabilities(t)
        else:
            raise MethodIncompatibility(
                f"mtreatreg.predict: type must be one of ['mu', 'po', 'pr', 'xb']; "
                f"got {kind!r}.",
                recovery_hint="Use 'po' for the potential outcome means.",
            )
        return pd.DataFrame(out, index=self.index)

    def _probabilities(self, t: np.ndarray) -> pd.DataFrame:
        G = t[: self.J * self.q].reshape(self.J, self.q)
        grid = np.meshgrid(*([self._z] * self.J), indexing="ij")
        u = np.column_stack([g.ravel() for g in grid])
        wg = np.meshgrid(*([self._v] * self.J), indexing="ij")
        v = np.prod([g.ravel() for g in wg], axis=0)
        eta = (self.d.X @ G.T)[:, None, :] + u[None]
        top = np.maximum(eta.max(axis=2), 0.0)
        e = np.exp(eta - top[:, :, None])
        den = np.exp(-top) + e.sum(axis=2)
        P = np.einsum("nmj,m->nj", e / den[:, :, None], v)
        table = {self.base: 1.0 - P.sum(axis=1)}
        table.update({a: P[:, j] for j, a in enumerate(self.arms)})
        assert self.d.density is not None
        out = pd.DataFrame(table, index=self.index)
        return out[list(self.d.density.outcomes)]

    def margins(
        self, dydx: Union[str, Sequence[str]], kind: str, equation: Optional[str]
    ) -> pd.DataFrame:
        if kind not in ("marginal", "fixedonly"):
            raise MethodIncompatibility(
                "mtreatreg.margins: predict must be 'marginal' or 'fixedonly'.",
                recovery_hint="'marginal' integrates the latent factors out.",
            )
        covs = [c for c in self.y.terms[: -self.J] if c != "_cons"]
        names = [dydx] if isinstance(dydx, str) else list(dydx)
        if names in (["*"], ["all"]):
            names = [self.trt] + covs
        lost = [v for v in names if v not in covs + [self.trt]]
        if lost:
            raise ColumnNotFound(
                f"mtreatreg.margins: {lost} are not terms of the outcome equation.",
                recovery_hint=f"Use {self.trt!r} or some of {covs}.",
            )
        wn = self.w / self.w.sum()
        full = kind == "marginal"
        rows, crit = [], float(stats.norm.ppf(1.0 - self.alpha / 2.0))
        for name in names:
            jobs = []
            if name == self.trt:
                for j, a in enumerate(self.arms):
                    label = f"{a} vs {self.base}"
                    jobs.append((label, self._arm(j + 1), self._arm(0), 1.0))
            else:
                k, h = self.y.terms.index(name), 1e-5
                h *= max(float(np.abs(self.y.X[:, k]).max()), 1e-3)
                up, dn = self.y.X.copy(), self.y.X.copy()
                up[:, k] += h
                dn[:, k] -= h
                jobs.append(("dy/dx", up, dn, 2.0 * h))
            for label, A, B, div in jobs:

                def f(t: np.ndarray) -> np.ndarray:
                    gap = self._mean(t, A, full) - self._mean(t, B, full)
                    return np.atleast_1d(wn @ gap / div)

                b = float(np.real(f(self.fit.theta))[0])
                g = jacobian(f, self.fit.theta)
                s = float(se_from_vcov(g @ self.V @ g.T)[0])
                z = b / s if s > 0 else np.nan
                rows.append(
                    {
                        "term": name,
                        "contrast": label,
                        "estimate": b,
                        "std_error": s,
                        "statistic": z,
                        "p_value": float(2.0 * stats.norm.sf(abs(z))),
                        "conf_low": b - crit * s,
                        "conf_high": b + crit * s,
                    }
                )
        return pd.DataFrame(rows)
