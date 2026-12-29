"""Bayesian regression with covariates measured with error:
``sp.bayes_measurement_error``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg, special

from .._input_validation import check_columns, require_finite
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.utils import create_design_matrices
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..output._lineage import records_provenance
from ._assemble import assemble
from ._chains import ChainRun
from ._core import (
    check_mcmc_args,
    design_for,
    is_default,
    normal_prior,
    note_default_prior,
    rinvgamma,
    rinvwishart,
    rmvnorm_prec,
    rtruncnorm,
)
from ._gibbs import run_sampler
from ._polyagamma import rpolyagamma
from .regress import BayesRegressResult

_FN = "sp.bayes_measurement_error"


@dataclass
class BayesMeasurementErrorResult(BayesRegressResult):
    """Posterior of a regression fitted by :func:`bayes_measurement_error`.

    Everything of :class:`BayesRegressResult`. After the outcome
    coefficients come ``sigma`` (gaussian outcome), the sd of each true
    covariate given the error-free ones (``sd_true:x``), the measurement
    error sd (``sd_error:x``, when estimated) and the reliability of one
    measurement (``reliability:x``), the share of its variance given the
    error-free covariates that is not error.

    Attributes
    ----------
    true_values : pd.DataFrame
        Posterior mean and sd of the true covariates of every row.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=150)
    >>> d = pd.DataFrame({"y": 1 + x + rng.normal(size=150)})
    >>> d["w1"], d["w2"] = x + rng.normal(0, 0.7, (2, 150))
    >>> fit = sp.bayes_measurement_error("y ~ x", d, error={"x": ["w1", "w2"]},
    ...                                  draws=500, burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesMeasurementErrorResult)
    True
    >>> fit.true_values.shape
    (150, 2)
    """

    true_values: pd.DataFrame = field(default_factory=pd.DataFrame)
    _parts: Any = field(default=None, repr=False)

    _citation_keys = ("richardson1993bayesian", "carroll2006measurement")

    def posterior_epred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the expected outcome at given *true* covariate values:
        ``data`` holds them in columns named as in the formula."""
        p = self._parts
        if data is None:
            raise MethodIncompatibility(
                "posterior_epred: pass data= with the true covariate values; those "
                "of the sample are unknown (see true_values)."
            )
        Z = design_for(p["info"], p["znames"], data)
        X = np.column_stack([Z, data[p["xnames"]].to_numpy(dtype=float)])
        b = self.draws.to_numpy()[:, : X.shape[1]]
        b = b if index is None else b[np.asarray(index)]
        eta = b @ X.T
        if p["family"] == "gaussian":
            return np.asarray(eta)
        return np.asarray(
            special.ndtr(eta) if p["family"] == "probit" else special.expit(eta)
        )

    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        level: Optional[float] = None,
    ) -> Any:
        """Posterior mean of the expected outcome at true covariate values,
        or ``what='interval'``."""
        mu = self.posterior_epred(data)
        if what == "mean":
            return mu.mean(axis=0)
        if what != "interval":
            raise MethodIncompatibility(
                f"what must be 'mean' or 'interval'; got {what!r}."
            )
        lo = (1.0 - (self.level if level is None else float(level))) / 2.0
        return pd.DataFrame(
            {
                "mean": mu.mean(axis=0),
                "lower": np.quantile(mu, lo, axis=0),
                "upper": np.quantile(mu, 1.0 - lo, axis=0),
            },
            index=data.index if data is not None else None,
        )


class _EIV:
    """Gibbs sampler of the structural model. ``X`` is drawn given the
    outcome, the measurements and its own regression on ``Z``."""

    def __init__(
        self,
        y: np.ndarray,
        Z: np.ndarray,
        wbar: np.ndarray,
        info: np.ndarray,
        reps: List[Optional[Tuple[float, float]]],
        family: str,
        pb: Tuple[np.ndarray, np.ndarray],
        pa: Tuple[np.ndarray, np.ndarray],
        ig: Tuple[float, float],
        igu: Tuple[float, float],
        iw: Tuple[float, np.ndarray],
    ) -> None:
        self.y, self.Z, self.family = y, Z, family
        self.wbar = wbar  # mean measurement, rows by covariates
        self.info = info  # replicates, or precision when the sd is known
        self.reps = reps  # (within sum of squares, replicates) or None
        self.n, self.q = Z.shape
        self.p = wbar.shape[1]
        (self.rb, self.Pb), (self.ra, self.Pa) = pb, pa
        self.ig, self.igu, self.iw = ig, igu, iw
        self.ZZ = Z.T @ Z
        self.watch: Tuple[np.ndarray, np.ndarray] = (
            np.zeros((self.n, self.p)),
            np.zeros((self.n, self.p)),
        )
        self.count = 0

    def start(self, rng: np.random.Generator, jitter: bool) -> Dict[str, Any]:
        X = self.wbar.copy()
        sx = X.std(axis=0, ddof=1)
        if jitter:
            X = X + rng.normal(0.0, 0.3 * sx, X.shape)
        a = _lstsq(self.Z, X, rcond=None)[0]
        su = np.array(
            [
                1.0 if r is None else max(r[0] / max(r[1] - self.n, 1), 1e-12)
                for r in self.reps
            ]
        )
        return {
            "X": X,
            "a": a,
            "S": np.cov(X - self.Z @ a, rowvar=False).reshape(self.p, self.p)
            + 1e-10 * np.diag(sx**2),
            "su2": su,
            "b": np.zeros(self.q + self.p),
            "s2": float(np.var(self.y)) if self.family == "gaussian" else 1.0,
        }

    def step(
        self, rng: np.random.Generator, st: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float]:
        X, a, S, su2, s2, b = (st[k] for k in ("X", "a", "S", "su2", "s2", "b"))
        n, q, p, Z = self.n, self.q, self.p, self.Z
        # outcome equation in the form t = [Z X] b + N(0, 1 / om)
        D = np.column_stack([Z, X])
        if self.family == "gaussian":
            t, om = self.y, np.full(n, 1.0 / s2)
        elif self.family == "probit":
            eta = D @ b
            lo = np.where(self.y > 0, 0.0, -np.inf)
            hi = np.where(self.y > 0, np.inf, 0.0)
            t, om = rtruncnorm(rng, eta, 1.0, lo, hi), np.ones(n)
        else:
            om = rpolyagamma(rng, D @ b)
            t = (self.y - 0.5) / om
        P = (D * om[:, None]).T @ D + self.Pb
        b, _ = rmvnorm_prec(rng, D.T @ (om * t) + self.rb, P)
        if self.family == "gaussian":
            e = t - D @ b
            s2 = rinvgamma(rng, self.ig[0] + 0.5 * n, self.ig[1] + 0.5 * float(e @ e))
            om = np.full(n, 1.0 / s2)
        bz, bx = b[:q], b[q:]
        # true covariates
        Si = linalg.inv(S)
        prec_w = self.info / su2
        Q = Si[None] + om[:, None, None] * np.outer(bx, bx)
        Q = np.broadcast_to(Q, (n, p, p)).copy()
        Q[:, np.arange(p), np.arange(p)] += prec_w
        rhs = (Z @ a) @ Si + prec_w * self.wbar + (om * (t - Z @ bz))[:, None] * bx
        if p == 1:
            v = 1.0 / Q[:, 0, 0]
            X = (v * rhs[:, 0] + np.sqrt(v) * rng.standard_normal(n))[:, None]
        else:
            L = np.linalg.cholesky(Q)
            m = np.linalg.solve(Q, rhs[:, :, None])
            z = rng.standard_normal((n, p, 1))
            X = (m + np.linalg.solve(np.swapaxes(L, 1, 2), z))[:, :, 0]
        # measurement error variances
        su2 = su2.copy()
        for j, r in enumerate(self.reps):
            if r is not None:
                ss = r[0] + float(self.info[:, j] @ (self.wbar[:, j] - X[:, j]) ** 2)
                su2[j] = rinvgamma(
                    rng, self.igu[0] + 0.5 * r[1], self.igu[1] + 0.5 * ss
                )
        # regression of the true covariates on the error-free ones
        Si = linalg.inv(S)
        P = np.kron(Si, self.ZZ) + self.Pa
        va, _ = rmvnorm_prec(rng, (Z.T @ X @ Si).T.reshape(-1) + self.ra, P)
        a = va.reshape(p, q).T
        E = X - Z @ a
        S = rinvwishart(rng, self.iw[0] + n, self.iw[1] + E.T @ E)
        return {"X": X, "a": a, "S": S, "su2": su2, "b": b, "s2": s2}, 1.0

    def keep(self, st: Dict[str, Any]) -> None:
        self.watch[0][:] += st["X"]
        self.watch[1][:] += st["X"] ** 2
        self.count += 1

    def row(self, st: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        sd = np.sqrt(np.diag(st["S"]))
        su = np.sqrt(st["su2"])
        out = [st["b"]]
        if self.family == "gaussian":
            out.append(np.array([np.sqrt(st["s2"])]))
        out.append(sd)
        for j, r in enumerate(self.reps):
            if r is not None:
                out.append(np.array([su[j]]))
        for j, r in enumerate(self.reps):
            if r is not None:
                out.append(np.array([sd[j] ** 2 / (sd[j] ** 2 + su[j] ** 2)]))
        return np.concatenate(out)


def _split_terms(formula: str, errs: List[str]) -> Tuple[str, str]:
    """The formula without the mismeasured covariates, which must enter as
    plain terms."""
    lhs, sep, rhs = formula.partition("~")
    terms = [t.strip() for t in rhs.split("+")]
    missing = [v for v in errs if v not in terms]
    if not sep or missing:
        raise MethodIncompatibility(
            f"{_FN}: {missing or errs} must be terms of the formula, as in "
            f"'y ~ {' + '.join(errs)} + z'; got {formula!r}."
        )
    rest = [t for t in terms if t not in errs]
    import re

    inside = [t for t in rest for v in errs if re.search(rf"\b{re.escape(v)}\b", t)]
    if inside:
        raise MethodIncompatibility(
            f"{_FN}: {inside} transforms a mismeasured covariate; the model is "
            "linear in it.",
            recovery_hint="Use sp.simex for a nonlinear term.",
        )
    return lhs.strip(), " + ".join(rest) or "1"


def _measurements(
    work: pd.DataFrame, error: Mapping[str, Any]
) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
    wbar: List[np.ndarray] = []
    info: List[np.ndarray] = []
    reps: List[Optional[Tuple[float, float]]] = []
    for v, spec in error.items():
        if isinstance(spec, (list, tuple)):
            W = work[list(spec)].to_numpy(dtype=float)
            m = (~np.isnan(W)).sum(axis=1).astype(float)
            mean = np.nansum(W, axis=1) / m
            within = float(np.nansum((W - mean[:, None]) ** 2))
            if m.sum() - len(m) < 2 or not within > 0:
                raise DataInsufficient(
                    f"{_FN}: the replicates of '{v}' do not vary within rows, so "
                    "the error variance cannot be estimated.",
                    recovery_hint="Give a known error sd instead.",
                )
            wbar.append(mean)
            info.append(m)
            reps.append((within, float(m.sum())))
        else:
            sd = (
                work[spec].to_numpy(dtype=float)
                if isinstance(spec, str)
                else np.full(len(work), float(spec))
            )
            if np.any(~(sd > 0)):
                raise MethodIncompatibility(
                    f"{_FN}: the error sd of '{v}' must be positive."
                )
            wbar.append(work[v].to_numpy(dtype=float))
            info.append(1.0 / sd**2)
            reps.append(None)
    return np.column_stack(wbar), np.column_stack(info), reps


@records_provenance(_FN, record_defaults=("seed",))
def bayes_measurement_error(
    formula: str,
    data: pd.DataFrame,
    error: Mapping[str, Union[float, str, List[str]]],
    family: Literal["gaussian", "probit", "logit"] = "gaussian",
    prior_mean: Any = 0.0,
    prior_var: Any = 1000.0,
    sigma_prior: Tuple[float, float] = (0.001, 0.001),
    error_prior: Tuple[float, float] = (0.001, 0.001),
    exposure_prior_var: float = 1000.0,
    exposure_sigma_prior: Optional[Tuple[float, Any]] = None,
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesMeasurementErrorResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesMeasurementErrorResult:
    """Bayesian regression with covariates measured with error.

    Three models fitted together: the outcome given the true covariates, the
    measurements given the true covariates (classical additive normal error)
    and the true covariates given the error-free ones (normal linear
    regression). The true values are parameters, so the posterior of the
    coefficients is corrected for attenuation and carries the uncertainty
    about them.

    Parameters
    ----------
    formula : str
        ``"y ~ x + z"``. The mismeasured covariates are plain terms.
    data : DataFrame
        Rows with a missing outcome or error-free covariate, or without any
        measurement, are dropped.
    error : dict
        For each mismeasured covariate, a list of columns with replicate
        measurements (the error variance is then estimated; a row may lack
        some), or the known error standard deviation of the column of that
        name, as a number or as a column with one value per row.
    family : {'gaussian', 'probit', 'logit'}
        Outcome model.
    prior_mean, prior_var
        Normal prior of the outcome coefficients, in the order of the table
        (error-free terms first): scalars, a vector or a matrix.
    sigma_prior : (float, float)
        Shape and rate of the inverse gamma prior of the outcome variance.
    error_prior : (float, float)
        The same for the measurement error variances.
    exposure_prior_var : float
        Variance of the normal prior, centred at zero, of the coefficients of
        the true covariates on the error-free ones.
    exposure_sigma_prior : (df, scale), optional
        ``InvWishart(df, scale)`` prior of the covariance matrix of the true
        covariates given the error-free ones. Default ``p + 1`` degrees of
        freedom and 0.02 times the variances of the measurements.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesMeasurementErrorResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesMeasurementErrorResult

    Notes
    -----
    Replicate measurements or a known error sd are what identifies the model;
    an error in the covariate that depends on the outcome is not covered.
    :func:`statspai.simex` makes no assumption on the distribution of the true
    covariate. For two instruments that measure the same quantity see
    :func:`statspai.bayes_method_comparison`.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.normal(size=300)
    >>> x = 0.5 * z + rng.normal(size=300)
    >>> d = pd.DataFrame({"z": z, "y": 1 + x + 0.5 * z + rng.normal(size=300)})
    >>> d["x"] = x + rng.normal(0, 0.8, 300)
    >>> fit = sp.bayes_measurement_error("y ~ x + z", d, error={"x": 0.8},
    ...                                  draws=1000, burnin=300, seed=1)
    >>> naive = sp.regress("y ~ x + z", d).params["x"]
    >>> bool(naive < 0.75 < fit.params["x"])
    True

    References
    ----------
    [@richardson1993bayesian; @carroll2006measurement]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if family not in ("gaussian", "probit", "logit"):
        raise MethodIncompatibility(
            f"{_FN}: family must be 'gaussian', 'probit' or 'logit'; got {family!r}."
        )
    for nm, pair in (("sigma_prior", sigma_prior), ("error_prior", error_prior)):
        if len(pair) != 2 or min(pair) <= 0:
            raise MethodIncompatibility(
                f"{_FN}: {nm} must be two positive numbers (shape, rate); got {pair!r}."
            )
    if not isinstance(error, Mapping) or not error:
        raise MethodIncompatibility(
            f"{_FN}: error must be a dict such as {{'x': ['w1', 'w2']}} or "
            "{'x': 0.3}."
        )
    ctl = ChainRun(
        "bayes_measurement_error",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    errs = list(error)
    lhs, rest = _split_terms(formula, errs)
    roles: Dict[str, Any] = {}
    need: List[str] = []
    for v, spec in error.items():
        if isinstance(spec, (list, tuple)):
            if len(spec) < 2:
                raise MethodIncompatibility(
                    f"{_FN}: '{v}' needs at least two replicate columns, or a known "
                    "error sd."
                )
            roles[f"replicates of {v}"] = list(spec)
        else:
            roles[v] = v
            need.append(v)
            if isinstance(spec, str):
                roles[f"error sd of {v}"] = spec
                need.append(spec)
    check_columns(data, roles, function=_FN)
    work = data.reset_index(drop=True)
    ok = work[need].notna().all(axis=1) if need else pd.Series(True, index=work.index)
    for spec in error.values():
        if isinstance(spec, (list, tuple)):
            ok &= work[list(spec)].notna().any(axis=1)
    work = work[ok]
    y_df, Z_df = create_design_matrices(f"{lhs} ~ {rest}", work)
    keep = Z_df.index
    work = work.loc[keep]
    y = np.asarray(y_df, dtype=float).reshape(len(keep), -1)[:, 0]
    Z = Z_df.to_numpy(dtype=float)
    info_d = getattr(Z_df, "design_info", None)
    zn = ["Intercept" if c == "const" else str(c) for c in Z_df.columns]
    n, q = Z.shape
    p = len(errs)
    require_finite(pd.DataFrame({lhs: y}), [lhs], function=_FN)
    if n < q + p + 3:
        raise DataInsufficient(f"{_FN}: {n} usable rows for {q + p} coefficients.")
    if family != "gaussian" and (
        not np.isin(y, (0.0, 1.0)).all() or not 0 < y.sum() < n
    ):
        raise MethodIncompatibility(
            f"{_FN}: family='{family}' needs a 0/1 outcome that takes both values."
        )
    wbar, info, reps = _measurements(work, error)
    require_finite(pd.DataFrame(wbar, columns=errs), errs, function=_FN)
    if _matrix_rank(np.column_stack([Z, wbar])) < q + p:
        raise MethodIncompatibility(
            f"{_FN}: the covariates {zn + errs} are collinear.",
            recovery_hint="Drop a redundant covariate.",
        )
    names = zn + errs
    b0, B0, Pb = normal_prior(q + p, prior_mean, prior_var, names)
    if not exposure_prior_var > 0:
        raise MethodIncompatibility(f"{_FN}: exposure_prior_var must be positive.")
    if exposure_sigma_prior is None:
        nu0, S0 = p + 1.0, 0.02 * np.diag(wbar.var(axis=0, ddof=1))
    else:
        nu0 = float(exposure_sigma_prior[0])
        sc = np.asarray(exposure_sigma_prior[1], dtype=float)
        S0 = sc * np.eye(p) if sc.ndim == 0 else sc
        if S0.shape != (p, p) or not nu0 > p - 1 or np.linalg.eigvalsh(S0)[0] <= 0:
            raise MethodIncompatibility(
                f"{_FN}: exposure_sigma_prior must be (df, scale) with df > {p - 1} "
                f"and scale a positive number or a positive definite {p} x {p} "
                "matrix."
            )
    Pa = np.eye(p * q) / exposure_prior_var
    sampler = _EIV(
        y,
        Z,
        wbar,
        info,
        reps,
        family,
        (Pb @ b0, Pb),
        (np.zeros(p * q), Pa),
        (float(sigma_prior[0]), float(sigma_prior[1])),
        (float(error_prior[0]), float(error_prior[1])),
        (nu0, S0),
    )
    pieces, _ = run_sampler(
        ctl,
        sampler,
        {
            "y": y,
            "Z": Z,
            "w": wbar,
            "info": info,
            "reps": [r or 0.0 for r in reps],
            "prior": [b0, B0, sigma_prior, error_prior, exposure_prior_var, nu0, S0],
            "family": family,
        },
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=2000,
    )
    est = [v for v, r in zip(errs, reps) if r is not None]
    all_names = (
        names
        + (["sigma"] if family == "gaussian" else [])
        + [f"sd_true:{v}" for v in errs]
        + [f"sd_error:{v}" for v in est]
        + [f"reliability:{v}" for v in est]
    )
    res = assemble(
        BayesMeasurementErrorResult,
        ctl,
        pieces,
        all_names,
        level=level,
        burnin=burnin,
        info={
            "family": family,
            "error": {
                v: ("replicates " + ", ".join(s) if isinstance(s, (list, tuple)) else s)
                for v, s in error.items()
            },
        },
        model="measurement_error",
        formula=formula,
        n_obs=n,
        sampler="Gibbs",
        acceptance_rate=None,
        prior={
            "coefficients": "normal, as given by prior_mean and prior_var",
            **(
                {"sigma^2": f"InvGamma({sigma_prior[0]:g}, {sigma_prior[1]:g})"}
                if family == "gaussian"
                else {}
            ),
            **(
                {"error variances": f"InvGamma({error_prior[0]:g}, {error_prior[1]:g})"}
                if est
                else {}
            ),
            "true covariates | error-free": f"N(0, {exposure_prior_var:g}) "
            f"coefficients, InvWishart(df {nu0:g}, scale diag "
            f"{np.diag(S0).round(5).tolist()})",
        },
    )
    if is_default(prior_var, 1000.0):
        t = res.table.loc[names]
        note_default_prior(
            res.diagnostics_info["warnings"],
            names,
            t["mean"].to_numpy(),
            t["sd"].to_numpy(),
            b0,
            np.sqrt(np.diag(B0)),
        )
    m1 = sampler.watch[0] / sampler.count
    sd = np.sqrt(np.maximum(sampler.watch[1] / sampler.count - m1**2, 0.0))
    res.true_values = pd.DataFrame(
        np.column_stack([np.column_stack([m1[:, j], sd[:, j]]) for j in range(p)]),
        columns=[c for v in errs for c in (v, f"{v}_sd")],
        index=data.index[keep],
    )
    res._parts = {"info": info_d, "znames": zn, "xnames": errs, "family": family}
    return res  # type: ignore[no-any-return]


__all__ = ["bayes_measurement_error", "BayesMeasurementErrorResult"]
