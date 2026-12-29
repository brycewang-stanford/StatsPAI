"""Bayesian sample selection model: ``sp.bayes_heckman``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Literal, Optional, Tuple, cast

import numpy as np
import pandas as pd
from scipy import special

from .._input_validation import require_finite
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
    rmvnorm_prec,
    rtruncnorm,
)
from ._gibbs import run_sampler
from .regress import BayesRegressResult

_FN = "sp.bayes_heckman"
_LOG_2PI = float(np.log(2.0 * np.pi))


@dataclass
class BayesHeckmanResult(BayesRegressResult):
    """Posterior of a selection model fitted by :func:`bayes_heckman`.

    Everything of :class:`BayesRegressResult`. Outcome coefficients keep
    their names, those of the selection equation are ``select:<term>``, and
    ``sigma``, ``rho`` and ``lambda`` (their product) follow.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=200), "z": rng.normal(size=200)})
    >>> e = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=200)
    >>> d["s"] = (0.3 + d["z"] + e[:, 1] > 0).astype(int)
    >>> d["y"] = np.where(d["s"] == 1, 1 + d["x"] + e[:, 0], np.nan)
    >>> fit = sp.bayes_heckman("y ~ x", d, select="s ~ x + z", draws=500,
    ...                        burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesHeckmanResult)
    True
    >>> fit.predict(d.head(2), what="selection").shape
    (2,)
    """

    _parts: Any = field(default=None, repr=False)

    _citation_keys = ("vanhasselt2011bayesian",)

    def _index(
        self, data: Optional[pd.DataFrame], index: Optional[Any], which: str
    ) -> np.ndarray:
        p = self._parts
        X = (
            p[which]
            if data is None
            else design_for(*cast(Tuple[Any, Any], p["info_" + which]), data)
        )
        K = p["X"].shape[1]
        d = self.draws.to_numpy()
        d = d if index is None else d[np.asarray(index)]
        b = d[:, :K] if which == "X" else d[:, K : K + p["Z"].shape[1]]
        return np.asarray(b @ X.T)

    def posterior_epred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the expected outcome of every row in the whole
        population, observed or not."""
        return self._index(data, index, "X")

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Log likelihood of every row of the estimation sample (outcome and
        selection together) under every draw."""
        if data is not None:
            raise MethodIncompatibility(
                "BayesHeckmanResult.log_lik is kept for the fitted rows only."
            )
        p = self._parts
        d = self.draws if index is None else self.draws.iloc[np.asarray(index)]
        return selection_loglik(
            p["y"],
            p["s"],
            self._index(None, index, "X"),
            self._index(None, index, "Z"),
            d["sigma"].to_numpy()[:, None],
            d["rho"].to_numpy()[:, None],
        )

    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: Literal["mean", "conditional", "selection", "interval"] = "mean",
        level: Optional[float] = None,
    ) -> Any:
        """Posterior predictions for the rows of ``data``.

        Parameters
        ----------
        data : DataFrame, optional
            New rows; the estimation sample when omitted.
        what : {'mean', 'conditional', 'selection', 'interval'}
            Expected outcome in the population, expected outcome given that
            the row is selected, probability of selection, or the population
            mean with its credible interval.
        level : float, optional
            Mass of the interval.
        """
        if what not in ("mean", "conditional", "selection", "interval"):
            raise MethodIncompatibility(
                "what must be 'mean', 'conditional', 'selection' or 'interval'; "
                f"got {what!r}."
            )
        if what == "selection":
            return special.ndtr(self._index(data, None, "Z")).mean(axis=0)
        mu = self._index(data, None, "X")
        if what == "conditional":
            zg = self._index(data, None, "Z")
            mills = np.exp(-0.5 * (zg**2 + _LOG_2PI) - special.log_ndtr(zg))
            return (mu + self.draws["lambda"].to_numpy()[:, None] * mills).mean(axis=0)
        if what == "mean":
            return mu.mean(axis=0)
        lo = (1.0 - (self.level if level is None else float(level))) / 2.0
        return pd.DataFrame(
            {
                "mean": mu.mean(axis=0),
                "lower": np.quantile(mu, lo, axis=0),
                "upper": np.quantile(mu, 1.0 - lo, axis=0),
            },
            index=self._parts["index"] if data is None else data.index,
        )


def selection_loglik(
    y: np.ndarray,
    s: np.ndarray,
    mu: np.ndarray,
    zg: np.ndarray,
    sigma: Any,
    rho: Any,
) -> np.ndarray:
    """Rowwise log likelihood of the selection model (latent variables
    integrated out); arrays broadcast."""
    r = (np.where(s, y, 0.0) - mu) / sigma
    a = (zg + rho * r) / np.sqrt(1.0 - rho**2)
    obs = -0.5 * (r**2 + _LOG_2PI) - np.log(sigma) + special.log_ndtr(a)
    return np.asarray(np.where(s, obs, special.log_ndtr(-zg)))


class _Heckman:
    """Gibbs sampler in the parametrisation ``y = x'b + c (s* - z'g) + e``,
    ``e ~ N(0, w)``: no outcome is imputed for the rows without one, which
    speeds up mixing."""

    def __init__(
        self,
        y: np.ndarray,
        X: np.ndarray,
        Z: np.ndarray,
        s: np.ndarray,
        pb: Tuple[np.ndarray, np.ndarray],
        pg: Tuple[np.ndarray, np.ndarray],
        tau: float,
        ig: Tuple[float, float],
    ) -> None:
        self.s = s
        self.y, self.X = y[s], X[s]
        self.Z, self.Z1, self.Z0 = Z, Z[s], Z[~s]
        self.rb, self.Pb = pb
        self.rg, self.Pg = pg
        self.tau, self.a, self.b = tau, *ig
        self.G1, self.G0 = self.Z1.T @ self.Z1, self.Z0.T @ self.Z0
        self.K = X.shape[1]

    def start(self, rng: np.random.Generator, jitter: bool) -> Any:
        b = _lstsq(self.X, self.y, rcond=None)[0]
        w = float(np.mean((self.y - self.X @ b) ** 2))
        g = np.zeros(self.Z.shape[1])
        c = 0.0
        if jitter:
            c = float(rng.uniform(-0.7, 0.7) * np.sqrt(w))
            w *= float(rng.uniform(0.6, 1.6))
        return {"b": b, "g": g, "c": c, "w": w}

    def step(self, rng: np.random.Generator, st: Any) -> Tuple[Any, float]:
        b, g, c, w = st["b"], st["g"], st["c"], st["w"]
        # latent index: given the outcome for the selected rows
        zg1, zg0 = self.Z1 @ g, self.Z0 @ g
        s2 = w + c * c
        m1 = zg1 + c / s2 * (self.y - self.X @ b)
        l1 = rtruncnorm(rng, m1, np.sqrt(w / s2), lower=0.0)
        l0 = rtruncnorm(rng, zg0, 1.0, upper=0.0)
        # (b, c): regression of y on x and the selection error
        u = l1 - zg1
        W = np.column_stack([self.X, u])
        P = W.T @ W / w
        P[: self.K, : self.K] += self.Pb
        P[self.K, self.K] += 1.0 / (self.tau * w)
        rhs = W.T @ self.y / w
        rhs[: self.K] += self.rb
        bc, _ = rmvnorm_prec(rng, rhs, P)
        b, c = bc[: self.K], float(bc[self.K])
        e = self.y - self.X @ b - c * u
        w = rinvgamma(
            rng,
            self.a + 0.5 * (self.y.size + 1),
            self.b + 0.5 * (float(e @ e) + c * c / self.tau),
        )
        # selection coefficients: two sources of information for a selected row
        r = self.y - self.X @ b
        h = 1.0 + c * c / w
        t1 = l1 + c / w * (c * l1 - r)
        P = self.Pg + h * self.G1 + self.G0
        g, _ = rmvnorm_prec(rng, self.rg + self.Z1.T @ t1 + self.Z0.T @ l0, P)
        return {"b": b, "g": g, "c": c, "w": w}, 1.0

    def row(self, st: Any, rng: np.random.Generator) -> np.ndarray:
        sig = np.sqrt(st["w"] + st["c"] ** 2)
        return np.concatenate([st["b"], st["g"], [sig, st["c"] / sig, st["c"]]])


def _design(
    formula: str, frame: pd.DataFrame, who: str
) -> Tuple[pd.DataFrame, List[str], Any]:
    _, X = create_design_matrices("_sp_row ~ " + formula.partition("~")[2], frame)
    names = ["Intercept" if c == "const" else str(c) for c in X.columns]
    if _matrix_rank(X.to_numpy(dtype=float)) < X.shape[1]:
        raise MethodIncompatibility(
            f"{_FN}: the regressors of the {who} equation are collinear: {names}.",
            recovery_hint="Drop a redundant regressor.",
        )
    return X, names, getattr(X, "design_info", None)


@records_provenance(_FN, record_defaults=("seed",))
def bayes_heckman(
    formula: str,
    data: pd.DataFrame,
    select: str,
    prior_mean: Any = 0.0,
    prior_var: Any = 1000.0,
    select_prior_mean: Any = 0.0,
    select_prior_var: Any = 1000.0,
    sigma_prior: Tuple[float, float] = (0.001, 0.001),
    rho_prior_var: float = 1.0,
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    continue_from: Optional[BayesHeckmanResult] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
) -> BayesHeckmanResult:
    """Bayesian sample selection (Heckman) model.

    The outcome is observed for the rows with a positive latent index
    ``s* = z'g + v``; its error and ``v`` are jointly normal with
    correlation ``rho``. The model of Stata ``heckman`` and of
    :func:`statspai.heckman`, with the uncertainty about ``rho`` carried
    into every coefficient.

    Parameters
    ----------
    formula : str
        Outcome equation, ``"wage ~ educ + exper"``.
    data : DataFrame
        All rows, selected or not.
    select : str
        Selection equation, ``"work ~ educ + age + kids"``, with a 0/1
        left-hand side. With only a right-hand side (``"~ educ + kids"``) the
        rows with a non-missing outcome are the selected ones. Outcomes of
        unselected rows are ignored.
    prior_mean, prior_var
        Normal prior of the outcome coefficients: scalars, a vector or a
        matrix.
    select_prior_mean, select_prior_var
        The same for the selection coefficients, which are in units of a
        standard normal error.
    sigma_prior : (float, float)
        ``w ~ InvGamma(shape, rate)``, where ``w`` is the variance of the
        outcome error left after its projection on the selection error.
    rho_prior_var : float
        Variance ``t`` in ``cov(outcome, selection errors) | w ~ N(0, t w)``.
        It states a prior for ``rho / sqrt(1 - rho^2) ~ N(0, t)`` that does
        not depend on the units of the outcome: 95% of it lies in
        ``|rho| < 0.89`` at the default of one. Large values put the mass on
        ``|rho|`` near one, they are not uninformative.
    draws, burnin, thin, chains, seed, level
        As in :func:`statspai.bayes_regress`.
    continue_from : BayesHeckmanResult, optional
        Extend the chains of an earlier fit of the same model without a new
        burn-in.
    verbose : bool, default False
        Print a line when each chain starts and ends.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws``.

    Returns
    -------
    BayesHeckmanResult

    Notes
    -----
    Without a variable that enters the selection equation only, ``rho`` is
    identified by the normality of the errors alone; a warning says so and
    the prior of ``rho`` then matters.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    >>> e = rng.multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], size=n)
    >>> d["y"] = np.where(d["x"] + d["z"] + e[:, 1] > 0, 1 + d["x"] + e[:, 0], np.nan)
    >>> fit = sp.bayes_heckman("y ~ x", d, select="~ x + z", draws=1000,
    ...                        burnin=300, seed=1)
    >>> list(fit.params.index)[-3:]
    ['sigma', 'rho', 'lambda']
    >>> bool(fit.prob("rho > 0") > 0.95)
    True

    References
    ----------
    [@vanhasselt2011bayesian; @heckman1979sample]
    """
    check_mcmc_args(draws, burnin, thin, chains)
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    if not rho_prior_var > 0:
        raise MethodIncompatibility(f"{_FN}: rho_prior_var must be positive.")
    if len(sigma_prior) != 2 or min(sigma_prior) <= 0:
        raise MethodIncompatibility(
            f"{_FN}: sigma_prior must be two positive numbers (shape, rate); "
            f"got {sigma_prior!r}."
        )
    ctl = ChainRun(
        "bayes_heckman",
        continue_from=continue_from,
        verbose=verbose,
        keep_burnin=keep_burnin,
    )
    if "~" not in formula or "~" not in select:
        raise MethodIncompatibility(
            f"{_FN}: formula and select are formulas, 'y ~ x' and 's ~ x + z'."
        )
    frame = data.reset_index(drop=True).copy()
    frame["_sp_row"] = np.arange(len(frame), dtype=float)
    lhs, dep = formula.partition("~")[0].strip(), select.partition("~")[0].strip()

    def outcome(expr: str) -> np.ndarray:
        """The left-hand side with NaN where it cannot be computed."""
        yy, _ = create_design_matrices(f"{expr} ~ 1", frame)
        v = np.asarray(yy, dtype=float).reshape(len(yy), -1)[:, 0]
        return np.asarray(pd.Series(v, index=yy.index).reindex(frame.index).to_numpy())

    y = outcome(lhs)
    if dep:
        sv = outcome(dep)
        seen = sv[~np.isnan(sv)]
        if not np.isin(seen, (0.0, 1.0)).all():
            raise MethodIncompatibility(f"{_FN}: '{dep}' must be 0 or 1.")
        if np.any((sv == 1) & np.isnan(y)):
            raise MethodIncompatibility(
                f"{_FN}: {int(np.sum((sv == 1) & np.isnan(y)))} selected rows "
                f"have no outcome '{lhs}'.",
                recovery_hint="Drop them, or code their selection as missing.",
            )
    else:
        sv = (~np.isnan(y)).astype(float)
    Xf, xn, xi = _design(formula, frame, "outcome")
    Zf, zn, zi = _design(select, frame, "selection")
    keep = np.intersect1d(Zf.index, np.flatnonzero(~np.isnan(sv)))
    # regressors of the outcome may be missing where the outcome is
    ok = np.isin(keep, Xf.index) | (sv[keep] == 0)
    keep = keep[ok]
    X = Xf.reindex(keep).fillna(0.0).to_numpy(dtype=float)
    Z = Zf.loc[keep].to_numpy(dtype=float)
    y, s = y[keep], sv[keep] == 1
    require_finite(pd.DataFrame({lhs: y[s]}), [lhs], function=_FN)
    if s.all() or not s.any():
        raise DataInsufficient(
            f"{_FN}: {int(s.sum())} of {s.size} rows are selected; both kinds "
            "are needed."
        )
    if s.sum() <= X.shape[1] or _matrix_rank(X[s]) < X.shape[1]:
        raise DataInsufficient(
            f"{_FN}: {int(s.sum())} selected rows do not identify the "
            f"{X.shape[1]} outcome coefficients."
        )
    b0, B0, Pb = normal_prior(X.shape[1], prior_mean, prior_var, xn)
    g0, G0, Pg = normal_prior(Z.shape[1], select_prior_mean, select_prior_var, zn)
    sampler = _Heckman(
        y,
        X,
        Z,
        s,
        (Pb @ b0, Pb),
        (Pg @ g0, Pg),
        float(rho_prior_var),
        (float(sigma_prior[0]), float(sigma_prior[1])),
    )
    pieces, _ = run_sampler(
        ctl,
        sampler,
        {
            "y": np.where(s, y, 0.0),
            "X": np.where(s[:, None], X, 0.0),
            "Z": Z,
            "s": s,
            "prior": [b0, B0, g0, G0, sigma_prior, rho_prior_var],
        },
        draws=draws,
        burnin=burnin,
        thin=thin,
        chains=chains,
        seed=seed,
        default_burnin=2000,
    )
    names = xn + [f"select:{c}" for c in zn] + ["sigma", "rho", "lambda"]
    res = assemble(
        BayesHeckmanResult,
        ctl,
        pieces,
        names,
        level=level,
        burnin=burnin,
        info={"selected": int(s.sum()), "unselected": int((~s).sum())},
        model="heckman",
        formula=f"{formula}; select: {select}",
        n_obs=int(s.size),
        sampler="Gibbs",
        acceptance_rate=None,
        prior={
            "outcome coefficients": "normal, as given by prior_mean and prior_var",
            "selection coefficients": "normal, as given by select_prior_mean and "
            "select_prior_var",
            "w = sigma^2 (1 - rho^2)": f"InvGamma({sigma_prior[0]:g}, "
            f"{sigma_prior[1]:g})",
            "lambda | w": f"N(0, {rho_prior_var:g} w)",
        },
    )
    notes = res.diagnostics_info["warnings"]
    if is_default(prior_var, 1000.0):
        t = res.table.loc[xn]
        note_default_prior(
            notes,
            xn,
            t["mean"].to_numpy(),
            t["sd"].to_numpy(),
            b0,
            np.sqrt(np.diag(B0)),
        )
    # an instrument adds a direction that the outcome regressors do not span
    both = _matrix_rank(np.column_stack([X[s], Z[s]]))
    if both == _matrix_rank(X[s]):
        import warnings

        from ..exceptions import AssumptionWarning

        text = (
            f"{_FN}: every selection regressor is in the outcome equation too, so "
            "rho is identified by the normality of the errors alone."
        )
        notes.append(text)
        warnings.warn(text, AssumptionWarning, stacklevel=2)
    res._parts = {
        "y": y,
        "s": s,
        "X": X,
        "Z": Z,
        "info_X": (xi, xn),
        "info_Z": (zi, zn),
        "index": data.index[keep],
    }
    return res  # type: ignore[no-any-return]


__all__ = ["bayes_heckman", "BayesHeckmanResult"]
