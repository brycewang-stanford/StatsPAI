"""
Bayesian regression by MCMC: ``sp.bayes_regress``.

One entry point for the single-equation models of an introductory
Bayesian econometrics course: the Gaussian linear model (conjugate, or
with independent priors), Student-t errors, logit, probit, ordered
probit, Poisson, negative binomial, tobit and quantile regression. The
samplers are plain NumPy (Gibbs, data augmentation, random-walk
Metropolis), so nothing beyond the core dependencies is needed. For the
causal designs (DiD, RD, IV, ...) with PyMC see :mod:`statspai.bayes`.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import linalg, special

from .._deferred import stats
from .._frame_input import accepts_frames
from .._input_validation import check_columns, offset_rule, weight_rule
from .._result_serialize import ResultProtocolMixin
from ..core._levels import level_codes
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.utils import create_design_matrices
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    StatsPAIWarning,
)
from ..output._lineage import records_provenance
from . import _approx as A
from . import _marglik as ML
from . import _models as M
from . import _workflow as W
from ._chains import (
    Progress,
    check_continuation,
    model_fingerprint,
    resolve_inits,
    restore_generator,
)
from ._core import (
    check_mcmc_args,
    drops_intercept,
    is_default,
    normal_prior,
    note_default_prior,
    prediction_design,
    refuse_idle,
    rows_by_position,
    spawn_rngs,
)
from ._extended import ExtOptions, intercept_first
from .diagnostics import (
    _spectrum0_ar,
    gelman_rubin,
    geweke_diag,
    heidel_diag,
    hpd_interval,
    mcmc_summary,
    raftery_diag,
)

_MODEL_ALIASES = {
    "gaussian": "normal",
    "linear": "normal",
    "regress": "normal",
    "ols": "normal",
    "student": "t",
    "student-t": "t",
    "ordered_probit": "oprobit",
    "ordered-probit": "oprobit",
    "ordered_logit": "ologit",
    "ordered-logit": "ologit",
    "polr": "ologit",
    "nbreg": "negbin",
    "negative_binomial": "negbin",
    "qreg": "quantile",
    "binomial": "logit",
    "skew_normal": "skewnormal",
    "skew-normal": "skewnormal",
    "adjacent": "acat",
    "adjacent_category": "acat",
}

_CITATIONS = {
    "normal": ("gelfand1990sampling",),
    "conjugate": ("ramirezhassan2026introduction",),
    "t": ("geweke1993bayesian",),
    "probit": ("albert1993bayesian",),
    "oprobit": ("albert1993bayesian", "cowles1996accelerating"),
    "ologit": ("metropolis1953equation", "hastings1970monte"),
    "tobit": ("chib1992bayes",),
    "quantile": ("kozumi2011gibbs",),
    "logit": ("metropolis1953equation", "hastings1970monte"),
    "poisson": ("metropolis1953equation", "hastings1970monte"),
    "negbin": ("metropolis1953equation", "hastings1970monte"),
    "bayes_bootstrap": ("rubin1981bayesian",),
    "mlogit": ("metropolis1953equation", "hastings1970monte"),
    "sur": ("zellner1962efficient", "rossi2005bayesian"),
    "lasso": ("park2008bayesian",),
    "ssvs": ("george1993variable",),
    "skewnormal": ("azzalini1999statistical",),
    "acat": ("metropolis1953equation", "hastings1970monte"),
    "pointmass": ("smith1996nonparametric",),
    "horseshoe": ("carvalho2010horseshoe", "makalic2016simple"),
    "iv": ("rossi2005bayesian",),
    "stochvol": ("kastner2014ancillarity",),
    "mvprobit": ("rossi2005bayesian", "albert1993bayesian"),
    "mnprobit": ("mcculloch1994exact", "rossi2005bayesian"),
    "mixture": ("neal2000markov", "escobar1995bayesian"),
    "abc": ("beaumont2002approximate", "wood2010statistical"),
    "arima": ("metropolis1953equation", "hastings1970monte"),
}


class _ConjugateNormal:
    """Normal / inverse-gamma conjugate regression, in closed form.

    ``beta | sigma2 ~ N(b0, sigma2 B0)``, ``sigma2 ~ IG(a0/2, d0/2)``.
    """

    name = "conjugate"
    sampler = "exact (independent draws from the closed-form posterior)"

    def __init__(
        self,
        y: Any,
        X: Any,
        xnames: Any,
        prior_mean: Any,
        prior_var: Any,
        a0: Any,
        d0: Any,
    ) -> None:
        self.y = np.asarray(y, dtype=float)
        self.X = np.asarray(X, dtype=float)
        self.n, self.k = self.X.shape
        self.xnames = [str(c) for c in xnames]
        self.b0, self.B0, self.B0inv = normal_prior(
            self.k, prior_mean, prior_var, self.xnames
        )
        if a0 <= 0 or d0 <= 0:
            raise MethodIncompatibility(
                "sigma2_prior must be two positive numbers (alpha0, delta0)."
            )
        self.a0, self.d0 = float(a0), float(d0)
        prec = self.B0inv + self.X.T @ self.X
        self.prec_chol = linalg.cholesky(prec, lower=True)
        self.Bn = linalg.cho_solve((self.prec_chol, True), np.eye(self.k))
        self.Bn = 0.5 * (self.Bn + self.Bn.T)
        rhs = self.B0inv @ self.b0 + self.X.T @ self.y
        self.bn = self.Bn @ rhs
        self.an = self.a0 + self.n
        self.dn = float(
            self.d0 + self.y @ self.y + self.b0 @ self.B0inv @ self.b0 - self.bn @ rhs
        )
        self.names = self.xnames + ["sigma2"]

    def log_marginal_likelihood(self) -> float:
        logdet_bn = -2.0 * np.log(np.diag(self.prec_chol)).sum()
        logdet_b0 = np.linalg.slogdet(self.B0)[1]
        return float(
            -0.5 * self.n * np.log(np.pi)
            + 0.5 * self.a0 * np.log(self.d0)
            - 0.5 * self.an * np.log(self.dn)
            + 0.5 * (logdet_bn - logdet_b0)
            + special.gammaln(self.an / 2.0)
            - special.gammaln(self.a0 / 2.0)
        )

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        s2 = (self.dn / 2.0) / rng.gamma(self.an / 2.0, size=n)
        chol = linalg.cholesky(self.Bn, lower=True)
        z = rng.standard_normal((n, self.k)) @ chol.T
        beta = self.bn[None, :] + np.sqrt(s2)[:, None] * z
        return np.column_stack([beta, s2])

    def exact_table(self, level: float) -> pd.DataFrame:
        """Posterior moments and quantiles from the closed form."""
        scale = np.sqrt(self.dn / self.an * np.diag(self.Bn))
        lo, hi = (1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0
        tdist = stats.t(df=self.an)
        mean = np.append(self.bn, self.dn / (self.an - 2.0))
        sd_beta = scale * np.sqrt(self.an / (self.an - 2.0))
        sd_s2 = (self.dn / 2.0) / ((self.an / 2.0 - 1.0) * np.sqrt(self.an / 2.0 - 2.0))
        ig = stats.invgamma(self.an / 2.0, scale=self.dn / 2.0)
        return pd.DataFrame(
            {
                "mean": mean,
                "sd": np.append(sd_beta, sd_s2),
                "lower": np.append(self.bn + scale * tdist.ppf(lo), ig.ppf(lo)),
                "median": np.append(self.bn, ig.ppf(0.5)),
                "upper": np.append(self.bn + scale * tdist.ppf(hi), ig.ppf(hi)),
                "prob_positive": np.append(tdist.cdf(self.bn / scale), 1.0),
            },
            index=self.names,
        )

    def linear_predictor(self, draws: np.ndarray, X: np.ndarray) -> np.ndarray:
        return np.asarray(draws[:, : self.k] @ X.T)

    @staticmethod
    def expected_value(eta: np.ndarray) -> np.ndarray:
        return eta


@dataclass
class _OffsetSpec:
    """The known term of the linear index and how to rebuild it."""

    values: np.ndarray
    column: Optional[str]
    log: bool
    label: str

    @classmethod
    def build(
        cls,
        offset: Any,
        exposure: Optional[str],
        data: pd.DataFrame,
        frame: pd.DataFrame,
        model_key: str,
    ) -> Optional["_OffsetSpec"]:
        if offset is None and exposure is None:
            return None
        if offset is not None and exposure is not None:
            raise MethodIncompatibility("Pass offset or exposure, not both.")
        if model_key not in ("logit", "poisson", "negbin"):
            raise MethodIncompatibility(
                "offset / exposure are for the logit, poisson and negbin "
                f"models; got model='{model_key}'."
            )
        if exposure is not None and model_key == "logit":
            raise MethodIncompatibility("exposure is for count models.")
        name = exposure if exposure is not None else offset
        take_log = exposure is not None
        if isinstance(name, str):
            arg = "exposure" if take_log else "offset"
            check_columns(
                data,
                {arg: name},
                message=f"Column {name!r} is not in data.",
            )
            raw = frame[name].to_numpy(dtype=float)
            column: Optional[str] = name
            label = f"log({name})" if take_log else name
        else:
            arr = np.asarray(name, dtype=float).reshape(-1)
            if arr.size != len(data):
                raise MethodIncompatibility(
                    f"offset has {arr.size} entries for {len(data)} rows of data."
                )
            raw = pd.Series(arr, index=data.index).loc[frame.index].to_numpy()
            column, label = None, "array"
        if take_log:
            if np.any(raw <= 0):
                raise MethodIncompatibility("exposure must be positive.")
            raw = np.log(raw)
        if not np.all(np.isfinite(raw)):
            raise MethodIncompatibility(
                "The offset has infinite values on the estimation sample."
            )
        return cls(values=raw, column=column, log=take_log, label=label)

    def for_data(self, data: pd.DataFrame) -> np.ndarray:
        if self.column is None:
            raise MethodIncompatibility(
                "The offset was passed as an array, so it cannot be rebuilt "
                "for new data. Fit with offset='<column>'."
            )
        check_columns(
            data,
            {"exposure" if self.log else "offset": self.column},
            message=f"The new data lack the offset column {self.column!r}.",
        )
        raw = data[self.column].to_numpy(dtype=float)
        return np.asarray(np.log(raw) if self.log else raw)


_CBIND_OUTCOME = re.compile(r"^\s*cbind\(\s*([^,()]+?)\s*,\s*([^()]+?)\s*\)\s*~")


@dataclass
class _TrialsSpec:
    """Number of trials of a grouped binomial outcome, and how to rebuild it.

    Either a column of the data (``trials='n'``) or the two expressions of
    an outcome written ``cbind(successes, failures) ~ ...``, in which case
    ``formula`` is the internal formula on the columns ``_successes`` and
    ``_trials``.
    """

    values: np.ndarray
    column: Optional[str]
    exprs: Optional[Tuple[str, str]]
    formula: Optional[str]
    label: str

    def augment(self, data: pd.DataFrame) -> pd.DataFrame:
        """``data`` with the internal outcome columns, for a cbind outcome."""
        if self.exprs is None:
            return data
        try:
            succ = np.asarray(data.eval(self.exprs[0]), dtype=float)
            fail = np.asarray(data.eval(self.exprs[1]), dtype=float)
        except (
            SyntaxError,
            NameError,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            pd.errors.UndefinedVariableError,
        ) as exc:
            raise MethodIncompatibility(
                f"Could not evaluate cbind({self.exprs[0]}, {self.exprs[1]}) "
                f"on the data: {exc}"
            ) from exc
        return data.assign(_successes=succ, _trials=succ + fail)

    def for_data(self, data: pd.DataFrame) -> np.ndarray:
        name = "_trials" if self.exprs is not None else self.column
        check_columns(
            data,
            {"trials": name},
            message=f"The new data lack the trials column {name!r}.",
        )
        return np.asarray(data[name].to_numpy(dtype=float))


class _PredictiveMethods:
    """Predictive distribution and pointwise likelihood of a fitted model."""

    _model: Any
    _offset: Any
    _trials: Any
    _ext: Any
    _frame: Any
    _call: Dict[str, Any]
    _design_info: Any
    draws: pd.DataFrame
    formula: str
    model: str
    #: provided by the result class
    _design: Any

    def _offset_for(self, data: Optional[pd.DataFrame]) -> Any:
        if self._offset is None:
            return 0.0
        if data is None:
            return self._offset.values
        return self._offset.for_data(data)

    def _linear_index(
        self, draws: np.ndarray, X: np.ndarray, data: Optional[pd.DataFrame]
    ) -> np.ndarray:
        """Linear index by draw and row, with the offset when there is one.

        Goes through the model's own ``linear_predictor`` so that the
        result classes built on a shim (mixed models, systems) keep
        working.
        """
        eta = self._model.linear_predictor(draws, X)
        if self._offset is None:
            return np.asarray(eta)
        return np.asarray(eta + self._offset_for(data))

    def _predictive_model(self, what: str) -> Any:
        mdl = self._model
        if mdl is None or getattr(mdl, "name", None) not in W.PREDICTIVE_MODELS:
            raise MethodIncompatibility(
                f"{what} is available for the fits of sp.bayes_regress and "
                "sp.bayes_shrink, not for this model."
            )
        return mdl

    def _trials_for(self, data: Optional[pd.DataFrame]) -> Any:
        if self._trials is None:
            return None
        if data is None:
            return self._trials.values
        return self._trials.for_data(data)

    def _draw_rows(self, index: Optional[Any]) -> np.ndarray:
        d = self.draws.to_numpy()
        return np.asarray(d if index is None else d[np.asarray(index)])

    def _outcome_and_rows(self, data: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
        """Outcome of new data on the model's scale, and the rows used."""
        if self.model in M.ORDERED + ("mlogit",):
            lhs = self.formula.split("~", 1)[0].strip()
            check_columns(
                data,
                {"outcome": lhs},
                message=f"The new data lack the outcome {lhs!r}.",
            )
            rows = data.loc[data[lhs].notna()]
            levels = list(self._model.levels)
            codes = level_codes(rows[lhs], levels)
            if np.any(codes < 0):
                raise MethodIncompatibility(
                    "The new data have outcome values the model was not "
                    f"fitted to; known levels: {levels}."
                )
            return np.asarray(codes, dtype=float), rows
        formula = self.formula
        if self._trials is not None and self._trials.formula is not None:
            formula = self._trials.formula
        data = rows_by_position(data)
        y_df, _ = create_design_matrices(formula, data)
        rows = data.loc[y_df.index]
        return np.asarray(y_df, dtype=float).reshape(-1), rows

    def posterior_linpred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the linear index: one row per draw, one column per row
        of ``data`` (the estimation sample when omitted). ``index``
        selects draws."""
        X = self._design(data)
        return np.asarray(self._linear_index(self._draw_rows(index), X, data))

    def posterior_epred(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Draws of the expected outcome ``E[y | x]``: the probability for
        binary models, the rate for count models. Uncertainty about the
        coefficients only; see :meth:`posterior_predict` for new
        outcomes.

        For three models this is not the mean of the observed outcome.
        ``model='tobit'`` and the ordered models (``'oprobit'``,
        ``'ologit'``) return the latent linear index ``x'beta``: the mean
        of the uncensored variable, and the location of the latent scale
        the cutpoints divide. ``model='quantile'`` returns the fitted
        conditional quantile ``x'beta`` at the ``quantile`` of the fit."""
        return np.asarray(
            self._model.expected_value(self.posterior_linpred(data, index))
        )

    def posterior_predict(
        self,
        data: Optional[pd.DataFrame] = None,
        draws: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Draws of new outcomes from the posterior predictive distribution.

        One simulated outcome per posterior draw and row of ``data``:
        coefficient uncertainty plus the observation noise of the model.
        Ordered and multinomial outcomes come back as positions in the
        list of levels.

        Parameters
        ----------
        data : DataFrame, optional
            New data; the estimation sample when omitted.
        draws : int, optional
            Use this many posterior draws, evenly spaced; all by default.
        seed : int, optional
        """
        total = len(self.draws)
        index = None
        if draws is not None:
            if not 1 <= int(draws) <= total:
                raise MethodIncompatibility(
                    f"draws must be between 1 and {total}; got {draws}."
                )
            index = np.unique(np.linspace(0, total - 1, int(draws)).round().astype(int))
        mdl = self._predictive_model("posterior_predict()")
        if data is not None and self._trials is not None:
            data = self._trials.augment(data)
        X = self._design(data)
        rng = np.random.default_rng(seed)
        return W.predictive_draws(
            mdl,
            self._draw_rows(index),
            X,
            rng,
            self._offset_for(data),
            self._trials_for(data),
            None if self._ext is None else self._ext.aux_for(data),
        )

    def log_lik(
        self, data: Optional[pd.DataFrame] = None, index: Optional[Any] = None
    ) -> np.ndarray:
        """Pointwise log-likelihood: one row per draw, one column per
        observation of ``data`` (the estimation sample when omitted).

        The input of :func:`statspai.loo` and :func:`statspai.waic`. For
        new data the outcome column must be present; rows with missing
        values are dropped.
        """
        mdl = self._predictive_model("log_lik()")
        d = self._draw_rows(index)
        if data is None:
            y = mdl.yi if self.model in M.ORDERED + ("mlogit",) else mdl.y
            return W.pointwise_log_lik(
                mdl, d, y, mdl.X, self._offset_for(None), self._trials_for(None)
            )
        if self._trials is not None:
            data = self._trials.augment(data)
        y, rows = self._outcome_and_rows(data)
        X = self._design(rows)
        return W.pointwise_log_lik(
            mdl,
            d,
            y,
            X,
            self._offset_for(rows),
            self._trials_for(rows),
            None if self._ext is None else self._ext.aux_for(rows),
        )

    def _refit(self, data: pd.DataFrame) -> Any:
        """The same model fitted to other data (cross-validation)."""
        call = dict(self._call)
        if call.get("offset") is not None and not isinstance(call["offset"], str):
            raise MethodIncompatibility(
                "Refitting needs the offset as a column name, not an array."
            )
        if call.get("weights") is not None and not isinstance(call["weights"], str):
            raise MethodIncompatibility(
                "Refitting needs the weights as a column name, not an array."
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", StatsPAIWarning)
            return bayes_regress(self.formula, data, **call)


@dataclass
class BayesRegressResult(_PredictiveMethods, ResultProtocolMixin):
    """Posterior of a model fitted by :func:`bayes_regress`.

    Attributes
    ----------
    model : str
        The likelihood (``'normal'``, ``'logit'``, ...).
    params : pd.Series
        Posterior means.
    std_errors : pd.Series
        Posterior standard deviations.
    table : pd.DataFrame
        One row per parameter: posterior mean, standard deviation, Monte
        Carlo standard error of the mean (``mcse``), effective sample
        size, the equal-tailed credible interval, the median and the
        posterior probability of a positive value.
    draws : pd.DataFrame
        The retained draws, chains stacked, one column per parameter.
    chain : np.ndarray
        Chain label of every row of ``draws``.
    acceptance_rate : float or None
        Metropolis acceptance rate, when the sampler has such a step.
    prior : dict
        The prior actually used.
    n_obs : int
    level : float
        Mass of the credible interval in ``table``.
    inits : pd.DataFrame or None
        The starting state of each chain (one row per chain), as passed in
        ``inits=`` or chosen by the sampler. NaN marks a parameter the
        first step draws from its full conditional before using it (the
        variance of the Gibbs normal model). ``None`` for the closed-form
        and variational fits.
    burnin_draws : pd.DataFrame or None
        The burn-in iterations, chains stacked, when the fit was called
        with ``keep_burnin=True``; ``burnin_chain`` labels their rows.
        ``plot(kind='trace')`` then shows them before the kept draws.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=200)})
    >>> df["y"] = 1 + 0.5 * df["x"] + rng.normal(size=200)
    >>> fit = sp.bayes_regress("y ~ x", df, draws=1000, burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesRegressResult)
    True
    >>> list(fit.params.index)
    ['Intercept', 'x', 'sigma2']
    >>> fit.conf_int().shape
    (3, 2)
    """

    model: str
    formula: str
    params: pd.Series
    std_errors: pd.Series
    table: pd.DataFrame
    draws: pd.DataFrame
    chain: np.ndarray
    n_obs: int
    n_draws: int
    burnin: int
    thin: int
    chains: int
    sampler: str
    acceptance_rate: Optional[float]
    prior: Dict[str, Any]
    level: float = 0.95
    model_info: Dict[str, Any] = field(default_factory=dict)
    diagnostics_info: Dict[str, Any] = field(default_factory=dict)
    _model: Any = field(default=None, repr=False)
    _extras: Dict[str, Any] = field(default_factory=dict, repr=False)
    _design_info: Any = field(default=None, repr=False)
    _lml_cache: Dict[str, Dict[str, float]] = field(default_factory=dict, repr=False)
    _frame: Any = field(default=None, repr=False)
    _call: Dict[str, Any] = field(default_factory=dict, repr=False)
    _offset: Any = field(default=None, repr=False)
    _trials: Any = field(default=None, repr=False)
    _ext: Any = field(default=None, repr=False)
    inits: Optional[pd.DataFrame] = field(default=None, repr=False)
    burnin_draws: Optional[pd.DataFrame] = field(default=None, repr=False)
    burnin_chain: Optional[np.ndarray] = field(default=None, repr=False)
    #: per chain, the generator state and sampler state after the last
    #: iteration (``continue_from=``)
    _chain_state: Optional[List[Dict[str, Any]]] = field(default=None, repr=False)
    _chain_key: Optional[str] = field(default=None, repr=False)
    _seed: Any = field(default=None, repr=False)

    #: every paper a model of this family rests on; an instance carries
    #: only the ones of its fitted model (``__post_init__``)
    _citation_keys = tuple(sorted({k for v in _CITATIONS.values() for k in v}))

    def __post_init__(self) -> None:
        # The result contract reads ``_citation_keys`` for the payload's
        # ``citation_key``. Left at the family tuple, every fit reported the
        # alphabetically first key (``albert1993bayesian``, the probit
        # sampler) whatever model was fitted. A subclass that declares its
        # own keys keeps them.
        if type(self)._citation_keys is BayesRegressResult._citation_keys:
            object.__setattr__(
                self, "_citation_keys", tuple(_CITATIONS.get(self.model, ()))
            )

    @property
    def method(self) -> str:
        """``'Bayesian <model> regression (<sampler>)'``, the payload's name."""
        return f"Bayesian {self.model} regression ({self.sampler})"

    def cite(self, format: str = "keys") -> Any:  # noqa: A002
        """The verified ``paper.bib`` keys behind the fitted model."""
        keys = list(self._citation_keys)
        if format == "json":
            return {
                "citation_keys": keys,
                "source": "paper.bib",
                "resolve_with": "sp.bibtex(keys=[...])",
            }
        if format != "keys":
            raise MethodIncompatibility(
                f"format must be 'keys' or 'json'; got {format!r}"
            )
        return "\n".join(keys)

    # -- basic accessors ---------------------------------------------------
    @property
    def coef(self) -> pd.Series:
        return self.params

    def conf_int(
        self, level: Optional[float] = None, kind: str = "equal"
    ) -> pd.DataFrame:
        """Credible intervals.

        Parameters
        ----------
        level : float, optional
            Posterior mass; defaults to the level the model was fitted
            with.
        kind : {'equal', 'hpd'}
            Equal-tailed (quantiles) or highest posterior density.
        """
        level = self.level if level is None else level
        if kind == "hpd":
            return hpd_interval(self.draws, prob=level)
        if kind != "equal":
            raise MethodIncompatibility("kind must be 'equal' or 'hpd'.")
        if self.model == "conjugate" and level == self.level:
            return self.table[["lower", "upper"]].copy()
        if self.model == "conjugate":
            return self._model.exact_table(level)[["lower", "upper"]]
        lo = (1.0 - level) / 2.0
        q = self.draws.quantile([lo, 1.0 - lo]).T
        q.columns = ["lower", "upper"]
        return q

    def prob(self, expr: str) -> float:
        """Posterior probability of a statement about the parameters.

        ``expr`` is evaluated on the draws with the parameter names as
        variables, e.g. ``fit.prob("x > 0")`` or
        ``fit.prob("x1 > x2")``. Names that are not valid Python
        identifiers are available through backticks, as in
        ``DataFrame.eval``.
        """
        try:
            val = self.draws.eval(expr)
        except (SyntaxError, NameError, KeyError, TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                f"Could not evaluate {expr!r} on the draws: {exc}. Available "
                f"parameters: {list(self.draws.columns)}."
            ) from exc
        arr = np.asarray(val)
        if arr.dtype != bool:
            raise MethodIncompatibility(
                f"{expr!r} is not a true / false statement about the "
                "parameters (e.g. 'x > 0')."
            )
        return float(arr.mean())

    # -- summaries ---------------------------------------------------------
    def summary(self) -> str:
        pct = f"{100 * self.level:g}%"
        lines = [
            f"Bayesian {self.model} regression    {self.formula}",
            f"Observations: {self.n_obs}    Sampler: {self.sampler}",
        ]
        if self.model in ("conjugate", "bayes_bootstrap"):
            lines.append(f"{self.n_draws} independent draws.")
        else:
            lines.append(
                f"Chains: {self.chains}    Draws kept: {self.n_draws}    "
                f"Burn-in: {self.burnin}    Thinning: {self.thin}"
            )
        if self.acceptance_rate is not None:
            lines.append(f"Acceptance rate: {self.acceptance_rate:.3f}")
        lines.append("")
        show = self.table.rename(
            columns={
                "lower": f"[{pct}",
                "upper": "interval]",
                "prob_positive": "P(>0)",
            }
        )
        lines.append(show.to_string(float_format=lambda v: f"{v:.5g}"))
        notes = self.diagnostics_info.get("warnings") or []
        if notes:
            lines.append("")
            lines.extend(f"Note: {n}" for n in notes)
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        table = self.table
        if conf_level is not None and conf_level != self.level:
            if not 0.0 < conf_level < 1.0:
                raise MethodIncompatibility(
                    f"conf_level must be in (0, 1); got {conf_level}."
                )
            a = 0.5 * (1.0 - conf_level)
            q = self.draws[list(table.index)].quantile([a, 1.0 - a])
            table = table.assign(lower=q.iloc[0], upper=q.iloc[1])
        out = table.reset_index().rename(columns={"index": "term"})
        out = out.rename(columns={"mean": "estimate", "sd": "std_error"})
        return out

    def to_dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return {
            "model": self.model,
            "formula": self.formula,
            "n_obs": int(self.n_obs),
            "sampler": self.sampler,
            "chains": int(self.chains),
            "n_draws": int(self.n_draws),
            "burnin": int(self.burnin),
            "thin": int(self.thin),
            "acceptance_rate": self.acceptance_rate,
            "level": self.level,
            "prior": {
                k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v)
                for k, v in self.prior.items()
            },
            "posterior": {
                str(term): {c: float(row[c]) for c in self.table.columns}
                for term, row in self.table.iterrows()
            },
            "model_info": dict(self.model_info),
            "diagnostics": {
                k: v for k, v in self.diagnostics_info.items() if k != "warnings"
            },
            "warnings": list(self.diagnostics_info.get("warnings") or []),
        }

    # -- convergence -------------------------------------------------------
    def chain_list(self) -> List[pd.DataFrame]:
        """The retained draws of each chain."""
        return [
            self.draws.loc[self.chain == c].reset_index(drop=True)
            for c in range(self.chains)
        ]

    def diagnostics(self) -> Dict[str, Any]:
        """Convergence diagnostics of the retained draws.

        Returns a dict with ``geweke``, ``heidel`` and ``raftery``
        (first chain) and, when several chains were run,
        ``gelman_rubin``. A diagnostic that cannot be computed on this
        chain (for instance Raftery-Lewis on a short run) carries the
        reason instead.
        """
        if (
            self.model in ("conjugate", "bayes_bootstrap")
            or self.model_info.get("inference") == "vb"
        ):
            raise MethodIncompatibility(
                f"model='{self.model}' here produces independent draws; "
                "there is no Markov chain to diagnose."
            )
        first = self.chain_list()[0]
        out: Dict[str, Any] = {
            "geweke": geweke_diag(first),
            "heidel": heidel_diag(first),
        }
        try:
            out["raftery"] = raftery_diag(first)
        except DataInsufficient as exc:
            out["raftery"] = str(exc)
        if self.chains > 1:
            out["gelman_rubin"] = gelman_rubin(self.chain_list())
        return out

    # -- prediction --------------------------------------------------------
    def _design(self, data: Optional[pd.DataFrame]) -> np.ndarray:
        if self._model is None and self.model == "bayes_bootstrap":
            raise MethodIncompatibility(
                "predict() is available for regression fits, not for a "
                "user-supplied statistic."
            )
        if self._model is None:
            raise MethodIncompatibility(
                f"predict() is not available for this fit (model='{self.model}'): "
                "there is no single regression design to predict from. It "
                "is implemented for sp.bayes_regress, sp.bayes_shrink, "
                "sp.bayes_mixed and sp.bayes_ivreg."
            )
        if getattr(self._model, "no_design", False):
            raise MethodIncompatibility(
                "predict() needs a regression design; this fit has a user-written "
                "density. Evaluate your own function on result.draws."
            )
        if data is None:
            return np.asarray(self._model.X)
        # a multinomial logit repeats the design columns once per level;
        # its coefficient names are not column names
        names = getattr(self._model, "base_xnames", self._model.xnames)
        # refuses a row with a missing regressor: the formula parser would
        # drop it and shift every later prediction onto the wrong row
        return prediction_design(self._design_info, names, data)

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        level: Optional[float] = None,
    ) -> Union[np.ndarray, pd.DataFrame]:
        """Posterior of the expected outcome at the rows of ``data``.

        Parameters
        ----------
        data : DataFrame, optional
            New data; the estimation sample when omitted.
        what : {'mean', 'interval', 'linear', 'draws', 'probabilities'}
            ``'mean'``: posterior mean of ``E[y | x]`` (the probability
            for logit / probit, the rate for count models, the latent
            mean for tobit, the conditional quantile for quantile
            regression, the latent index for ordered probit).
            ``'interval'``: that mean with its credible interval.
            ``'linear'``: posterior mean of the linear index.
            ``'draws'``: the full matrix, one row per posterior draw.
            ``'probabilities'``: for ordered probit, the posterior mean
            probability of each category.
        level : float, optional
            Mass of the interval for ``what='interval'``.
        """
        X = self._design(data)
        d = self.draws.to_numpy()
        if what == "probabilities":
            if self.model not in M.ORDERED + ("mlogit",):
                raise MethodIncompatibility(
                    "what='probabilities' is for the ordered models (ologit, "
                    "oprobit, acat) and 'mlogit'."
                )
            probs = self._model.category_probabilities(d, X)
            return pd.DataFrame(probs, columns=[str(v) for v in self._model.levels])
        eta = self._linear_index(d, X, data)
        if what == "linear":
            return np.asarray(eta.mean(axis=0))
        mu = self._model.expected_value(eta)
        if what == "mean":
            return mu.mean(axis=0)
        if what == "draws":
            return mu
        if what == "interval":
            level = self.level if level is None else level
            lo = (1.0 - level) / 2.0
            return pd.DataFrame(
                {
                    "mean": mu.mean(axis=0),
                    "lower": np.quantile(mu, lo, axis=0),
                    "upper": np.quantile(mu, 1.0 - lo, axis=0),
                }
            )
        raise MethodIncompatibility(
            "what must be 'mean', 'interval', 'linear', 'draws' or " "'probabilities'."
        )

    # -- marginal likelihood ----------------------------------------------
    def log_marginal_likelihood(
        self, method: Optional[str] = None, alpha: float = 0.05
    ) -> float:
        """Log marginal likelihood ``log p(y | model)``.

        Parameters
        ----------
        method : {'exact', 'chib', 'chib-jeliazkov', 'gelfand-dey', 'bridge', \
'laplace'}, optional
            ``'exact'``: closed form, conjugate model only.
            ``'chib'``: Chib (1995) from the Gibbs output; normal, probit,
            Student-t (fixed ``dof``) and tobit models with a normal prior
            (the last two with a reduced run).
            ``'chib-jeliazkov'``: Chib and Jeliazkov (2001), one block with
            an independence kernel fitted to the draws; every model.
            ``'bridge'``: bridge sampling (Gronau et al. 2017) with a
            normal proposal fitted to half of the draws; every model.
            ``'gelfand-dey'``: Gelfand and Dey (1994) with Geweke's
            truncated normal weighting density; every model.
            ``'laplace'``: Laplace approximation at the posterior mode;
            every model with a smooth posterior (not quantile).
            Default: exact where it exists, then Chib, then Gelfand-Dey.
        alpha : float, default 0.05
            Tail mass truncated from the weighting density of the
            Gelfand-Dey estimator.

        Returns
        -------
        float

        Notes
        -----
        A marginal likelihood is only meaningful under a proper prior and
        depends on it: with a prior variance of ``c`` on a coefficient the
        marginal likelihood falls like ``c^{-1/2}`` as ``c`` grows.
        ``marginal_likelihood_details`` has the numerical standard error
        of the simulation-based estimates.
        """
        details = self.marginal_likelihood_details(method, alpha)
        return float(details["log_marginal_likelihood"])

    def marginal_likelihood_details(
        self, method: Optional[str] = None, alpha: float = 0.05
    ) -> Dict[str, Any]:
        """Log marginal likelihood with its method and numerical error."""
        mdl = self._model
        if self.model == "bayes_bootstrap":
            raise MethodIncompatibility(
                "The Bayesian bootstrap has no parametric likelihood and "
                "therefore no marginal likelihood."
            )
        if self.model_info.get("inference") == "vb":
            raise MethodIncompatibility(
                "A variational fit has an evidence lower bound, "
                "model_info['elbo'], not a marginal likelihood."
            )
        if not hasattr(mdl, "log_kernel") and self.model != "conjugate":
            raise MethodIncompatibility(
                f"A marginal likelihood is not implemented for model="
                f"'{self.model}'."
            )
        if method is None:
            if self.model == "conjugate":
                method = "exact"
            elif getattr(mdl, "has_chib", False):
                method = "chib"
            else:
                method = "gelfand-dey"
        method = method.lower().replace("_", "-")
        key = f"{method}:{alpha}"
        if key in self._lml_cache:
            return dict(self._lml_cache[key])
        if self.model == "conjugate":
            if method != "exact":
                raise MethodIncompatibility(
                    "model='conjugate' has a closed-form marginal likelihood; "
                    "use method='exact'."
                )
            out: Dict[str, Any] = {
                "log_marginal_likelihood": mdl.log_marginal_likelihood(),
                "method": "exact",
                "mcse": 0.0,
            }
        elif method == "exact":
            raise MethodIncompatibility(
                "Only model='conjugate' has an exact marginal likelihood. Use "
                "'chib', 'bridge', 'gelfand-dey' or 'laplace'."
            )
        elif not _proper_prior(mdl):
            raise MethodIncompatibility(
                "A marginal likelihood needs a proper prior; this fit has a flat "
                "prior on some coefficients, or a cutpoint prior whose constant is "
                "unknown.",
                recovery_hint="State a proper prior, for instance "
                "coef_prior='normal(0, sd=10)'.",
            )
        elif method == "chib":
            reduced = isinstance(mdl, (M.StudentTModel, M.TobitModel))
            if not (reduced or getattr(mdl, "has_chib", False)):
                raise MethodIncompatibility(
                    "Chib's method is implemented for the normal and probit "
                    "models, for t and tobit, with a normal prior, not for this fit "
                    f"(model='{self.model}'). Use 'bridge' or 'gelfand-dey'."
                )
            d = self.draws.to_numpy()
            if reduced:
                got = ML.chib_reduced(mdl, d)
                val, info = got.pop("log_marginal_likelihood"), got
            elif self.model == "probit":
                val, info = mdl.chib(d, self._extras["cond_mean"])
            else:
                val, info = mdl.chib(d)
            out = {"log_marginal_likelihood": val, "method": "chib", **info}
        elif method == "laplace":
            mode, cov = mdl.mode()
            val = (
                mdl.log_kernel(mode)
                + 0.5 * mode.size * np.log(2.0 * np.pi)
                + 0.5 * np.linalg.slogdet(cov)[1]
            )
            out = {"log_marginal_likelihood": float(val), "method": "laplace"}
        elif method == "gelfand-dey":
            out = _gelfand_dey(mdl, self.draws.to_numpy(), alpha)
        elif method == "bridge":
            out = ML.bridge(mdl, self.draws.to_numpy())
        elif method == "chib-jeliazkov":
            out = ML.chib_jeliazkov(mdl, self.draws.to_numpy())
        else:
            raise MethodIncompatibility(
                "method must be 'exact', 'chib', 'chib-jeliazkov', 'gelfand-dey', "
                f"'bridge' or 'laplace'; got {method!r}."
            )
        self._lml_cache[key] = dict(out)
        return out

    # -- plots -------------------------------------------------------------
    def plot(self, params: Optional[Sequence[str]] = None, kind: str = "trace") -> Any:
        """Trace and density plots of the draws.

        Parameters
        ----------
        params : list of str, optional
            Parameters to show; all by default (at most 12).
        kind : {'trace', 'density', 'acf'}
            ``'trace'`` draws each chain against its iteration number. A
            fit with ``keep_burnin=True`` shows the burn-in in a shaded
            band before a dashed line, the kept draws after it.
        """
        import matplotlib.pyplot as plt

        cols = list(params) if params is not None else list(self.draws.columns)[:12]
        missing = [c for c in cols if c not in self.draws.columns]
        if missing:
            raise MethodIncompatibility(
                f"Unknown parameters {missing}; available: "
                f"{list(self.draws.columns)}."
            )
        if kind not in ("trace", "density", "acf"):
            raise MethodIncompatibility("kind must be 'trace', 'density' or 'acf'.")
        ncol = 2 if kind == "trace" else 1
        fig, axes = plt.subplots(
            len(cols), ncol, figsize=(5.0 * ncol, 2.2 * len(cols)), squeeze=False
        )
        burn = self.burnin_draws
        for i, c in enumerate(cols):
            if kind == "trace":
                for ch in range(self.chains):
                    x = self.draws.loc[self.chain == ch, c].to_numpy()
                    if burn is not None and self.burnin_chain is not None:
                        # iteration numbers: burn-in first, then the kept
                        # draws every ``thin`` iterations
                        xb = burn.loc[self.burnin_chain == ch, c].to_numpy()
                        it_kept = xb.size + self.thin * np.arange(x.size)
                        line = axes[i, 0].plot(it_kept, x, lw=0.6)[0]
                        axes[i, 0].plot(
                            np.arange(xb.size),
                            xb,
                            lw=0.6,
                            color=line.get_color(),
                            alpha=0.35,
                        )
                    else:
                        axes[i, 0].plot(x, lw=0.6)
                    axes[i, 1].hist(x, bins=40, density=True, alpha=0.6)
                if burn is not None and self.burnin:
                    axes[i, 0].axvline(self.burnin - 0.5, color="0.4", ls="--", lw=0.8)
                    axes[i, 0].axvspan(-0.5, self.burnin - 0.5, color="0.9", zorder=0)
                axes[i, 0].set_title(f"{c}: trace")
                axes[i, 1].set_title(f"{c}: posterior")
            elif kind == "density":
                axes[i, 0].hist(self.draws[c].to_numpy(), bins=50, density=True)
                axes[i, 0].set_title(str(c))
            else:
                x = self.draws.loc[self.chain == 0, c].to_numpy()
                x = x - x.mean()
                nl = min(50, x.size - 1)
                acf = np.array(
                    [1.0] + [x[:-k] @ x[k:] / (x @ x) for k in range(1, nl + 1)]
                )
                axes[i, 0].bar(np.arange(nl + 1), acf, width=0.6)
                axes[i, 0].set_title(f"{c}: autocorrelation")
        fig.tight_layout()
        return fig


def _proper_prior(mdl: Any) -> bool:
    """Whether the stated prior of the model integrates to one."""
    cut = getattr(mdl, "cut_prior", None)
    prior = getattr(mdl, "coef_prior", None) or getattr(mdl, "prior", None)
    return bool(getattr(prior, "proper", True) and (cut is None or cut.proper))


def _gelfand_dey(mdl: Any, draws: np.ndarray, alpha: float) -> Dict[str, Any]:
    """Gelfand and Dey (1994) estimator with Geweke's (1999) truncated
    normal weighting density, on the model's unconstrained scale."""
    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(f"alpha must be in (0, 1); got {alpha}.")
    u = np.atleast_2d(mdl.to_u(draws))
    n, d = u.shape
    if n < 10 * d:
        raise DataInsufficient(
            f"The Gelfand-Dey estimator needs many more draws ({n}) than "
            f"parameters ({d})."
        )
    center = u.mean(axis=0)
    cov = np.atleast_2d(np.cov(u, rowvar=False))
    try:
        chol = linalg.cholesky(cov, lower=True)
    except linalg.LinAlgError as exc:
        raise MethodIncompatibility(
            "The posterior draws have a singular covariance matrix; the "
            "Gelfand-Dey estimator is not defined."
        ) from exc
    z = linalg.solve_triangular(chol, (u - center).T, lower=True).T
    dist = (z * z).sum(axis=1)
    inside = dist <= stats.chi2.ppf(1.0 - alpha, d)
    log_g = (
        -0.5 * d * np.log(2.0 * np.pi)
        - np.log(np.diag(chol)).sum()
        - 0.5 * dist
        - np.log(1.0 - alpha)
    )
    log_w = np.full(n, -np.inf)
    idx = np.where(inside)[0]
    kern = np.array([mdl.log_kernel(u[i]) for i in idx])
    log_w[idx] = log_g[idx] - kern
    shift = np.max(log_w[idx])
    w = np.exp(log_w - shift)  # zeros outside the truncation region
    mean_w = w.mean()
    # under constraints the weighting density loses the mass outside them
    share = ML.region_share(mdl, center, chol, stats.chi2.ppf(1.0 - alpha, d))
    lml = -(np.log(mean_w) + shift) + np.log(share)
    s0 = _spectrum0_ar(w)
    mcse = float(np.sqrt(s0 / n) / mean_w) if np.isfinite(s0) else float("nan")
    return {
        "log_marginal_likelihood": float(lml),
        "method": "gelfand-dey",
        "mcse": mcse,
        "alpha": alpha,
    }


# --------------------------------------------------------------------------
# The entry point
# --------------------------------------------------------------------------


def _ordered_codes(
    col: pd.Series, *, ordinal: bool = False, function: str = "bayes_regress"
) -> Tuple[np.ndarray, List[Any]]:
    """Integer codes of an outcome and its levels, in outcome order.

    With ``ordinal=True`` (ordered probit / logit) text labels whose order is
    not declared are refused rather than sorted alphabetically.
    """
    if ordinal:
        from ..regression.multinomial import require_ordered_outcome

        require_ordered_outcome(col, function=function)
    if isinstance(col.dtype, pd.CategoricalDtype):
        cat = col.cat.remove_unused_categories()
        return cat.cat.codes.to_numpy().astype(float), list(cat.cat.categories)
    levels = sorted(pd.unique(col.dropna()))
    mapping = {v: i for i, v in enumerate(levels)}
    return col.map(mapping).to_numpy(dtype=float), levels


#: models with an error variance, the one ``sigma2_prior=`` is about
_WITH_SIGMA2 = ("normal", "conjugate", "t", "tobit", "skewnormal")
#: models drawn from full conditionals, with no proposal for ``tune=`` to scale
_WITHOUT_PROPOSAL = _WITH_SIGMA2 + ("probit", "quantile")


@offset_rule("bayes_regress", rows=("weights",))
@records_provenance("sp.bayes_regress", record_defaults=("seed",))
@weight_rule("bayes_regress", rows=("offset",))
def bayes_regress(
    formula: str,
    data: pd.DataFrame,
    model: str = "normal",
    prior_mean: Any = None,
    prior_var: Any = None,
    sigma2_prior: Optional[Tuple[float, float]] = None,
    draws: int = 10000,
    burnin: int = 2000,
    thin: int = 1,
    chains: int = 1,
    seed: Optional[int] = None,
    level: float = 0.95,
    tune: Optional[float] = None,
    quantile: float = 0.5,
    scale: Optional[float] = None,
    scale_prior: Tuple[float, float] = (0.001, 0.001),
    lower: Optional[float] = None,
    upper: Optional[float] = None,
    dof: Union[float, str] = 5.0,
    size_prior: Optional[Tuple[float, float]] = None,
    cut_prior_var: float = 1.0,
    inference: str = "mcmc",
    prior: Optional[str] = None,
    offset: Any = None,
    exposure: Optional[str] = None,
    trials: Optional[str] = None,
    inits: Any = None,
    continue_from: Optional["BayesRegressResult"] = None,
    verbose: bool = False,
    keep_burnin: bool = False,
    coef_prior: Any = None,
    constraints: Any = None,
    weights: Any = None,
    variance: Optional[str] = None,
    variance_link: str = "exp",
    variance_prior: Any = None,
    ar: int = 0,
    ma: int = 0,
    arma_prior: Any = None,
    ar_start: str = "stationary",
    time: Optional[str] = None,
    dof_prior: Any = None,
    cut_prior: Any = None,
    subsample: Optional[int] = None,
) -> BayesRegressResult:
    """Bayesian regression by MCMC.

    Fits one of thirteen likelihoods with a normal prior on the
    coefficients (or another, ``coef_prior=``) and returns the posterior
    draws with their summary, convergence diagnostics and marginal
    likelihood.

    Parameters
    ----------
    formula : str
        ``'y ~ x1 + x2'``.
    data : DataFrame
        Rows with a missing value in the outcome or in any variable of the
        formula are dropped before fitting (listwise deletion), with an
        ``AssumptionWarning`` that counts them; ``n_obs`` on the result is the
        number of rows used.
    model : str, default 'normal'
        ``'normal'``    Gaussian linear model, independent priors
        ``beta ~ N(b0, B0)``, ``sigma2 ~ IG(alpha0/2, delta0/2)``; Gibbs.
        ``'conjugate'`` Gaussian linear model with the conjugate prior
        ``beta | sigma2 ~ N(b0, sigma2 B0)``; closed form, exact marginal
        likelihood.
        ``'t'``         linear model with Student-t errors of ``dof``
        degrees of freedom (outlier-robust); Gibbs.
        ``'logit'``, ``'poisson'``, ``'negbin'``  Metropolis with two
        proposals shaped by the posterior curvature at the mode, a random
        walk and a heavy-tailed independence proposal centred at the mode
        (most draws are then nearly independent). For grouped data the
        logit takes ``trials=`` or an outcome written
        ``cbind(successes, failures)``.
        ``'probit'``    Albert and Chib (1993) data augmentation.
        ``'ologit'``    ordered logit (proportional odds), the model of
        ``sp.ologit`` and R ``polr``; same reporting as ``'oprobit'``;
        Metropolis on all parameters.
        ``'oprobit'``   ordered probit: Albert and Chib (1993) data
        augmentation, the cutpoints updated by a Metropolis step with the
        latent data integrated out (in the spirit of Cowles 1996).
        ``'tobit'``     censored regression (``lower=``, ``upper=``),
        Chib (1992).
        ``'quantile'``  asymmetric Laplace likelihood at ``quantile=``,
        Kozumi and Kobayashi (2011).
        ``'acat'``      adjacent-category logit for an ordered outcome,
        ``log(P(y=j+1) / P(y=j)) = x'b - cut_j`` (R ``brms::acat()``); the
        cutpoints need not be in increasing order; Metropolis.
        ``'skewnormal'``  linear model with skew-normal errors
        ``e = delta |u| + sigma v``, ``u`` and ``v`` standard normal:
        ``delta`` carries the skewness and moves the mean, so the intercept
        is the location, not the mean, and ``E(y) = x'b + delta sqrt(2 /
        pi)`` (``predict`` adds it). ``delta`` has the prior width of an intercept
        unless ``coef_prior={"delta": ...}`` sets it; Gibbs.
        ``'mlogit'``    multinomial logit, first level of the outcome as
        the base; coefficients are named ``<level>:<term>``; random-walk
        Metropolis.
    prior_mean : float or array, optional
        Prior mean of the coefficients (scalar or one per coefficient,
        in the order of the design matrix). 0 when not given; giving it
        selects ``prior='vague'``.
    prior_var : float, array or matrix, optional
        Prior variance: a scalar, a vector of variances or a full
        covariance matrix. Under ``prior='vague'`` the default is 1000 (1
        for ``'conjugate'``, where it multiplies ``sigma2``, and for the
        scale-free binary and ordered models 100). That default is vague
        only for regressors on a moderate scale; a note is attached to
        the result when it is not.
    sigma2_prior : (alpha0, delta0), optional
        ``sigma2 ~ InvGamma(alpha0 / 2, delta0 / 2)`` for the normal,
        conjugate, t and tobit models. Default ``(0.001, 0.001)``; with
        ``prior='weakly_informative'`` the default is instead
        ``sigma ~ Exponential(1 / sd(y))``.
    draws : int, default 10000
        Draws kept per chain.
    burnin : int, default 2000
        Iterations discarded at the start of each chain.
    thin : int, default 1
        Keep one draw in ``thin``; each chain runs
        ``burnin + draws * thin`` iterations.
    chains : int, default 1
        Number of independent chains. With more than one, chains start
        from dispersed values and the Gelman-Rubin factor is reported.
    seed : int, optional
    level : float, default 0.95
        Mass of the credible intervals in the summary.
    tune : float, optional
        Scale of the Metropolis proposal relative to the posterior
        curvature. Default ``2.38 / sqrt(number of parameters moved)``.
    quantile : float, default 0.5
        Quantile for ``model='quantile'``.
    scale : float, optional
        Fix the scale of the asymmetric Laplace likelihood instead of
        estimating it (``scale=1`` is R ``MCMCpack::MCMCquantreg``). With
        a fixed scale the posterior spread depends on the units of ``y``.
    scale_prior : (n0, s0), default (0.001, 0.001)
        ``sigma ~ InvGamma(n0 / 2, s0 / 2)`` on the estimated scale of
        the asymmetric Laplace likelihood.
    lower, upper : float, optional
        Censoring points for ``model='tobit'``. Observations at or beyond
        a point are treated as censored there.
    dof : float or 'estimate', default 5
        Degrees of freedom for ``model='t'``. ``'estimate'`` samples them
        with the prior ``dof_prior``; they are then the parameter ``dof``.
    size_prior : (shape, rate), optional
        Gamma prior on the size ``1 / alpha`` of the negative binomial.
        Default ``(0.5, 0.1)``; ``(1, 1)``, an Exponential(1), with
        ``prior='weakly_informative'``.
    cut_prior_var : float, default 1
        Ordered models (``model='oprobit'`` and ``model='ologit'``):
        prior variance of the log distance between consecutive cutpoints,
        ``log(cut_j - cut_{j-1}) ~ N(0, cut_prior_var)`` for ``j >= 2``.
        The first cutpoint is the negative of the intercept of the
        internal parameterisation, so ``-cut1`` takes the ``Intercept``
        entry of ``prior_mean`` / ``prior_var`` (mean zero and the default
        variance unless set). Ignored by the other models.
    inference : {'mcmc', 'vb', 'subsample'}, default 'mcmc'
        ``'vb'``: variational Bayes. For ``model='normal'`` mean field,
        ``q(beta) q(sigma2)`` by coordinate ascent: the means are close to
        the posterior means, the standard deviations too small when
        coefficients and variance are dependent a posteriori. For logit,
        probit and poisson the best normal approximation to the posterior,
        with a full covariance matrix. ``draws`` are then independent
        draws from the approximation and ``model_info['elbo']`` is the
        evidence lower bound.
        ``'subsample'`` (logit, probit, poisson): for very many rows.
        Every Metropolis step evaluates the likelihood on ``subsample``
        rows and corrects with a second-order expansion at the mode
        (Quiroz et al. 2019); the target differs from the posterior by a
        bias that vanishes with ``model_info['loglik_variance']``, which
        should be well below one.
    prior : {'vague', 'weakly_informative'}, optional
        Omitted, it is ``'weakly_informative'`` for the models that have
        one (normal, logit, probit, poisson, negbin) when ``prior_mean`` and
        ``prior_var`` are left at their defaults and ``inference='mcmc'``,
        and ``'vague'`` otherwise. ``'vague'`` uses ``prior_mean`` and
        ``prior_var`` as given. ``'weakly_informative'`` scales independent
        normal priors to the data (models normal, logit, probit, poisson,
        negbin): standard deviation ``2.5 sd(y) / sd(x)`` for each slope and
        ``2.5 sd(y)`` for the intercept, centred at ``mean(y)``, with the
        regressors centred; ``sd(y)`` is replaced by 1 and ``mean(y)`` by 0
        outside the Gaussian model. These are the defaults of R ``rstanarm``.
        They rule out effects that are absurd on the scale of the data and
        little else, so the result does not depend on the units of the
        regressors, as it does under a fixed ``prior_var``. ``prior_mean`` and
        ``prior_var`` must be left at their defaults.

        .. versionchanged:: 1.40.0
            Omitted, it was ``'vague'`` (a fixed ``N(0, 1000)``, ``N(0,
            100)`` for logit and probit) before 1.40. Pass
            ``prior='vague'`` for the earlier numbers.
    offset : str or array, optional
        A term added to the linear index with coefficient one (logit,
        Poisson and negative binomial models): a column of ``data`` or
        an array. Predictions for new data need the column form.
    exposure : str, optional
        Column whose logarithm is the offset of a count model.
    trials : str, optional
        ``model='logit'`` on grouped data: column with the number of
        trials of each row, the outcome being the number of successes.
        ``posterior_epred`` is then the success probability and
        ``posterior_predict`` a number of successes.
    inits : dict, list of dicts or array, optional
        Starting values, on the scale of ``result.params`` (cutpoints of
        the ordered models included). A dict ``{parameter: value}`` starts
        every chain there; a list of dicts gives one per chain; an array
        has shape ``(n_par,)`` or ``(chains, n_par)``. Every parameter
        needs a value inside the support. Without it the chain starts at
        the least-squares fit or the posterior mode, dispersed around it
        when ``chains > 1``. The Gibbs normal model draws ``sigma2`` first,
        so its starting ``sigma2`` is not used. ``result.inits`` records
        the starting state of each chain.
    continue_from : BayesRegressResult, optional
        Extend the chains of an earlier fit of the same formula, data,
        model and prior by ``draws`` more draws each. Each chain resumes
        from its last state and its own random-number generator, with no
        new burn-in; ``chains`` and ``thin`` are those of that fit, and
        the result holds the earlier draws followed by the new ones. For
        the Gibbs and data-augmentation samplers (normal, t, probit,
        tobit, quantile, oprobit) a fit of ``m`` draws continued by ``m'``
        equals one fit of ``m + m'`` draws with the same seed, draw for
        draw. The Metropolis samplers (logit, poisson, negbin, ologit,
        mlogit) draw a whole run's proposals at once, so their continued
        draws are a valid continuation of the same chain, reproducible
        from the earlier result, but not the draws of one longer run.
    verbose : bool, default False
        Print a line to standard output when each chain starts and ends
        (iterations, time, acceptance rate). Warnings are not affected:
        a ``ConvergenceWarning`` is raised whatever the setting. Off by
        default, since the result already reports what the lines say and
        agent and notebook callers read stdout.
    keep_burnin : bool, default False
        Keep the burn-in iterations in ``result.burnin_draws`` so that
        ``plot(kind='trace')`` can show them. They are never used in the
        summaries.
    coef_prior : dict or str, optional
        Priors by coefficient in place of the normal one, for example
        ``{"x1": "laplace(0, 0.5)", "x2": "cauchy(0, 2.5)"}``; the key
        ``"*"`` stands for the rest, and one string for every coefficient,
        the intercept included. ``normal(mean, sd=)``, ``t(df, loc, scale)``,
        ``cauchy(loc, scale)``, ``laplace(loc, scale)`` or ``flat``.
        Coefficients without an entry keep the prior of ``prior_mean`` /
        ``prior_var`` / ``prior``. All models but ``'conjugate'``.
    constraints : str, list or dict, optional
        Linear inequalities on the coefficients, which cut the prior to
        that region: ``"x1 > 0"``, ``["x1 + x2 <= 1", "0 < x3 < 1"]`` or
        ``{"x1": (0, None)}``. All models but ``'conjugate'``.
    weights : str or array, optional
        Known precision weights, ``Var(e_i) = sigma2 / w_i`` (models
        normal, t and skewnormal).
    variance : str, optional
        Regressors of the error variance, written like a right-hand side:
        ``"z"``, ``"np.log(z)"``. Their coefficients are the parameters
        ``lnsigma2:<term>`` (models normal, t and skewnormal).
    variance_link : {'exp', 'square'}, default 'exp'
        ``'exp'``: ``sigma2 * exp(z'g)``; with ``variance="np.log(z)"``
        the power function ``sigma2 * z ** g``. ``'square'``:
        ``sigma2 * (1 + z'a) ** 2`` (models normal and t).
    variance_prior : str or dict, optional
        Prior of the variance coefficients, one for all or by term
        (``{"z": ...}``): any univariate prior such as ``"normal(0,
        sd=1)"``, ``"uniform(0, 3)"`` or ``"flat"``. Default normal with
        mean 0 and standard deviation 5 per standard deviation of the term.
    ar, ma : int, default 0
        Order of autoregressive or moving-average errors (one of the two;
        ``model='normal'``). Parameters ``ar1``, ... or ``ma1``, ...,
        restricted to the stationary or invertible region.
    arma_prior : str, optional
        Prior of every AR or MA coefficient, cut to that region, such as
        ``"normal(0, sd=0.3)"``. Default uniform over the region.
    ar_start : {'stationary', 'conditional'}, default 'stationary'
        ``'stationary'`` uses the exact likelihood, ``'conditional'``
        conditions on the first ``ar`` observations.
    time : str, optional
        Time column that orders the rows for ``ar=`` and ``ma=``; without
        it the order of ``data`` is the time order.
    dof_prior : str, optional
        Prior of the degrees of freedom when they are estimated; default
        ``"exponential(mean=25)"``.
    cut_prior : str or dict, optional
        Ordered models: priors stated on the cutpoints themselves, instead
        of ``cut_prior_var``: one prior for every cutpoint, cut to
        increasing order (``"normal(0, sd=2)"``, or by name ``{"cut1": ...,
        "cut2": ...}``), or the first cutpoint and the distances between
        neighbours: ``{"cut1": "normal(0, sd=1)", "gap": "gamma(5,
        scale=0.2)"}``. With ``'acat'`` the cutpoints have no order.
    subsample : int, optional
        Rows per evaluation with ``inference='subsample'``; default
        ``5 sqrt(n)``.

    Returns
    -------
    BayesRegressResult

    Notes
    -----
    Missing values: rows with a missing value in the outcome or in any
    variable of the formula are dropped before fitting (listwise
    deletion), and an ``AssumptionWarning`` says how many. ``result.n_obs``
    is the number of rows used.

    Convergence is checked on every fit: a ``ConvergenceWarning`` is
    raised when the smallest effective sample size is below 100 or the
    split potential scale reduction factor exceeds 1.05.
    ``result.diagnostics()`` runs the Geweke, Heidelberger-Welch and
    Raftery-Lewis diagnostics.

    The result carries the predictive side of the model:
    ``posterior_linpred`` (linear index), ``posterior_epred`` (expected
    outcome) and ``posterior_predict`` (new outcomes, with observation
    noise) return one row per draw, and ``log_lik`` the pointwise
    log-likelihoods that :func:`statspai.loo`, :func:`statspai.waic` and
    :func:`statspai.kfold` consume. See also :func:`statspai.ppc`,
    :func:`statspai.bayes_r2` and :func:`statspai.loo_r2`.

    The ordered probit reports the slopes and ``J - 1`` cutpoints and has
    no intercept, as ``sp.oprobit``. The prior ``N(prior_mean, prior_var)``
    applies to the slopes and to minus the first cutpoint.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=300)})
    >>> df["y"] = (0.3 + df["x"] + rng.normal(size=300) > 0).astype(int)
    >>> fit = sp.bayes_regress("y ~ x", df, model="probit", draws=2000,
    ...                        burnin=500, seed=1,
    ...                        prior="weakly_informative")
    >>> bool(fit.prob("x > 0") > 0.99)
    True
    >>> lml = fit.log_marginal_likelihood()

    References
    ----------
    albert1993bayesian, cowles1996accelerating, chib1992bayes,
    chib1995marginal, gelfand1990sampling, gelfand1994bayesian,
    geweke1999using, kozumi2011gibbs, ramirezhassan2026introduction,
    gelman2008weakly, gelman2020regression, chib2001marginal,
    gronau2017tutorial, azzalini1999statistical, quiroz2019speeding,
    opper2009variational
    """
    model_in = str(model).lower()
    model_key = _MODEL_ALIASES.get(model_in, model_in)
    if model_key not in M.MODELS:
        raise MethodIncompatibility(
            f"Unknown model {model!r}. Available: {', '.join(M.MODELS)}."
        )
    check_mcmc_args(draws, burnin, thin, chains)
    progress = Progress(verbose, "bayes_regress")
    if not isinstance(keep_burnin, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"keep_burnin must be True or False; got {keep_burnin!r}."
        )
    call = {
        "model": model,
        "prior_mean": prior_mean,
        "prior_var": prior_var,
        "sigma2_prior": sigma2_prior,
        "draws": draws,
        "burnin": burnin,
        "thin": thin,
        "chains": chains,
        "seed": seed,
        "level": level,
        "tune": tune,
        "quantile": quantile,
        "scale": scale,
        "scale_prior": scale_prior,
        "lower": lower,
        "upper": upper,
        "dof": dof,
        "size_prior": size_prior,
        "cut_prior_var": cut_prior_var,
        "inference": inference,
        "prior": prior,
        "offset": offset,
        "exposure": exposure,
        "trials": trials,
        "coef_prior": coef_prior,
        "constraints": constraints,
        "weights": weights,
        "variance": variance,
        "variance_link": variance_link,
        "variance_prior": variance_prior,
        "ar": ar,
        "ma": ma,
        "arma_prior": arma_prior,
        "ar_start": ar_start,
        "time": time,
        "dof_prior": dof_prior,
        "cut_prior": cut_prior,
        "subsample": subsample,
    }
    mean_given = prior_mean is not None
    if prior_mean is None:
        prior_mean = 0.0
    if prior is None:
        # The default (since 1.40): the data-scaled prior for the models that
        # have one, unless the coefficient prior is set by hand.
        prior = (
            "weakly_informative"
            if model_key in W.WEAK_PRIOR_MODELS
            and prior_var is None
            and not mean_given
            and (str(inference).lower() != "vb" or model_key != "normal")
            else "vague"
        )
    prior_kind = str(prior).lower().replace("-", "_")
    # a refit (cross-validation) repeats the prior that was used
    call["prior"] = prior
    if prior_kind in ("weakly_informative", "weak", "auto", "rstanarm"):
        prior_kind = "weakly_informative"
    elif prior_kind not in ("vague", "default"):
        raise MethodIncompatibility(
            f"prior must be 'vague' or 'weakly_informative'; got {prior!r}."
        )
    else:
        prior_kind = "vague"
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(f"level must be in (0, 1); got {level}.")
    inference = str(inference).lower()
    if inference not in ("mcmc", "vb", "subsample"):
        raise MethodIncompatibility("inference must be 'mcmc', 'vb' or 'subsample'.")
    ext = ExtOptions(
        model=model_key,
        coef_prior=coef_prior,
        constraints=constraints,
        weights=weights,
        variance=variance,
        variance_link=variance_link,
        variance_prior=variance_prior,
        ar=ar,
        ma=ma,
        arma_prior=arma_prior,
        ar_start=ar_start,
        time=time,
        dof=dof,
        dof_prior=dof_prior,
        cut_prior=cut_prior,
        subsample=subsample,
        inference=inference,
    )
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "sp.bayes_regress: "
            f"data must be a pandas DataFrame; got {type(data).__name__}."
        )
    if "~" not in formula:
        raise MethodIncompatibility(
            f"formula must look like 'y ~ x1 + x2'; got {formula!r}."
        )
    # rows are matched to the design by label further down
    data = rows_by_position(data)
    data = ext.rows(data)

    user_formula = formula
    grouped = _CBIND_OUTCOME.match(formula)
    cbind_exprs: Optional[Tuple[str, str]] = None
    if grouped is not None:
        if model_key != "logit":
            raise MethodIncompatibility(
                "A cbind(successes, failures) outcome is for model='logit'."
            )
        if trials is not None:
            raise MethodIncompatibility(
                "With a cbind(successes, failures) outcome the trials are "
                "their sum; do not pass trials= as well."
            )
        cbind_exprs = (grouped.group(1), grouped.group(2))
        probe = _TrialsSpec(np.zeros(0), None, cbind_exprs, None, "")
        data = probe.augment(data)
        data = data.loc[data["_trials"] > 0]
        formula = "_successes ~" + formula.split("~", 1)[1]
        trials = "_trials"
    cutpoints = model_key in ("oprobit", "ologit")
    refuse_idle(
        "bayes_regress",
        {
            "quantile": (
                quantile != 0.5 and model_key != "quantile",
                "model='quantile'",
            ),
            "scale": (
                scale is not None and model_key != "quantile",
                "model='quantile'",
            ),
            "lower": (lower is not None and model_key != "tobit", "model='tobit'"),
            "upper": (upper is not None and model_key != "tobit", "model='tobit'"),
            "dof": (dof != 5.0 and model_key != "t", "model='t'"),
            "size_prior": (
                size_prior is not None and model_key != "negbin",
                "model='negbin'",
            ),
            "cut_prior_var": (
                cut_prior_var != 1.0 and (not cutpoints or cut_prior is not None),
                "model='oprobit' or 'ologit' without cut_prior=",
            ),
            "sigma2_prior": (
                sigma2_prior is not None and model_key not in _WITH_SIGMA2,
                "a model with an error variance such as model='normal'",
            ),
            "scale_prior": (
                not is_default(scale_prior, (0.001, 0.001))
                and (model_key != "quantile" or scale is not None),
                "model='quantile' with scale=None",
            ),
            "variance_link": (variance_link != "exp" and variance is None, "variance="),
            "ar_start": (ar_start != "stationary" and not ar, "ar="),
            "tune": (
                tune is not None
                and (model_key in _WITHOUT_PROPOSAL or inference == "vb"),
                "a model sampled by Metropolis steps such as model='logit'",
            ),
        },
    )
    if trials is not None and model_key != "logit":
        raise MethodIncompatibility(
            f"trials= is for model='logit'; got model='{model_key}'."
        )
    if trials is not None and not isinstance(trials, str):
        raise MethodIncompatibility(
            "trials must name a column of data holding the number of trials."
        )
    if trials is not None:
        check_columns(
            data,
            {"trials": trials},
            message="trials must name a column of data holding the number of "
            f"trials; {trials!r} is not one.",
        )

    levels: List[Any] = []
    work = data
    if model_key in M.ORDERED + ("mlogit",):
        lhs = formula.split("~", 1)[0].strip()
        check_columns(
            data,
            {"outcome": lhs},
            message=f"For model='{model_key}' the left-hand side must be a "
            f"column of data; {lhs!r} is not.",
        )
        work = data.loc[data[lhs].notna()].copy()
        codes, levels = _ordered_codes(
            work[lhs],
            ordinal=model_key in M.ORDERED,
            function=f"bayes_regress(model={model_key!r})",
        )
        work[lhs] = codes
        no_const = drops_intercept(formula.split("~", 1)[1])
        if model_key in M.ORDERED and no_const:
            raise MethodIncompatibility(
                "An ordered model has free cutpoints in place of an "
                "intercept; write the formula without '- 1'."
            )
    y_df, X_df = create_design_matrices(formula, work)
    y = np.asarray(y_df, dtype=float).reshape(-1)
    X = np.asarray(X_df, dtype=float)
    xnames = [str(c) for c in X_df.columns]
    design_info = getattr(X_df, "design_info", None)
    frame = work.loc[y_df.index] if hasattr(y_df, "index") else work
    if ext.structured:
        complete = ext.variance_design(formula.split("~", 1)[0], frame)
        keep_rows = frame.index.isin(complete.index)
        y, X, frame = y[keep_rows], X[keep_rows], complete
        ext.finish_rows(frame, data)
    n, k = X.shape
    n_par, what = k, "coefficients"
    if model_key == "mlogit":
        n_par = k * max(len(levels) - 1, 1)
    elif model_key in M.ORDERED:
        # slopes and cutpoints; the intercept is the first cutpoint
        n_par, what = k + max(len(levels) - 2, 0), "coefficients and cutpoints"
    if n <= n_par:
        hint = (
            f" The outcome has {len(levels)} distinct values, and each is a "
            "category of its own; these models are for a few categories."
            if n_par > k
            else ""
        )
        raise DataInsufficient(
            f"{n} observations for {n_par} {what}; the model needs more "
            f"observations than {what}.{hint}"
        )
    if not (np.isfinite(y).all() and np.isfinite(X).all()):
        raise MethodIncompatibility(
            "The outcome or a regressor has infinite values on the "
            "estimation sample; remove or recode those rows."
        )
    rank = _matrix_rank(X)
    if rank < k:
        raise MethodIncompatibility(
            f"The regressors are collinear (rank {rank} of {k}). Drop the "
            "redundant columns; a prior does not make the dropped direction "
            "meaningful."
        )

    offset_spec = _OffsetSpec.build(offset, exposure, work, frame, model_key)
    trials_spec: Optional[_TrialsSpec] = None
    if trials is not None:
        trials_spec = _TrialsSpec(
            values=frame[trials].to_numpy(dtype=float),
            column=None if cbind_exprs is not None else trials,
            exprs=cbind_exprs,
            formula=formula if cbind_exprs is not None else None,
            label=(
                f"{cbind_exprs[0]} + ({cbind_exprs[1]})"
                if cbind_exprs is not None
                else trials
            ),
        )
    default_prior = prior_var is None and prior_kind == "vague"
    weak_info: Dict[str, Any] = {}
    exp_sigma_rate: Optional[float] = None
    if prior_kind == "weakly_informative":
        if prior_var is not None or np.any(np.asarray(prior_mean) != 0.0):
            raise MethodIncompatibility(
                "prior='weakly_informative' sets the coefficient prior from "
                "the data; leave prior_mean and prior_var at their defaults, "
                "or use prior='vague' with your own."
            )
        if inference == "vb" and model_key == "normal":
            raise MethodIncompatibility(
                "prior='weakly_informative' is not available with inference='vb' "
                "for model='normal'."
            )
        prior_mean, prior_var, weak_info = W.weakly_informative_prior(
            model_key, y, X, xnames
        )
        if model_key in ("normal", "skewnormal") and sigma2_prior is None:
            exp_sigma_rate = 1.0 / float(np.std(y, ddof=1))
        if size_prior is None:
            size_prior = (1.0, 1.0)
    if prior_var is None:
        prior_var = {
            "probit": 100.0,
            "logit": 100.0,
            "oprobit": 100.0,
            "ologit": 100.0,
            "acat": 100.0,
            "mlogit": 100.0,
        }.get(model_key, 1000.0)
    a0, d0 = (float(v) for v in (sigma2_prior or (0.001, 0.001)))
    if size_prior is None:
        size_prior = (0.5, 0.1)

    prior_info: Dict[str, Any] = {
        "coefficients": "normal",
        "prior_mean": prior_mean,
        "prior_var": prior_var,
    }
    if weak_info:
        prior_info.update(weak_info)
        prior_info["kind"] = "weakly_informative"
    info: Dict[str, Any] = {}

    if model_key == "conjugate" or inference == "vb":
        if inits is not None or continue_from is not None or keep_burnin:
            raise MethodIncompatibility(
                "inits=, continue_from= and keep_burnin= are for Markov "
                "chains; "
                + (
                    "model='conjugate' draws independently from the exact " "posterior."
                    if model_key == "conjugate"
                    else "inference='vb' draws from a fitted approximation."
                ),
                recovery_hint="Drop them, or raise draws= for more draws.",
            )
    if model_key == "conjugate":
        conj = _ConjugateNormal(y, X, xnames, prior_mean, prior_var, a0, d0)
        if conj.an <= 4:
            raise DataInsufficient(
                "The conjugate posterior needs alpha0 + n > 4 for finite " "variances."
            )
        rng = spawn_rngs(seed, 1)[0]
        arr = conj.sample(rng, draws)
        d_df = pd.DataFrame(arr, columns=conj.names)
        table = conj.exact_table(level)
        table.insert(2, "mcse", 0.0)
        table.insert(3, "ess", float(draws))
        prior_info.update(
            {
                "coefficients": "normal, scaled by sigma2",
                "sigma2": f"InvGamma({a0 / 2:g}, {d0 / 2:g})",
            }
        )
        info = {
            "posterior_mean": conj.bn,
            "posterior_scale": conj.dn / conj.an * conj.Bn,
            "posterior_df": conj.an,
            "sigma2_shape": conj.an / 2.0,
            "sigma2_rate": conj.dn / 2.0,
        }
        res = BayesRegressResult(
            model="conjugate",
            formula=formula,
            params=table["mean"].copy(),
            std_errors=table["sd"].copy(),
            table=table,
            draws=d_df,
            chain=np.zeros(draws, dtype=int),
            n_obs=n,
            n_draws=draws,
            burnin=0,
            thin=1,
            chains=1,
            sampler=conj.sampler,
            acceptance_rate=None,
            prior=prior_info,
            level=level,
            model_info=info,
            diagnostics_info={"warnings": []},
            _model=conj,
            _design_info=design_info,
            _frame=frame,
            _call=call,
        )
        _note_default_prior(
            res, default_prior, conj.b0, conj.B0 * table.loc["sigma2", "mean"]
        )
        return res

    if inference == "vb" and model_key not in ("normal",) + A.INDEX_MODELS:
        raise MethodIncompatibility(
            "inference='vb' is implemented for models normal, logit, probit and "
            "poisson.",
            recovery_hint="Use inference='mcmc' for this model.",
        )
    if model_key in M.ORDERED:
        X, xnames = intercept_first(X, xnames)
    if ext.used:
        mdl: Any = ext.build(
            y,
            X,
            xnames,
            prior_mean,
            prior_var,
            sigma2_prior=(a0, d0),
            sigma_rate=exp_sigma_rate,
            tune=tune,
            levels=levels,
            size_prior=(float(size_prior[0]), float(size_prior[1])),
            cut_prior_var=cut_prior_var,
            trials=None if trials_spec is None else trials_spec.values,
            lower=lower,
            upper=upper,
            quantile=quantile,
            scale=scale,
            scale_prior=(float(scale_prior[0]), float(scale_prior[1])),
            prior_info=prior_info,
            info=info,
        )
        if trials_spec is not None:
            info["trials"] = trials_spec.label
    elif model_key == "normal" and exp_sigma_rate is not None:
        mdl = W.NormalExpSigmaModel(y, X, xnames, prior_mean, prior_var, exp_sigma_rate)
        prior_info["sigma"] = f"Exponential(rate {exp_sigma_rate:.5g})"
    elif model_key == "normal":
        mdl = M.NormalModel(y, X, xnames, prior_mean, prior_var, a0, d0)
        prior_info["sigma2"] = f"InvGamma({a0 / 2:g}, {d0 / 2:g})"
        if inference == "vb":
            res = _vb_normal(mdl, formula, draws, seed, level, prior_info, design_info)
            _note_default_prior(res, default_prior, mdl.b0, mdl.B0)
            return res
    elif model_key == "t":
        mdl = M.StudentTModel(y, X, xnames, prior_mean, prior_var, a0, d0, float(dof))
        prior_info["sigma2"] = f"InvGamma({a0 / 2:g}, {d0 / 2:g})"
        info["dof"] = float(dof)
    elif model_key == "probit":
        mdl = M.ProbitModel(y, X, xnames, prior_mean, prior_var)
    elif model_key == "logit":
        mdl = M.LogitModel(
            y,
            X,
            xnames,
            prior_mean,
            prior_var,
            tune,
            None if trials_spec is None else trials_spec.values,
        )
        if trials_spec is not None:
            info["trials"] = trials_spec.label
    elif model_key == "poisson":
        mdl = M.PoissonModel(y, X, xnames, prior_mean, prior_var, tune)
    elif model_key == "negbin":
        sh, rt = (float(v) for v in size_prior)
        mdl = M.NegBinModel(y, X, xnames, prior_mean, prior_var, tune, sh, rt)
        prior_info["size"] = f"Gamma({sh:g}, rate {rt:g}) on 1 / alpha"
    elif model_key == "tobit":
        mdl = M.TobitModel(y, X, xnames, prior_mean, prior_var, a0, d0, lower, upper)
        prior_info["sigma2"] = f"InvGamma({a0 / 2:g}, {d0 / 2:g})"
        info.update(
            {
                "lower": mdl.lower,
                "upper": mdl.upper,
                "n_left_censored": int(mdl.left.sum()),
                "n_right_censored": int(mdl.right.sum()),
            }
        )
    elif model_key == "quantile":
        n0, s0 = (float(v) for v in scale_prior)
        mdl = M.QuantileModel(
            y, X, xnames, prior_mean, prior_var, quantile, n0, s0, scale
        )
        info["quantile"] = float(quantile)
        if scale is None:
            prior_info["sigma"] = f"InvGamma({n0 / 2:g}, {s0 / 2:g})"
        else:
            info["scale"] = float(scale)
    elif model_key == "mlogit":
        mdl = M.MultinomialLogitModel(y, X, xnames, prior_mean, prior_var, tune, levels)
        info["levels"] = [str(v) for v in levels]
        info["base_level"] = str(levels[0])
    else:  # oprobit, ologit
        ordered_cls = (
            M.OrderedProbitModel if model_key == "oprobit" else M.OrderedLogitModel
        )
        mdl = ordered_cls(
            y, X, xnames, prior_mean, prior_var, tune, cut_prior_var, levels
        )
        prior_info["cutpoints"] = (
            f"log increments ~ N(0, {cut_prior_var:g}); "
            "minus the first cutpoint shares the coefficient prior"
        )
        info["levels"] = [str(v) for v in levels]

    if offset_spec is not None:
        mdl.offset = offset_spec.values
        info["offset"] = offset_spec.label
    if inference == "vb":
        d_df, table, vb_info = A.vb_fit(mdl, draws, spawn_rngs(seed, 1)[0], level)
        res = BayesRegressResult(
            model=model_key,
            formula=user_formula,
            params=table["mean"].copy(),
            std_errors=table["sd"].copy(),
            table=table,
            draws=d_df,
            chain=np.zeros(draws, dtype=int),
            n_obs=n,
            n_draws=draws,
            burnin=0,
            thin=1,
            chains=1,
            sampler="Gaussian variational Bayes",
            acceptance_rate=None,
            prior=prior_info,
            level=level,
            model_info={**info, **vb_info},
            diagnostics_info={"warnings": []},
            _model=mdl,
            _design_info=design_info,
            _frame=frame,
            _call=call,
            _offset=offset_spec,
            _trials=trials_spec,
        )
        _note_default_prior(res, default_prior, mdl.b0, mdl.B0)
        return res

    chain_key = model_fingerprint(mdl)
    prev: Optional[BayesRegressResult] = None
    if continue_from is not None:
        stored = check_continuation(
            continue_from,
            mdl,
            model_key,
            chains=chains,
            thin=thin,
            burnin=burnin,
            seed=seed,
            inits=inits,
        )
        prev = continue_from
        chains, thin, seed = prev.chains, prev.thin, prev._seed
        rngs = [restore_generator(st["rng"]) for st in stored]
        starts: List[Optional[np.ndarray]] = [
            np.asarray(st["state"], dtype=float) for st in stored
        ]
        run_burnin = 0
    else:
        rngs = spawn_rngs(seed, chains)
        starts = [None] * chains
        if inits is not None:
            starts = [
                mdl.state_from(row)
                for row in resolve_inits(inits, mdl.names, chains, mdl)
            ]
        run_burnin = burnin
    n_iter = run_burnin + draws * thin
    pieces: List[np.ndarray] = []
    burn_pieces: List[np.ndarray] = []
    accepts: List[float] = []
    extras: Dict[str, Any] = {}
    rate_parts: Dict[str, List[float]] = {}
    first_states: List[np.ndarray] = []
    end_states: List[Dict[str, Any]] = []
    for c in range(chains):
        progress.say(
            f"chain {c + 1}/{chains}: {n_iter} iterations"
            + (f" ({run_burnin} burn-in)" if run_burnin else "")
            + (f", continuing from draw {prev.n_draws // chains}" if prev else "")
        )
        t0 = perf_counter()
        out = mdl.sample(rngs[c], n_iter, jitter=chains > 1, start=starts[c])
        keep = slice(run_burnin, n_iter, thin)
        pieces.append(out["draws"][keep])
        if keep_burnin and run_burnin:
            burn_pieces.append(out["draws"][:run_burnin])
        first_states.append(np.asarray(out["start"], dtype=float))
        end_states.append(
            {
                "rng": rngs[c].bit_generator.state,
                "state": np.asarray(out["state"], dtype=float).copy(),
            }
        )
        if out["accept"] is not None:
            accepts.append(out["accept"])
        for key, val in out["extras"].items():
            if isinstance(val, np.ndarray) and val.shape[0] == n_iter:
                extras.setdefault(key, []).append(val[keep])
            else:
                extras[key] = val
                if key.endswith("_accept"):
                    rate_parts.setdefault(key, []).append(float(val))
        progress.say(
            f"chain {c + 1}/{chains} done in {perf_counter() - t0:.2f} s"
            + (f", acceptance {out['accept']:.2f}" if out["accept"] is not None else "")
        )
    for key, val in list(extras.items()):
        if isinstance(val, list):
            if prev is not None and isinstance(prev._extras.get(key), np.ndarray):
                old = prev._extras[key]
                val = [np.vstack([old[prev.chain == c], val[c]]) for c in range(chains)]
            extras[key] = np.vstack(val)
    if prev is not None:
        # earlier draws first, chain by chain
        pieces = [
            np.vstack([prev.draws.to_numpy()[prev.chain == c], pieces[c]])
            for c in range(chains)
        ]
        # rates over all iterations of both runs (n_prev before, n_iter now)
        n_prev = prev.burnin + (prev.n_draws // chains) * thin
        w_old, w_new = n_prev / (n_prev + n_iter), n_iter / (n_prev + n_iter)
        if accepts and prev.acceptance_rate is not None:
            accepts = [w_old * prev.acceptance_rate + w_new * float(np.mean(accepts))]
        for key, rates in rate_parts.items():
            old_rate = prev._extras.get(key)
            if isinstance(old_rate, (float, np.floating)):
                extras[key] = w_old * float(old_rate) + w_new * float(np.mean(rates))
    draws_per_chain = pieces[0].shape[0]
    arr = np.vstack(pieces)
    if not np.isfinite(arr).all():
        raise MethodIncompatibility(
            "The sampler produced non-finite draws. This usually means the "
            "likelihood is degenerate for these data (separation, an "
            "outcome outside the model's support) or the prior is improper."
        )
    names = mdl.names
    d_df = pd.DataFrame(arr, columns=names)
    chain_idx = np.repeat(np.arange(chains), draws_per_chain)

    summ = mcmc_summary(d_df, quantiles=())
    if chains > 1:
        # pool the per-chain effective sample sizes
        ess = np.zeros(len(names))
        for c in range(chains):
            ess += mcmc_summary(d_df.loc[chain_idx == c], quantiles=())[
                "ess"
            ].to_numpy()
        summ["ess"] = ess
        with np.errstate(divide="ignore", invalid="ignore"):
            summ["ts_se"] = summ["sd"] / np.sqrt(ess)
    lo = (1.0 - level) / 2.0
    table = pd.DataFrame(
        {
            "mean": summ["mean"],
            "sd": summ["sd"],
            "mcse": summ["ts_se"],
            "ess": summ["ess"],
            "lower": d_df.quantile(lo),
            "median": d_df.quantile(0.5),
            "upper": d_df.quantile(1.0 - lo),
            "prob_positive": (d_df > 0).mean(),
        }
    )

    diag_info: Dict[str, Any] = {"warnings": []}
    diag_info["min_ess"] = float(table["ess"].min())
    try:
        gr = gelman_rubin([d_df.loc[chain_idx == c] for c in range(chains)], split=True)
        diag_info["max_split_rhat"] = float(gr.table["psrf"].max())
    except (MethodIncompatibility, DataInsufficient):
        diag_info["max_split_rhat"] = float("nan")

    res = BayesRegressResult(
        model=model_key,
        formula=user_formula,
        params=table["mean"].copy(),
        std_errors=table["sd"].copy(),
        table=table,
        draws=d_df,
        chain=chain_idx,
        n_obs=n,
        n_draws=draws_per_chain * chains,
        burnin=burnin if prev is None else prev.burnin,
        thin=thin,
        chains=chains,
        sampler=mdl.sampler,
        acceptance_rate=float(np.mean(accepts)) if accepts else None,
        prior=prior_info,
        level=level,
        model_info=info,
        diagnostics_info=diag_info,
        _model=mdl,
        _extras=extras,
        _design_info=design_info,
        _frame=frame,
        _call=call,
        _offset=offset_spec,
        _trials=trials_spec,
        _ext=ext if ext.used else None,
        inits=(
            prev.inits
            if prev is not None
            else pd.DataFrame(np.vstack(first_states), columns=names)
        ),
        burnin_draws=(
            pd.DataFrame(np.vstack(burn_pieces), columns=names)
            if burn_pieces
            else (prev.burnin_draws if prev is not None else None)
        ),
        burnin_chain=(
            np.repeat(np.arange(chains), run_burnin)
            if burn_pieces
            else (prev.burnin_chain if prev is not None else None)
        ),
        _chain_state=end_states,
        _chain_key=chain_key,
        _seed=seed,
    )
    if prev is not None:
        info["continued"] = {
            "draws_before": prev.n_draws // chains,
            "draws_added": draws,
            "exact": bool(mdl.exact_continuation),
        }
    progress.say(
        f"{chains} chain(s) x {draws_per_chain} draws; min ESS "
        f"{diag_info['min_ess']:.0f}, max split R-hat "
        f"{diag_info['max_split_rhat']:.3f}"
    )

    if inference == "subsample":
        info["loglik_variance"] = float(extras["loglik_variance"])
    msgs = []
    if inference == "subsample" and info["loglik_variance"] > 1.0:
        msgs.append(
            "the variance of the estimated log-likelihood is "
            f"{info['loglik_variance']:.2g} (it should be below one; raise subsample=)"
        )
    if diag_info["min_ess"] < 100:
        worst = str(table["ess"].idxmin())
        msgs.append(
            f"effective sample size is {diag_info['min_ess']:.0f} for " f"'{worst}'"
        )
    rhat = diag_info["max_split_rhat"]
    if np.isfinite(rhat) and rhat > 1.05:
        msgs.append(f"split potential scale reduction factor is {rhat:.3f}")
    if res.acceptance_rate is not None and not 0.1 <= res.acceptance_rate <= 0.7:
        msgs.append(
            f"Metropolis acceptance rate is {res.acceptance_rate:.2f} "
            "(aim for 0.2 to 0.5; change tune=)"
        )
    if msgs:
        text = (
            "The chain may not have converged or mixes slowly: "
            + "; ".join(msgs)
            + ". Increase draws / burnin, thin the chain, or check "
            "result.diagnostics()."
        )
        diag_info["warnings"].append(text)
        warnings.warn(text, ConvergenceWarning, stacklevel=2)
    _note_default_prior(res, default_prior, mdl.b0, mdl.B0)
    return res


def _vb_normal(
    mdl: Any,
    formula: str,
    draws: int,
    seed: Optional[int],
    level: float,
    prior: Dict[str, Any],
    design_info: Any,
) -> BayesRegressResult:
    """Mean-field variational Bayes for the normal linear model.

    ``q(beta) = N(m, S)``, ``q(sigma2) = InvGamma(an / 2, dn / 2)`` with
    the coordinate ascent updates
    ``S = (B0^{-1} + r X'X)^{-1}``, ``m = S (B0^{-1} b0 + r X'y)``,
    ``dn = d0 + |y - X m|^2 + tr(X'X S)``, ``r = E_q[1 / sigma2] = an / dn``.
    """
    n, k = mdl.n, mdl.k
    an = mdl.a0 + n
    r = 1.0 / max(mdl._ssr(mdl._ols()) / max(n - k, 1), 1e-12)
    logdet_b0 = np.linalg.slogdet(mdl.B0)[1]
    elbo_old = -np.inf
    elbo = -np.inf
    m = np.zeros(k)
    S = np.eye(k)
    dn = 1.0
    for it in range(500):
        S = linalg.inv(mdl.B0inv + r * mdl.XtX)
        S = 0.5 * (S + S.T)
        m = S @ (mdl.B0inv_b0 + r * mdl.Xty)
        dn = mdl.d0 + mdl._ssr(m) + float(np.trace(mdl.XtX @ S))
        r_prev, r = r, an / dn
        e_log_s2 = np.log(dn / 2.0) - special.digamma(an / 2.0)
        dev = m - mdl.b0
        elbo = float(
            -0.5 * n * (np.log(2 * np.pi) + e_log_s2)
            - 0.5 * r * (mdl._ssr(m) + np.trace(mdl.XtX @ S))
            - 0.5 * (k * np.log(2 * np.pi) + logdet_b0)
            - 0.5 * (dev @ mdl.B0inv @ dev + np.trace(mdl.B0inv @ S))
            + 0.5 * mdl.a0 * np.log(mdl.d0 / 2.0)
            - special.gammaln(mdl.a0 / 2.0)
            - (mdl.a0 / 2.0 + 1.0) * e_log_s2
            - 0.5 * mdl.d0 * r
            + 0.5 * (k * (1 + np.log(2 * np.pi)) + np.linalg.slogdet(S)[1])
            + an / 2.0
            + np.log(dn / 2.0)
            + special.gammaln(an / 2.0)
            - (1.0 + an / 2.0) * special.digamma(an / 2.0)
        )
        if (
            abs(elbo - elbo_old) < 1e-12 * (1.0 + abs(elbo))
            and abs(r - r_prev) < 1e-13 * r
        ):
            break
        elbo_old = elbo
    rng = spawn_rngs(seed, 1)[0]
    beta = rng.multivariate_normal(m, S, size=draws, method="cholesky")
    s2 = (dn / 2.0) / rng.gamma(an / 2.0, size=draws)
    d_df = pd.DataFrame(np.column_stack([beta, s2]), columns=mdl.names)
    lo = (1.0 - level) / 2.0
    sd_beta = np.sqrt(np.diag(S))
    ig = stats.invgamma(an / 2.0, scale=dn / 2.0)
    mean = np.append(m, dn / (an - 2.0))
    sd = np.append(sd_beta, float(ig.std()))
    zq = stats.norm.ppf(1.0 - lo)
    table = pd.DataFrame(
        {
            "mean": mean,
            "sd": sd,
            "mcse": 0.0,
            "ess": float(draws),
            "lower": np.append(m - zq * sd_beta, ig.ppf(lo)),
            "median": np.append(m, ig.ppf(0.5)),
            "upper": np.append(m + zq * sd_beta, ig.ppf(1.0 - lo)),
            "prob_positive": np.append(stats.norm.cdf(m / sd_beta), 1.0),
        },
        index=mdl.names,
    )
    return BayesRegressResult(
        model="normal",
        formula=formula,
        params=table["mean"].copy(),
        std_errors=table["sd"].copy(),
        table=table,
        draws=d_df,
        chain=np.zeros(draws, dtype=int),
        n_obs=n,
        n_draws=draws,
        burnin=0,
        thin=1,
        chains=1,
        sampler="variational Bayes (mean field, coordinate ascent)",
        acceptance_rate=None,
        prior=prior,
        level=level,
        model_info={
            "inference": "vb",
            "elbo": elbo,
            "iterations": it + 1,
            "q_beta_mean": m,
            "q_beta_cov": S,
            "q_sigma2_shape": an / 2.0,
            "q_sigma2_rate": dn / 2.0,
        },
        diagnostics_info={"warnings": []},
        _model=mdl,
        _design_info=design_info,
    )


def _note_default_prior(
    res: BayesRegressResult, default_prior: bool, b0: np.ndarray, B0: np.ndarray
) -> None:
    """Flag a default prior that is not vague at the scale of the data."""
    if not default_prior:
        return
    k = b0.size
    stated = set((res.prior.get("coef_prior") or {}))
    names = list(res.table.index)[:k]
    if res.model == "acat":
        # minus every cutpoint has the intercept's prior; the slopes theirs
        names = ["-cut1"] + names[: k - 1]
        post_mean = res.table["mean"].to_numpy()[: k - 1]
        post_sd = res.table["sd"].to_numpy()[: k - 1]
        post_mean = np.append(-res.table.loc["cut1", "mean"], post_mean)
        post_sd = np.append(res.table.loc["cut1", "sd"], post_sd)
    elif res.model in M.ORDERED:
        # prior is on (intercept, slopes); reported are slopes then cuts
        post_mean = np.append(
            -res.table.loc["cut1", "mean"], res.table["mean"].to_numpy()[: k - 1]
        )
        post_sd = np.append(
            res.table.loc["cut1", "sd"], res.table["sd"].to_numpy()[: k - 1]
        )
        names = ["-cut1"] + names[: k - 1]
    else:
        post_mean = res.table["mean"].to_numpy()[:k]
        post_sd = res.table["sd"].to_numpy()[:k]
    sd0 = np.sqrt(np.diag(B0))
    if stated or "cut_prior" in res.prior:
        # coefficients with a prior of their own are not under the default
        use = np.array(
            [
                nm not in stated and not (nm == "-cut1" and "cut_prior" in res.prior)
                for nm in names
            ]
        )
        if not use.any():
            return
        names = [nm for nm, u in zip(names, use) if u]
        post_mean, post_sd, b0, sd0 = (v[use] for v in (post_mean, post_sd, b0, sd0))
    note_default_prior(
        res.diagnostics_info["warnings"],
        names,
        post_mean,
        post_sd,
        b0,
        sd0,
        advice=(
            "Use prior='weakly_informative' (priors "
            "scaled to the data), set prior_var= (and prior_mean=) to "
            "match the scale of these regressors, or rescale them."
        ),
        stacklevel=4,
    )
