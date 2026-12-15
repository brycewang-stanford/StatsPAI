"""Result class and prediction helpers of :func:`statspai.bayes_mixed`."""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import special

from .._frame_input import accepts_frames
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._core import prediction_design
from .regress import BayesRegressResult

#: the draws of the group effects are kept by default up to this many numbers
KEEP_RANDOM_LIMIT = 10_000_000


class _MixedShim:
    """Model interface for ``predict`` (fixed part of the model)."""

    def __init__(self, X: np.ndarray, xnames: List[str], family: str):
        self.X = X
        self.k = X.shape[1]
        self.xnames = xnames
        self.family = family

    def linear_predictor(self, draws: np.ndarray, X: np.ndarray) -> np.ndarray:
        return np.asarray(draws[:, : self.k] @ X.T)

    def expected_value(self, eta: np.ndarray) -> np.ndarray:
        if self.family == "logit":
            return np.asarray(special.expit(eta))
        if self.family in ("poisson", "negbin"):
            return np.asarray(np.exp(eta))
        return eta


def _re_names(wnames: Sequence[str]) -> Tuple[List[str], List[Tuple[int, int]]]:
    """Names and (row, col) positions of the reported elements of D."""
    names, pos = [], []
    q = len(wnames)
    for a in range(q):
        names.append(f"var({wnames[a]})")
        pos.append((a, a))
    for a in range(q):
        for b in range(a + 1, q):
            names.append(f"cov({wnames[a]},{wnames[b]})")
            pos.append((a, b))
    return names, pos


class _Running:
    """Running mean and variance of the random effects over kept draws."""

    def __init__(self, shape: Tuple[int, int]):
        self.n = 0
        self.s1 = np.zeros(shape)
        self.s2 = np.zeros(shape)

    def add(self, b: np.ndarray) -> None:
        self.n += 1
        self.s1 += b
        self.s2 += b * b

    def merge(self, other: "_Running") -> None:
        self.n += other.n
        self.s1 += other.s1
        self.s2 += other.s2

    def moments(self) -> Tuple[np.ndarray, np.ndarray]:
        mean = self.s1 / self.n
        var = np.clip(self.s2 / self.n - mean * mean, 0.0, None)
        return mean, np.sqrt(var * self.n / max(self.n - 1, 1))


def group_regressors(
    data: pd.DataFrame, group: Any, columns: Sequence[str]
) -> np.ndarray:
    """Columns that describe the groups, one row per row of ``data``."""
    out = data[list(columns)].to_numpy(dtype=float)
    frame = pd.DataFrame(out, columns=[str(c) for c in columns], index=data.index)
    spread = frame.groupby(data[group].to_numpy(), observed=True).agg(np.ptp)
    size = np.maximum(np.abs(out).max(axis=0), 1.0)
    bad = [
        str(c)
        for c, s, v in zip(columns, size, spread.to_numpy().max(axis=0))
        if v > 1e-9 * s
    ]
    if bad:
        raise MethodIncompatibility(
            f"sp.bayes_mixed: unit_regressors {bad} vary within the groups of "
            f"{group!r}; they must describe the group, one value each.",
            recovery_hint="Put variables that change within a group in the "
            "formula, or use their group means.",
            diagnostics={"columns": bad},
        )
    return np.asarray(out)


def add_group_interactions(X: np.ndarray, W: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """``X`` followed by every product of a random-effect column and a
    group-level regressor (``z_1 w_1, z_1 w_2, ..., z_2 w_1, ...``)."""
    parts = [X] + [
        W[:, [j]] * Z[:, [a]] for a in range(Z.shape[1]) for j in range(W.shape[1])
    ]
    return np.column_stack(parts)


@dataclass
class BayesMixedResult(BayesRegressResult):
    """Posterior of a hierarchical model fitted by :func:`bayes_mixed`.

    Everything of :class:`BayesRegressResult`, plus:

    Attributes
    ----------
    random_effects : pd.DataFrame
        Posterior mean and standard deviation of every group's random
        effects (columns ``<term>`` and ``<term>_sd``), indexed by group.
    re_cov : pd.DataFrame
        Posterior mean of the covariance matrix ``D`` of the random
        effects.
    n_groups : int
    random_draws : np.ndarray or None
        Draws of the group effects, ``draws x groups x terms`` in the order
        of ``random_effects`` (``None`` when ``keep_random=False``, or by
        default above ten million numbers).
    group_sigma2 : pd.DataFrame or None
        With ``error_variance='group'``: posterior mean and standard
        deviation of every group's error variance.

    Notes
    -----
    ``posterior_linpred``, ``posterior_epred`` and everything built on them
    (``sp.avg_predictions``, ``sp.avg_comparisons``, ``sp.poststratify``)
    add the draws of the group effects, as Stata ``melogit``'s
    ``predict, mu`` and R ``brms`` do; pass ``include_random=False`` for the
    fixed part of the model (``brms`` ``re_formula = NA``). A group that was
    not in the estimation sample is refused unless ``new_groups='sample'``
    (its effects are drawn from ``N(0, D)``, one value per posterior draw)
    or ``new_groups='zero'``. ``predict`` returns the fixed part unless
    ``include_random=True``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> g = np.repeat(np.arange(30), 6)
    >>> df = pd.DataFrame({"id": g, "x": rng.normal(size=180)})
    >>> df["y"] = 1 + 0.5 * df["x"] + rng.normal(size=30)[g] + rng.normal(size=180)
    >>> fit = sp.bayes_mixed("y ~ x", df, group="id", draws=500, burnin=200, seed=1)
    >>> isinstance(fit, sp.BayesMixedResult)
    True
    >>> list(fit.params.index)
    ['Intercept', 'x', 'sigma2', 'var(Intercept)']
    >>> fit.random_effects.shape
    (30, 2)
    >>> fit.posterior_epred(df.head(3)).shape
    (500, 3)
    """

    random_effects: pd.DataFrame = field(default_factory=pd.DataFrame)
    re_cov: pd.DataFrame = field(default_factory=pd.DataFrame)
    n_groups: int = 0
    random_draws: Optional[np.ndarray] = field(default=None, repr=False)
    group_sigma2: Optional[pd.DataFrame] = field(default=None, repr=False)
    group_sigma2_draws: Optional[np.ndarray] = field(default=None, repr=False)

    _citation_keys = ("chib1999mcmc",)

    def __post_init__(self) -> None:
        super().__post_init__()
        keys = self.model_info.get("citation_keys")
        if keys:
            object.__setattr__(self, "_citation_keys", tuple(keys))

    def cite(self, format: str = "keys") -> Any:  # noqa: A002
        """The verified ``paper.bib`` key of the sampler."""
        if format == "json":
            return {
                "citation_keys": list(self._citation_keys),
                "source": "paper.bib",
                "resolve_with": "sp.bibtex(keys=[...])",
            }
        if format != "keys":
            raise MethodIncompatibility(
                f"format must be 'keys' or 'json'; got {format!r}"
            )
        return "\n".join(self._citation_keys)

    def log_marginal_likelihood(
        self, method: Optional[str] = None, alpha: float = 0.05
    ) -> float:
        raise MethodIncompatibility(
            "A marginal likelihood is not implemented for hierarchical "
            "models: it requires integrating the random effects out of "
            "every posterior ordinate."
        )

    def marginal_likelihood_details(
        self, method: Optional[str] = None, alpha: float = 0.05
    ) -> Dict[str, Any]:
        self.log_marginal_likelihood()
        return {}  # pragma: no cover

    def summary(self) -> str:
        base = (
            super()
            .summary()
            .replace(
                f"Bayesian {self.model} regression",
                f"Bayesian hierarchical {self.model} model",
                1,
            )
        )
        sizes = self.model_info.get("group_sizes", {})
        extra = (
            f"Groups: {self.n_groups}"
            f"    Observations per group: min {sizes.get('min')}, "
            f"mean {sizes.get('mean'):.1f}, max {sizes.get('max')}"
        )
        lines = base.split("\n")
        lines.insert(2, extra)
        if self.group_sigma2 is not None:
            v = self.group_sigma2["sigma2"]
            lines.insert(
                3,
                f"Error variance by group: median {v.median():.4g}, range "
                f"{v.min():.4g} to {v.max():.4g} (group_sigma2)",
            )
        return "\n".join(lines)

    def to_dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        out = super().to_dict(*args, **kwargs)
        out["n_groups"] = int(self.n_groups)
        out["re_cov"] = {
            str(r): {str(c): float(v) for c, v in row.items()}
            for r, row in self.re_cov.iterrows()
        }
        return out

    # -- predictions -------------------------------------------------------
    def _design(self, data: Optional[pd.DataFrame]) -> np.ndarray:
        if data is None:
            return np.asarray(self._model.X)
        unit = self.model_info.get("unit_regressors") or []
        k = len(self._model.xnames) - len(unit) * len(self.model_info["random_terms"])
        X = prediction_design(self._design_info, self._model.xnames[:k], data)
        if not unit:
            return np.asarray(X)
        missing = [c for c in unit if c not in data.columns]
        if missing:
            raise MethodIncompatibility(
                f"The new data lack the unit_regressors {missing}."
            )
        return add_group_interactions(
            X, self._random_design(data), data[unit].to_numpy(dtype=float)
        )

    def _random_design(self, data: pd.DataFrame) -> np.ndarray:
        cols = []
        terms = list(self.model_info["random_terms"])
        slopes = list(self.model_info["random_columns"])
        if len(terms) > len(slopes):
            cols.append(np.ones(len(data)))
        for c in slopes:
            if c not in data.columns:
                raise MethodIncompatibility(
                    f"The new data lack {c!r}, which has a random slope."
                )
            cols.append(data[c].to_numpy(dtype=float))
        return np.column_stack(cols)

    def _random_part(
        self, data: Optional[pd.DataFrame], index: Optional[Any], new_groups: str
    ) -> np.ndarray:
        """Draws (rows) by observations (columns) of ``w' b_i``."""
        if new_groups not in ("error", "sample", "zero"):
            raise MethodIncompatibility(
                "new_groups must be 'error', 'sample' or 'zero'; got "
                f"{new_groups!r}."
            )
        if self.random_draws is None:
            raise MethodIncompatibility(
                "This sp.bayes_mixed fit did not keep the draws of the group "
                "effects, which a prediction for a group needs.",
                recovery_hint="Refit with keep_random=True, or pass "
                "include_random=False for the fixed part of the model.",
            )
        frame = self._frame if data is None else data
        group = self.model_info["group"]
        if group not in frame.columns:
            raise MethodIncompatibility(
                f"The new data lack the grouping column {group!r}; the "
                "prediction includes the group effects.",
                recovery_hint="Add the column, or pass include_random=False "
                "(sp.avg_predictions: use fit.posterior_epred(data, "
                "include_random=False)) for the fixed part of the model.",
            )
        W = self._random_design(frame)
        labels = frame[group]
        if labels.isna().any():
            raise MethodIncompatibility(
                f"The grouping column {group!r} of the new data has missing " "values."
            )
        code = self.random_effects.index.get_indexer(pd.Index(labels))
        rows = np.arange(len(self.draws)) if index is None else np.asarray(index)
        b = self.random_draws if index is None else self.random_draws[rows]
        new = code < 0
        out = np.zeros((len(b), len(frame)))
        known = np.flatnonzero(~new)
        for j in range(W.shape[1]):
            out[:, known] += b[:, code[known], j] * W[known, j]
        if not new.any() or new_groups == "zero":
            return out
        fresh = list(pd.unique(labels[new]))
        if new_groups == "error":
            raise MethodIncompatibility(
                f"{len(fresh)} group(s) of {group!r} were not in the "
                f"estimation sample: {fresh[:5]}"
                + (" ..." if len(fresh) > 5 else "")
                + ".",
                recovery_hint="Pass new_groups='sample' to draw their effects "
                "from the estimated distribution of the groups, or "
                "new_groups='zero' for a group at its centre.",
                diagnostics={"new_groups": [str(v) for v in fresh]},
            )
        roots = self._cov_roots()[rows]
        values = labels.to_numpy()
        for g in fresh:
            # the same effect for a group wherever it is asked for, so that
            # contrasts and pieces of a data set line up
            rng = np.random.default_rng([zlib.crc32(str(g).encode()), 7919])
            z = rng.standard_normal((len(self.draws), W.shape[1]))[rows]
            eff = np.einsum("sab,sb->sa", roots, z)
            at = np.flatnonzero(new & (values == g))
            out[:, at] = eff @ W[at].T
        return out

    def _cov_roots(self) -> np.ndarray:
        """Cholesky factor of ``D`` for every draw."""
        names, pos = _re_names(self.model_info["random_terms"])
        q = len(self.model_info["random_terms"])
        D = np.zeros((len(self.draws), q, q))
        for nm, (i, j) in zip(names, pos):
            D[:, i, j] = D[:, j, i] = self.draws[nm].to_numpy()
        return np.linalg.cholesky(D)

    def _expected(self, eta: np.ndarray, index: Optional[Any]) -> np.ndarray:
        """Mean outcome at the index, with the observation-level error of
        ``obs_error=True`` averaged out."""
        if not self.model_info.get("obs_error"):
            return np.asarray(self._model.expected_value(eta))
        s2 = self.draws["sigma2"].to_numpy()
        s2 = (s2 if index is None else s2[np.asarray(index)])[:, None]
        if self.model == "poisson":
            return np.asarray(np.exp(eta + 0.5 * s2))
        nodes, weights = np.polynomial.hermite_e.hermegauss(21)
        out = np.zeros_like(eta)
        for x, w in zip(nodes, weights / weights.sum()):
            out += w * special.expit(eta + x * np.sqrt(s2))
        return out

    @accepts_frames
    def posterior_linpred(
        self,
        data: Optional[pd.DataFrame] = None,
        index: Optional[Any] = None,
        include_random: bool = True,
        new_groups: str = "error",
    ) -> np.ndarray:
        """Draws of the linear index: one row per posterior draw, one column
        per row of ``data`` (the estimation sample when omitted).

        Parameters
        ----------
        data : DataFrame, optional
            New data, with the grouping column unless
            ``include_random=False``.
        index : array of int, optional
            Positions of the posterior draws to use.
        include_random : bool, default True
            Add the draws of each row's group effects. ``False`` is the
            fixed part of the model (R ``brms`` ``re_formula = NA``).
        new_groups : {'error', 'sample', 'zero'}
            Groups that were not in the estimation sample: refuse, draw
            their effects from ``N(0, D)``, or put them at zero.
        """
        eta = self._model.linear_predictor(self._draw_rows(index), self._design(data))
        if not include_random:
            return np.asarray(eta)
        return np.asarray(eta + self._random_part(data, index, new_groups))

    @accepts_frames
    def posterior_epred(
        self,
        data: Optional[pd.DataFrame] = None,
        index: Optional[Any] = None,
        include_random: bool = True,
        new_groups: str = "error",
    ) -> np.ndarray:
        """Draws of the expected outcome (the probability for a logit, the
        rate for a count model), group effects included. The arguments are
        those of :meth:`posterior_linpred`. With ``obs_error=True`` the
        observation-level error is averaged out."""
        eta = self.posterior_linpred(
            data, index, include_random=include_random, new_groups=new_groups
        )
        return self._expected(eta, index)

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "mean",
        level: Optional[float] = None,
        include_random: bool = False,
        new_groups: str = "error",
    ) -> Union[np.ndarray, pd.DataFrame]:
        """Posterior of the expected outcome at the rows of ``data``.

        Parameters
        ----------
        data : DataFrame, optional
            New data; the estimation sample when omitted.
        what : {'mean', 'interval', 'linear', 'draws'}
            As in :meth:`BayesRegressResult.predict`.
        level : float, optional
            Mass of the interval for ``what='interval'``.
        include_random : bool, default False
            ``False``: the fixed part of the model, a group whose effects
            are zero. ``True``: add each row's group effects.
        new_groups : {'error', 'sample', 'zero'}
            As in :meth:`posterior_linpred`.
        """
        if what not in ("mean", "interval", "linear", "draws"):
            raise MethodIncompatibility(
                "what must be 'mean', 'interval', 'linear' or 'draws'; got "
                f"{what!r}."
            )
        eta = self.posterior_linpred(
            data, include_random=include_random, new_groups=new_groups
        )
        if what == "linear":
            return np.asarray(eta.mean(axis=0))
        mu = self._expected(eta, None)
        if what == "draws":
            return mu
        if what == "mean":
            return np.asarray(mu.mean(axis=0))
        level = self.level if level is None else level
        lo = (1.0 - level) / 2.0
        return pd.DataFrame(
            {
                "mean": mu.mean(axis=0),
                "lower": np.quantile(mu, lo, axis=0),
                "upper": np.quantile(mu, 1.0 - lo, axis=0),
            }
        )


def group_variance_table(
    running: _Running, labels: pd.Index, group: Any
) -> pd.DataFrame:
    mean, sd = running.moments()
    if not np.isfinite(mean).all():
        raise DataInsufficient("sp.bayes_mixed: an error variance is not finite.")
    return pd.DataFrame(
        {"sigma2": mean[:, 0], "sigma2_sd": sd[:, 0]},
        index=pd.Index(labels, name=group),
    )


__all__ = ["BayesMixedResult"]
