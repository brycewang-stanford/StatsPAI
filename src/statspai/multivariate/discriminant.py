"""Discriminant analysis and classification (Stata ``discrim``).

:func:`discrim` classifies the rows into the groups of a categorical
variable from continuous predictors. One entry point, four rules:

- ``'lda'``: linear discriminant analysis (Stata ``discrim lda``, R
  ``MASS::lda``), with the canonical discriminant functions of Stata's
  ``estat loadings``.
- ``'qda'``: quadratic discriminant analysis (``discrim qda``,
  ``MASS::qda``).
- ``'naive_bayes'``: Gaussian naive Bayes (R ``e1071::naiveBayes``).
- ``'knn'``: k-nearest-neighbour discrimination (``discrim knn``).
"""

from __future__ import annotations

import warnings
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility, NumericalInstability

__all__ = ["discrim", "DiscrimResult"]

_METHODS = ("lda", "qda", "naive_bayes", "knn")
_TIES = ("missing", "first", "nearest")
_VARIANCES = ("unbiased", "ml")


class DiscrimResult(ResultProtocolMixin):
    """Outcome of :func:`discrim`.

    Attributes
    ----------
    method : str
    groups : list
        Group labels in sorted order (the column order of every table).
    priors : pandas.Series
    counts : pandas.Series
    means : pandas.DataFrame
        Group means, groups in rows.
    covariance : pandas.DataFrame or None
        LDA: the pooled within-group covariance matrix.
    group_covariances : dict or None
        QDA: each group's covariance matrix.
    group_sd : pandas.DataFrame or None
        Naive Bayes: each group's standard deviation of each variable.
    loadings : pandas.DataFrame or None
        LDA: unstandardised canonical discriminant function coefficients
        with a ``_cons`` row (Stata ``estat loadings, unstandardized``).
    canonical : pandas.DataFrame or None
        LDA: eigenvalue, proportion, cumulative proportion and canonical
        correlation of each discriminant function.
    posterior : pandas.DataFrame
        Resubstitution posterior probabilities of the estimation sample.
    predicted : pandas.Series
        Resubstitution classification (missing for an unresolved tie of
        the k-NN rule with ``ties='missing'``).
    confusion : pandas.DataFrame
        True group in rows, classified group in columns.
    error_rate : float
        Share of the classified rows put in the wrong group.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"g": np.repeat([1, 2], 50)})
    >>> df["x"] = rng.normal(size=100) + 2 * (df["g"] == 2)
    >>> res = sp.discrim(df, "g", ["x"])
    >>> res.posterior.shape
    (100, 2)
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("hastie2009elements",)

    def __init__(self, **kw: Any) -> None:
        self.method: str = kw["method"]
        self.y_name: str = kw["y_name"]
        self.variables: List[str] = kw["variables"]
        self.groups: List[Any] = kw["groups"]
        self.priors: pd.Series = kw["priors"]
        self.counts: pd.Series = kw["counts"]
        self.means: pd.DataFrame = kw["means"]
        self.covariance: Optional[pd.DataFrame] = kw.get("covariance")
        self.group_covariances: Optional[Dict[Any, pd.DataFrame]] = kw.get(
            "group_covariances"
        )
        self.group_sd: Optional[pd.DataFrame] = kw.get("group_sd")
        self.loadings: Optional[pd.DataFrame] = kw.get("loadings")
        self.canonical: Optional[pd.DataFrame] = kw.get("canonical")
        self.k: Optional[int] = kw.get("k")
        self.ties: str = kw["ties"]
        self.variance: str = kw["variance"]
        self.n_obs = int(self.counts.sum())
        self._x: np.ndarray = kw["x"]
        self._codes: np.ndarray = kw["codes"]
        self._index: pd.Index = kw["index"]
        post, pred = self._classify(self._x, exclude_self=False)
        self.posterior = pd.DataFrame(post, index=self._index, columns=self.groups)
        self.predicted = self._labels(pred, self._index)
        truth = pd.Series(
            pd.Categorical.from_codes(self._codes, categories=self.groups),
            index=self._index,
        )
        self.confusion = _confusion(truth, self.predicted, self.groups)
        ok = self.predicted.notna()
        self.error_rate = float((self.predicted[ok] != truth[ok]).mean())

    # ------------------------------------------------------------------
    def _labels(self, pred: np.ndarray, index: pd.Index) -> pd.Series:
        values = [self.groups[int(p)] if p >= 0 else None for p in pred]
        return pd.Series(
            pd.Categorical(values, categories=self.groups), index=index, name="class"
        )

    def _scores(self, x: np.ndarray, exclude_self: bool) -> np.ndarray:
        """Log posterior up to a constant per row (LDA / QDA / NB)."""
        if exclude_self:
            out = np.empty((x.shape[0], len(self.groups)))
            for i in range(x.shape[0]):
                keep = np.ones(x.shape[0], dtype=bool)
                keep[i] = False
                fit = _fit_gaussian(
                    self.method,
                    self._x[keep],
                    self._codes[keep],
                    len(self.groups),
                    self.priors.to_numpy(),
                    self.variance,
                )
                out[i] = _log_scores(self.method, fit, x[i : i + 1])[0]
            return out
        fit = _fit_gaussian(
            self.method,
            self._x,
            self._codes,
            len(self.groups),
            self.priors.to_numpy(),
            self.variance,
        )
        return _log_scores(self.method, fit, x)

    def _classify(
        self, x: np.ndarray, exclude_self: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.method == "knn":
            return _knn(
                self._x,
                self._codes,
                x,
                int(self.k or 1),
                self.priors.to_numpy(),
                self.counts.to_numpy(dtype=float),
                self.ties,
                exclude_self,
            )
        s = self._scores(x, exclude_self)
        s = s - s.max(axis=1, keepdims=True)
        post = np.exp(s)
        post /= post.sum(axis=1, keepdims=True)
        return post, post.argmax(axis=1)

    def predict(
        self, data: pd.DataFrame, type: str = "class"
    ) -> Union[pd.Series, pd.DataFrame]:
        """Classify new rows: ``type='class'`` (groups) or
        ``type='posterior'`` (probabilities, one column per group). Rows
        with a missing predictor are dropped."""
        if type not in ("class", "posterior"):
            raise MethodIncompatibility(
                f"DiscrimResult.predict: unknown type {type!r}.",
                recovery_hint="Use type='class' or type='posterior'.",
            )
        frame = _predictors(data, self.variables, "DiscrimResult.predict")
        post, pred = self._classify(frame.to_numpy(dtype=float), exclude_self=False)
        _warn_ties(pred, "DiscrimResult.predict")
        if type == "posterior":
            return pd.DataFrame(post, index=frame.index, columns=self.groups)
        return self._labels(pred, frame.index)

    def loo(self) -> pd.DataFrame:
        """Leave-one-out classification of the estimation sample (Stata
        ``predict, looclass``; R ``lda(..., CV = TRUE)``): each row is
        classified by the rule fitted without it. Columns: the posterior
        probability of each group and ``class``. The priors are not
        estimated again."""
        post, pred = self._classify(self._x, exclude_self=True)
        _warn_ties(pred, "DiscrimResult.loo")
        out = pd.DataFrame(post, index=self._index, columns=self.groups)
        out["class"] = self._labels(pred, self._index)
        return out

    def summary(self) -> str:
        lines = [
            f"Discriminant analysis: {self.method}"
            + (f" (k = {self.k})" if self.method == "knn" else ""),
            f"Number of obs = {self.n_obs:,}    groups = {len(self.groups)}    "
            f"resubstitution error rate = {self.error_rate:.4f}",
            "",
            "Priors and group means",
            self.means.assign(prior=self.priors, n=self.counts).to_string(
                float_format=lambda v: f"{v:.4f}"
            ),
        ]
        if self.canonical is not None and self.loadings is not None:
            lines += [
                "",
                "Canonical discriminant functions",
                self.canonical.to_string(float_format=lambda v: f"{v:.4f}"),
                "",
                self.loadings.to_string(float_format=lambda v: f"{v:.6f}"),
            ]
        lines += ["", "Resubstitution classification", self.confusion.to_string()]
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "method": self.method,
            "groups": [str(g) for g in self.groups],
            "n_obs": self.n_obs,
            "priors": {str(k): float(v) for k, v in self.priors.items()},
            "means": self.means.to_dict(orient="index"),
            "error_rate": self.error_rate,
            "confusion": self.confusion.to_dict(orient="index"),
        }
        if self.loadings is not None and self.canonical is not None:
            out["loadings"] = self.loadings.to_dict()
            out["canonical"] = self.canonical.to_dict(orient="index")
        if self.k is not None:
            out["k"] = self.k
        return out

    def __repr__(self) -> str:
        return self.summary()


# ----------------------------------------------------------------------
def _predictors(data: pd.DataFrame, names: Sequence[str], who: str) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{who}: data must be a pandas DataFrame.",
            recovery_hint="Pass the predictors as columns of a DataFrame.",
        )
    missing = [v for v in names if v not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"{who}: {missing} are not columns of the data.",
            recovery_hint="Check the predictor names.",
        )
    frame = data[list(names)].apply(pd.to_numeric, errors="coerce").dropna()
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise MethodIncompatibility(
            f"{who}: the predictors hold infinite values.",
            recovery_hint="Set them to missing or drop those rows.",
        )
    return frame


def _confusion(truth: pd.Series, pred: pd.Series, groups: List[Any]) -> pd.DataFrame:
    table = pd.crosstab(
        pd.Categorical(truth, categories=groups),
        pd.Categorical(pred, categories=groups),
        dropna=False,
    )
    table = table.reindex(index=groups, columns=groups, fill_value=0)
    table.index.name, table.columns.name = "true", "classified"
    return table


def _warn_ties(pred: np.ndarray, who: str) -> None:
    unresolved = int((pred < 0).sum())
    if unresolved:
        warnings.warn(
            f"{who}: {unresolved} rows are tied between groups and left "
            "unclassified (ties='missing', Stata's default).",
            UserWarning,
            stacklevel=3,
        )


def _fit_gaussian(
    method: str,
    x: np.ndarray,
    codes: np.ndarray,
    n_groups: int,
    priors: np.ndarray,
    variance: str,
) -> Dict[str, Any]:
    n, p = x.shape
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    if (counts < 1).any():
        raise DataInsufficient(
            "sp.discrim: a group has no observations left in the fit.",
            recovery_hint="Check the group variable.",
        )
    means = np.vstack([x[codes == g].mean(axis=0) for g in range(n_groups)])
    centred = x - means[codes]
    fit: Dict[str, Any] = {"means": means, "log_priors": np.log(priors)}
    if method == "lda":
        denom = n - n_groups if variance == "unbiased" else n
        if denom <= 0:
            raise DataInsufficient(
                f"sp.discrim: {n} observations for {n_groups} groups; the pooled "
                "covariance needs more observations than groups.",
                recovery_hint="Add observations or merge groups.",
            )
        fit["cov"] = centred.T @ centred / denom
        _require_pd(fit["cov"], "the pooled covariance matrix")
    elif method == "qda":
        covs = []
        for g in range(n_groups):
            c = centred[codes == g]
            denom = counts[g] - 1 if variance == "unbiased" else counts[g]
            if denom < p:
                raise DataInsufficient(
                    f"sp.discrim: group {g + 1} has {int(counts[g])} observations "
                    f"for {p} predictors; QDA needs more than p per group.",
                    recovery_hint="Use method='lda' or fewer predictors.",
                )
            cov = c.T @ c / denom
            _require_pd(cov, f"the covariance matrix of group {g + 1}")
            covs.append(cov)
        fit["covs"] = covs
    else:  # naive Bayes
        ddof = 1 if variance == "unbiased" else 0
        sd = np.vstack(
            [
                (
                    x[codes == g].std(axis=0, ddof=ddof)
                    if counts[g] > ddof
                    else np.zeros(p)
                )
                for g in range(n_groups)
            ]
        )
        if (sd <= 0).any():
            raise NumericalInstability(
                "sp.discrim: a predictor does not vary within a group (or the "
                "group has one row), so its normal density is degenerate.",
                recovery_hint="Drop that predictor or merge small groups.",
            )
        fit["sd"] = sd
    return fit


def _require_pd(matrix: np.ndarray, what: str) -> None:
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as err:
        raise NumericalInstability(
            f"sp.discrim: {what} is singular (collinear predictors).",
            recovery_hint="Drop collinear predictors.",
        ) from err


def _log_scores(method: str, fit: Dict[str, Any], x: np.ndarray) -> np.ndarray:
    means, logp = fit["means"], fit["log_priors"]
    if method == "lda":
        inv = np.linalg.inv(fit["cov"])
        lin = x @ inv @ means.T
        const = -0.5 * np.einsum("gi,ij,gj->g", means, inv, means)
        return np.asarray(lin + const + logp)
    if method == "qda":
        out = np.empty((x.shape[0], means.shape[0]))
        for g, cov in enumerate(fit["covs"]):
            chol = np.linalg.cholesky(cov)
            z = np.linalg.solve(chol, (x - means[g]).T)
            logdet = 2.0 * np.log(np.diag(chol)).sum()
            out[:, g] = logp[g] - 0.5 * logdet - 0.5 * (z**2).sum(axis=0)
        return out
    sd = fit["sd"]
    z = (x[:, None, :] - means[None, :, :]) / sd[None, :, :]
    return np.asarray(logp - np.log(sd).sum(axis=1) - 0.5 * (z**2).sum(axis=2))


def _canonical(
    x: np.ndarray, codes: np.ndarray, n_groups: int, names: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Canonical discriminant functions: eigenvectors of W^-1 B (within and
    between SSCP), scaled to unit pooled within-group variance."""
    n, p = x.shape
    means = np.vstack([x[codes == g].mean(axis=0) for g in range(n_groups)])
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    grand = x.mean(axis=0)
    centred = x - means[codes]
    within = centred.T @ centred
    dev = means - grand
    between = (dev * counts[:, None]).T @ dev
    chol = np.linalg.cholesky(within)
    m = np.linalg.solve(chol, np.linalg.solve(chol, between).T)
    values, u = np.linalg.eigh((m + m.T) / 2.0)
    order = np.argsort(values)[::-1]
    r = min(n_groups - 1, p)
    values, u = values[order][:r], u[:, order][:, :r]
    v = np.linalg.solve(chol.T, u) * np.sqrt(n - n_groups)
    # sign: Stata reports each function with a negative last coefficient
    v = v * np.where(v[-1] > 0, -1.0, 1.0)
    labels = [f"function{j + 1}" for j in range(r)]
    load = pd.DataFrame(
        np.vstack([v, -grand @ v]), index=names + ["_cons"], columns=labels
    )
    values = np.clip(values, 0.0, None)
    canon = pd.DataFrame(
        {
            "eigenvalue": values,
            "proportion": values / values.sum() if values.sum() > 0 else np.nan,
            "cumulative": (
                np.cumsum(values) / values.sum() if values.sum() > 0 else np.nan
            ),
            "canon_corr": np.sqrt(values / (1.0 + values)),
        },
        index=labels,
    )
    return load, canon


def _knn(
    train: np.ndarray,
    codes: np.ndarray,
    x: np.ndarray,
    k: int,
    priors: np.ndarray,
    counts: np.ndarray,
    ties: str,
    exclude_self: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    n_groups = priors.size
    post = np.empty((x.shape[0], n_groups))
    pred = np.empty(x.shape[0], dtype=int)
    if exclude_self:
        k = min(k, train.shape[0] - 1)
    for i in range(x.shape[0]):
        d = np.sqrt(((train - x[i]) ** 2).sum(axis=1))
        size = counts
        if exclude_self:
            d[i] = np.inf
            # the row's own group has one member fewer (Stata looclass); the
            # priors stay those of the full sample, as for LDA and QDA
            size = counts - (np.arange(n_groups) == codes[i])
        kth = np.partition(d, k - 1)[k - 1]
        near = d <= kth  # ties at the k-th distance are all kept (Stata)
        votes = np.bincount(codes[near], minlength=n_groups).astype(float)
        w = priors * votes / np.maximum(size, 1.0)
        post[i] = w / w.sum()
        top = np.flatnonzero(post[i] >= post[i].max() * (1 - 1e-12))
        if top.size == 1 or ties == "first":
            pred[i] = top[0]
        elif ties == "nearest":
            dmin = d[near & np.isin(codes, top)].min()
            closest = np.unique(codes[(d == dmin) & np.isin(codes, top)])
            pred[i] = closest[0] if closest.size == 1 else -1
        else:
            pred[i] = -1
    return post, pred


def discrim(
    data: pd.DataFrame,
    y: str,
    x: Sequence[str],
    method: str = "lda",
    *,
    priors: Union[str, Mapping[Any, float], Sequence[float]] = "proportional",
    k: Optional[int] = None,
    ties: str = "missing",
    variance: str = "unbiased",
) -> DiscrimResult:
    """Discriminant analysis: LDA, QDA, Gaussian naive Bayes and k-nearest
    neighbours (Stata ``discrim``, R ``MASS::lda`` / ``qda``,
    ``e1071::naiveBayes``).

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing group or predictor are dropped.
    y : str
        Group variable (any labels; groups are ordered by sorting them).
    x : list of str
        Continuous predictors.
    method : {'lda', 'qda', 'naive_bayes', 'knn'}, default 'lda'
    priors : 'proportional', 'equal', dict or sequence, default 'proportional'
        Prior probabilities of the groups: the group shares (R's default,
        Stata ``priors(proportional)``), equal (Stata's default
        ``priors(equal)``), or given per group (a dict keyed by group, or
        values in sorted group order) summing to one.
    k : int, optional
        Number of neighbours for ``method='knn'`` (required there).
    ties : {'missing', 'first', 'nearest'}, default 'missing'
        k-NN only, as Stata's ``predict, ties()``: a row whose posterior is
        tied between groups is left unclassified (with a warning), put in
        the first tied group, or put in the group of its closest tied
        neighbour (unclassified if that is tied too).
    variance : {'unbiased', 'ml'}, default 'unbiased'
        Denominators of the covariance matrices: ``n - G`` for the pooled
        (LDA) and ``n_g - 1`` for each group (QDA, naive Bayes), as Stata,
        R and scikit-learn up to 1.8; ``'ml'`` uses ``n`` and ``n_g``
        (scikit-learn 1.9's LDA / QDA and ``GaussianNB``, which also adds a
        tiny variance smoothing).

    Returns
    -------
    DiscrimResult
        ``means``, ``priors``, ``covariance`` (LDA), ``group_covariances``
        (QDA), ``group_sd`` (naive Bayes), ``loadings`` and ``canonical``
        (LDA), ``posterior``, ``predicted``, ``confusion``, ``error_rate``,
        ``predict(data, type=)``, ``loo()``.

    Notes
    -----
    LDA and QDA classify by the largest posterior probability under normal
    groups with a common (LDA) or group-specific (QDA) covariance matrix;
    naive Bayes takes the predictors as independent normals within a group.
    The k-NN posterior of group ``g`` is proportional to ``q_g k_g / n_g``
    (``k_g`` of the nearest neighbours in group ``g``, prior ``q_g``, group
    size ``n_g``); all rows tied at the k-th distance count as neighbours,
    and the row itself is one of its own neighbours in the resubstitution
    table (as Stata). Distances are Euclidean on the predictors as given.

    The canonical discriminant functions are defined up to sign; each is
    reported with a negative coefficient on the last predictor, which is
    what Stata prints. R's ``lda`` ``scaling`` is the same matrix up to the
    sign of each column.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> g = np.repeat(["a", "b", "c"], 40)
    >>> X = rng.normal(size=(120, 2)) + np.repeat([[0, 0], [2, 0], [0, 2]], 40, axis=0)
    >>> df = pd.DataFrame({"g": g, "x1": X[:, 0], "x2": X[:, 1]})
    >>> res = sp.discrim(df, "g", ["x1", "x2"], method="lda")
    >>> res.loadings.shape
    (3, 2)
    >>> bool(np.allclose(res.posterior.sum(axis=1), 1))
    True
    >>> knn = sp.discrim(df, "g", ["x1", "x2"], method="knn", k=5, ties="nearest")
    >>> knn.confusion.shape
    (3, 3)
    """
    if method not in _METHODS:
        raise MethodIncompatibility(
            f"sp.discrim: unknown method {method!r}.",
            recovery_hint=f"Use one of {list(_METHODS)}.",
        )
    if ties not in _TIES:
        raise MethodIncompatibility(
            f"sp.discrim: unknown ties rule {ties!r}.",
            recovery_hint=f"Use one of {list(_TIES)}.",
        )
    if variance not in _VARIANCES:
        raise MethodIncompatibility(
            f"sp.discrim: unknown variance {variance!r}.",
            recovery_hint="Use variance='unbiased' or variance='ml'.",
        )
    if isinstance(x, str):
        x = [x]
    names = [str(v) for v in x]
    if not names:
        raise MethodIncompatibility(
            "sp.discrim: give at least one predictor in x.",
            recovery_hint="x=['x1', 'x2'].",
        )
    if not isinstance(data, pd.DataFrame) or y not in data.columns:
        raise MethodIncompatibility(
            f"sp.discrim: y={y!r} is not a column of the data.",
            recovery_hint="Name the group variable.",
        )
    if method == "knn":
        if k is None or isinstance(k, bool) or int(k) != k or k < 1:
            raise MethodIncompatibility(
                f"sp.discrim: method='knn' needs a positive whole k, got {k!r}.",
                recovery_hint="Pass the number of neighbours, e.g. k=5.",
            )
    elif k is not None:
        raise MethodIncompatibility(
            f"sp.discrim: k= applies to method='knn' only, not {method!r}.",
            recovery_hint="Drop k or use method='knn'.",
        )
    # by position: index labels may repeat
    labels = data.index
    data = data.reset_index(drop=True)
    frame = _predictors(data, names, "sp.discrim")
    group = data.loc[frame.index, y]
    frame = frame[group.notna()]
    group = group[group.notna()]
    frame.index = group.index = labels[frame.index]
    codes, uniques = pd.factorize(group, sort=True)
    groups = list(uniques)
    n_groups = len(groups)
    if n_groups < 2:
        raise DataInsufficient(
            f"sp.discrim: {y!r} has {n_groups} group(s); discrimination needs two.",
            recovery_hint="Check the group variable.",
        )
    counts = pd.Series(np.bincount(codes, minlength=n_groups), index=groups, name="n")
    if method == "knn" and int(k) > len(frame):  # type: ignore[arg-type]
        raise DataInsufficient(
            f"sp.discrim: k={k} exceeds the {len(frame)} complete rows.",
            recovery_hint="Use a smaller k.",
        )
    prior = _priors(priors, groups, counts)
    xm = frame.to_numpy(dtype=float)
    means = pd.DataFrame(
        np.vstack([xm[codes == g].mean(axis=0) for g in range(n_groups)]),
        index=groups,
        columns=names,
    )
    extra: Dict[str, Any] = {}
    if method in ("lda", "qda", "naive_bayes"):
        fit = _fit_gaussian(method, xm, codes, n_groups, prior.to_numpy(), variance)
        if method == "lda":
            extra["covariance"] = pd.DataFrame(fit["cov"], index=names, columns=names)
            extra["loadings"], extra["canonical"] = _canonical(
                xm, codes, n_groups, names
            )
        elif method == "qda":
            extra["group_covariances"] = {
                g: pd.DataFrame(c, index=names, columns=names)
                for g, c in zip(groups, fit["covs"])
            }
        else:
            extra["group_sd"] = pd.DataFrame(fit["sd"], index=groups, columns=names)
    result = DiscrimResult(
        method=method,
        y_name=y,
        variables=names,
        groups=groups,
        priors=prior,
        counts=counts,
        means=means,
        k=int(k) if k is not None else None,
        ties=ties,
        variance=variance,
        x=xm,
        codes=codes,
        index=frame.index,
        **extra,
    )
    _warn_ties(np.where(result.predicted.isna().to_numpy(), -1, 0), "sp.discrim")
    return result


def _priors(priors: Any, groups: List[Any], counts: pd.Series) -> pd.Series:
    if isinstance(priors, str):
        if priors == "proportional":
            return (counts / counts.sum()).rename("prior").astype(float)
        if priors == "equal":
            return pd.Series(1.0 / len(groups), index=groups, name="prior")
        raise MethodIncompatibility(
            f"sp.discrim: unknown priors {priors!r}.",
            recovery_hint="Use 'proportional', 'equal', a dict or a sequence.",
        )
    if isinstance(priors, Mapping):
        missing = [g for g in groups if g not in priors]
        if missing:
            raise MethodIncompatibility(
                f"sp.discrim: priors has no value for groups {missing}.",
                recovery_hint="Give a prior for every group.",
            )
        values = np.array([float(priors[g]) for g in groups])
    else:
        values = np.asarray(list(priors), dtype=float)
        if values.size != len(groups):
            raise MethodIncompatibility(
                f"sp.discrim: {values.size} priors for {len(groups)} groups.",
                recovery_hint="Give one prior per group, in sorted group order.",
            )
    if (values <= 0).any() or abs(values.sum() - 1.0) > 1e-8:
        raise MethodIncompatibility(
            "sp.discrim: priors must be positive and sum to one, got "
            f"{values.tolist()}.",
            recovery_hint="Normalise the prior probabilities.",
        )
    return pd.Series(values, index=groups, name="prior")
