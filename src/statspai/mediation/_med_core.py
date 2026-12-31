"""Shared parts of the mediation estimators that take several mediators.

Used by :mod:`.linear_effects`, :mod:`.ipw_effects` and
:mod:`.robust_effects`: reading the columns, interaction blocks, weighted
least squares and logit fits, the censoring of weights inside a treatment
arm, the two kinds of inference (stacked estimating equations, and a
bootstrap that repeats every fit) and the result object.

The estimating-equation variance is written once. Each estimator supplies
``moments(theta)``, an ``n x k`` matrix of estimating functions that accepts
a complex ``theta``; the Jacobian is taken by complex steps, so it has no
truncation error.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.results import CausalResult
from ..exceptions import (
    AssumptionWarning,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
)

BoolOrList = Union[bool, Sequence[str]]
Mediators = Union[str, Sequence[Union[str, Sequence[str]]]]

#: failures of one bootstrap replication that are counted, not raised
FIT_ERRORS = (
    np.linalg.LinAlgError,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
    FloatingPointError,
    ValueError,
)


@dataclass
class MedData:
    """The complete rows of one mediation call, as arrays."""

    y: np.ndarray
    d: np.ndarray
    C: np.ndarray
    M: np.ndarray
    L: np.ndarray
    w: np.ndarray
    c_names: List[str]
    m_names: List[str]
    l_names: List[str]
    blocks: List[List[int]]
    cluster: Optional[np.ndarray]
    index: np.ndarray
    n_dropped: int = 0

    @property
    def n(self) -> int:
        return int(len(self.y))

    def take(self, rows: np.ndarray) -> "MedData":
        """The rows ``rows`` (with repeats), for the bootstrap."""
        return MedData(
            y=self.y[rows],
            d=self.d[rows],
            C=self.C[rows],
            M=self.M[rows],
            L=self.L[rows],
            w=self.w[rows] / self.w[rows].mean(),
            c_names=self.c_names,
            m_names=self.m_names,
            l_names=self.l_names,
            blocks=self.blocks,
            cluster=None,
            index=self.index[rows],
        )

    def mediators(self, upto: int) -> np.ndarray:
        """Columns of the first ``upto`` mediator blocks."""
        cols = [j for b in self.blocks[:upto] for j in b]
        return self.M[:, cols]


def as_blocks(mediators: Mediators, function: str) -> List[List[str]]:
    """``'m'`` / ``['m1', ['m2a', 'm2b']]`` as a list of column blocks."""
    if isinstance(mediators, str):
        mediators = [mediators]
    blocks = [[b] if isinstance(b, str) else list(b) for b in mediators]
    cols = [c for b in blocks for c in b]
    if not cols or any(not b for b in blocks):
        raise MethodIncompatibility(
            f"{function}: at least one mediator is needed.",
            recovery_hint="Pass mediators='m' or a list of columns.",
        )
    if len(set(cols)) != len(cols):
        raise MethodIncompatibility(
            f"{function}: a column appears twice among the mediators.",
            recovery_hint="List each mediator column once.",
        )
    return blocks


def read_data(
    data: pd.DataFrame,
    *,
    function: str,
    y: str,
    treat: str,
    mediators: Mediators,
    covariates: Optional[Sequence[str]],
    confounders: Optional[Sequence[str]] = None,
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    binary_treatment: bool = True,
) -> MedData:
    """Check the columns, drop incomplete rows, return arrays."""
    from ..core._validate import treatment_as_float

    blocks = as_blocks(mediators, function)
    m_cols = [c for b in blocks for c in b]
    c_cols = list(covariates or [])
    l_cols = [confounders] if isinstance(confounders, str) else list(confounders or [])
    check_columns(
        data,
        {
            "y": y,
            "treat": treat,
            "mediators": m_cols,
            "covariates": c_cols or None,
            "post_confounders": l_cols or None,
            "weights": weights,
            "cluster": cluster,
        },
        function=f"sp.{function}",
    )
    roles = [y, treat] + m_cols + c_cols + l_cols
    twice = sorted({c for c in roles if roles.count(c) > 1})
    if twice:
        raise MethodIncompatibility(
            f"{function}: {twice} is used in more than one role.",
            recovery_hint="A column is the outcome, the treatment, a mediator, "
            "a covariate or a post-treatment confounder, not two of these.",
        )
    cols = roles + [c for c in (weights, cluster) if c and c not in roles]
    used = data[cols]
    keep = used.notna().all(axis=1).to_numpy()
    dropped = int((~keep).sum())
    used = used.loc[keep]
    d = treatment_as_float(used[treat], function=f"sp.{function}")
    if binary_treatment and (not np.isin(d, (0.0, 1.0)).all() or len(np.unique(d)) < 2):
        raise MethodIncompatibility(
            f"{function}: treatment {treat!r} must be 0/1 with both values.",
            recovery_hint="Recode the treatment to 0/1; "
            "sp.mediate_linear(treat_values=) takes a continuous one.",
            diagnostics={"values": np.unique(d)[:10].tolist()},
        )

    def block(names: List[str]) -> np.ndarray:
        if not names:
            return np.zeros((len(used), 0))
        try:
            out: np.ndarray = used[names].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise MethodIncompatibility(
                f"{function}: {names} must be numeric.",
                recovery_hint="Encode text columns as indicators first "
                "(covariates= does it for you).",
            ) from exc
        if not np.isfinite(out).all():
            raise MethodIncompatibility(
                f"{function}: {names} contain infinite values.",
                recovery_hint="Drop or recode the infinite rows.",
            )
        return out

    w = np.ones(len(used))
    if weights:
        w = used[weights].to_numpy(dtype=float)
        if not np.isfinite(w).all() or (w < 0).any() or not (w > 0).any():
            raise MethodIncompatibility(
                f"{function}: weights must be finite and non-negative, not all zero.",
                recovery_hint="Fix or drop the rows with negative weights.",
            )
        w = w / w.mean()
    pos = {c: j for j, c in enumerate(m_cols)}
    return MedData(
        y=block([y])[:, 0],
        d=d,
        C=block(c_cols),
        M=block(m_cols),
        L=block(l_cols),
        w=w,
        c_names=c_cols,
        m_names=m_cols,
        l_names=l_cols,
        blocks=[[pos[c] for c in b] for b in blocks],
        cluster=pd.factorize(used[cluster])[0] if cluster else None,
        index=np.flatnonzero(keep),
        n_dropped=dropped,
    )


def pick(flag: BoolOrList, names: List[str], argument: str, function: str) -> List[int]:
    """Positions selected by ``True`` / ``False`` / a list of names."""
    if flag is None or flag is False:
        return []
    if flag is True:
        return list(range(len(names)))
    chosen = [flag] if isinstance(flag, str) else list(flag)
    unknown = [c for c in chosen if c not in names]
    if unknown:
        raise MethodIncompatibility(
            f"{function}: {argument} names {unknown}, which the call does not "
            "include as main effects.",
            recovery_hint=f"Use True for all of them, or a subset of {names}.",
            diagnostics={"unknown": unknown, "available": names},
        )
    return [names.index(c) for c in chosen]


def products(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """All products of the columns of ``a`` and ``b``, ``n x (p q)``."""
    a = a[:, None] if a.ndim == 1 else a
    out: np.ndarray = (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)
    return out


def check_rank(X: np.ndarray, what: str, function: str) -> None:
    """Refuse a rank-deficient design (columns scaled to unit length)."""
    scale = np.sqrt((X**2).sum(axis=0))
    if (scale == 0).any() or _matrix_rank(X / scale) < X.shape[1]:
        raise MethodIncompatibility(
            f"{function}: the design of the {what} is rank deficient.",
            recovery_hint="Drop collinear or constant covariates, mediators or "
            "interactions (for a set of category indicators, leave one out).",
            diagnostics={"model": what, "n_columns": int(X.shape[1])},
        )


def wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least-squares coefficients (one column of ``y`` or several)."""
    sw = np.sqrt(w)
    ys = y * sw if y.ndim == 1 else y * sw[:, None]
    coef: np.ndarray = _lstsq(X * sw[:, None], ys, rcond=None)[0]
    return coef


def logit_fit(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, function: str = "mediation"
) -> np.ndarray:
    """Weighted logit coefficients for a 0/1 (or fractional) ``y``."""
    check_rank(X, "logit model", function)
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        p = expit(X @ beta)
        H = (X * (w * p * (1.0 - p))[:, None]).T @ X
        try:
            step = np.linalg.solve(H, X.T @ (w * (y - p)))
        except np.linalg.LinAlgError as exc:
            raise ConvergenceFailure(
                f"{function}: a logit model is not identified: the "
                "regressors predict its outcome perfectly.",
                recovery_hint="Drop the covariate that separates the arms.",
            ) from exc
        beta = beta + step
        if np.max(np.abs(step)) < 1e-11 * (1.0 + np.max(np.abs(beta))):
            return beta
    raise ConvergenceFailure(
        f"{function}: a logit model did not converge in 100 Newton steps.",
        recovery_hint="Check for perfect prediction of the treatment or the "
        "mediator by the covariates, or rescale the covariates.",
    )


def expit(z: Any) -> Any:
    """Logistic function; accepts complex input for complex-step derivatives."""
    if np.iscomplexobj(z):
        return 1.0 / (1.0 + np.exp(-z))
    from scipy.special import expit as _expit

    return _expit(z)


def check_censor(
    censor: Optional[Tuple[float, float]], quantile: str, function: str
) -> Optional[Tuple[float, float]]:
    if quantile not in ("centile", "linear"):
        raise MethodIncompatibility(
            f"{function}: censor_quantile must be 'centile' or 'linear', got "
            f"{quantile!r}.",
            recovery_hint="'centile' is Stata's centile, 'linear' R's quantile().",
        )
    if censor is None:
        return None
    try:
        lo, hi = (float(v) for v in censor)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{function}: censor must be a pair such as (0.01, 0.99), or None."
        ) from exc
    if not 0.0 <= lo < hi <= 1.0:
        raise MethodIncompatibility(
            f"{function}: censor must satisfy 0 <= low < high <= 1, got "
            f"{(lo, hi)}.",
            recovery_hint="Give proportions, not percentages: (0.01, 0.99).",
        )
    return lo, hi


def censor_weights(
    v: np.ndarray,
    rows: np.ndarray,
    limits: Optional[Tuple[float, float]],
    quantile: str,
) -> np.ndarray:
    """Pull the weights of ``rows`` back to their own two quantiles."""
    if limits is None:
        return v
    sub = v[rows]
    if not sub.size:
        return v
    method: Any = "weibull" if quantile == "centile" else "linear"
    lo, hi = np.quantile(sub, limits, method=method)
    out = v.copy()
    out[rows] = np.clip(sub, lo, hi)
    return out


def wmean(v: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(v * w) / np.sum(w))


# ----------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------


def stacked_influence(
    theta: np.ndarray, moments: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Influence functions of the solution of ``mean(moments(theta)) = 0``.

    Row ``i`` is ``A^-1 psi_i`` with ``A = -d mean(psi) / d theta``.
    """
    psi = moments(theta)
    k = theta.size
    A = np.empty((k, k))
    h = 1e-30
    for j in range(k):
        z = theta.astype(complex)
        z[j] += 1j * h
        A[:, j] = -moments(z).imag.mean(axis=0) / h
    try:
        out: np.ndarray = np.linalg.solve(A, psi.T).T
    except np.linalg.LinAlgError as exc:
        raise ConvergenceFailure(
            "mediation: the stacked estimating equations are singular.",
            recovery_hint="Drop collinear covariates or use " "inference='bootstrap'.",
        ) from exc
    return out


def influence_cov(phi: np.ndarray, cluster: Optional[np.ndarray]) -> np.ndarray:
    """``sum phi phi' / n^2``, or over cluster sums with ``G / (G - 1)``."""
    n = len(phi)
    if cluster is None:
        out: np.ndarray = phi.T @ phi / n**2
        return out
    G = int(cluster.max()) + 1
    if G < 2:
        raise DataInsufficient(
            "mediation: clustered standard errors need two clusters or more.",
            recovery_hint="Drop cluster=, or use a finer cluster.",
        )
    S = np.zeros((G, phi.shape[1]))
    np.add.at(S, cluster, phi)
    out = S.T @ S / n**2 * G / (G - 1.0)
    return out


def bootstrap_draws(
    md: MedData,
    estimate: Callable[[MedData], Dict[str, float]],
    names: List[str],
    *,
    n_boot: int,
    seed: Optional[int],
    function: str,
) -> Tuple[np.ndarray, int]:
    """``estimate`` on ``n_boot`` resamples of rows (of whole clusters)."""
    rng = np.random.default_rng(seed)
    n = md.n
    members: List[np.ndarray] = []
    if md.cluster is not None:
        members = [np.flatnonzero(md.cluster == g) for g in range(md.cluster.max() + 1)]
    draws = np.full((int(n_boot), len(names)), np.nan)
    first: Optional[str] = None
    for b in range(int(n_boot)):
        if members:
            pickg = rng.integers(0, len(members), len(members))
            rows = np.concatenate([members[g] for g in pickg])
        else:
            rows = rng.integers(0, n, n)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = estimate(md.take(rows))
            draws[b] = [est[k] for k in names]
        except FIT_ERRORS as exc:
            first = first or f"{type(exc).__name__}: {exc}"
    ok = np.isfinite(draws).all(axis=1)
    failed = int((~ok).sum())
    if ok.sum() < max(2, int(n_boot) // 2):
        raise ConvergenceFailure(
            f"{function}: only {int(ok.sum())} of {n_boot} bootstrap "
            f"replications could be fitted. First failure: {first}",
            recovery_hint="Check for a nearly constant mediator or a separated "
            "logit, or raise n_boot.",
            diagnostics={"n_boot": int(n_boot), "n_failed": failed},
        )
    if failed:
        warnings.warn(
            AssumptionWarning(
                f"{function}: {failed} of {n_boot} bootstrap replications could "
                f"not be fitted and were dropped. First failure: {first}",
                diagnostics={"n_failed": failed},
            ),
            stacklevel=3,
        )
    return draws[ok], failed


def effect_table(
    names: List[str],
    est: np.ndarray,
    alpha: float,
    *,
    cov: Optional[np.ndarray] = None,
    draws: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Estimate, SE, p-value and interval per effect.

    From a covariance: normal intervals. From bootstrap draws: the SD of the
    draws, percentile intervals, and the sign p-value ``sp.mediate`` uses.
    Neither: the inference columns are missing.
    """
    rows = []
    z = float(stats.norm.ppf(1 - alpha / 2))
    for j, name in enumerate(names):
        e = float(est[j])
        se = lo = hi = p = float("nan")
        if cov is not None:
            se = float(np.sqrt(max(cov[j, j], 0.0)))
            lo, hi = e - z * se, e + z * se
            p = float(2 * stats.norm.sf(abs(e / se))) if se > 0 else float("nan")
        elif draws is not None and len(draws) >= 2:
            x = draws[:, j]
            se = float(np.std(x, ddof=1))
            lo, hi = (float(v) for v in np.quantile(x, [alpha / 2, 1 - alpha / 2]))
            side = np.mean(x <= 0) if np.mean(x) >= 0 else np.mean(x >= 0)
            p = float(np.clip(2 * side, 1.0 / len(x), 1.0))
        rows.append(
            {
                "effect": name,
                "estimate": e,
                "se": se,
                "pvalue": p,
                "ci_lower": lo,
                "ci_upper": hi,
            }
        )
    return pd.DataFrame(rows)


def make_result(
    detail: pd.DataFrame,
    headline: str,
    *,
    method: str,
    estimand: str,
    alpha: float,
    n_obs: int,
    model_info: Dict[str, Any],
    citation_key: str,
) -> CausalResult:
    row = detail.set_index("effect").loc[headline]
    info = dict(model_info)
    info["effects"] = {
        str(k): float(v) for k, v in zip(detail["effect"], detail["estimate"])
    }
    return CausalResult(
        method=method,
        estimand=estimand,
        estimate=float(row["estimate"]),
        se=float(row["se"]),
        pvalue=float(row["pvalue"]),
        ci=(float(row["ci_lower"]), float(row["ci_upper"])),
        alpha=alpha,
        n_obs=n_obs,
        detail=detail,
        model_info=info,
        _citation_key=citation_key,
    )


def provenance(
    result: CausalResult, data: pd.DataFrame, function: str, params: Dict[str, Any]
) -> CausalResult:
    """Attach the call to the result (a failure here is not a fit failure)."""
    from ..output._lineage import attach_provenance

    attach_provenance(
        result, function=f"sp.{function}", params=params, data=data, overwrite=False
    )
    return result


def check_choice(
    value: str, allowed: Sequence[str], argument: str, function: str
) -> str:
    v = str(value).lower()
    if v not in allowed:
        raise MethodIncompatibility(
            f"{function}: {argument} must be one of {tuple(allowed)}, got {value!r}.",
            recovery_hint=f"Pick one of {', '.join(allowed)}.",
            diagnostics={argument: value},
        )
    return v


def refuse_unused(function: str, reason: str, given: Dict[str, bool]) -> None:
    """Stop when an option was set that this estimate would not read."""
    names = [k for k, is_set in given.items() if is_set]
    if names:
        raise MethodIncompatibility(
            f"{function}: {', '.join(names)} would not be used {reason}.",
            recovery_hint=f"Drop {', '.join(names)}; the estimate is the same.",
            diagnostics={"unused": names},
        )


def path_names(K: int) -> List[str]:
    """Names of the ``K + 1`` path-specific effects plus the total."""
    return ["direct"] + [f"via_M{j}" for j in range(K, 0, -1)] + ["total"]


def paths_from_natural(nde: Sequence[Any], nie1: Any) -> List[Any]:
    """Path-specific effects from the natural effects of ``{M1..Mk}``.

    ``nde[k - 1]`` is the natural direct effect with the first ``k`` mediators
    as the mediator set; ``nie1`` the natural indirect effect of ``M1``.
    """
    K = len(nde)
    out = [nde[K - 1]]
    for k in range(K, 1, -1):
        out.append(nde[k - 2] - nde[k - 1])
    out.append(nie1)
    out.append(nde[0] + nie1)
    return out
