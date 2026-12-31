"""
Invariant Causal Prediction (ICP).

The identifying principle: if S is the true set of direct causes of Y,
then the *conditional distribution* P(Y | X_S) is invariant across
environments (interventional settings) that do not directly intervene
on Y. ICP exploits this by testing, for every candidate subset S, the
null hypothesis of invariance; the intersection of subsets accepted by
the test is a conservative estimate of the parents of Y.

Reference
---------
Peters, J., Buehlmann, P., & Meinshausen, N. (2016).
"Causal inference using invariant prediction: identification and
confidence intervals." *JRSS-B* 78(5): 947-1012.

Heinze-Deml, C., Peters, J., & Meinshausen, N. (2018).
"Invariant Causal Prediction for Nonlinear Models." *Journal of
Causal Inference* 6(2).

Notes
-----
This implementation performs a **level-alpha** subset search. The
invariance of a subset is tested on the residuals of the pooled
regression. The linear method tests equal means and equal variances across
environments, in one of two versions (``test=``): a one-way analysis of
variance with Levene's test, the default, and the environment-against-
the-rest t and F tests of Peters et al.'s approximate method, which is
what R ``InvariantCausalPrediction::ICP(test = "normal")`` computes. The
nonlinear method is the invariant residual distribution test of Heinze-Deml
et al. with a generalized additive model, in :mod:`._icp_nonlinear`. For
large p, pass ``max_subset_size`` < p to keep runtime tractable.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Literal

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv


@dataclass
class ICPResult(ResultProtocolMixin):
    """Result of an Invariant Causal Prediction run (:func:`icp`).

    Attributes
    ----------
    parents : set of str
        Provably-causal parents of ``Y`` -- the intersection of every
        subset accepted by the invariance test. Empty when no informative
        subset is accepted (the conservative answer).
    accepted_subsets : list of frozenset
        All candidate subsets that passed the level-alpha invariance test.
    rejection_reason : dict
        Maps each rejected subset to a human-readable reason string.
    alpha : float
        Level at which each subset's invariance test was run.
    coefficients : dict
        ``var -> (lo, hi)`` confidence interval for each parent's
        coefficient: the union, over the accepted subsets, of the OLS
        interval at level ``1 - alpha/2`` (normal quantile), as R
        ``InvariantCausalPrediction::ICP`` reports ``ConfInt``. It follows
        ``alpha``. Empty when the regression is a GAM, whose curves have no
        single coefficient.
    method : str
        ``"linear"`` or ``"nonlinear"``.
    regression : str
        ``"linear"`` (pooled least squares) or ``"gam"``.
    test : str
        The test applied to the residuals.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> env = np.r_[np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)]
    >>> x1 = 3.0 * env + rng.normal(size=n)
    >>> y = 1.5 * x1 + rng.normal(size=n)
    >>> x2 = y + rng.normal(size=n)
    >>> X = pd.DataFrame({"X1": x1, "X2": x2})
    >>> res = sp.icp(X, y, env)
    >>> isinstance(res, sp.ICPResult)
    True
    >>> sorted(res.parents)
    ['X1']
    """

    parents: set[str]
    accepted_subsets: list[frozenset]
    rejection_reason: dict[frozenset, str]
    alpha: float
    coefficients: dict[str, tuple[float, float]]  # var -> (lo, hi) CI
    method: str
    regression: str = "linear"
    test: str = "anova"

    def summary(self) -> str:
        if not self.accepted_subsets:
            return (
                f"ICP @ alpha={self.alpha}: no subset accepted, not even the "
                "empty set; the invariance model is rejected for these data."
            )
        if not self.parents:
            return (
                f"ICP @ alpha={self.alpha}: {len(self.accepted_subsets)} "
                "subsets accepted, with an empty intersection; no variable "
                "is a provable parent (the conservative answer)."
            )
        lines = [
            f"ICP (method={self.method}, alpha={self.alpha}) -- "
            f"plausible parents of Y: {sorted(self.parents)}",
            f"Residuals of a pooled {self.regression} fit, test={self.test!r}",
        ]
        if self.coefficients:
            lines.append("Confidence intervals for parent coefficients:")
        for v, (lo, hi) in self.coefficients.items():
            lines.append(f"  {v}: [{lo:.3f}, {hi:.3f}]")
        lines.append(
            f"{len(self.accepted_subsets)} subsets accepted by " "invariance test."
        )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"ICPResult(parents={sorted(self.parents)}, "
            f"n_accepted={len(self.accepted_subsets)})"
        )


def icp(
    X: pd.DataFrame | np.ndarray,
    y: np.ndarray,
    environment: np.ndarray,
    alpha: float = 0.05,
    method: str = "linear",
    max_subset_size: int | None = None,
    test: Literal["anova", "normal", "ks", "levene_wilcoxon"] | None = None,
    regression: Literal["gam", "linear"] | None = None,
    gam_k: int = 10,
) -> ICPResult:
    """Infer the direct parents of ``y`` via Invariant Causal Prediction.

    Parameters
    ----------
    X : pd.DataFrame | np.ndarray
        Predictor matrix (n, p). A DataFrame preserves column names.
    y : array-like
        Response vector (length n).
    environment : array-like
        Integer-coded environment label (length n). At least two
        environments required; more give stronger identification.
    alpha : float, default 0.05
        Level of each subset's invariance test. A subset is accepted when
        its p-value is at least ``alpha``; only the test of the true
        parent set matters for the guarantee that ``parents`` is a subset
        of the true parents with probability at least ``1 - alpha``, so no
        correction for the number of subsets is applied (as in R
        ``InvariantCausalPrediction::ICP``).
    method : {"linear", "nonlinear"}, default "linear"
        ``"linear"`` regresses ``y`` on the subset by pooled least squares
        and compares the means and variances of the residuals across
        environments. ``"nonlinear"`` is the invariant residual distribution
        test of Heinze-Deml et al. (2018): a pooled generalized additive
        model, then a test that the residuals have one distribution in all
        environments. See Notes.
    max_subset_size : int, optional
        Cap on the cardinality of subsets tested. Default: min(p, 6).
    test : {"anova", "normal", "ks", "levene_wilcoxon"}, optional
        Test of the residuals. For the linear method, ``"anova"`` (its
        default) compares all environments at once: a one-way analysis of
        variance for the means and Levene's test for the variances, the
        smaller p-value doubled. ``"normal"`` compares each environment with
        the rest: Welch's t test for the means and the two-sided F test for
        the variances, the smallest p-value multiplied by ``2 * (K - 1)`` for
        ``K`` environments. The second is the approximate test of Peters et
        al. (2016) as R ``InvariantCausalPrediction::ICP(test = "normal")``
        runs it, and with it the accepted sets and the intervals are that
        function's.

        For the nonlinear method, ``"ks"`` (its default) compares each
        environment with the rest by the two-sample Kolmogorov-Smirnov test
        and multiplies the smallest p-value by ``K`` (by one when ``K = 2``).
        ``"levene_wilcoxon"`` does the same with the Wilcoxon rank-sum test,
        adds Levene's test around the means, and doubles the smaller of the
        two p-values. It is the default of R ``nonlinearICP`` and sees only
        location and spread.
    regression : {"gam", "linear"}, optional
        Regression of the nonlinear method. ``"gam"`` (its default) is the
        additive model ``s(x1) + s(x2) + ...`` with thin plate splines and
        generalized cross-validation, as R ``mgcv::gam`` fits it by default.
        A predictor with fewer distinct values than ``gam_k`` enters as one
        indicator per value. ``"linear"`` is pooled least squares.
    gam_k : int, default 10
        Basis functions of each smooth.

    Returns
    -------
    ICPResult

    Notes
    -----
    The guarantee needs the regression to contain the truth. If ``y`` is a
    nonlinear function of its parents, the residuals of a linear fit differ
    across environments even for the true parent set, which is then rejected.
    The additive model covers nonlinear main effects and no interaction
    between predictors. The noise must be additive with a distribution that
    does not depend on the predictors.

    .. versionchanged:: 1.61.0
        ``method="nonlinear"`` fits an additive model. It used least squares,
        which is now ``regression="linear"``. With three or more environments
        the Kolmogorov-Smirnov test compares each with the rest (Algorithm 5
        of the paper) instead of every pair. ``coefficients`` is empty for
        the additive model.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> env = np.r_[np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)]
    >>> x1 = 3.0 * env + rng.normal(size=n)   # environment intervenes on X1
    >>> y = 1.5 * x1 + rng.normal(size=n)     # invariant conditional Y | X1
    >>> x2 = y + rng.normal(size=n)           # X2 is a child of Y
    >>> X = pd.DataFrame({"X1": x1, "X2": x2})
    >>> res = sp.icp(X, y, env, alpha=0.05)
    >>> sorted(res.parents)
    ['X1']
    """
    X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
    y = np.asarray(y, dtype=float)
    env = np.asarray(environment)
    n, p = X.shape
    if len(y) != n or len(env) != n:
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            f"icp: X has {n} rows but y has {len(y)} and environment " f"{len(env)}.",
            recovery_hint="Pass y and environment aligned with the rows of X.",
        )
    env_labels = np.unique(env)
    if len(env_labels) < 2:
        raise ValueError("ICP needs at least 2 environments.")

    from ._data import check_alpha

    check_alpha(alpha, "icp")
    test_used, regression_used = _resolve_options(method, test, regression)
    _require_finite(X, y)
    if method == "nonlinear":
        from ._icp_nonlinear import ResidualTester

        tester = ResidualTester(X, y, env, regression_used, test_used, gam_k)
    # Each subset is tested at alpha. Through 1.41 alpha was divided by
    # 2**p - 1, so adding pure-noise predictors made the test of every
    # subset stricter and the true parent dropped out of the intersection.
    per_subset_alpha = alpha

    if max_subset_size is None:
        max_subset_size = min(p, 6)

    accepted: list[frozenset] = []
    rejection: dict[frozenset, str] = {}

    cols = list(X.columns)
    candidate_sizes = range(0, max_subset_size + 1)

    for k in candidate_sizes:
        for subset in combinations(cols, k):
            S = frozenset(subset)
            if method == "nonlinear":
                pval, reason = tester.pvalue(subset)
            else:
                pval, reason = _invariance_test(
                    X[list(subset)].to_numpy(), y, env, method=method, test=test_used
                )
            if pval >= per_subset_alpha:
                accepted.append(S)
            else:
                rejection[S] = (
                    f"pval={pval:.4g} < alpha={per_subset_alpha:.2g}: " f"{reason}"
                )

    if method == "nonlinear":
        tester.report()

    if not accepted:
        return ICPResult(
            parents=set(),
            accepted_subsets=[],
            rejection_reason=rejection,
            alpha=alpha,
            coefficients={},
            method=method,
            regression=regression_used,
            test=test_used,
        )

    parents = set.intersection(*(set(s) for s in accepted))

    # Interval for each parent: the union over the accepted subsets of the
    # OLS interval of that coefficient at level 1 - alpha/2 (normal
    # quantile), which is how R InvariantCausalPrediction::ICP reports its
    # confidence intervals. Through 1.41 this was a fixed 95% interval
    # from the fit on the parents alone, whatever alpha was.
    coefficients: dict[str, tuple[float, float]] = {}
    if parents and regression_used == "linear":
        z = float(stats.norm.ppf(1 - alpha / 4))
        for S in accepted:
            names = sorted(S)
            Xs = np.column_stack([np.ones(n), X[names].to_numpy(dtype=float)])
            beta, *_ = _lstsq(Xs, y, rcond=None)
            resid = y - Xs @ beta
            sigma2 = float(resid @ resid / max(n - Xs.shape[1], 1))
            try:
                xtx_inv = np.linalg.inv(Xs.T @ Xs)
            except np.linalg.LinAlgError:
                xtx_inv = _pinv(Xs.T @ Xs)
            se = np.sqrt(np.diag(sigma2 * xtx_inv))
            for i, v in enumerate(names, start=1):
                if v not in parents:
                    continue
                lo = float(beta[i] - z * se[i])
                hi = float(beta[i] + z * se[i])
                if v in coefficients:
                    lo = min(lo, coefficients[v][0])
                    hi = max(hi, coefficients[v][1])
                coefficients[v] = (lo, hi)
        coefficients = {v: coefficients[v] for v in sorted(parents)}

    return ICPResult(
        parents=parents,
        accepted_subsets=accepted,
        rejection_reason=rejection,
        alpha=alpha,
        coefficients=coefficients,
        method=method,
        regression=regression_used,
        test=test_used,
    )


_TESTS = {"linear": ("anova", "normal"), "nonlinear": ("ks", "levene_wilcoxon")}
_REGRESSIONS = {"linear": ("linear",), "nonlinear": ("gam", "linear")}


def _resolve_options(
    method: str, test: str | None, regression: str | None
) -> tuple[str, str]:
    """The test and the regression in force; the first listed is the default."""
    from ..exceptions import MethodIncompatibility

    if method not in _TESTS:
        raise MethodIncompatibility(
            f"Unknown ICP method: {method!r}",
            recovery_hint="Use method='linear' or method='nonlinear'.",
            diagnostics={"method": method},
        )
    used = []
    for name, value, table in (
        ("test", test, _TESTS),
        ("regression", regression, _REGRESSIONS),
    ):
        choices = table[method]
        if value is not None and value not in choices:
            raise MethodIncompatibility(
                f"icp: {name}={value!r} is not available for method={method!r}.",
                recovery_hint=f"Use {name}= one of {list(choices)}.",
                diagnostics={name: value, "method": method},
            )
        used.append(choices[0] if value is None else value)
    return used[0], used[1]


def _require_finite(X: pd.DataFrame, y: np.ndarray) -> None:
    """Refuse missing values: every subset is tested on the same rows."""
    numeric = X.select_dtypes(include=[np.number, bool])
    bad = [str(c) for c in numeric if not np.isfinite(numeric[c].astype(float)).all()]
    if bad or not np.isfinite(y).all():
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            "icp: missing or infinite values in "
            + ", ".join(bad + ([] if np.isfinite(y).all() else ["y"]))
            + ".",
            recovery_hint="Drop the incomplete rows first, from X, y and "
            "environment together.",
            diagnostics={"columns": bad},
        )


def _invariance_test(
    X: np.ndarray, y: np.ndarray, env: np.ndarray, method: str, test: str = "anova"
) -> tuple[float, str]:
    """Return (pvalue, reason) for the null hypothesis of invariance."""
    n = X.shape[0]
    X_with_const = np.column_stack([np.ones(n), X]) if X.size else np.ones((n, 1))

    beta, *_ = _lstsq(X_with_const, y, rcond=None)
    resid = y - X_with_const @ beta

    env_labels = np.unique(env)
    if method == "linear" and test == "normal":
        # Each environment against the rest: Welch t test for the mean of
        # the residuals, two-sided F test for their variance; Bonferroni
        # over the two tests and K - 1 environments.
        smallest = 1.0
        for e in env_labels:
            inside = resid[env == e]
            rest = resid[env != e]
            if inside.size < 2 or rest.size < 2:
                return 0.0, "environment too small"
            p_mean = float(stats.ttest_ind(inside, rest, equal_var=False).pvalue)
            ratio = inside.var(ddof=1) / rest.var(ddof=1)
            tail = float(stats.f.cdf(ratio, inside.size - 1, rest.size - 1))
            p_var = 2.0 * min(tail, 1.0 - tail)
            smallest = min(smallest, p_mean, p_var)
        factor = 2.0 * (len(env_labels) - 1)
        return float(min(1.0, factor * smallest)), "mean/variance invariance"

    if method == "linear":
        means = []
        vars_ = []
        ns = []
        for e in env_labels:
            r = resid[env == e]
            if r.size < 2:
                return 0.0, "environment too small"
            means.append(r.mean())
            vars_.append(r.var(ddof=1))
            ns.append(r.size)
        # Welch-style test for equality of means
        _, p_mean = stats.f_oneway(*[resid[env == e] for e in env_labels])
        # Levene-style test for equality of variances
        _, p_var = stats.levene(*[resid[env == e] for e in env_labels])
        p = min(p_mean, p_var)
        # Bonferroni for two sub-tests:
        return float(min(1.0, 2.0 * p)), "mean/variance invariance"

    raise ValueError(f"Unknown ICP method: {method!r}")


def nonlinear_icp(
    X: pd.DataFrame | np.ndarray,
    y: np.ndarray,
    environment: np.ndarray,
    alpha: float = 0.05,
    **kw: Any,
) -> ICPResult:
    """Invariant causal prediction for nonlinear models.

    ``icp(..., method="nonlinear")``: the invariant residual distribution
    test of Heinze-Deml, Peters and Meinshausen (2018). For every subset of
    the predictors a generalized additive model is fitted to the pooled data,
    and the subset is accepted if the residuals have the same distribution in
    all environments. The parents are the predictors common to all accepted
    subsets.

    Parameters
    ----------
    X : pd.DataFrame | np.ndarray
        Predictor matrix (n, p).
    y : array-like
        Response vector.
    environment : array-like
        Environment label of each row, at least two.
    alpha : float, default 0.05
        Level of each subset's test.
    **kw
        ``regression``, ``test``, ``gam_k`` and ``max_subset_size`` of
        :func:`icp`.

    Returns
    -------
    ICPResult

    Notes
    -----
    With ``test="ks"`` (default) and ``test="levene_wilcoxon"`` this is R
    ``nonlinearICP`` with a GAM and ``ksResidualDistributions`` or
    ``leveneAndWilcoxResidualDistributions``. The package's default is the
    second. Its Kolmogorov-Smirnov p-value is the asymptotic one; the exact
    one is used here up to 10,000 rows. The random forest the package offers
    in place of the GAM is not available.

    .. versionchanged:: 1.61.0
        Fits an additive model instead of a straight line, see :func:`icp`.

    References
    ----------
    [@heinzedeml2018invariant]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 600
    >>> env = np.repeat([0, 1], n // 2)
    >>> x1 = (1 + env) * rng.normal(size=n)  # spread doubles in env 1
    >>> y = x1**2 + rng.normal(size=n)       # the same curve in both
    >>> x2 = y + rng.normal(size=n)          # a child of y
    >>> X = pd.DataFrame({"X1": x1, "X2": x2})
    >>> sorted(sp.nonlinear_icp(X, y, env).parents)
    ['X1']

    A straight line misses the curve, rejects the true parent and names the
    child:

    >>> sorted(sp.nonlinear_icp(X, y, env, regression="linear").parents)
    ['X2']
    """
    return icp(X, y, environment, alpha=alpha, method="nonlinear", **kw)
