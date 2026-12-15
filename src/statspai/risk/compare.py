"""Compare distribution fits to one sample."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Sequence, Union, cast

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import ConvergenceWarning, MethodIncompatibility, StatsPAIError
from ._common import as_returns, check_alpha
from .fit import DistName, DistributionFitResult, fit_distribution

DEFAULT_DISTS = ("normal", "t", "ged", "sstd", "hyp", "nig", "vg", "ghyp")


class DistributionComparison(DictResult):
    """Result of :func:`compare_distributions`: ``table``, the ``fits`` by
    name and the name of the ``best`` one.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.random.default_rng(0).standard_normal(300)
    >>> res = sp.compare_distributions(x, dists=("normal", "t"))
    >>> isinstance(res, sp.DistributionComparison), len(res.table)
    (True, 2)
    """

    _title = "Distribution fits ordered by information criterion"


def compare_distributions(
    x: Any,
    dists: Sequence[str] = DEFAULT_DISTS,
    *,
    symmetric: bool = False,
    criterion: str = "aic",
    alpha: Optional[Union[float, Sequence[float]]] = None,
) -> DistributionComparison:
    """Fit several distributions to one sample and rank them.

    Parameters
    ----------
    x : array-like
        The sample, e.g. daily returns. Missing values raise.
    dists : sequence of str
        Names accepted by :func:`fit_distribution`. By default the normal,
        Student t, generalised error, skewed t, hyperbolic, normal inverse
        Gaussian, variance gamma and generalised hyperbolic distributions.
    symmetric : bool, default False
        Add the symmetric (``beta = 0``) version of each member of the
        generalised hyperbolic family, named like ``"nig (symmetric)"``, with
        the likelihood-ratio p-value of symmetry in ``p_symmetric``.
    criterion : {"aic", "bic"}, default "aic"
        Ranking; smaller is better.
    alpha : float or sequence of float, optional
        Probabilities at which to add the value at risk and expected
        shortfall of every fit (``var_0.01``, ``es_0.01``, ...).

    Returns
    -------
    DistributionComparison
        ``table``: one row per distribution in order of the criterion, with
        ``n_params``, ``loglik``, ``aic``, ``bic``, ``converged``; ``fits``: the
        fit objects; ``best``: the first row's name. Distributions that cannot
        be fitted are listed with their message in ``failed``.

    Notes
    -----
    The role of R ``ghyp::stepAIC.ghyp``. ``converged`` is False when the
    likelihood has no interior maximum; the fit then describes a limiting law
    with fewer parameters, so its AIC carries a penalty that is too large.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> x = np.random.default_rng(0).standard_t(4, size=600)
    >>> res = sp.compare_distributions(x, dists=("normal", "t", "nig"))
    >>> res.best != "normal"
    True

    References
    ----------
    [@akaike1974new]
    """
    fn = "compare_distributions"
    data = as_returns(x, fn)
    if criterion not in ("aic", "bic"):
        raise MethodIncompatibility(
            f"{fn}: criterion={criterion!r} must be 'aic' or 'bic'.",
            recovery_hint="'bic' penalises parameters by log(n).",
        )
    names = [dists] if isinstance(dists, str) else list(dists)
    if not names:
        raise MethodIncompatibility(
            f"{fn}: dists= is empty.", recovery_hint="Name at least one distribution."
        )
    probs = [] if alpha is None else [check_alpha(a, fn, True) for a in np.ravel(alpha)]
    fits: Dict[str, DistributionFitResult] = {}
    failed: Dict[str, str] = {}
    p_sym: Dict[str, float] = {}
    for name in names:
        jobs: Dict[str, Any] = {name: None}
        if symmetric and name in ("ghyp", "hyp", "nig", "vg"):
            jobs[f"{name} (symmetric)"] = {"beta": 0.0}
        for label, fixed in jobs.items():
            try:
                with warnings.catch_warnings():
                    # reported in the table's converged column
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    fits[label] = fit_distribution(data, cast(DistName, name), fixed)
            except StatsPAIError as exc:
                failed[label] = str(exc)
        if len(jobs) == 2 and all(k in fits for k in jobs):
            full, small = (fits[k] for k in jobs)
            p_sym[name] = full.lr_test(small)["pvalue"]
    if not fits:
        raise MethodIncompatibility(
            f"{fn}: none of the distributions could be fitted. "
            + " ".join(failed.values()),
            recovery_hint="Check the names and the support of the data.",
        )
    rows = []
    for label, fit in fits.items():
        row: Dict[str, Any] = {
            "dist": label,
            "n_params": len(fit["params"]) - len(fit.get("fixed", [])),
            "loglik": fit["loglik"],
            "aic": fit["aic"],
            "bic": fit["bic"],
            "converged": fit["converged"],
        }
        if symmetric:
            row["p_symmetric"] = p_sym.get(label, np.nan)
        for a in probs:
            row[f"var_{a:g}"] = fit.value_at_risk(a)
            row[f"es_{a:g}"] = fit.expected_shortfall(a)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(criterion, kind="stable", ignore_index=True)
    return DistributionComparison(
        table=table,
        fits=fits,
        best=str(table["dist"].iloc[0]),
        criterion=criterion,
        n=int(data.size),
        failed=failed,
    )


__all__ = ["compare_distributions", "DistributionComparison"]
