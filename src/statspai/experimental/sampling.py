"""Random sampling of units, the ``*_rs`` family of R ``randomizr``.

:func:`random_sample` draws which units enter a sample: simple (independent
Bernoulli), complete (a fixed number), stratified (complete within each
stratum, optionally with per-stratum sizes or probabilities), clustered
(whole clusters) and stratified-clustered. Counts follow the same rule as
:func:`statspai.randomize`: ``floor(N p)`` units, plus one more with
probability equal to the fractional part, so each unit's inclusion
probability is exactly ``p``.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from ._block_design import block_rules, fixed_count_ra

__all__ = ["random_sample"]


def random_sample(
    data: Union[pd.DataFrame, int],
    n: Optional[int] = None,
    prob: Optional[float] = None,
    strata: Optional[str] = None,
    cluster: Optional[str] = None,
    method: str = "complete",
    strata_n: Optional[Any] = None,
    strata_prob: Optional[Any] = None,
    seed: Optional[int] = None,
) -> pd.Series:
    """Draw a random sample of units (``randomizr``'s ``*_rs`` functions).

    Parameters
    ----------
    data : pd.DataFrame or int
        The units, one row each, or the number of units ``N`` when there
        are no strata or clusters.
    n : int, optional
        Number of units to sample (of clusters with ``cluster=``); with
        ``strata=``, the number sampled in every stratum. Not with
        ``method='simple'``.
    prob : float, optional
        Inclusion probability. Default 0.5 when neither ``n`` nor ``prob``
        nor a per-stratum option is given.
    strata : str, optional
        Column of strata: sampling is done separately in each stratum
        (``strata_rs``).
    cluster : str, optional
        Column of clusters: whole clusters are sampled (``cluster_rs``).
        With ``strata=`` too, whole clusters within strata
        (``strata_and_cluster_rs``); every cluster must lie in one stratum.
    method : {'complete', 'simple'}, default 'complete'
        ``'complete'`` samples a fixed number (``complete_rs``);
        ``'simple'`` draws each unit independently with probability
        ``prob`` (``simple_rs``) and takes no strata or clusters.
    strata_n : list or dict, optional
        Number sampled in each stratum (units, or clusters with
        ``cluster=``), in the order of the sorted strata values or keyed
        by stratum (``strata_n``).
    strata_prob : list or dict, optional
        Inclusion probability in each stratum (``strata_prob``).
    seed : int, optional
        Random seed.

    Returns
    -------
    pd.Series
        0 / 1 inclusion indicators named ``'sampled'``, indexed like
        ``data`` (``0 .. N-1`` for an integer ``N``).

    Notes
    -----
    With ``N p`` not a whole number the sample size is ``floor(N p)`` or
    ``floor(N p) + 1``, the latter with probability equal to the
    fractional part, so every unit's inclusion probability is exactly
    ``p``, as in ``randomizr::complete_rs``. The draws themselves use
    NumPy's generator and are not those of R.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"region": ["N"] * 6 + ["S"] * 4})
    >>> s = sp.random_sample(df, strata="region", strata_n={"N": 2, "S": 3},
    ...                      seed=1)
    >>> s.groupby(df["region"]).sum().to_dict()
    {'N': 2, 'S': 3}
    >>> int(sp.random_sample(100, n=30, seed=2).sum())
    30
    """
    rng = np.random.default_rng(seed)
    if isinstance(data, (int, np.integer)) and not isinstance(data, bool):
        if strata is not None or cluster is not None:
            raise MethodIncompatibility(
                "random_sample: strata= / cluster= need a data frame, not N.",
                recovery_hint="Pass the data frame of units.",
            )
        if int(data) < 0:
            raise MethodIncompatibility(
                f"random_sample: N={data} must be non-negative."
            )
        frame = pd.DataFrame(index=pd.RangeIndex(int(data)))
    elif isinstance(data, pd.DataFrame):
        frame = data
    else:
        raise MethodIncompatibility(
            "random_sample: data must be a DataFrame or the number of units.",
            recovery_hint="Pass a DataFrame or an int N.",
        )
    N = len(frame)

    if method not in ("complete", "simple"):
        raise MethodIncompatibility(
            f"random_sample: method must be 'complete' or 'simple'; got {method!r}."
        )
    per_stratum = strata_n is not None or strata_prob is not None
    if sum(v is not None for v in (n, prob, strata_n, strata_prob)) > 1:
        raise MethodIncompatibility(
            "random_sample: give only one of n, prob, strata_n, strata_prob.",
            recovery_hint="They are alternative ways to set the sample size.",
        )
    if per_stratum and strata is None:
        raise MethodIncompatibility(
            "random_sample: strata_n / strata_prob need strata=.",
            recovery_hint="Pass strata=<column>, or use n / prob.",
        )
    if prob is None and n is None and not per_stratum:
        prob = 0.5
    if prob is not None and not 0.0 <= float(prob) <= 1.0:
        raise MethodIncompatibility(
            f"random_sample: prob={prob!r} is not a probability."
        )

    if method == "simple":
        if strata is not None or cluster is not None or n is not None:
            raise MethodIncompatibility(
                "random_sample: method='simple' draws each unit independently "
                "with probability prob; it takes no n, strata or clusters.",
                recovery_hint="Use method='complete' for fixed sample sizes.",
            )
        assert prob is not None
        draw = (rng.random(N) < float(prob)).astype(int)
        return pd.Series(draw, index=frame.index, name="sampled")

    for role, col in (("strata", strata), ("cluster", cluster)):
        if col is not None and frame[col].isna().any():
            raise DataInsufficient(
                f"random_sample: {role} column {col!r} has missing values.",
                recovery_hint=f"Fill or drop rows with a missing {role}.",
            )
    strata_codes = (
        frame.groupby(strata, sort=True, observed=True).ngroup().to_numpy()
        if strata is not None
        else np.zeros(N, dtype=int)
    )
    cluster_codes = (
        pd.factorize(frame[cluster], sort=True)[0] if cluster is not None else None
    )
    if cluster_codes is not None and strata is not None:
        per_cluster = pd.Series(strata_codes).groupby(cluster_codes).nunique()
        if (per_cluster > 1).any():
            raise MethodIncompatibility(
                f"random_sample: clusters of {cluster!r} span more than one "
                f"stratum of {strata!r}.",
                recovery_hint="Clusters must be nested in strata.",
            )

    n_g = int(strata_codes.max()) + 1 if N else 0
    if strata is not None:
        levels = (
            frame[strata].groupby(strata_codes).first().reindex(range(n_g)).tolist()
        )
    else:
        levels = ["all"] * n_g
    if cluster_codes is None:
        sizes = np.bincount(strata_codes, minlength=n_g).tolist()
    else:
        sizes = [
            int(np.unique(cluster_codes[strata_codes == g]).size) for g in range(n_g)
        ]

    if n is not None:
        if int(n) != n or n < 0:
            raise MethodIncompatibility(f"random_sample: n={n!r} must be a count.")
        strata_n = [int(n)] * n_g
    p = 0.5 if prob is None else float(prob)
    rules = block_rules(
        levels,
        sizes,
        2,
        np.array([1.0 - p, p]),
        block_prob=strata_prob,
        block_m=strata_n,
        function="random_sample",
        names=("strata_prob", "strata_n"),
    )

    from .design import _complete_ra

    out = np.empty(N, dtype=int)
    for g in range(n_g):
        idx = np.flatnonzero(strata_codes == g)
        kind, v = rules[g]
        lab = (
            fixed_count_ra(v, rng)
            if kind == "count"
            else _complete_ra(sizes[g], v, rng)
        )
        if cluster_codes is None:
            out[idx] = lab
        else:
            sub = pd.factorize(cluster_codes[idx], sort=True)[0]
            out[idx] = lab[sub]
    return pd.Series(out, index=frame.index, name="sampled")
