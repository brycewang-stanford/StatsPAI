"""Joint choice of the two orders of a VARX(p, s) for :func:`statspai.varsoc`."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient
from ._var_exog import estimation_sample, with_exog_lags

__all__ = ["varx_table"]


def varx_table(
    data: pd.DataFrame,
    variables: Sequence[str],
    exog: List[str],
    maxlag: int,
    exog_lags: int,
    trend: str,
) -> pd.DataFrame:
    """Criteria of every VARX(p, s), ``p <= maxlag`` and ``s <= exog_lags``,
    on the rows that the largest of them can use."""
    from .var_diagnostics import _design, _ml_sigma

    who = "sp.varsoc"
    data, labels = with_exog_lags(data, exog, exog_lags, who)
    exog_lags, k_x = int(exog_lags), len(exog)
    # the lags of the exogenous variables may need more rows than those of y
    values, extra = estimation_sample(data, list(variables), labels, maxlag, who)
    n, k = values.shape
    T = n - maxlag
    det_terms = {"c": 1, "ct": 2, "n": 0}[trend]
    largest = k * maxlag + det_terms + len(labels)
    if T <= largest:
        raise DataInsufficient(
            f"{who}: {T} usable rows cannot support maxlag={maxlag} and "
            f"exog_lags={exog_lags} ({largest} coefficients per equation).",
            recovery_hint="Lower maxlag or exog_lags.",
        )
    rows, keys = [], []
    for p in range(maxlag + 1):
        Y, base = _design(values, p, trend, maxlag)
        for s in range(exog_lags + 1):
            X = np.hstack([base, extra[:, : k_x * (s + 1)]])
            logdet = np.linalg.slogdet(_ml_sigma(Y, X))[1]
            ll = -0.5 * T * (k * (1.0 + np.log(2.0 * np.pi)) + logdet)
            m = X.shape[1]
            total = k * m
            keys.append((p, s))
            rows.append(
                {
                    "LL": ll,
                    "n_params": total,
                    "FPE": float(np.exp(logdet)) * ((T + m) / (T - m)) ** k,
                    "AIC": (-2.0 * ll + 2.0 * total) / T,
                    "HQIC": (-2.0 * ll + 2.0 * np.log(np.log(T)) * total) / T,
                    "SBIC": (-2.0 * ll + np.log(T) * total) / T,
                }
            )
    table = pd.DataFrame(
        rows, index=pd.MultiIndex.from_tuples(keys, names=["lag", "exog_lag"])
    )
    table.attrs.update(
        selected={
            c: tuple(int(v) for v in table[c].idxmin())
            for c in ("FPE", "AIC", "HQIC", "SBIC")
        },
        n=int(T),
        variables=list(variables),
    )
    return table
