"""Driscoll-Kraay and panel Newey-West covariances of ``sp.feols``.

Both are kernel covariances in the time dimension of a panel. With the
score of an observation ``s_it = x~_it u_it`` (the within-transformed
regressors times the residual, both scaled by the root of the weight),
Driscoll-Kraay sums the scores of a period over the units,
``h_t = sum_i s_it``, and applies Bartlett weights ``1 - l / (L + 1)`` to
the autocovariances of ``h_t``: any dependence between units of the same or
of nearby periods is allowed. Newey-West takes the products
``s_it s_i,t-l'`` inside a unit only.

The conventions are those of R ``fixest`` (``vcov = DK(L)`` / ``NW(L)``):
the lag runs over the ordered distinct periods of the estimation sample, the
small-sample factor is ``(n - 1) / (n - K) * T / (T - 1)`` with ``K``
counting every absorbed effect, the t tests have ``T - 1`` degrees of
freedom, and a matrix that is not positive semi-definite has its negative
eigenvalues set to zero. Without absorbed effects Driscoll-Kraay is Stata's
``xtscc, lag(L)`` as well.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility

_LABELS = {"DK": "Driscoll-Kraay", "NW": "Newey-West"}


@dataclass(frozen=True)
class PanelHAC:
    """A ``vcov='DK'`` / ``'NW'`` request with its ``vcov_kwargs``."""

    kind: str  # 'DK' | 'NW'
    time: str
    unit: Optional[str]
    lag: int

    @property
    def label(self) -> str:
        """``Driscoll-Kraay (L=3)``, as R fixest prints it."""
        return f"{_LABELS[self.kind]} (L={self.lag})"


def is_panel_hac(vcov: Any) -> bool:
    """Whether ``vcov=`` asks for one of the two estimators here."""
    return isinstance(vcov, str) and vcov.strip().upper() in _LABELS


def read_request(vcov: str, vcov_kwargs: Dict[str, Any]) -> PanelHAC:
    """The request behind ``vcov=`` and ``vcov_kwargs=`` of ``sp.feols``."""
    kind = vcov.strip().upper()
    unknown = sorted(set(vcov_kwargs) - {"time_id", "panel_id", "lag"})
    if unknown:
        raise MethodIncompatibility(
            f"feols: vcov={kind!r} does not read vcov_kwargs {unknown}.",
            recovery_hint="Use vcov_kwargs={'time_id': ..., 'panel_id': ..., "
            "'lag': ...}.",
            diagnostics={"unknown": unknown},
        )
    lag = vcov_kwargs["lag"]
    whole = isinstance(lag, (int, float, np.integer, np.floating))
    if not whole or isinstance(lag, bool) or lag != int(lag) or lag < 0:
        raise MethodIncompatibility(
            f"feols: lag={lag!r} in vcov_kwargs is not a whole number of "
            "periods, 0 or more.",
            recovery_hint="Pass for instance 'lag': 2; a common choice is "
            "floor(T ** 0.25), T the number of periods.",
            diagnostics={"lag": lag},
        )
    return PanelHAC(kind, vcov_kwargs["time_id"], vcov_kwargs.get("panel_id"), int(lag))


def _period_codes(time: pd.Series) -> Tuple[np.ndarray, int]:
    """0-based rank of each row's period, and the number of periods."""
    values: Any = time
    ordered = isinstance(time.dtype, pd.CategoricalDtype) and time.cat.ordered
    if ordered:
        values = time.cat.codes
    elif not (
        pd.api.types.is_numeric_dtype(time)
        or pd.api.types.is_datetime64_any_dtype(time)
        or isinstance(time.dtype, pd.PeriodDtype)
    ):
        # '9' sorts after '10' as text: the periods need an order.
        values = pd.to_numeric(time.astype(object), errors="coerce")
        if values.isna().any():
            raise MethodIncompatibility(
                f"feols: the time variable {time.name!r} is text, which has no "
                "order in time.",
                recovery_hint="Convert it to numbers, dates or an ordered "
                "categorical first.",
                diagnostics={"time_id": time.name},
            )
    codes, levels = pd.factorize(values, sort=True)
    return np.asarray(codes, dtype=np.int64), len(levels)


def _bartlett(lag: int, L: int) -> float:
    return 1.0 - lag / (L + 1.0)


def meat(scores: np.ndarray, rows: pd.DataFrame, hac: PanelHAC) -> Tuple[Any, int]:
    """Kernel-weighted outer products of the scores, and the periods ``T``.

    ``scores`` has one row per row of ``rows``, which holds the time (and
    unit) columns.
    """
    for col in (hac.time, hac.unit):
        if col is not None and rows[col].isna().any():
            raise DataInsufficient(
                f"feols: {col!r} has missing values in the estimation sample, "
                f"so vcov={hac.kind!r} cannot place those rows.",
                recovery_hint="Drop those rows before the fit.",
                diagnostics={"column": col, "missing": int(rows[col].isna().sum())},
            )
    t, T = _period_codes(rows[hac.time])
    if T < 2:
        raise DataInsufficient(
            f"feols: vcov={hac.kind!r} needs at least two periods; "
            f"{hac.time!r} has {T} in the estimation sample.",
            recovery_hint="Cluster by unit instead.",
            diagnostics={"n_periods": T},
        )
    k = scores.shape[1]
    out = np.zeros((k, k))
    if hac.kind == "DK":
        H = np.column_stack(
            [np.bincount(t, weights=scores[:, j], minlength=T) for j in range(k)]
        )
        for lag in range(min(hac.lag, T - 1) + 1):
            G = H[lag:].T @ H[: T - lag]
            out += G if lag == 0 else _bartlett(lag, hac.lag) * (G + G.T)
        return out, T
    if hac.unit is None:
        unit: np.ndarray = np.zeros(len(t), dtype=np.int64)
    else:
        unit = np.asarray(pd.factorize(rows[hac.unit])[0], dtype=np.int64)
    cell = unit * T + t
    order = np.argsort(cell, kind="stable")
    cell, S = cell[order], scores[order]
    if (cell[1:] == cell[:-1]).any():
        raise MethodIncompatibility(
            f"feols: vcov='NW' needs one row per period"
            f"{'' if hac.unit is None else ' and unit'}; "
            f"{hac.time!r} repeats.",
            recovery_hint=(
                "Name the unit with 'panel_id' in vcov_kwargs, or use vcov='DK', "
                "which allows repeated periods."
            ),
            diagnostics={"repeated": int((cell[1:] == cell[:-1]).sum())},
        )
    for lag in range(min(hac.lag, T - 1) + 1):
        if lag == 0:
            out += S.T @ S
            continue
        # The row of the same unit ``lag`` periods earlier, where there is one.
        at = np.searchsorted(cell, cell - lag)
        found = (cell % T >= lag) & (cell[np.minimum(at, len(cell) - 1)] == cell - lag)
        G = S[found].T @ S[at[found]]
        out += _bartlett(lag, hac.lag) * (G + G.T)
    return out, T


def covariance(
    X: np.ndarray,
    u: np.ndarray,
    bread: np.ndarray,
    rows: pd.DataFrame,
    hac: PanelHAC,
    *,
    ssc: Optional[Dict[str, Any]],
    df_k: int,
) -> Tuple[np.ndarray, int, int]:
    """``(V, T, n_negative)`` for a design and residual on the same scale.

    ``X`` and ``u`` already carry the root of the weights; ``df_k`` counts
    the slopes and every absorbed effect.
    """
    from ..inference.jackknife import psd_adjust
    from ._native import _SSC_DEFAULT, _ssc_factor

    M, T = meat(X * u[:, None], rows, hac)
    n, p = X.shape
    cfg = dict(_SSC_DEFAULT) if ssc is None else ssc
    # fixest counts every absorbed effect here: nothing is "nested"
    factor = _ssc_factor(cfg, "cr1", n, p, df_k, df_k, T)
    V = bread @ M @ bread * factor
    V, n_negative = psd_adjust((V + V.T) / 2.0)
    return V, T, n_negative
