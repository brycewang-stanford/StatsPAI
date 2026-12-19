"""Argument checks of :func:`statspai.did.lp_did`."""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility


def _check_pre_mean(pre_mean: Any, windowed: bool) -> None:
    """Refuse a baseline that is not a count of periods or ``'max'``."""
    if pre_mean is None or (pre_mean == "max" and not windowed):
        return
    if pre_mean == "max":
        raise MethodIncompatibility(
            "pre_mean='max' averages over every earlier period, and with a "
            "stabilization window some of them carry the effect of an earlier "
            "spell.",
            recovery_hint="Pass a number of periods, e.g. pre_mean=nonabsorbing.",
            diagnostics={"pre_mean": pre_mean},
        )
    if (
        isinstance(pre_mean, (bool, str))
        or int(pre_mean) != pre_mean
        or int(pre_mean) < 1
    ):
        raise MethodIncompatibility(
            f"pre_mean must be a positive integer or 'max', got {pre_mean!r}.",
            recovery_hint="Pass the number of pre-treatment periods to average.",
            diagnostics={"pre_mean": repr(pre_mean)},
        )


def _check_n_boot(n_boot: Any, adjusted: bool) -> None:
    """Refuse a draw count too small to test with, or a non-regression."""
    if n_boot is None:
        return
    if isinstance(n_boot, bool) or int(n_boot) != n_boot or int(n_boot) < 99:
        raise MethodIncompatibility(
            f"n_boot must be an integer of at least 99, got {n_boot!r}.",
            recovery_hint="Use n_boot=999, or 9999 for a reported p-value.",
            diagnostics={"n_boot": repr(n_boot)},
        )
    if adjusted:
        raise MethodIncompatibility(
            "n_boot= resamples one regression, and reweight=True with "
            "controls, outcome lags or absorb= is regression adjustment.",
            recovery_hint="Drop the covariates, reweight or n_boot.",
            diagnostics={"n_boot": int(n_boot)},
        )


def _check_lags(**lags: Any) -> None:
    """Refuse a lag count that is not a positive integer."""
    for name, value in lags.items():
        if value is None:
            continue
        if isinstance(value, (bool, str)) or int(value) != value or int(value) < 1:
            raise MethodIncompatibility(
                f"{name} must be a positive integer, got {value!r}.",
                recovery_hint=f"Pass the number of lags, e.g. {name}=2.",
                diagnostics={name: repr(value)},
            )


def _check_weights(weights: pd.Series) -> None:
    """Refuse weights that are not numbers, or are negative."""
    values = pd.to_numeric(weights, errors="coerce")
    negative = int((values < 0).sum())
    unreadable = int((values.isna() & weights.notna()).sum())
    if negative or unreadable or bool(np.isinf(values).any()):
        raise MethodIncompatibility(
            f"weights column {weights.name!r} must hold finite numbers >= 0 "
            f"({negative} negative, {unreadable} not numeric).",
            recovery_hint="Pass sampling weights; zero or missing drops a row.",
            diagnostics={"negative": negative, "not_numeric": unreadable},
        )


def _check_window(
    name: str, window: Any, lowest: Optional[int], highest: Optional[int]
) -> None:
    """Refuse a pooled window that is not an ordered pair on its side of t."""
    if window is None:
        return
    ok = (
        isinstance(window, (tuple, list))
        and len(window) == 2
        and all(isinstance(v, (int, np.integer)) for v in window)
        and window[0] <= window[1]
        and (lowest is None or window[0] >= lowest)
        and (highest is None or window[1] <= highest)
    )
    if not ok:
        example = "(1, 4)" if lowest is not None else "(-4, -2)"
        raise MethodIncompatibility(
            f"{name} must be an ordered pair of event times on its side of t, "
            f"got {window!r}.",
            recovery_hint=f"Example: {name}={example}.",
            diagnostics={name: repr(window)},
        )


def _warn_if_spells(df: pd.DataFrame, unit: str, treatment: str) -> None:
    """Warn when ``one_off=True`` meets an indicator that marks spells."""
    on = (df[treatment] == 1).to_numpy()
    same_unit = (df[unit] == df[unit].shift(1)).to_numpy()
    n_on = int(on.sum())
    repeats = int((on[1:] & on[:-1] & same_unit[1:]).sum())
    if n_on and repeats > n_on / 2:
        warnings.warn(
            f"sp.lp_did: one_off=True, but {repeats} of the {n_on} treated rows "
            "follow a treated row of the same unit. Each is taken as a new "
            "shock. If units stay treated, drop one_off.",
            UserWarning,
            stacklevel=3,
        )
