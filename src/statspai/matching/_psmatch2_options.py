"""Validation and set-up of ``sp.psmatch2``'s ``replace=False`` /
``descending`` / ``trim`` / ``weights`` options (kept out of
``psmatch2.py`` to keep that file's size in check)."""

from __future__ import annotations

import warnings
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import ColumnNotFound, MethodIncompatibility

_ALTERNATIVES = ["sp.psmatch2", "sp.match", "sp.psm"]


def _error(message: str, hint: str, **diagnostics: object) -> MethodIncompatibility:
    return MethodIncompatibility(
        message,
        recovery_hint=hint,
        diagnostics=diagnostics or None,
        alternative_functions=_ALTERNATIVES,
    )


def check_noreplace_trim(
    *,
    replace: bool,
    descending: bool,
    trim: Optional[float],
    method: str,
    distance: str,
    k: int,
    ties: bool,
    ate: bool,
    se_method: str,
    common_support: str,
) -> Tuple[bool, Optional[float]]:
    """Whether psmatch2's noreplacement sweep applies, and the trim level.

    Returns ``(sweep, trim_level)``; ``trim_level`` is ``None`` for no
    trimming (Stata's ``trim(100)``).
    """
    nn = method in ("neighbor", "nearest", "nn")
    sweep = (not replace) and nn and distance == "propensity" and int(k) == 1
    sweep = sweep and not (ties or ate)
    if descending and replace:
        raise _error(
            "descending=True applies to matching without replacement "
            "(Stata: descending makes only sense with noreplacement).",
            "Pass replace=False with descending=True.",
            descending=descending,
            replace=replace,
        )
    if not replace and not sweep and not (ties or ate):
        if descending:
            raise _error(
                "descending=True needs psmatch2's noreplacement matching: "
                "neighbor=1 on the propensity score.",
                "Pass neighbor=1 and method='neighbor'.",
                neighbor=k,
                method=method,
                distance=distance,
            )
        warnings.warn(
            "psmatch2: Stata's noreplacement is only implemented for 1-to-1 "
            "propensity-score matching and refuses this call; sp.match's "
            "greedy matching without replacement is used instead, so the "
            "result is not one psmatch2 reports.",
            UserWarning,
            stacklevel=4,
        )
    if sweep and se_method != "psmatch2":
        raise _error(
            "replace=False (psmatch2's noreplacement) reports psmatch2's "
            f"analytic standard error only; se={se_method!r} is not "
            "available with it.",
            "Leave se at 'psmatch2' (and ai=0), or use "
            "sp.match(replace=False, se_method=...) for the greedy matcher.",
            se=se_method,
        )
    if trim is None:
        return sweep, None
    try:
        level = float(trim)
    except (TypeError, ValueError) as exc:
        raise _error(
            f"trim must be a number in [0, 100], got {trim!r}.",
            "Pass a percentage such as trim=5.",
            trim=repr(trim),
        ) from exc
    if not 0.0 <= level <= 100.0:
        raise _error(
            f"trim must lie in [0, 100], got {trim!r} (Stata: trim level out "
            "of range).",
            "Pass a percentage such as trim=5.",
            trim=level,
        )
    if level >= 100.0:
        return sweep, None
    if ties or ate:
        raise _error(
            "trim= is not implemented with ties=True or ate=True.",
            "Drop ties / ate, or trim beforehand.",
            ties=ties,
            ate=ate,
        )
    if common_support == "treated":
        raise _error(
            "trim= is a common-support rule of its own; it cannot be combined "
            "with common_support='treated'.",
            "Use common_support='none' (or 'minmax', which trim replaces).",
            common_support=common_support,
        )
    if distance != "propensity":
        raise _error(
            "trim= trims on the propensity score; it needs distance='propensity'.",
            "Match on the propensity score, or drop trim=.",
            distance=distance,
        )
    return sweep, level


def trim_rule(level: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The ``sp.match`` support rule of ``psmatch2 ..., trim(level)``."""
    from ._psmatch2_trim import trim_support

    def rule(pscore: np.ndarray, treated: np.ndarray) -> np.ndarray:
        return trim_support(pscore, treated, level)

    return rule


def weighted_score_column(
    data: pd.DataFrame,
    *,
    treat: str,
    covariates: List[str],
    weights: str,
    outcome: Optional[str],
    pscore: Optional[str],
    ps_model: str,
    ps_poly: int,
    se_method: str,
) -> Tuple[pd.DataFrame, str]:
    """A copy of ``data`` with the sampling-weighted propensity score.

    The score is the weighted logit / probit of ``treat`` on the
    covariates over the rows where the treatment, covariates, weight (and
    outcome) are all observed; it is missing elsewhere, so those rows
    leave the matching sample. Returns the frame and the score's column.
    """
    if pscore is not None:
        raise _error(
            "weights= weights the propensity-score model; with pscore= the "
            "score is given and the weights would not be used.",
            "Drop weights=, or let psmatch2 fit the score (covariates=).",
            pscore=pscore,
        )
    if se_method == "bootstrap":
        raise _error(
            "weights= is not available with se='bootstrap' (the bootstrap "
            "re-fits an unweighted score).",
            "Use the default analytic standard error.",
        )
    if not isinstance(weights, str) or weights not in data.columns:
        raise ColumnNotFound.from_missing(
            {"weights": weights},
            list(data.columns),
            message=f"weights column {weights!r} not found in data.",
        )
    from ._weighted_binary import weighted_binary_fit
    from .match import MatchEstimator

    cols = [treat, *covariates, weights] + ([outcome] if outcome else [])
    rows = data[list(dict.fromkeys(cols))].dropna().index
    X = data.loc[rows, covariates].to_numpy(dtype=float)
    X = MatchEstimator._expand_poly(X, int(ps_poly))
    t = data.loc[rows, treat].to_numpy(dtype=float)
    w = data.loc[rows, weights].to_numpy(dtype=float)
    model = str(ps_model).lower()
    if model not in ("logit", "probit"):
        raise _error(
            f"ps_model must be 'logit' or 'probit', got {ps_model!r}.",
            "Use ps_model='logit' or 'probit'.",
        )
    fit = weighted_binary_fit(X, t, w, model)
    name = "_pscore_weighted"
    while name in data.columns:
        name += "_"
    out = data.copy()
    out[name] = np.nan
    out.loc[rows, name] = fit["pscore"]
    return out, name
