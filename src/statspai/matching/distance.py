"""Treated-by-control distance matrices for optimal matching.

:func:`match_distance` builds the matrix that the optimal matchers
minimise over, as a sum of terms: rank-based or ordinary Mahalanobis
distances, penalties for differing on a nominal covariate, penalised
calipers, integer and quantile penalties. These are the building blocks of
``DOS2`` (``mahal``, ``smahal``, ``addcaliper``, ``addalmostexact``) and
``iTOS`` (``addMahal``, ``addNearExact``, ``addcaliper``, ``addinteger``,
``addquantile``) [@rosenbaum2010design]. The result is a labelled
DataFrame that :func:`statspai.optimal_match`, :func:`statspai.full_match`
and :func:`statspai.two_criteria_match` accept in place of covariates.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from .two_criteria import Term, _fit_pscore, _numeric, _prepare, _sum_terms

__all__ = ["match_distance"]


def match_distance(
    data: pd.DataFrame,
    treat: str,
    terms: Union[Term, Sequence[Term]],
    *,
    ps: Union[str, Sequence[str], None] = None,
) -> pd.DataFrame:
    """Treated-by-control distance matrix built from cost terms.

    Each term is a dict; the matrix is their sum, taken in the order
    given. Pass the result to :func:`statspai.optimal_match` or
    :func:`statspai.full_match` (``distance=``), or to
    :func:`statspai.two_criteria_match` (``pair=`` / ``balance=``).

    Parameters
    ----------
    data : DataFrame
        One row per unit. Rows with a missing ``treat`` are ignored. The
        index labels name the rows and columns of the result.
    treat : str
        0/1 treatment indicator.
    terms : dict or list of dict
        Each with a ``"type"`` and the column(s) it is ``"on"``:

        * ``{"type": "mahalanobis", "on": [...], "rank": True}``: squared
          rank-based Mahalanobis distance (``DOS2::smahal``,
          ``iTOS::addMahal``); ``"rank": False`` gives the squared
          Mahalanobis distance with the whole-sample covariance and its
          Moore-Penrose inverse (``DOS2::mahal``).
        * ``{"type": "near_exact", "on": col, "penalty": p}``: ``p`` when
          the two units differ (``iTOS::addNearExact``). ``"mult": m``
          instead of ``"penalty"`` makes ``p`` equal ``m`` times the
          largest entry of the terms before it (``DOS2::addalmostexact``).
        * ``{"type": "caliper", "on": col, "width": w, "penalty": p,
          "two_step": True}``: ``p`` when treated minus control is beyond
          the caliper and ``p`` more beyond twice the caliper
          (``iTOS::addcaliper``). ``w`` is a half-width or a pair
          ``(low, high)``; ``"sd": c`` gives a half-width of ``c``
          standard deviations of the column; the default is 0.2 standard
          deviations. ``"linear": True`` charges ``p`` times the distance
          beyond the caliper instead (``DOS2::addcaliper``).
        * ``{"type": "integer", "on": col, "penalty": p}``: ``p`` times
          the absolute difference (``iTOS::addinteger``).
        * ``{"type": "quantile", "on": col, "probs": [...], "penalty":
          p}``: the integer penalty on the covariate cut at its quantiles
          (``iTOS::addquantile``).

        Penalties default to 1000.
    ps : str or list of str, optional
        A column holding a propensity score, or covariates of a logistic
        regression fitted to make one; either way a term can then refer to
        the column ``"pscore"``.

    Returns
    -------
    DataFrame
        Shape ``(n_treated, n_control)``. The index holds the labels of
        the treated rows and the columns those of the controls, both in
        data order. ``attrs['treat']`` names the treatment column.

    Notes
    -----
    Distances are used as computed. Mahalanobis terms are squared
    distances, as ``DOS2`` and ``iTOS`` return them.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"age": rng.normal(50, 10, 40),
    ...                    "female": rng.integers(0, 2, 40)})
    >>> df["z"] = (np.arange(40) % 4 == 0).astype(int)
    >>> D = sp.match_distance(df, "z", [
    ...     {"type": "mahalanobis", "on": ["age", "female"]},
    ...     {"type": "near_exact", "on": "female", "penalty": 100}])
    >>> D.shape
    (10, 30)
    >>> fit = sp.optimal_match(df.assign(y=df.age), "z", "y", distance=D)
    >>> fit.n_matched
    10

    References
    ----------
    [@rosenbaum2010design], [@zhang2023matching]
    """
    frame, treated = _prepare(data, treat, "match_distance")
    if frame.index.has_duplicates:
        raise MethodIncompatibility(
            "match_distance: the index of data has duplicate labels, so the "
            "rows and columns of the matrix could not name the units.",
            recovery_hint="Call data.reset_index(drop=True) first.",
        )
    if terms is None or (not isinstance(terms, Mapping) and len(terms) == 0):
        raise MethodIncompatibility(
            "match_distance: give at least one term.",
            recovery_hint="For instance terms=[{'type': 'mahalanobis', "
            "'on': ['x1', 'x2']}].",
        )
    if isinstance(terms, np.ndarray):
        raise MethodIncompatibility(
            "match_distance: terms must be dicts; a matrix is already a " "distance.",
            recovery_hint="Pass the matrix to the matcher directly.",
        )
    if ps is not None:
        frame = frame.copy()
        if isinstance(ps, str):
            frame["pscore"] = _numeric(frame, ps, "ps")
        else:
            frame["pscore"] = _fit_pscore(frame, treated, list(ps))
    term_list: Sequence[Term] = [terms] if isinstance(terms, Mapping) else terms
    cost = _sum_terms(term_list, frame, treated, "terms")
    out = pd.DataFrame(cost, index=frame.index[treated], columns=frame.index[~treated])
    out.attrs["treat"] = treat
    return out


def user_distance(
    distance: Any,
    index: pd.Index,
    treated: np.ndarray,
    kept: np.ndarray,
    caller: str,
) -> np.ndarray:
    """A user distance as a treated-by-control matrix of the kept rows.

    ``index`` and ``treated`` describe the rows of the data that have a
    treatment value, in data order: an unlabelled matrix has one row per
    treated unit and one column per control among them. ``kept`` marks
    the rows the matcher uses (after dropping missing values). A DataFrame
    is aligned on its labels, an array by position. ``inf`` forbids a
    pairing; ``nan`` and negative entries are refused.
    """
    treated = np.asarray(treated, dtype=bool)
    kept = np.asarray(kept, dtype=bool)
    if isinstance(distance, pd.DataFrame):
        if index.has_duplicates:
            raise MethodIncompatibility(
                f"{caller}: the index of data has duplicate labels, so a "
                "labelled distance matrix cannot be aligned with it.",
                recovery_hint="Call data.reset_index(drop=True) and rebuild "
                "the matrix.",
            )
        if distance.index.has_duplicates or distance.columns.has_duplicates:
            raise MethodIncompatibility(
                f"{caller}: the distance matrix has duplicate labels.",
                recovery_hint="Label each unit once.",
            )
        t_lab, c_lab = index[kept & treated], index[kept & ~treated]
        missing_t = t_lab.difference(distance.index)
        missing_c = c_lab.difference(distance.columns)
        if len(missing_t) or len(missing_c):
            raise MethodIncompatibility(
                f"{caller}: the distance matrix has no row for "
                f"{len(missing_t)} treated unit(s) and no column for "
                f"{len(missing_c)} control(s) of the data.",
                recovery_hint="Rows must be labelled by the treated units' "
                "index labels and columns by the controls'; build it with "
                "sp.match_distance on the same data.",
                diagnostics={
                    "missing_treated": [str(v) for v in missing_t[:5]],
                    "missing_control": [str(v) for v in missing_c[:5]],
                },
            )
        mat = distance.loc[t_lab, c_lab].to_numpy(dtype=float)
    else:
        try:
            mat = np.asarray(distance, dtype=float)
        except (TypeError, ValueError):
            raise MethodIncompatibility(
                f"{caller}: distance must be a numeric matrix or DataFrame.",
                recovery_hint="Build one with sp.match_distance.",
            ) from None
        shape: Tuple[int, int] = (int(treated.sum()), int((~treated).sum()))
        if mat.shape != shape:
            raise MethodIncompatibility(
                f"{caller}: the distance matrix has shape {mat.shape}; the "
                f"data have {shape[0]} treated units and {shape[1]} controls.",
                recovery_hint="Rows are the treated units and columns the "
                "controls, each in data order; or pass a DataFrame labelled "
                "by the index (sp.match_distance).",
            )
        mat = mat[np.ix_(kept[treated], kept[~treated])]
    if np.isnan(mat).any() or (mat < 0).any():
        raise MethodIncompatibility(
            f"{caller}: distances must be non-negative and not NaN.",
            recovery_hint="Use inf to forbid a pairing.",
        )
    return np.asarray(mat, dtype=float)
