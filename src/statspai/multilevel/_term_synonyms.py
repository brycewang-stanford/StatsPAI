"""
``Intercept`` as a synonym of ``_cons`` on mixed-model results.

``sp.mixed`` and the GLMM family label the constant ``_cons``, Stata's name
and the one their variance components use (``var(_cons|school)``), while
``sp.regress`` and most other estimators say ``Intercept``.  Lookups by
``Intercept`` (or ``const`` / ``(Intercept)``) work here too, without a
warning: neither name is being retired.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..core._term_names import TermAliasFrame, TermAliasSeries

__all__ = ["constant_name", "with_synonyms"]

_SYNONYMS = ("Intercept", "const", "(Intercept)")


def constant_name(name: str, labels: Any) -> str:
    """``_cons`` for a synonym of it that is not itself among ``labels``."""
    return str(_swap(name, labels))


def _swap(key: Any, labels: Any) -> Any:
    if isinstance(key, list):
        return [_swap(k, labels) for k in key]
    if isinstance(key, str) and key in _SYNONYMS and key not in labels:
        return "_cons"
    return key


class CoefSeries(TermAliasSeries):
    """Coefficient Series whose constant answers to every usual name.

    ``series[0]`` still reads by position: the p-values of these results
    were a bare array before 1.53.
    """

    def _translate(self, key: Any) -> Any:
        return _swap(key, self.index)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            return self.iloc[key]
        return super().__getitem__(key)


class CoefFrame(TermAliasFrame):
    """The same for covariance matrices and interval tables."""

    def _translate(self, key: Any) -> Any:
        if isinstance(key, tuple):
            return tuple(_swap(k, self.index) for k in key)
        return _swap(key, self.index)


def with_synonyms(obj: Any) -> Any:
    """``obj`` with synonym lookup when it has a ``_cons`` label."""
    if isinstance(obj, (CoefSeries, CoefFrame)):
        return obj
    if isinstance(obj, pd.Series) and "_cons" in obj.index:
        return CoefSeries(obj)
    if isinstance(obj, pd.DataFrame) and "_cons" in obj.index:
        return CoefFrame(obj)
    return obj
