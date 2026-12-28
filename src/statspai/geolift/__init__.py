"""Geo-experiment ("geo-lift") causal measurement.

Estimates the incremental lift of an intervention switched on in a set of
treated geographies, against a synthetic counterfactual built from the untreated
geographies. See :func:`geolift`.
"""

from __future__ import annotations

import inspect
import sys
from types import ModuleType
from typing import Any

from .core import geolift

__all__ = ["geolift"]


class _CallableGeoliftModule(ModuleType):
    """Keeps ``sp.geolift(...)`` working after ``import statspai.geolift.core``.

    The subpackage has the name of its function and is loaded on demand, so
    importing it directly binds ``statspai.geolift`` to this module.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return geolift(*args, **kwargs)


sys.modules[__name__].__class__ = _CallableGeoliftModule
setattr(sys.modules[__name__], "__signature__", inspect.signature(geolift))
