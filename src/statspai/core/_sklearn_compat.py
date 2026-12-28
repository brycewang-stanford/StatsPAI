"""Logistic regressions that mean the same thing on every scikit-learn.

scikit-learn changed how the penalty of ``LogisticRegression`` is written three
times:

* before 1.8 it is ``penalty='l1' / 'l2' / None`` (``'none'`` before 1.2)
  and ``C``;
* 1.8 deprecates ``penalty`` for ``l1_ratio`` (``C=inf`` is no penalty);
* 1.10 removes ``penalty`` and deprecates ``C`` for ``alpha = 1 / C``.

The objective is the same throughout, so the constructor here takes the
penalty as ``C`` and ``l1`` and spells it for the installed version. The
signature is read rather than the version number. The cross-validated logit is
``core/_logit_cv.py``.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict

import numpy as np

__all__ = ["logistic_regression"]


def _penalty_kwargs(params: Any, *, C: float, l1: bool) -> Dict[str, Any]:
    """The penalty of ``LogisticRegression`` in the installed spelling."""
    kwargs: Dict[str, Any] = {}
    old = "penalty" in params and params["penalty"].default != "deprecated"
    if old:
        if np.isinf(C):
            # penalty=None since 1.2, the string 'none' before
            import sklearn

            major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
            return {"penalty": None if (major, minor) >= (1, 2) else "none"}
        kwargs["penalty"] = "l1" if l1 else "l2"
    elif l1:
        kwargs["l1_ratio"] = 1.0
    if "alpha" in params:
        kwargs["alpha"] = 1.0 / C  # 0.0 at C = inf
    else:
        kwargs["C"] = C
    return kwargs


def logistic_regression(*, C: float = 1.0, l1: bool = False, **kwargs: Any) -> Any:
    """``LogisticRegression`` with inverse penalty ``C`` (``inf``: none)."""
    from sklearn.linear_model import LogisticRegression

    params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs.setdefault("random_state", 0)  # never the global generator
    return LogisticRegression(**_penalty_kwargs(params, C=C, l1=l1), **kwargs)


def is_unpenalized(params: Dict[str, Any]) -> bool:
    """Whether the ``get_params()`` of a ``LogisticRegression`` have no penalty.

    ``C=inf`` or ``penalty=None``, and ``alpha=0`` from scikit-learn 1.10,
    where ``C`` reads ``'deprecated'``.
    """
    inverse = params.get("C")
    if isinstance(inverse, (int, float)) and np.isinf(inverse):
        return True
    if params.get("penalty", "l2") is None:
        return True
    return bool(params.get("alpha", 1.0) == 0)
