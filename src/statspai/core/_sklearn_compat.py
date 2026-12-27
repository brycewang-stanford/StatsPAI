"""Logistic regressions that mean the same thing on every scikit-learn.

scikit-learn changed how the penalty of ``LogisticRegression`` and
``LogisticRegressionCV`` is written three times:

* before 1.8 it is ``penalty='l1' / 'l2' / None`` (``'none'`` before 1.2)
  and ``C``;
* 1.8 deprecates ``penalty`` for ``l1_ratio`` (``C=inf`` is no penalty);
* 1.10 removes ``penalty`` and deprecates ``C`` for ``alpha = 1 / C`` (and
  ``Cs`` for ``alphas``).

The objective is the same throughout, so the two constructors here take the
penalty as ``C`` and ``l1`` and spell it for the installed version. The
signature is read rather than the version number. They also fix the
cross-validation score to accuracy, the default up to 1.10: 1.11 changes
that default to the log loss, which picks another penalty and so moves
every estimate that uses the cross-validated learner.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict

import numpy as np

__all__ = ["logistic_regression", "logistic_regression_cv"]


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


def logistic_regression_cv(*, l1: bool = False, **kwargs: Any) -> Any:
    """``LogisticRegressionCV`` over scikit-learn's 10 default penalties
    (``1e-4`` to ``1e4``), chosen by cross-validated accuracy. With ``l1``
    the solver is ``liblinear`` and the intercept is not penalised."""
    from sklearn.linear_model import LogisticRegressionCV

    params = inspect.signature(LogisticRegressionCV.__init__).parameters
    kwargs.setdefault("scoring", "accuracy")
    kwargs.setdefault("random_state", 0)  # never the global generator
    if "penalty" in params and params["penalty"].default != "deprecated":
        kwargs["penalty"] = "l1" if l1 else "l2"
    else:
        kwargs["l1_ratios"] = (1.0,) if l1 else (0.0,)
        legacy = params.get("use_legacy_attributes")
        if legacy is not None and legacy.default == "warn":
            # 1.8 and 1.9 warn unless the attribute layout is chosen; the
            # later default is False
            kwargs["use_legacy_attributes"] = False
    if l1:
        from ._unit_learners import LassoLogitCV

        kwargs = {"solver": "liblinear", "intercept_scaling": 1e4, **kwargs}
        return LassoLogitCV(**kwargs)
    return LogisticRegressionCV(**kwargs)
