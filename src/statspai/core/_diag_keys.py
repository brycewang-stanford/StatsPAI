"""One lookup for every spelling of a likelihood statistic.

``sp.logit`` stores ``'Pseudo R-squared'`` and ``'Log-Lik. (null)'``,
``sp.poisson`` / ``sp.nbreg`` ``'Pseudo R2'`` and ``'Log-Lik (null)'``, and
``sp.glm`` ``'Log-Likelihood (null)'``. The stored (and printed) names stay as
they are; ``result.diagnostics`` answers any of them, so one line of code
reads the statistic from every model.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = ["DiagnosticsDict", "SYNONYM_GROUPS", "with_key_synonyms"]

#: Spellings of one quantity. A group names the same number in every model.
SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("Pseudo R-squared", "Pseudo R2", "pseudo_r2", "McFadden R2"),
    ("Log-Likelihood", "Log-likelihood", "log_likelihood", "ll"),
    (
        "Log-Lik. (null)",
        "Log-Lik (null)",
        "Log-Likelihood (null)",
        "Log-likelihood (null)",
        "ll_null",
    ),
    ("Prob > chi2", "LR chi2 p-value"),
    ("AIC", "aic"),
    ("BIC", "bic"),
)
_GROUP_OF: Dict[str, Tuple[str, ...]] = {
    name: group for group in SYNONYM_GROUPS for name in group
}


class DiagnosticsDict(dict):
    """A ``dict`` whose ``[]`` and ``.get`` accept the synonyms of a key.

    Iteration, ``in``, ``len`` and equality see the stored keys only, so
    nothing is printed or exported twice.

    Examples
    --------
    >>> from statspai.core._diag_keys import DiagnosticsDict
    >>> d = DiagnosticsDict({"Pseudo R2": 0.2})
    >>> d["Pseudo R-squared"], d.get("pseudo_r2"), list(d)
    (0.2, 0.2, ['Pseudo R2'])
    """

    def _stored(self, key: Any) -> Optional[str]:
        group = _GROUP_OF.get(key, ()) if isinstance(key, str) else ()
        return next((k for k in group if dict.__contains__(self, k)), None)

    def __missing__(self, key: Any) -> Any:
        stored = self._stored(key)
        if stored is None:
            raise KeyError(key)
        return dict.__getitem__(self, stored)

    def get(self, key: Any, default: Any = None) -> Any:
        if not dict.__contains__(self, key):
            stored = self._stored(key)
            if stored is not None:
                return dict.__getitem__(self, stored)
        return dict.get(self, key, default)

    def copy(self) -> "DiagnosticsDict":
        return type(self)(self)


def with_key_synonyms(diagnostics: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """``diagnostics`` as a :class:`DiagnosticsDict` (subclasses are kept)."""
    if isinstance(diagnostics, dict) and type(diagnostics) is not dict:
        return diagnostics
    return DiagnosticsDict(diagnostics or {})
