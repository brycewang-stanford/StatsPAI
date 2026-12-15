"""Interventional effects of ``sp.mediate_interventional`` without simulation.

The outcome model is linear in the mediator and in the treatment-induced
confounders, also with the treatment x mediator product, so the mean of
``Y(a, G_a')`` needs only their conditional means::

    b0 + bD a + (bM + bDM a) E[M | a', C] + C'bC + E[L | a, C]'bL

averaged over the sample. The means come from a linear, logit, Poisson or
ordered logit model each.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from ..exceptions import MethodIncompatibility
from . import _densities as dens
from . import _med_core as mc

_FN = "mediate_interventional"
Effects = Tuple[float, float, float]


def families(
    models: Union[str, Mapping[str, str], None],
    names: List[str],
    values: np.ndarray,
) -> List[str]:
    """One model family per treatment-induced confounder."""
    if models is None:
        models = "linear"
    if isinstance(models, str):
        chosen = {c: models for c in names}
    else:
        unknown = sorted(set(models) - set(names))
        if unknown:
            raise MethodIncompatibility(
                f"{_FN}: confounder_models names {unknown}, which are not in "
                "tv_confounders.",
                recovery_hint=f"Use keys from {names}.",
            )
        chosen = {c: str(models.get(c, "linear")) for c in names}
    return [
        dens.check_family(values[:, j], chosen[c], c, _FN) for j, c in enumerate(names)
    ]


def exact_effects(
    interaction: bool, mediator_family: str, confounder_families: List[str]
) -> Callable[..., Effects]:
    """``compute(Y, D, M, C, L, rng)`` returning (IIE, IDE, total)."""

    def compute(
        Y: np.ndarray,
        D: np.ndarray,
        M: np.ndarray,
        C: np.ndarray,
        L: np.ndarray,
        rng: Optional[Any] = None,
    ) -> Effects:
        n = len(Y)
        w = np.ones(n)
        X = np.column_stack([w, D, M, C, L] + ([D * M] if interaction else []))
        mc.check_rank(X, "outcome model", _FN)
        b = mc.wls(X, Y, w)
        b_dm = float(b[-1]) if interaction else 0.0
        b_l = b[3 + C.shape[1] : 3 + C.shape[1] + L.shape[1]]
        Z = np.column_stack([w, D, C])
        at: Dict[float, np.ndarray] = {}
        for a in (0.0, 1.0):
            at[a] = Z.copy()
            at[a][:, 1] = a
        med = dens.fit_density(Z, M, w, mediator_family)
        m = {a: float(med.mean(at[a]).mean()) for a in at}
        l_part = {0.0: 0.0, 1.0: 0.0}
        for j, family in enumerate(confounder_families):
            fit = dens.fit_density(Z, L[:, j], w, family)
            for a in at:
                l_part[a] += float(b_l[j]) * float(fit.mean(at[a]).mean())

        def ey(a: float, ap: float) -> float:
            return float(b[1]) * a + (float(b[2]) + b_dm * a) * m[ap] + l_part[a]

        e11, e10, e00 = ey(1.0, 1.0), ey(1.0, 0.0), ey(0.0, 0.0)
        return e11 - e10, e10 - e00, e11 - e00

    return compute
