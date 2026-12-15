"""Covariate interactions of the single-equation mediation functions.

``sp.mediate``, ``sp.four_way_decomposition`` and ``sp.mediate_paths`` take
them in two spellings: the arguments ``treat_by_covariates`` (``cxd`` in
Stata ``cmed``) and ``mediator_by_covariates`` (``cxm``), or formula terms
``'d:x'`` / ``'m:x'`` in ``covariates``. This module turns both into lists of
covariate names.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union

from ..exceptions import MethodIncompatibility

BoolOrList = Union[bool, Sequence[str]]


def split_terms(
    covariates: Optional[Sequence[Any]],
    treat: str,
    mediators: Sequence[str],
    treat_by: BoolOrList,
    mediator_by: BoolOrList,
    columns: Sequence[Any],
    function: str,
) -> Tuple[List[Any], List[Any], List[Any]]:
    """(plain covariates, those times treatment, those times mediator).

    A product with several mediators applies to all of them, so ``'m1:x'``
    is accepted only when there is one mediator.
    """
    plain: List[Any] = []
    by_d: List[Any] = []
    by_m: List[Any] = []
    known = set(columns)
    for c in covariates or []:
        if not isinstance(c, str) or ":" not in c or c in known:
            plain.append(c)
            continue
        parts = [p.strip() for p in c.split(":")]
        if len(parts) == 2 and treat in parts:
            other = parts[1] if parts[0] == treat else parts[0]
            if other not in mediators:
                by_d.append(other)
                continue
            raise MethodIncompatibility(
                f"{function}: {c!r} is the treatment-mediator product.",
                recovery_hint="Use interaction=True for it.",
            )
        if len(parts) == 2 and len(mediators) == 1 and mediators[0] in parts:
            by_m.append(parts[1] if parts[0] == mediators[0] else parts[0])
            continue
        raise MethodIncompatibility(
            f"{function}: cannot read the covariate term {c!r}.",
            recovery_hint="Products with the treatment or the mediator are "
            f"accepted ('{treat}:x'); build any other product as a column.",
            diagnostics={"term": c},
        )
    flags: List[Tuple[BoolOrList, List[Any], str]] = [
        (treat_by, by_d, "treat_by_covariates"),
        (mediator_by, by_m, "mediator_by_covariates"),
    ]
    for flag, into, name in flags:
        if flag is True:
            into.extend(p for p in plain if p not in into)
        elif flag is not False and flag is not None:
            named = [flag] if isinstance(flag, str) else list(flag)
            into.extend(p for p in named if p not in into)
        unknown = [p for p in into if p not in plain]
        if unknown:
            raise MethodIncompatibility(
                f"{function}: {name} uses {unknown}, which the covariates do "
                "not include as main effects.",
                recovery_hint="Add the main effect to covariates=.",
                diagnostics={"unknown": unknown, "covariates": plain},
            )
    return plain, by_d, by_m
