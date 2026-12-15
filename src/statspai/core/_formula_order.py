"""Design columns in the order the formula writes its terms.

patsy groups the terms of a design by the numeric factors they contain and
puts the terms without one (pure categorical terms) first, so
``y ~ x + C(g)`` arrives as ``Intercept, C(g)[T.2], C(g)[T.3], x``. R's
``lm``, Stata's ``regress y x i.g`` and ``sp.feols`` keep the written order:
``x`` before the dummies. Coefficients read by position, regression tables
put side by side with R or Stata, and the rule "a collinear set loses its
later member" all depend on that order.

:func:`formula_ordered` permutes the columns of a patsy design into the
written order and returns it with a rebuilt ``DesignInfo`` whose terms are in
the same order. patsy's choice of coding (which factor is coded in full when
there is no intercept, which interactions keep which cells) is kept as it
is: only the columns move, so the column space and every estimate are
unchanged. The new ``DesignInfo`` is what the result stores, so
``patsy.build_design_matrices([design_info], newdata)`` (``predict``,
``margins``) rebuilds the columns in the same written order without any
separate permutation.

Within one written term the column order is patsy's (levels in sorted order,
interaction cells as patsy lays them out); terms patsy adds that the formula
does not write (none in practice) keep their place after the written ones.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

__all__ = ["formula_ordered", "written_term_permutation"]


def written_term_permutation(
    formula: str, design_info: Any
) -> Optional[Tuple[Any, List[int]]]:
    """The formula-ordered ``DesignInfo`` and the column permutation.

    Returns ``None`` when the design is already in written order or the
    terms of the formula cannot be matched with those of the design (the
    design is then left as patsy built it).
    """
    import patsy

    from ._formula_depth import shallow_formula

    terms = list(getattr(design_info, "terms", None) or [])
    if len(terms) < 2:
        return None
    try:
        desc = patsy.ModelDesc.from_formula(shallow_formula(formula))
    except (patsy.PatsyError, SyntaxError, ValueError, TypeError):
        # a formula patsy built but this simpler reading cannot parse:
        # keep patsy's order (the module docstring)
        return None
    written = list(desc.rhs_termlist)
    rank: Dict[Any, int] = {}
    for pos, term in enumerate(written):
        rank.setdefault(term, pos)
    keyed = [
        (rank.get(term, len(written) + pos), pos, term)
        for pos, term in enumerate(terms)
    ]
    ordered = [t for _, _, t in sorted(keyed, key=lambda r: (r[0], r[1]))]
    if ordered == terms:
        return None
    slices = design_info.term_slices
    perm: List[int] = []
    for term in ordered:
        sl = slices[term]
        perm.extend(range(sl.start, sl.stop))
    if sorted(perm) != list(range(len(design_info.column_names))):
        return None
    names = [design_info.column_names[j] for j in perm]
    codings = OrderedDict((t, design_info.term_codings[t]) for t in ordered)
    info = patsy.DesignInfo(
        names, factor_infos=design_info.factor_infos, term_codings=codings
    )
    return info, perm


def formula_ordered(X: Any, formula: str) -> Any:
    """``X`` (a patsy design) with its columns in written term order.

    Accepts the ``DataFrame`` (``return_type='dataframe'``) and the
    ``DesignMatrix`` patsy returns; anything without a ``design_info`` is
    returned unchanged.
    """
    info = getattr(X, "design_info", None)
    if info is None:
        return X
    found = written_term_permutation(formula, info)
    if found is None:
        return X
    new_info, perm = found
    if hasattr(X, "iloc"):
        out = X.iloc[:, perm]
        out.design_info = new_info
        return out
    import patsy

    return patsy.DesignMatrix(np.asarray(X)[:, perm], new_info)
