"""What to say when linearmodels refuses regressors that are close.

``linearmodels`` tests the rank of the design with the tolerance of
``numpy.linalg.matrix_rank`` and raises when it falls short. For two
regressors that differ in the sixth digit, or the cube of a calendar year, it
says that the fixed effects absorb them, which is not so.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, List

import numpy as np
import pandas as pd

from ..core._collinear import uncorrelated_basis
from ..exceptions import MethodIncompatibility

_REFUSALS = ("fully absorbed", "full column rank")


@contextmanager
def explain_close_columns(
    data: pd.DataFrame, regressors: List[str], entity: str, method: str
) -> Iterator[None]:
    """Turn such a refusal into one that names the cause and the way out."""
    try:
        yield
    except Exception as exc:
        if not any(text in str(exc) for text in _REFUSALS):
            raise
        work = data[[entity, *regressors]].dropna()
        X = work[regressors].to_numpy(dtype=float)
        X = X - X.mean(axis=0)
        if method in ("fe", "twoway"):
            means = pd.DataFrame(X).groupby(work[entity].to_numpy()).transform("mean")
            X = X - means.to_numpy()
        if uncorrelated_basis(X) is None:
            raise
        gram = np.corrcoef(X.T)
        vec = np.abs(np.linalg.eigh(gram)[1][:, 0])
        close = [regressors[j] for j in np.flatnonzero(vec >= 0.3 * vec.max())]
        instead = (
            f"sp.feols('y ~ x1 + x2 | {entity}')"
            if method in ("fe", "twoway")
            else "sp.regress" if method == "pooled" else None
        )
        raise MethodIncompatibility(
            f"sp.panel(method={method!r}): the regressors {close} are so close "
            "to collinear that linearmodels, which fits this model, takes them "
            "for copies. They are not, and the fixed effects do not absorb "
            "them.",
            recovery_hint=(
                "Leave one of them out, or centre a variable before taking its "
                "powers (year - 2010 instead of year)."
                + (f" {instead} estimates them as they are." if instead else "")
            ),
            diagnostics={"collinear": close, "method": method},
            alternative_functions=["sp.feols", "sp.regress"],
        ) from exc


__all__ = ["explain_close_columns"]
