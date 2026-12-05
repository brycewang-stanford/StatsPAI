"""Outer-product-of-gradients variance for the count models.

``sp.poisson`` / ``sp.nbreg`` resolve ``robust=`` through the shared Stata
grammar (``core._vcov_spec.parse_se_request``), whose vocabulary has no
``opg``. Stata's ``vce(opg)`` (and R ``sandwich::vcovOPG``) is the inverse of
the summed outer products of the per-observation scores, ``(S'S)^{-1}``,
without a sandwich around it. The request is taken out here before the
shared parser sees it.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility, NumericalInstability

_VCE_WRAPPER = re.compile(r"^\s*vce\s*\((?P<body>.*)\)\s*$", re.IGNORECASE)


def split_opg_request(
    robust: Any, cluster: Any, weights: Optional[str], function: str
) -> Tuple[Any, bool]:
    """Return ``(robust, is_opg)``: ``'nonrobust'`` stands in for an OPG
    request so the shared parser accepts it.

    OPG is refused with ``cluster=`` (Stata has no clustered OPG) and with
    ``weights=`` (not implemented here).
    """
    if not isinstance(robust, str):
        return robust, False
    text = robust.strip()
    wrapped = _VCE_WRAPPER.match(text)
    if wrapped is not None:
        text = wrapped.group("body").strip()
    if text.lower() != "opg":
        return robust, False
    if cluster is not None:
        raise MethodIncompatibility(
            f"{function}: vce='opg' cannot be combined with cluster=.",
            recovery_hint="Use vce='cluster <var>' for clustered standard errors.",
            diagnostics={"robust": robust, "cluster": str(cluster)},
        )
    if weights is not None:
        raise MethodIncompatibility(
            f"{function}: vce='opg' is not implemented with weights=.",
            recovery_hint="Drop weights=, or use the model-based or robust variance.",
            diagnostics={"robust": robust, "weights": weights},
        )
    return "nonrobust", True


def opg_vcov(scores: np.ndarray, function: str) -> np.ndarray:
    """``(S'S)^{-1}`` from the ``(n, k)`` per-observation scores."""
    S = np.asarray(scores, dtype=float)
    meat = S.T @ S
    try:
        return np.asarray(np.linalg.inv(meat), dtype=float)
    except np.linalg.LinAlgError as exc:
        raise NumericalInstability(
            f"{function}: the outer product of the scores is singular, so "
            "the OPG variance is not defined.",
            recovery_hint="Use the model-based (OIM) or robust variance.",
        ) from exc
