"""Conditional-independence tests shared by ``pc_algorithm`` and ``fci``.

Both learners take the same ``ci_test=`` names, accept the same aliases
(the spellings of ``gCastle`` and ``causal-learn``), and cross-tabulate
categorical columns the same way. The categorical statistic itself lives
in :mod:`statspai.dag._ci_tests`, which ``DAG.test_implications`` also
uses, and the kernel test in :mod:`._kernels`, which :func:`kci_test` runs.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .._deferred import stats as sp_stats
from ..dag._ci_tests import discrete_ci_test
from ..exceptions import MethodIncompatibility

__all__ = [
    "DISCRETE_TESTS",
    "CI_TESTS",
    "canonical_ci_test",
    "encode_discrete",
    "discrete_pvalue",
    "kernel_pvalue",
    "check_ci_options",
]

#: Tests that cross-tabulate their columns.
DISCRETE_TESTS = ("chi-square", "g-test", "cressie-read")

#: Canonical names accepted by ``ci_test=``.
CI_TESTS = ("fisherz", "kci") + DISCRETE_TESTS

#: Other spellings: ``gCastle`` (``'chi2'``, ``'g2'``) and ``causal-learn``
#: (``'chisq'``, ``'gsq'``).
CI_ALIASES = {
    "fisher-z": "fisherz",
    "fisher_z": "fisherz",
    "chi2": "chi-square",
    "chisq": "chi-square",
    "chi_square": "chi-square",
    "x2": "chi-square",
    "g2": "g-test",
    "gsq": "g-test",
    "g_test": "g-test",
    "cressie_read": "cressie-read",
    "power-divergence": "cressie-read",
    "kernel": "kci",
}


def canonical_ci_test(name: str, function: str) -> str:
    """Return the canonical name of ``ci_test``, or raise."""
    key = str(name).strip().lower()
    key = CI_ALIASES.get(key, key)
    if key in CI_TESTS:
        return key
    raise MethodIncompatibility(
        f"{function}: ci_test={name!r} is not one of {CI_TESTS}. "
        f"Aliases: {sorted(CI_ALIASES)}.",
        recovery_hint=(
            "Use 'fisherz' for numeric data with linear relations, "
            "'kci' for numeric data with nonlinear relations, "
            "'chi-square', 'g-test' or 'cressie-read' for categorical data."
        ),
        diagnostics={"ci_test": name, "allowed": list(CI_TESTS)},
    )


def encode_discrete(
    frame: pd.DataFrame, var_names: Sequence[str], ci_test: str, function: str
) -> np.ndarray:
    """Category codes ``0 .. k-1`` of every column, refusing continuous ones."""
    wide = [c for c in var_names if frame[c].nunique() > 20]
    if wide:
        raise MethodIncompatibility(
            f"{function}: ci_test={ci_test!r} cross-tabulates "
            f"the columns, and {wide} take more than 20 distinct "
            "values.",
            recovery_hint=(
                "Bin them first (pd.qcut), drop them with "
                "variables=[...], or use ci_test='fisherz' on "
                "numeric data."
            ),
            diagnostics={"continuous_columns": wide},
        )
    X = np.empty((len(frame), len(var_names)), dtype=np.int64)
    for k, c in enumerate(var_names):
        X[:, k] = pd.factorize(frame[c], sort=True)[0]
    return X


def discrete_pvalue(X: np.ndarray, i: int, j: int, S: List[int], kind: str) -> float:
    """p-value of ``X_i _||_ X_j | X_S`` by a stratified contingency test.

    An independence no stratum can test (zero degrees of freedom) is not
    rejected: the p-value is 1.
    """
    strata = None
    if S:
        strata = np.unique(X[:, S], axis=0, return_inverse=True)[1].reshape(-1)
    stat, dof, _, _ = discrete_ci_test(X[:, i], X[:, j], strata, kind)
    return float(sp_stats.chi2.sf(stat, dof)) if dof else 1.0


def check_ci_options(
    options: Optional[Mapping[str, Any]], ci_test: str, function: str
) -> Dict[str, Any]:
    """Options of the kernel test; the other tests take none."""
    from ._kernels import check_kci_options

    if not options:
        return {}
    if ci_test != "kci":
        raise MethodIncompatibility(
            f"{function}: ci_options= is for ci_test='kci'; "
            f"ci_test={ci_test!r} takes no options.",
            recovery_hint="Drop ci_options= or pass ci_test='kci'.",
            diagnostics={"ci_test": ci_test, "ci_options": dict(options)},
        )
    return check_kci_options(dict(options), function)


def kernel_pvalue(
    X: np.ndarray, options: Mapping[str, Any]
) -> Callable[[int, int, List[int]], float]:
    """``p(x, y, S)`` by the kernel conditional independence test.

    A search asks for the same test from both ends of an edge and, in FCI,
    again in the Possible-D-SEP pass; each is computed once.
    """
    from ._kernels import KernelCITest

    engine = KernelCITest(X, **dict(options))
    known: Dict[Any, float] = {}

    def pvalue(x: int, y: int, S: List[int]) -> float:
        key = (min(x, y), max(x, y), tuple(sorted(S)))
        if key not in known:
            known[key] = engine.pvalue(key[0], key[1], key[2])
        return known[key]

    return pvalue
