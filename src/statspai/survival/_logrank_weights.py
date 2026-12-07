"""Weights of the weighted log-rank family behind :func:`sp.logrank_test`.

Every test of the family compares the observed with the expected events at
each distinct event time ``t_j``, multiplied by a weight ``w_j`` that depends
only on the pooled sample (the stratum, for a stratified test):

========== ======================================= ==========================
``test``   ``w_j``                                 Stata ``sts test``
========== ======================================= ==========================
logrank    ``1``                                   ``logrank`` (default)
wilcoxon   ``n_j`` (number at risk)                ``wilcoxon`` (Breslow /
                                                   Gehan)
tware      ``sqrt(n_j)``                           ``tware`` (Tarone-Ware)
peto       ``prod_{i <= j} (1 - d_i / (n_i + 1))`` ``peto`` (Peto-Peto-
                                                   Prentice)
========== ======================================= ==========================

The Fleming-Harrington ``S(t-)^rho`` weight (``rho=``) is the pooled
Kaplan-Meier curve just before ``t_j``; the Peto-Peto-Prentice weight is a
different estimate of the survivor function (``n + 1`` in the denominator,
evaluated *at* ``t_j``), so ``test='peto'`` and ``rho=1`` are different
statistics.
"""

from __future__ import annotations

import numpy as np

from ..exceptions import MethodIncompatibility

LOGRANK_TESTS = ("logrank", "wilcoxon", "tware", "peto")


def check_test(test: object, rho: float) -> str:
    """Canonical ``test`` name; refuse a combination with ``rho != 0``."""
    name = str(test).strip().lower() if isinstance(test, str) else None
    if name not in LOGRANK_TESTS:
        raise MethodIncompatibility(
            f"logrank_test: test={test!r} is not available.",
            recovery_hint="Use one of 'logrank', 'wilcoxon', 'tware', 'peto'.",
            diagnostics={"test": repr(test), "allowed": list(LOGRANK_TESTS)},
        )
    if name != "logrank" and rho != 0.0:
        raise MethodIncompatibility(
            f"logrank_test: rho={rho} and test={name!r} are two different "
            "weightings and cannot be combined.",
            recovery_hint="Pass rho= for a Fleming-Harrington S(t-)^rho "
            "weight, or test= for the Stata sts test weights, not both.",
            diagnostics={"rho": rho, "test": name},
        )
    return name


def event_time_weights(
    test: str, rho: float, d_tot: np.ndarray, n_tot: np.ndarray
) -> np.ndarray:
    """Weight at each distinct event time of one stratum.

    ``d_tot`` and ``n_tot`` are the pooled events and number at risk at the
    event times, in increasing time order.
    """
    if test == "wilcoxon":
        return np.asarray(n_tot, dtype=float)
    if test == "tware":
        w: np.ndarray = np.sqrt(np.asarray(n_tot, dtype=float))
        return w
    if test == "peto":
        return np.asarray(np.cumprod(1.0 - d_tot / (n_tot + 1.0)), dtype=float)
    if rho == 0.0:
        return np.ones(len(d_tot))
    # left-continuous pooled Kaplan-Meier: S(t-) at each event time
    surv = np.cumprod(1.0 - d_tot / n_tot)
    return np.asarray(np.concatenate([[1.0], surv[:-1]]) ** rho, dtype=float)
