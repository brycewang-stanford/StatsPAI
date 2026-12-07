"""Sample-size solvers shared by :func:`sp.power` (private).

* :func:`add_per_arm` reports, for two-arm designs with equal allocation,
  the per-arm size rounded up (Stata ``power twomeans``: ``N1 = N2 =
  ceil(N_frac / 2)``) and the fractional total.
* :func:`solve_cluster_size` solves a cluster-randomized design for the
  cluster size at a given number of clusters (Stata ``power twomeans,
  cluster k1() k2()``).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict

from scipy.optimize import brentq

from ..exceptions import ConvergenceFailure, MethodIncompatibility


def add_per_arm(
    result: Any,
    power_at: Callable[[float], float],
    lo: int,
    n_required: int,
    target: float,
    design: str,
) -> None:
    """Attach ``n_exact`` and the rounded-up per-arm size to ``result.params``.

    ``n_required`` is the smallest integer total reaching ``target``; the
    smallest per-arm size ``m`` with ``power(2 m) >= target`` is therefore
    ``ceil(n_required / 2)``.
    """
    lo_f = max(float(lo), 0.5)
    if power_at(lo_f) < target <= power_at(float(n_required)):
        n_exact = brentq(
            lambda x: power_at(x) - target,
            lo_f,
            float(n_required),
            xtol=1e-10,
            rtol=1e-14,
        )
    else:
        n_exact = float(n_required)
    per_arm = int(math.ceil(n_required / 2))
    key = "n_clusters_per_arm" if design == "cluster_rct" else "n_per_arm"
    result.params["n_exact"] = float(n_exact)
    result.params[key] = per_arm
    result.params["n_total_per_arm_rounded"] = 2 * per_arm


def solve_cluster_size(
    func: Callable[..., Any],
    n_clusters: Any,
    effect_size: Any,
    target: float,
    kwargs: Dict[str, Any],
) -> Any:
    """Smallest cluster size reaching ``target`` power with ``n_clusters``."""
    try:
        k = float(n_clusters)
        es = float(effect_size)
    except TypeError:
        raise MethodIncompatibility(
            "cluster_size=None solves for one cluster size: pass scalar n= and "
            "effect_size=.",
            recovery_hint="Loop over the values instead.",
        ) from None

    def power_at(m: float) -> float:
        res = func(n_clusters=k, cluster_size=m, effect_size=es, **kwargs)
        return float(res.power)

    if power_at(1e9) < target:
        icc = kwargs.get("icc")
        raise ConvergenceFailure(
            f"With {k:g} clusters no cluster size reaches power {target}: as "
            "the clusters grow the variance falls only to its between-cluster "
            "part (icc).",
            recovery_hint="Add clusters (solve n=None for the number of "
            "clusters) or revisit effect_size / icc.",
            diagnostics={"n_clusters": k, "icc": icc, "power_target": target},
        )
    if power_at(1.0) >= target:
        m_exact = 1.0
    else:
        m_exact = brentq(
            lambda m: power_at(m) - target, 1.0, 1e9, xtol=1e-10, rtol=1e-14
        )
    m_int = int(math.ceil(m_exact - 1e-9))
    result = func(n_clusters=n_clusters, cluster_size=m_int, effect_size=es, **kwargs)
    result.params["cluster_size_exact"] = float(m_exact)
    result.params["cluster_size"] = m_int
    result.params["power_target"] = target
    return result
