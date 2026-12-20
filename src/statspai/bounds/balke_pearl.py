"""
Balke-Pearl (1997) bounds for the ATE under a binary instrumental
variable, binary treatment and binary outcome.

Setting
-------
* Z, D, Y all binary ({0, 1}).
* Z ⊥ (Y(0), Y(1), D(0), D(1)) (instrument exogeneity).

Without further assumptions the ATE is **not** point-identified but
the tight upper and lower bounds are closed-form functions of the
joint distribution P(Y=y, D=d | Z=z). Balke & Pearl (1997) derived

.. math::

   \\ell_{BP} \\le ATE \\le u_{BP},

with

.. math::

   u_{BP} = \\min\\{ \\, ...\\, \\}, \\quad \\ell_{BP} = \\max\\{ \\, ...\\, \\},

where each argument is a sum of four joint probabilities. The exact
forms are taken from Balke-Pearl (1997, eq. 14-15) and Richardson
& Robins (2014, §3).

The model restricts the observed cells: for each ``d`` the sum over ``y`` of
``max_z P(Y=y, D=d | Z=z)`` cannot exceed one (the instrumental
inequality). Monotonicity (no defiers, Imbens & Angrist 1994) restricts them
further. When the cells satisfy the second set, the bounds with and without
monotonicity are the same numbers, so monotonicity does not tighten the
bounds on the ATE. When they do not, no-defier bounds do not exist.

References
----------
Balke, A. & Pearl, J. (1997). "Bounds on treatment effects from
studies with imperfect compliance." *JASA*, 92(439), 1171-1176. [@balke1997bounds]

Richardson, T. S. & Robins, J. M. (2014). "ACE bounds; SEMs with
equilibrium conditions." *Statistical Science*, 29(4), 363-396. [@richardson2014bounds]
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import AssumptionWarning


@dataclass
class BalkePearlResult(ResultProtocolMixin):
    """Result of :func:`statspai.balke_pearl`.

    Fields: ``lower``, ``upper``, ``width``, ``lower_monotone``,
    ``upper_monotone``, ``joint_probs``, ``n_obs``, ``iv_inequality``,
    ``monotonicity_inequality``, ``detail``.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.integers(0, 2, 400)
    >>> d = (z & (rng.random(400) < 0.8)).astype(int)
    >>> y = (rng.random(400) < 0.3 + 0.4 * d).astype(int)
    >>> res = sp.balke_pearl(pd.DataFrame({"y": y, "d": d, "z": z}),
    ...                      y="y", treat="d", instrument="z")
    >>> isinstance(res, sp.BalkePearlResult)
    True
    """

    lower: float
    upper: float
    width: float
    lower_monotone: float
    upper_monotone: float
    joint_probs: pd.DataFrame
    n_obs: int
    detail: Dict[str, Any] = field(default_factory=dict)
    iv_inequality: Optional[bool] = None
    monotonicity_inequality: Optional[bool] = None

    def summary(self) -> str:
        def said(holds: Optional[bool]) -> str:
            return "not checked" if holds is None else "hold" if holds else "VIOLATED"

        return (
            "Balke-Pearl ATE bounds\n"
            "----------------------\n"
            f"  N            : {self.n_obs}\n"
            f"  [lower, upper] (no monotonicity) : [{self.lower:+.4f}, "
            f"{self.upper:+.4f}]\n"
            f"  width                              : {self.width:.4f}\n"
            f"  [lower, upper] (monotone)          : [{self.lower_monotone:+.4f}, "
            f"{self.upper_monotone:+.4f}]\n"
            f"  instrumental inequalities          : {said(self.iv_inequality)}\n"
            "  monotonicity inequalities          : "
            f"{said(self.monotonicity_inequality)}"
        )

    def __repr__(self) -> str:  # pragma: no cover
        return f"BalkePearlResult([{self.lower:+.4f}, {self.upper:+.4f}])"


def _joint_probs(df: pd.DataFrame, y: str, d: str, z: str) -> np.ndarray:
    """Return P(Y=y, D=d | Z=z) as a (2,2,2) tensor indexed [z, d, y]."""
    P = np.zeros((2, 2, 2))
    for zi in (0, 1):
        sub = df[df[z] == zi]
        nz = max(len(sub), 1)
        for di in (0, 1):
            for yi in (0, 1):
                P[zi, di, yi] = float(((sub[d] == di) & (sub[y] == yi)).sum()) / nz
    return P


#: the inequalities compare ratios of counts, so an exact tie can miss by a
#: few units in the last place
_INEQ_TOL = 1e-12


def _iv_inequality_sums(P: np.ndarray) -> np.ndarray:
    """``sum_y max_z P(Y=y, D=d | Z=z)`` for d = 0, 1; at most one under IV."""
    return np.asarray(P.max(axis=0).sum(axis=1), dtype=float)


def _monotone_gap(P: np.ndarray, z_hi: int, z_lo: int) -> float:
    """Largest violation of the no-defier inequalities, 0 when they hold.

    Without defiers ``P(Y=y, D=1 | z)`` is larger in the high take-up arm and
    ``P(Y=y, D=0 | z)`` in the other, for both values of ``y``.
    """
    return float(
        max((P[z_lo, 1] - P[z_hi, 1]).max(), (P[z_hi, 0] - P[z_lo, 0]).max(), 0.0)
    )


def _sharp_bounds(P: np.ndarray) -> Tuple[float, float]:
    """Balke-Pearl bounds on the ATE from the cells ``P[z, d, y]``."""

    # p(y, d, z) = P(Y=y, D=d | Z=z).
    def p(yv: int, dv: int, zv: int) -> float:
        return float(P[zv, dv, yv])

    # Balke-Pearl (1997) sharp bounds on ATE = E[Y(1) - Y(0)]: the lower
    # bound is the maximum of eight linear expressions in p, the upper bound
    # the minimum of eight. They are the vertices of the linear program over
    # the 16 (compliance type) x (outcome response type) cells, and
    # tests/reference_parity/test_oct2026_correctness_fixes.py checks them
    # against that program solved directly.
    #
    # correctness fix (2026-10): this block used to carry five expressions
    # per side, three of them not Balke-Pearl terms. On random valid IV
    # models the reported interval differed from the sharp one 87% of the
    # time and excluded the true ATE about 5% of the time.
    lower_terms = [
        p(1, 1, 1) + p(0, 0, 0) - 1.0,
        p(1, 1, 0) + p(0, 0, 1) - 1.0,
        p(1, 1, 0) - p(1, 1, 1) - p(1, 0, 1) - p(0, 1, 0) - p(1, 0, 0),
        p(1, 1, 1) - p(1, 1, 0) - p(1, 0, 0) - p(0, 1, 1) - p(1, 0, 1),
        -p(0, 1, 1) - p(1, 0, 1),
        -p(0, 1, 0) - p(1, 0, 0),
        p(0, 0, 1) - p(0, 1, 1) - p(1, 0, 1) - p(0, 1, 0) - p(0, 0, 0),
        p(0, 0, 0) - p(0, 1, 0) - p(1, 0, 0) - p(0, 1, 1) - p(0, 0, 1),
    ]
    upper_terms = [
        1.0 - p(0, 1, 1) - p(1, 0, 0),
        1.0 - p(0, 1, 0) - p(1, 0, 1),
        -p(0, 1, 0) + p(0, 1, 1) + p(0, 0, 1) + p(1, 1, 0) + p(0, 0, 0),
        -p(0, 1, 1) + p(1, 1, 1) + p(0, 0, 1) + p(0, 1, 0) + p(0, 0, 0),
        p(1, 1, 1) + p(0, 0, 1),
        p(1, 1, 0) + p(0, 0, 0),
        -p(1, 0, 1) + p(1, 1, 1) + p(0, 0, 1) + p(1, 1, 0) + p(1, 0, 0),
        -p(1, 0, 0) + p(1, 1, 0) + p(0, 0, 0) + p(1, 1, 1) + p(1, 0, 1),
    ]
    return float(max(lower_terms)), float(min(upper_terms))


def balke_pearl(
    data: pd.DataFrame,
    y: str,
    treat: str,
    instrument: str,
    alpha: float = 0.05,
) -> BalkePearlResult:
    """
    Compute Balke-Pearl bounds on the ATE.

    All three variables must be binary (0/1).

    Parameters
    ----------
    data : pd.DataFrame
    y : str
    treat : str
    instrument : str
    alpha : float, default 0.05
        Accepted for API symmetry; no confidence interval is computed.

    Returns
    -------
    BalkePearlResult
        ``iv_inequality`` and ``monotonicity_inequality`` say whether the
        sample cells satisfy what each set of assumptions implies.

    Notes
    -----
    An exogenous instrument that affects Y only through D implies, for d = 0
    and 1, ``sum_y max_z P(Y=y, D=d | Z=z) <= 1``. If the cells violate it, no
    population with a valid instrument has them, ``iv_inequality`` is False
    and a warning is raised. ``lower`` can then exceed ``upper``. The sums are
    in ``detail["iv_inequality_sums"]``.

    ``lower_monotone`` / ``upper_monotone`` add monotonicity in the direction
    of the estimated first stage: no defiers relative to the arm of Z with
    the higher take-up (``detail["z_hi"]``). This implies
    ``P(Y=y, D=1 | Z)`` no smaller in that arm and ``P(Y=y, D=0 | Z)`` no
    larger, for both values of y. When the cells agree, the two pairs of
    bounds are the same numbers: monotonicity does not narrow the bounds on
    the ATE. When they do not, ``monotonicity_inequality`` is False, the
    monotone bounds are NaN, and a warning is raised.

    Both checks compare sample frequencies, so a small violation may be
    sampling noise. ``sp.kitagawa_test`` tests the second set.

    .. versionchanged:: 1.61.0
        The inequalities are checked. The monotone bounds are NaN when the
        cells contradict monotonicity; earlier versions printed numbers,
        narrower than the bounds without the assumption.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.integers(0, 2, 400)
    >>> d = (z & (rng.random(400) < 0.8)).astype(int)
    >>> y = (rng.random(400) < 0.3 + 0.4 * d).astype(int)
    >>> res = sp.balke_pearl(pd.DataFrame({"y": y, "d": d, "z": z}),
    ...                      y="y", treat="d", instrument="z")
    >>> bool(res.lower <= res.upper)
    True
    """
    df = data[[y, treat, instrument]].dropna()
    for col in [y, treat, instrument]:
        vals = set(pd.unique(df[col]))
        if not vals.issubset({0, 1}):
            raise ValueError(f"{col} must be binary (0/1), got {vals}")
    n = len(df)
    P = _joint_probs(df, y, treat, instrument)

    p00z0, p01z0 = P[0, 0, 0], P[0, 0, 1]
    p10z0, p11z0 = P[0, 1, 0], P[0, 1, 1]
    p00z1, p01z1 = P[1, 0, 0], P[1, 0, 1]
    p10z1, p11z1 = P[1, 1, 0], P[1, 1, 1]

    lb, ub = _sharp_bounds(P)

    # Under monotonicity (no defiers) the bounds use the arm in which more
    # units take the treatment: with z_hi that arm and z_lo the other,
    # E[Y(1)] in [P(Y=1, D=1 | z_hi), 1 - P(Y=0, D=1 | z_hi)] and
    # E[Y(0)] in [P(Y=1, D=0 | z_lo), 1 - P(Y=0, D=0 | z_lo)].
    # The direction of monotonicity is read from the first stage. Until
    # 2026-10-27 z_hi was always Z = 1, so an instrument that lowers take-up
    # (or a relabelled one) got bounds for the wrong direction.
    first_stage = float(P[1, 1, :].sum() - P[0, 1, :].sum())
    z_hi, z_lo = (1, 0) if first_stage >= 0 else (0, 1)
    E_Y1_lo = P[z_hi, 1, 1]
    E_Y1_hi = 1 - P[z_hi, 1, 0]
    E_Y0_lo = P[z_lo, 0, 1]
    E_Y0_hi = 1 - P[z_lo, 0, 0]
    ub_mono = float(E_Y1_hi - E_Y0_lo)
    lb_mono = float(E_Y1_lo - E_Y0_hi)

    # Clip to [-1, 1] (ATE for binary outcomes).
    ub = max(min(ub, 1.0), -1.0)
    lb = max(min(lb, 1.0), -1.0)
    ub_mono = max(min(ub_mono, 1.0), -1.0)
    lb_mono = max(min(lb_mono, 1.0), -1.0)

    iv_sums = _iv_inequality_sums(P)
    iv_ok = bool(iv_sums.max() <= 1.0 + _INEQ_TOL)
    gap = _monotone_gap(P, z_hi, z_lo)
    mono_ok = bool(iv_ok and gap <= _INEQ_TOL)
    if not iv_ok:
        warnings.warn(
            "balke_pearl: the cells violate the instrumental inequality "
            f"(sum over y of max over z of P(Y=y, D={int(iv_sums.argmax())} | Z=z) "
            f"is {iv_sums.max():.4f}, above 1). The instrument is not exogenous "
            "or affects Y directly, or the sample is small. Do not read the "
            "bounds as bounds on the ATE.",
            AssumptionWarning,
            stacklevel=2,
        )
    elif not mono_ok:
        warnings.warn(
            f"balke_pearl: the cells contradict monotonicity by {gap:.4f} (a "
            "cell of the treated is smaller, or one of the untreated larger, "
            f"in the arm Z={z_hi} with the higher take-up). The monotone "
            "bounds are set to NaN. The bounds without monotonicity stand.",
            AssumptionWarning,
            stacklevel=2,
        )
    if not mono_ok:
        lb_mono = ub_mono = float("nan")

    joint = pd.DataFrame(
        {
            "Z=0, D=0, Y=0": [p00z0],
            "Z=0, D=0, Y=1": [p01z0],
            "Z=0, D=1, Y=0": [p10z0],
            "Z=0, D=1, Y=1": [p11z0],
            "Z=1, D=0, Y=0": [p00z1],
            "Z=1, D=0, Y=1": [p01z1],
            "Z=1, D=1, Y=0": [p10z1],
            "Z=1, D=1, Y=1": [p11z1],
        }
    ).T.rename(columns={0: "probability"})

    _result = BalkePearlResult(
        lower=lb,
        upper=ub,
        width=ub - lb,
        lower_monotone=lb_mono,
        upper_monotone=ub_mono,
        joint_probs=joint,
        n_obs=n,
        detail={
            "first_stage": first_stage,
            "monotonicity": "D(z_hi) >= D(z_lo)",
            "z_hi": z_hi,
            "iv_inequality_sums": {d: float(v) for d, v in enumerate(iv_sums)},
            "monotonicity_gap": gap,
        },
        iv_inequality=iv_ok,
        monotonicity_inequality=mono_ok,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.bounds.balke_pearl",
            params={
                "y": y,
                "treat": treat,
                "instrument": instrument,
                "alpha": alpha,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


__all__ = ["balke_pearl", "BalkePearlResult"]
