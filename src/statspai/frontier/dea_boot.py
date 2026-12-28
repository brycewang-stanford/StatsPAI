"""Smoothed homogeneous bootstrap for DEA scores: ``sp.dea_boot``."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from .._result_tidy import check_stored_level
from ..core._call_record import records_call
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from ._dea_batch import radial_scores
from ._dea_data import columns_of, quantities, scales, unit_labels
from ._dea_lp import CONVEX, check_rts

__all__ = ["dea_boot", "DEABootResult"]


@dataclass
class DEABootResult(ResultProtocolMixin):
    """Bias-corrected DEA scores from :func:`dea_boot`.

    Attributes
    ----------
    table : pd.DataFrame
        ``efficiency``, ``bias``, ``bias_corrected``, ``se``, ``ci_lower``
        and ``ci_upper``, one row per unit.
    replicates : np.ndarray
        Bootstrap scores, replications by units, in the scale of
        ``efficiency``.
    bandwidth : float
        Smoothing parameter of the resampled distances.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(1, 10, 15)
    >>> df = pd.DataFrame({"x": x, "y": x**0.5 * rng.uniform(0.6, 1, 15)})
    >>> res = sp.dea_boot(df, "x", "y", reps=50, seed=0)
    >>> isinstance(res, sp.DEABootResult)
    True
    """

    table: pd.DataFrame
    replicates: np.ndarray
    bandwidth: float
    rts: str
    orientation: str
    info: Dict[str, Any] = field(default_factory=dict)

    _citation_keys = ("simar1998sensitivity",)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per unit, with the limits of the fit."""
        check_stored_level(conf_level, 1 - self.info["alpha"])
        out = self.table.copy()
        out.insert(0, "unit", out.index)
        return out.reset_index(drop=True)

    def summary(self) -> str:
        t = self.table
        level = 100 * (1 - self.info["alpha"])
        return "\n".join(
            [
                "DEA bootstrap (smoothed, homogeneous)",
                "=" * 60,
                f"Technology     : {self.rts}",
                f"Orientation    : {self.orientation}",
                f"Units          : {len(t)}",
                f"Replications   : {self.replicates.shape[0]}",
                f"Bandwidth      : {self.bandwidth:.4f}",
                "",
                f"Mean efficiency: {t['efficiency'].mean():.4f}",
                f"Bias-corrected : {t['bias_corrected'].mean():.4f}",
                f"{level:g}% intervals : mean width "
                f"{(t['ci_upper'] - t['ci_lower']).mean():.4f}",
            ]
        )

    def __repr__(self) -> str:
        return self.summary()


def _quantile(B: np.ndarray, p: float) -> np.ndarray:
    """Quantile by column with plotting positions ``(i - 3/8) / (n + 1/4)``."""
    S = np.sort(B, axis=0)
    n = S.shape[0]
    pos = p * (n + 0.25) + 0.375
    low = int(np.clip(np.floor(pos), 1, n))
    high = min(low + 1, n)
    g = float(np.clip(pos - low, 0.0, 1.0))
    return np.asarray((1 - g) * S[low - 1] + g * S[high - 1])


def _bandwidth(D: np.ndarray) -> float:
    """Normal-reference bandwidth of the distances."""
    sd = float(np.std(D, ddof=1))
    q75, q25 = np.percentile(D, [75, 25])
    spread = min(sd, float(q75 - q25) / 1.34) or sd
    return float(0.9 * spread * D.size ** (-0.2))


@records_call("dea_boot")
def dea_boot(
    data: pd.DataFrame,
    inputs: Union[str, Sequence[str]],
    outputs: Union[str, Sequence[str]],
    *,
    rts: Literal["vrs", "crs", "drs", "irs"] = "vrs",
    orientation: Literal["in", "out"] = "in",
    reps: int = 1000,
    alpha: float = 0.05,
    bandwidth: Optional[float] = None,
    seed: Optional[int] = None,
    id: Optional[str] = None,
) -> DEABootResult:
    """Bias correction and confidence intervals for DEA scores.

    The DEA frontier is spanned by observed units and lies inside the true
    one, so the scores overstate efficiency. The smoothed bootstrap of Simar
    and Wilson draws new distances to the frontier from a smooth version of
    their estimated distribution, rebuilds the frontier and compares the
    original units with it; the same gap then appears between the bootstrap
    and the estimate as between the estimate and the truth.

    Parameters
    ----------
    data : pd.DataFrame
        One row per unit, positive quantities in levels.
    inputs : str or list of str
        Columns with the quantities used (positive).
    outputs : str or list of str
        Columns with the quantities produced (positive).
    rts : {"vrs", "crs", "drs", "irs"}, default "vrs"
        Technology, as in :func:`dea`.
    orientation : {"in", "out"}, default "in"
        Input efficiency (at most 1) or output efficiency (at least 1).
    reps : int, default 1000
        Bootstrap replications; use 2000 or more for reported intervals.
    alpha : float, default 0.05
        One minus the confidence level.
    bandwidth : float, optional
        Standard deviation of the normal noise that smooths the distances
        (Shephard distances, at least 1). Default: ``0.9 min(sd, IQR / 1.34)
        n^(-1/5)`` of the estimated distances.
    seed : int, optional
        Seed of the draws.
    id : str, optional
        Column with the names of the units.

    Returns
    -------
    DEABootResult
        ``table`` with the estimate, its bias, the corrected score, the
        bootstrap standard error and the basic interval ``2 d - q``.

    Notes
    -----
    The input side works on ``1 / E`` and transforms back, as the default of
    ``Benchmarking::dea.boot``, so corrected scores stay positive; the
    corrected score is then ``1 / (1 / E - bias)``. The bootstrap assumes
    that efficiency has the same distribution at every input and output mix.

    In simulations with one input and one output the correction removes about
    two thirds of the bias and lowers the mean squared error. The nominal
    95 % intervals contained the true score of 60 to 72 % of the units in
    samples of 25 to 60 units, least often at the edge of the data, so read
    them as a lower bound on the uncertainty.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(1, 10, 20)
    >>> df = pd.DataFrame({"x": x, "y": x**0.5 * rng.uniform(0.6, 1, 20)})
    >>> res = sp.dea_boot(df, "x", "y", reps=100, seed=1)
    >>> bool((res.table["bias_corrected"] < res.table["efficiency"]).all())
    True

    See Also
    --------
    dea : the scores themselves, with peers and slacks.

    References
    ----------
    [@simar1998sensitivity], [@bogetoft2011benchmarking].
    """
    fn = "sp.dea_boot"
    rts_ = check_rts(rts, fn, CONVEX)
    ori = {"input": "in", "output": "out"}.get(orientation, orientation)
    if ori not in ("in", "out"):
        raise MethodIncompatibility(
            f"{fn}: orientation must be 'in' or 'out'; got {orientation!r}.",
            recovery_hint="The bootstrap rescales the inputs or the outputs.",
        )
    if int(reps) < 2 or not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"{fn}: reps must be at least 2 and alpha between 0 and 1.",
            recovery_hint="Use reps=2000, alpha=0.05.",
        )
    xs: List[str] = columns_of(inputs, "inputs", fn)
    ys: List[str] = columns_of(outputs, "outputs", fn)
    X = quantities(data, xs, "inputs", fn, positive=True)
    Y = quantities(data, ys, "outputs", fn, positive=True)
    labels = unit_labels(data, id, fn)
    X, Y = X / scales(X), Y / scales(Y)
    K = X.shape[0]
    if K < 3:
        raise DataInsufficient(
            f"{fn}: {K} units cannot describe a distribution of efficiency.",
            recovery_hint="Use more units.",
        )
    score = radial_scores(X, Y, X, Y, rts_, ori)
    D = np.maximum(1.0 / score if ori == "in" else score, 1.0)
    if np.all(D < 1 + 1e-9):
        raise DataInsufficient(
            f"{fn}: every unit is on the estimated frontier, so there is no "
            "inefficiency to resample.",
            recovery_hint="Use fewer inputs and outputs, more units, or rts='crs'.",
        )
    if bandwidth is None:
        h = _bandwidth(D)
    else:
        h = float(bandwidth)
        if not h >= 0:
            raise MethodIncompatibility(
                f"{fn}: bandwidth must be nonnegative; got {bandwidth!r}.",
                recovery_hint="Leave it out for the default rule.",
            )
    # variance of the sample reflected at one, the target of the smoothing
    s2 = float(np.mean((D - 1.0) ** 2))
    rng = np.random.default_rng(seed)
    R = int(reps)
    boot = np.empty((R, K))
    for r in range(R):
        draw = D[rng.integers(0, K, K)]
        noisy = draw + h * rng.standard_normal(K)
        noisy = np.where(noisy < 1.0, 2.0 - noisy, noisy)
        centre = draw.mean()
        new = centre + (noisy - centre) / np.sqrt(1.0 + h**2 / s2)
        new = np.maximum(new, 1e-3)
        if ori == "in":
            boot[r] = 1.0 / radial_scores(X * (new / D)[:, None], Y, X, Y, rts_, "in")
        else:
            boot[r] = radial_scores(X, Y * (D / new)[:, None], X, Y, rts_, "out")
    if K < 10 * (len(xs) + len(ys)) / 2:
        warnings.warn(
            f"{fn}: {K} units for {len(xs) + len(ys)} inputs and outputs. The "
            "frontier is estimated from very few units per dimension and the "
            "correction is unreliable.",
            AssumptionWarning,
            stacklevel=3,
        )
    return _finish(
        D, boot, ori, alpha, labels, h, rts_, {"alpha": alpha, "reps": R, "seed": seed}
    )


def _finish(
    D: np.ndarray,
    boot: np.ndarray,
    ori: str,
    alpha: float,
    labels: Any,
    h: float,
    rts: str,
    info: Dict[str, Any],
) -> DEABootResult:
    """Bias, corrected scores and intervals from replicated distances."""
    corrected = 2.0 * D - boot.mean(axis=0)
    lower = 2.0 * D - _quantile(boot, 1 - alpha / 2)
    upper = 2.0 * D - _quantile(boot, alpha / 2)
    if ori == "in":
        eff, corrected = 1.0 / D, 1.0 / corrected
        with np.errstate(divide="ignore"):
            lower, upper = 1.0 / upper, 1.0 / lower
        reps = 1.0 / boot
    else:
        eff, reps = D, boot
    table = pd.DataFrame(
        {
            "efficiency": eff,
            "bias": eff - corrected,
            "bias_corrected": corrected,
            "se": reps.std(axis=0, ddof=1),
            "ci_lower": lower,
            "ci_upper": upper,
        },
        index=labels,
    )
    return DEABootResult(
        table=table,
        replicates=reps,
        bandwidth=float(h),
        rts=rts,
        orientation=ori,
        info=info,
    )
