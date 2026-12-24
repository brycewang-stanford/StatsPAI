"""Silverman's test for the number of modes of a density."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ._np_semi_common import KernelTestResult, check_choice, check_count
from .tests_density import _vector

__all__ = ["silverman_test"]

# Hall and York (2001): lambda_alpha as a ratio of two cubics in alpha
_HY_NUM = (0.94029, -1.59914, 0.17695, 0.48971)
_HY_DEN = (1.0, -1.77793, 0.36162, 0.42423)


def _hall_york(alpha: float) -> float:
    return float(np.polyval(_HY_NUM, alpha) / np.polyval(_HY_DEN, alpha))


def _slope(v: np.ndarray, h: float, g: np.ndarray) -> np.ndarray:
    """Derivative of the Gaussian kernel density at ``g``, up to a factor."""
    slope = np.empty(g.size)
    step = max(1, 4_000_000 // v.size)
    for s in range(0, g.size, step):
        u = (v[None, :] - g[s : s + step, None]) / h
        slope[s : s + step] = np.einsum("gn,gn->g", u, np.exp(-0.5 * u * u))
    return slope


def _count_modes(
    v: np.ndarray,
    h: float,
    support: Optional[Tuple[float, float]],
    nodes: int,
    refine: bool = False,
) -> int:
    """Modes of the Gaussian kernel density with bandwidth ``h``: sign
    changes of its derivative from positive to negative.

    With ``refine`` the derivative is also evaluated where it comes closest
    to zero between two grid points without a sign change on the grid. Just
    below a critical bandwidth the new mode is narrower than any grid.
    """
    lo, hi = (float(v.min()), float(v.max())) if support is None else support
    g = np.linspace(lo, hi, nodes)
    if support is None:
        # the derivative is >= 0 at the smallest and <= 0 at the largest
        # observation, so every mode lies between them
        g = np.concatenate([[lo - 1e-3 * h], g, [hi + 1e-3 * h]])
    slope = _slope(v, h, g)
    if refine:
        a, b, c = slope[:-2], slope[1:-1], slope[2:]
        turn = ((b > 0) & (b <= a) & (b <= c)) | ((b < 0) & (b >= a) & (b >= c))
        turn &= a - 2.0 * b + c != 0.0
        i = np.flatnonzero(turn) + 1
        if i.size:
            # minimum of the parabola through the three points
            d1 = (slope[i + 1] - slope[i]) / (g[i + 1] - g[i])
            d0 = (slope[i] - slope[i - 1]) / (g[i] - g[i - 1])
            curve = (d1 - d0) / (g[i + 1] - g[i - 1])
            at = 0.5 * (g[i] + g[i - 1]) - 0.5 * d0 / curve
            slope = np.concatenate([slope, _slope(v, h, at)])
            slope = slope[np.argsort(np.concatenate([g, at]), kind="stable")]
    sign = np.sign(slope)
    sign = sign[sign != 0]
    return int(np.sum((sign[:-1] > 0) & (sign[1:] < 0)))


def _nodes(v: np.ndarray, h: float, support: Optional[Tuple[float, float]]) -> int:
    width = float(np.ptp(v)) if support is None else support[1] - support[0]
    return int(np.clip(np.ceil(12.0 * width / h), 256, 4096))


def _critical_bandwidth(
    v: np.ndarray, modes: int, support: Optional[Tuple[float, float]]
) -> float:
    """Smallest bandwidth with at most ``modes`` modes. The number of modes
    of a Gaussian kernel density does not increase with the bandwidth
    (Silverman 1981), so bisection finds it."""
    hi = 1.06 * float(v.std(ddof=1)) * v.size ** (-0.2)

    def many(h: float) -> bool:
        nodes = 4 * _nodes(v, h, support)
        return _count_modes(v, h, support, nodes, refine=True) > modes

    k = 0
    while many(hi):
        hi *= 2.0
        k += 1
        if k > 40:  # pragma: no cover - the limit is a single mode
            raise MethodIncompatibility("silverman_test: no critical bandwidth.")
    lo = hi / 2.0
    k = 0
    while not many(lo):
        hi, lo = lo, lo / 2.0
        k += 1
        if k > 30:
            raise MethodIncompatibility(
                f"silverman_test: the sample never shows more than {modes} modes.",
                recovery_hint="Test a smaller number of modes.",
            )
    while hi - lo > 1e-11 * hi:
        mid = 0.5 * (lo + hi)
        if many(mid):
            lo = mid
        else:
            hi = mid
    return float(hi)


def silverman_test(
    x: Union[str, pd.Series, np.ndarray],
    data: Optional[pd.DataFrame] = None,
    modes: int = 1,
    calibration: Optional[str] = None,
    support: Optional[Tuple[float, float]] = None,
    n_boot: int = 499,
    seed: Optional[int] = 0,
) -> KernelTestResult:
    """Silverman's test that a density has at most ``modes`` modes.

    The statistic is the critical bandwidth: the smallest one at which the
    Gaussian kernel density has no more than ``modes`` modes. A
    multimodal density needs a large one. Its null distribution comes from
    the smoothed bootstrap, samples from the density at the critical
    bandwidth rescaled to the variance of the data (Silverman 1981
    [@silverman1981using]). R ``multimode::modetest(method = "SI")``.

    Parameters
    ----------
    x : array, Series or column name
        One continuous variable.
    data : DataFrame, optional
        Frame ``x`` refers to.
    modes : int, default 1
        Number of modes under the null. Test 1, 2, ... in turn and stop at
        the first that is not rejected.
    calibration : {None, "hall-york"}, default None
        ``None`` is the original test, which rejects too rarely: its
        rejection rate under unimodality lies below the nominal level at
        every sample size. ``"hall-york"`` corrects the level for
        ``modes=1`` (Hall and York 2001 [@hall2001calibration]).
    support : (float, float), optional
        Interval in which modes are counted. Hall and York derive their
        correction for an interval that holds the mode and leaves out the
        tails, where outliers create modes.
    n_boot : int, default 499
        Bootstrap samples.
    seed : int, optional
        Seed of the bootstrap.

    Returns
    -------
    KernelTestResult
        ``statistic`` is the critical bandwidth. The p-value is the share
        of bootstrap samples with more than ``modes`` modes at that
        bandwidth (at ``lambda_p`` times it with the calibration). There is
        no normal approximation.

    Notes
    -----
    The calibrated p-value solves ``P*(h*_crit > lambda_p h_crit) = p``
    with the ratio of cubics ``lambda_alpha`` of Hall and York;
    ``lambda_0.05 = 1.129``. ``details["p_uncalibrated"]`` keeps the other.

    References
    ----------
    [@silverman1981using], [@hall2001calibration]

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(5)
    >>> v = np.concatenate([rng.normal(-3, 1, 60), rng.normal(3, 1, 60)])
    >>> sp.silverman_test(v, n_boot=99).reject()
    True
    >>> sp.silverman_test(v, modes=2, n_boot=99).reject()
    False
    """
    fn = "silverman_test"
    modes = check_count(modes, "modes", fn, 1)
    n_boot = check_count(n_boot, "n_boot", fn, 1)
    if calibration is not None:
        check_choice(calibration, ("hall-york",), "calibration", fn)
        if modes != 1:
            raise MethodIncompatibility(
                f"{fn}: calibration='hall-york' is for modes=1.",
                recovery_hint="Use calibration=None for more modes.",
            )
    v, name = _vector(x, data, fn)
    if not np.ptp(v) > 0:
        raise MethodIncompatibility(
            f"{fn}: {name} does not vary.", recovery_hint="Check the variable."
        )
    box = None
    if support is not None:
        box = (float(support[0]), float(support[1]))
        if not (box[0] < box[1] and np.sum((v >= box[0]) & (v <= box[1])) >= 5):
            raise MethodIncompatibility(
                f"{fn}: support={support!r} must be an interval (low, high) that "
                "holds observations.",
                recovery_hint="Pass two increasing numbers within the data.",
            )
    n = v.size
    h = _critical_bandwidth(v, modes, box)
    rng = np.random.default_rng(seed)
    shrink = 1.0 / np.sqrt(1.0 + h * h / float(v.var(ddof=1)))
    draws = np.empty((n_boot, n))
    for b in range(n_boot):
        s = v[rng.integers(0, n, n)]
        draws[b] = v.mean() + shrink * (s - v.mean() + h * rng.standard_normal(n))

    def share(scale: float) -> Tuple[float, np.ndarray]:
        c = np.array(
            [_count_modes(d, scale * h, box, _nodes(d, scale * h, box)) for d in draws]
        )
        return float((1 + np.sum(c > modes)) / (n_boot + 1)), c

    p0, counts = share(1.0)
    info: Dict[str, Any] = {
        "modes": modes,
        "critical_bandwidth": h,
        "p_uncalibrated": p0,
        "support": box,
    }
    p = p0
    if calibration is not None:
        lo, hi = 0.0, 1.0
        while hi - lo > 1e-3:
            mid = 0.5 * (lo + hi)
            if share(_hall_york(mid))[0] <= mid:
                hi = mid
            else:
                lo = mid
        p = hi
        info["lambda"] = _hall_york(p)
    plural = "mode" if modes == 1 else "modes"
    return KernelTestResult(
        test="Silverman test for the number of modes",
        method=(
            "Critical bandwidth, smoothed bootstrap"
            + (" (Hall-York calibration)" if calibration else "")
        ),
        null_hypothesis=f"the density of {name} has at most {modes} {plural}",
        alternative=f"it has more than {modes} {plural}",
        statistic=h,
        pvalue=p,
        pvalue_asymptotic=float("nan"),
        raw=h,
        bandwidth={name: h},
        n_obs=n,
        n_boot=n_boot,
        critical_values={},
        details={**info, "modes_resampled": counts},
        _keys=(
            ("silverman1981using", "hall2001calibration")
            if calibration
            else ("silverman1981using",)
        ),
    )
