"""
Kitagawa (2015) Test for LATE Validity
=======================================

Tests the necessary conditions for a valid LATE (Local Average Treatment
Effect) interpretation in IV / Wald estimands.

Under the LATE assumptions (independence, exclusion, monotonicity) with a
binary instrument that raises take-up, the sub-densities of the outcome
are nested: for every set ``V`` of outcome values

1. P(Y in V, D=1 | Z=1) >= P(Y in V, D=1 | Z=0)   (treated compliers)
2. P(Y in V, D=0 | Z=0) >= P(Y in V, D=0 | Z=1)   (untreated compliers)

because the two differences are the probabilities that a complier's
treated (untreated) outcome falls in ``V``. Kitagawa (2015) tests the two
families of inequalities over intervals ``V = (y, y']``.

The statistic is the largest violation over both families and all
intervals with end points on a grid: unweighted (the raw difference of the
two interval probabilities), or divided by its standard-error estimate and
scaled by ``sqrt(n1 n0 / n)``. A bootstrap from the pooled sample, the
least favourable null, gives the p-value.

Reference
---------
Kitagawa, T. (2015). A test for instrument validity. Econometrica, 83(5),
    2043-2063.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility

# --------------------------------------------------------------------------- #
# Result class
# --------------------------------------------------------------------------- #


@dataclass
class KitagawaResult(ResultProtocolMixin):
    """
    Result of the Kitagawa (2015) LATE validity test.

    Attributes
    ----------
    statistic : float
        Test statistic (maximum violation of the inequality conditions).
    p_value : float
        Bootstrap p-value.
    first_stage : float
        First-stage effect: P(D=1|Z=1) - P(D=1|Z=0).
    n_boot : int
        Number of bootstrap replications used.
    n_obs : int
        Number of observations.
    max_violation_treated : float
        Largest violation of the treated-complier inequality over the
        intervals: a difference of two interval probabilities.
    max_violation_untreated : float
        The same for the untreated-complier inequality.
    weighting : str
        ``"unweighted"`` or ``"variance"``: how ``statistic`` was formed.

    Methods
    -------
    summary()
        Print a formatted summary.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(4)
    >>> z = rng.integers(0, 2, 400)
    >>> d = ((0.3 + 0.5 * z + rng.normal(0, 0.2, 400)) > 0.5).astype(int)
    >>> y = 1.0 + 0.8 * d + rng.normal(size=400)
    >>> df = pd.DataFrame({"outcome": y, "treated": d, "assigned": z})
    >>> res = sp.kitagawa_test(data=df, y="outcome", treatment="treated",
    ...                        instrument="assigned", n_boot=200, seed=42)
    >>> type(res).__name__
    'KitagawaResult'
    >>> bool(0.0 <= res.p_value <= 1.0)
    True
    """

    statistic: float
    p_value: float
    first_stage: float
    n_boot: int
    n_obs: int
    max_violation_treated: float
    max_violation_untreated: float
    weighting: str = "unweighted"

    def summary(self) -> str:
        """Return a formatted summary string."""
        s = self._format()
        print(s)
        return s

    def _format(self) -> str:
        reject = "Yes" if self.p_value < 0.05 else "No"
        return (
            "\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "  Kitagawa (2015) Test for LATE Validity\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"  H0: LATE assumptions hold (monotonicity + exclusion)\n"
            f"  H1: Assumptions violated\n"
            f"\n"
            f"  Test statistic:       {self.statistic:.6f}\n"
            f"  Bootstrap p-value:    {self.p_value:.4f}\n"
            f"  Reject at 5%:         {reject}\n"
            f"\n"
            f"  First stage:          {self.first_stage:.4f}\n"
            f"  Max violation (treated CDF):   {self.max_violation_treated:.6f}\n"
            f"  Max violation (untreated CDF): {self.max_violation_untreated:.6f}\n"
            f"\n"
            f"  N obs:                {self.n_obs}\n"
            f"  Bootstrap reps:       {self.n_boot}\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        )

    def _repr_html_(self) -> str:
        reject = "Yes" if self.p_value < 0.05 else "No"
        colour = "#d32f2f" if self.p_value < 0.05 else "#388e3c"
        return (
            "<div style='font-family:monospace; padding:12px; "
            "border:1px solid #ccc; border-radius:6px; max-width:520px;'>"
            "<h3 style='margin:0 0 8px 0;'>Kitagawa (2015) Test for LATE Validity</h3>"
            "<table style='border-collapse:collapse;'>"
            f"<tr><td style='padding:2px 12px 2px 0;'>Test statistic</td>"
            f"<td>{self.statistic:.6f}</td></tr>"
            f"<tr><td style='padding:2px 12px 2px 0;'>Bootstrap p-value</td>"
            f"<td style='color:{colour};font-weight:bold;'>{self.p_value:.4f}</td></tr>"
            f"<tr><td style='padding:2px 12px 2px 0;'>Reject at 5%</td>"
            f"<td style='color:{colour};font-weight:bold;'>{reject}</td></tr>"
            f"<tr><td style='padding:2px 12px 2px 0;'>First stage</td>"
            f"<td>{self.first_stage:.4f}</td></tr>"
            f"<tr><td style='padding:2px 12px 2px 0;'>N obs</td>"
            f"<td>{self.n_obs}</td></tr>"
            f"<tr><td style='padding:2px 12px 2px 0;'>Bootstrap reps</td>"
            f"<td>{self.n_boot}</td></tr>"
            "</table></div>"
        )

    def __repr__(self) -> str:
        return (
            f"KitagawaResult(statistic={self.statistic:.6f}, "
            f"p_value={self.p_value:.4f}, first_stage={self.first_stage:.4f})"
        )


# --------------------------------------------------------------------------- #
# Core test statistic computation
# --------------------------------------------------------------------------- #


def _grid_position(y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Index of the first grid point at or above each outcome.

    ``y <= grid[g]`` exactly when ``g >= position``; an outcome above the
    whole grid gets ``len(grid)`` and is never counted.
    """
    out: np.ndarray = np.searchsorted(grid, y, side="left")
    return out


def _interval_probabilities(sub_cdf: np.ndarray) -> np.ndarray:
    """``M[i, j] = P(g_{i-1} < Y <= g_j, D = d | Z)`` from the sub-CDF on the
    grid, with ``g_{-1}`` minus infinity; only ``j >= i`` is meaningful."""
    ext = np.concatenate([[0.0], sub_cdf])
    out: np.ndarray = ext[None, :] - ext[:, None]
    return out


def _compute_test_statistic(
    pos: np.ndarray,
    d: np.ndarray,
    z_high: np.ndarray,
    n_grid: int,
    weighting: str = "unweighted",
    xi: float = 0.1,
) -> tuple:
    """Kitagawa's statistic for one sample.

    Parameters
    ----------
    pos : grid position of each outcome (:func:`_grid_position`).
    d : 0/1 treatment.
    z_high : True in the instrument arm with the higher take-up.
    n_grid : number of grid points.

    Returns ``(statistic, max_violation_treated, max_violation_untreated)``;
    the two violations are unweighted differences of interval probabilities.
    """
    n_high = int(z_high.sum())
    n_low = int(z_high.size - n_high)
    if n_high == 0 or n_low == 0:
        return 0.0, 0.0, 0.0
    width = n_grid + 1
    cell = (z_high.astype(np.intp) * 2 + d.astype(np.intp)) * width + pos
    counts = np.bincount(cell, minlength=4 * width).reshape(2, 2, width)
    # sub-CDF on the grid: share of the arm with D = d and Y <= g
    cdf = np.cumsum(counts, axis=2)[:, :, :n_grid] / np.array(
        [n_low, n_high], dtype=float
    ).reshape(2, 1, 1)
    upper = np.triu(np.ones((width, width), dtype=bool))
    total = n_low + n_high
    scale = float(np.sqrt(n_low * n_high / total))
    raw = [0.0, 0.0]
    stat = 0.0
    # d = 1: the low-take-up arm must not put more mass on an interval;
    # d = 0: the high-take-up arm must not
    for plane, sign in ((1, 1.0), (0, -1.0)):
        p_low = _interval_probabilities(cdf[0, plane])
        p_high = _interval_probabilities(cdf[1, plane])
        gap = sign * (p_low - p_high)
        raw[plane] = max(float(gap[upper].max()), 0.0)
        if weighting == "variance":
            # variance of sqrt(n_low n_high / n) (P_low - P_high)
            var = (n_high / total) * p_low * (1.0 - p_low) + (n_low / total) * (
                p_high * (1.0 - p_high)
            )
            se = np.maximum(np.sqrt(np.maximum(var, 0.0)), xi)
            stat = max(stat, scale * float((gap / se)[upper].max()))
    if weighting != "variance":
        stat = max(raw)
    return max(stat, 0.0), raw[1], raw[0]


# --------------------------------------------------------------------------- #
# Main function
# --------------------------------------------------------------------------- #


@accepts_aliases(treat="treatment")
def kitagawa_test(
    data: pd.DataFrame,
    y: str,
    treatment: str,
    instrument: str,
    n_boot: int = 1000,
    n_grid: int = 100,
    seed: Optional[int] = None,
    weighting: str = "unweighted",
    xi: float = 0.1,
) -> KitagawaResult:
    """
    Kitagawa (2015) specification test for the validity of LATE.

    Tests whether the data are consistent with the LATE assumptions
    (independence, exclusion restriction, monotonicity). Under them the arm
    of the instrument with the higher take-up puts at least as much
    probability on ``{Y in V, D = 1}`` as the other arm, and no more on
    ``{Y in V, D = 0}``, for every interval ``V``. The statistic is the
    largest violation over the intervals ``(g, g']`` with end points on the
    grid (and the half-lines up to each grid point).

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    y : str
        Outcome variable name.
    treatment : str
        Endogenous binary treatment variable (D).
    instrument : str
        Binary instrument variable (Z).
    n_boot : int, default 1000
        Number of bootstrap replications for the p-value.
    n_grid : int, default 100
        Number of equally spaced grid points between the smallest and the
        largest outcome; the intervals have their end points on this grid.
    seed : int, optional
        Random seed for reproducibility.
    weighting : {"unweighted", "variance"}, default "unweighted"
        ``"unweighted"``: the statistic is the largest violation itself, a
        difference of two interval probabilities. ``"variance"``: each
        difference is divided by its standard-error estimate (not allowed
        below ``xi``) and the maximum is scaled by ``sqrt(n1 n0 / n)``,
        which gives more weight to intervals of small probability.
    xi : float, default 0.1
        Trimming constant of ``weighting="variance"``: the lower bound on
        the standard-error estimate. Ignored otherwise.

    Returns
    -------
    KitagawaResult
        Test results including statistic, p-value, and first-stage effect.

    Raises
    ------
    ValueError
        If instrument or treatment are not binary, or first stage is zero.
    MethodIncompatibility
        An unknown ``weighting`` or a ``xi`` that is not positive.

    Notes
    -----
    The instrument may lower take-up: the arms are ordered by their share
    of treated, so recoding ``Z`` as ``1 - Z`` leaves the test unchanged.

    The p-value is a bootstrap one and depends on ``seed``. The statistic
    is deterministic: with the same grid it equals that of R
    ``ivcheck::iv_kitagawa`` (``weighting="variance"``, ``se_floor = xi``),
    which uses a grid of 50 outcome quantiles, or every distinct outcome
    when there are at most 50.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z = rng.integers(0, 2, size=800)  # binary instrument
    >>> d = ((0.2 + 0.5 * z + rng.normal(scale=0.3, size=800)) > 0.5)
    >>> d = d.astype(int)  # first stage: z shifts take-up
    >>> y = 1.0 + 0.8 * d + rng.normal(size=800)
    >>> df = pd.DataFrame(
    ...     {"outcome": y, "treated": d, "assigned": z})
    >>> result = sp.kitagawa_test(
    ...     data=df,
    ...     y="outcome",
    ...     treatment="treated",
    ...     instrument="assigned",
    ...     n_boot=200,
    ...     seed=42,
    ... )
    >>> type(result).__name__
    'KitagawaResult'
    >>> bool(0.0 <= result.p_value <= 1.0)
    True
    """
    weighting = str(weighting).strip().lower()
    if weighting not in ("unweighted", "variance"):
        raise MethodIncompatibility(
            f"kitagawa_test: weighting must be 'unweighted' or 'variance', "
            f"got {weighting!r}.",
            recovery_hint="'unweighted' reports the largest violation; "
            "'variance' divides each violation by its standard error.",
        )
    if weighting == "variance" and not (np.isfinite(xi) and xi > 0):
        raise MethodIncompatibility(
            f"kitagawa_test: xi must be positive, got {xi!r}.",
            recovery_hint="xi bounds the standard-error estimate from below; "
            "pass a positive number such as 0.1.",
        )
    df = data.dropna(subset=[y, treatment, instrument])
    y_arr = df[y].values.astype(float)
    d_arr = df[treatment].values.astype(float)
    z_arr = df[instrument].values.astype(float)
    n_obs = len(y_arr)

    # Validate binary variables
    if not set(np.unique(z_arr)).issubset({0.0, 1.0}):
        raise ValueError(
            f"Instrument '{instrument}' must be binary (0/1). "
            f"Found values: {np.unique(z_arr)}"
        )
    if not set(np.unique(d_arr)).issubset({0.0, 1.0}):
        raise ValueError(
            f"Treatment '{treatment}' must be binary (0/1). "
            f"Found values: {np.unique(d_arr)}"
        )

    # First stage
    first_stage = d_arr[z_arr == 1].mean() - d_arr[z_arr == 0].mean()
    if abs(first_stage) < 1e-10:
        raise ValueError(
            "First stage is essentially zero — the instrument has no effect "
            "on the treatment. Cannot test LATE validity."
        )

    # Evaluation grid
    grid = np.linspace(np.min(y_arr), np.max(y_arr), n_grid)
    pos = _grid_position(y_arr, grid)
    d_int = d_arr.astype(np.intp)
    # The inequalities are stated for the arm that raises take-up.
    #
    # correctness fix (2026-12): they used to be checked as if Z = 1 were
    # always that arm, so a valid instrument that lowers take-up was
    # rejected, and only over half-lines (-inf, y], which misses a violation
    # that the lower tail averages out.
    z_high = (z_arr == 1) if first_stage > 0 else (z_arr == 0)

    # Observed test statistic
    stat_obs, viol_t, viol_u = _compute_test_statistic(
        pos, d_int, z_high, n_grid, weighting, xi
    )

    # Bootstrap under the least-favourable null. The inequalities bind when
    # the joint law of (Y, D) is the same in both instrument arms, so each
    # replicate draws (Y, D) pairs from the pooled sample and leaves the
    # instrument labels where they are (Kitagawa 2015 resamples both arms
    # from the pooled empirical measure).
    #
    # correctness fix (2026-10): replicates used to be drawn from the
    # sample as it stands, instrument label included. That bootstrap
    # distribution is centred on the observed statistic, not on the null,
    # so the p-value sat near 0.5 whatever the data: the test rejected 0 of
    # 40 samples with a gross exclusion violation.
    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n_obs, size=n_obs, replace=True)
        boot_stats[b] = _compute_test_statistic(
            pos[idx], d_int[idx], z_high, n_grid, weighting, xi
        )[0]

    # Monte Carlo p-value with the +1 correction, so it is never exactly 0.
    p_value = float((1 + np.sum(boot_stats >= stat_obs)) / (n_boot + 1))

    return KitagawaResult(
        statistic=stat_obs,
        p_value=p_value,
        first_stage=first_stage,
        n_boot=n_boot,
        n_obs=n_obs,
        max_violation_treated=viol_t,
        max_violation_untreated=viol_u,
        weighting=weighting,
    )
