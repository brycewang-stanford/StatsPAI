"""``sp.replay_correction``: the p-value after an agent chose the analysis."""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Dict, Sequence, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility, StatsPAIWarning
from ._interval import corrected_interval


@dataclass(frozen=True)
class ReplayCorrection:
    """Result of :func:`replay_correction`.

    Attributes
    ----------
    p_value : float
        Corrected p-value. NaN when the replays do not determine it
        (``status`` says why).
    upper_bound : float
        One-sided ``1 - alpha`` upper bound. The replay test rejects at
        ``alpha`` when it is below ``alpha``.
    ci : tuple of float
        Two-sided ``1 - 2 * alpha`` interval.
    multiplier : float
        ``p_value / uncorrected``.
    tail_rate, body_rate : float
        Shares of replays that select the analysis.
    tipping_ratio : float
        How many times more often the judge must have recognized a true
        match in the body than in the tail for the corrected p-value to
        be ``alpha``. Above 1 when ``p_value < alpha``; the closer to 1,
        the more the conclusion rests on the matching.
    status : str
        ``"estimated"``, ``"no_match"``, ``"no_tail_match"``,
        ``"missing_stratum"`` or ``"boundary"``.

    Examples
    --------
    If the judge recognized true matches in the body twice as often as in
    the tail, the corrected p-value would be larger:

    >>> import statspai as sp
    >>> r = sp.replay_correction(0.01, 20, 100, 10, 100)
    >>> round(r.p_value, 3), round(r.with_recognition(0.5), 3)
    (0.02, 0.039)
    """

    uncorrected: float
    p_value: float
    upper_bound: float
    ci: Tuple[float, float]
    multiplier: float
    tail_rate: float
    body_rate: float
    tipping_ratio: float
    alpha: float
    counts: Dict[str, int]
    status: str

    @property
    def rejects(self) -> bool:
        """Whether the replay test rejects the null at ``alpha``."""
        return bool(self.upper_bound < self.alpha)

    def with_recognition(self, ratio: float) -> float:
        """Corrected p-value if the judge's errors differ by stratum.

        Parameters
        ----------
        ratio : float
            Recognition rate of true matches in the tail divided by the
            rate in the body. 1 returns ``p_value``.

        Returns
        -------
        float
            The corrected p-value with the judge's misses undone. It
            assumes the judge accepts no false match.
        """
        if not (math.isfinite(ratio) and ratio > 0):
            raise MethodIncompatibility(
                "ratio must be a positive number",
                recovery_hint="Pass tail recognition / body recognition.",
            )
        if not 0 < self.p_value < 1:
            return self.p_value
        odds = self.p_value / (1 - self.p_value) / ratio
        return odds / (1 + odds)

    def summary(self) -> str:
        c = self.counts
        level = 100 * (1 - self.alpha)
        return "\n".join(
            [
                "Replay-corrected p-value",
                f"  uncorrected        {self.uncorrected:.4f}",
                f"  tail replays       {c['tail_matches']} of {c['tail_replays']}"
                " select the analysis",
                f"  body replays       {c['body_matches']} of {c['body_replays']}"
                " select the analysis",
                f"  corrected          {self.p_value:.4f}"
                f"  (multiplier {self.multiplier:.2f}, {self.status})",
                f"  {level:g}% upper bound    {self.upper_bound:.4f}"
                f"  ({'rejects' if self.rejects else 'does not reject'}"
                f" at {self.alpha:g})",
                f"  tipping ratio      {self.tipping_ratio:.2f}",
            ]
        )

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["ci"] = list(self.ci)
        out["rejects"] = self.rejects
        return {
            k: None if isinstance(v, float) and not math.isfinite(v) else v
            for k, v in out.items()
        }

    def __repr__(self) -> str:
        return self.summary()


def _count(value: Any, name: str, top: Any = None) -> int:
    number = float(value) if isinstance(value, (int, float, np.number)) else np.nan
    if not (math.isfinite(number) and number >= 0 and number == int(number)) or (
        top is not None and number > top
    ):
        limit = "" if top is None else f" no larger than {top}"
        raise MethodIncompatibility(
            f"{name} must be a non-negative integer{limit}, got {value!r}",
            recovery_hint="Pass counts of replays, not shares.",
        )
    return int(number)


def replay_correction(
    pvalue: float,
    tail_matches: int,
    tail_replays: int,
    body_matches: int,
    body_replays: int,
    *,
    alpha: float = 0.05,
) -> ReplayCorrection:
    """Correct a p-value for the search of the agent that reported it.

    An AI agent that tries many analyses and reports one gives a p-value
    that ignores the search. The agent can be reset and run again on
    subsamples of the data. If it selects the same analysis much more
    often when that analysis looks significant, the reported p-value is
    too small. Gunsilius, Van Dijcke and Wüthrich
    [@gunsilius2026inference] turn the two selection rates into a
    corrected p-value, ``p * a1 / (p * a1 + (1 - p) * a0)``.

    Parameters
    ----------
    pvalue : float
        The p-value the original analysis reported on the full data.
    tail_matches, tail_replays : int
        Tail replays ran on subsamples where the original analysis gives
        a p-value of at most ``pvalue``. Their number, and how many
        selected the original analysis.
    body_matches, body_replays : int
        The same for the other subsamples.
    alpha : float, default 0.05
        Level of the replay test and of the upper bound.

    Returns
    -------
    ReplayCorrection
        ``p_value``, ``upper_bound``, ``ci``, ``multiplier``,
        ``tipping_ratio``, ``rejects``, ``with_recognition(ratio)``,
        ``summary()`` and ``to_dict()``.

    Raises
    ------
    MethodIncompatibility
        A count or a probability is out of range.

    Warns
    -----
    StatsPAIWarning
        The replays do not determine the corrected p-value.

    Notes
    -----
    * The counts have to come from real replays of the same agent, reset
      each time. A list of the specifications one agent tried is not a
      substitute.
    * Someone decides whether a replay selected the same analysis. If
      that judge misses true matches at the same rate in both strata, the
      corrected p-value stays centred and only precision is lost. If the
      rates differ, it is biased: the odds of the measured value are the
      odds of the true one times the ratio of the two rates.
      ``tipping_ratio`` says how large a difference would change the
      conclusion, and :func:`match_analyses` removes the problem when the
      programs of the replays exist.
    * The interval is translated from the authors' replication code
      (MIT License) and agrees with it to the width of its search grid,
      1e-5.

    References
    ----------
    [@gunsilius2026inference]

    Examples
    --------
    The minimum-wage application of the paper:

    >>> import statspai as sp
    >>> r = sp.replay_correction(0.02516931664290065, 143, 1135, 133, 1850)
    >>> round(r.p_value, 3), round(r.upper_bound, 3)
    (0.043, 0.052)
    >>> r.rejects, round(r.tipping_ratio, 2)
    (False, 1.16)
    """
    if not (isinstance(pvalue, (int, float, np.number)) and 0 <= pvalue <= 1):
        raise MethodIncompatibility(
            f"pvalue must lie in [0, 1], got {pvalue!r}",
            recovery_hint="Pass the p-value on the full data.",
        )
    if not 0 < alpha < 0.5:
        raise MethodIncompatibility(
            f"alpha must lie in (0, 0.5), got {alpha!r}",
            recovery_hint="Use 0.05 for a 5 percent test.",
        )
    u = float(pvalue)
    n1 = _count(tail_replays, "tail_replays")
    n0 = _count(body_replays, "body_replays")
    x1 = _count(tail_matches, "tail_matches", n1)
    x0 = _count(body_matches, "body_matches", n0)
    a1 = x1 / n1 if n1 else np.nan
    a0 = x0 / n0 if n0 else np.nan

    if u in (0.0, 1.0):
        status = "boundary"
    elif not n1 or not n0:
        status = "missing_stratum"
    elif x1 + x0 == 0:
        status = "no_match"
    elif x1 == 0:
        status = "no_tail_match"
    else:
        status = "estimated"
    ci = (0.0, 1.0)
    if status in ("estimated", "no_tail_match"):
        ci = corrected_interval(u, x1, n1, x0, n0, 2 * alpha)
    p = tipping = np.nan
    if status == "estimated":
        p = u * a1 / (u * a1 + (1 - u) * a0)
        tipping = (alpha / (1 - alpha)) / (p / (1 - p)) if p < 1 else 0.0
    else:
        why = {
            "boundary": "the uncorrected p-value is 0 or 1",
            "missing_stratum": "one stratum has no replays",
            "no_match": "no replay selected the original analysis",
            "no_tail_match": "no tail replay selected the original analysis",
        }[status]
        warnings.warn(
            f"the corrected p-value is not determined: {why}. "
            "Use the upper bound, or run more replays.",
            StatsPAIWarning,
            stacklevel=2,
        )
    return ReplayCorrection(
        uncorrected=u,
        p_value=float(p),
        upper_bound=float(ci[1]),
        ci=(float(ci[0]), float(ci[1])),
        multiplier=float(p / u) if u > 0 else np.nan,
        tail_rate=float(a1),
        body_rate=float(a0),
        tipping_ratio=float(tipping),
        alpha=float(alpha),
        counts=dict(tail_matches=x1, tail_replays=n1, body_matches=x0, body_replays=n0),
        status=status,
    )


__all__: Sequence[str] = ["replay_correction", "ReplayCorrection"]
