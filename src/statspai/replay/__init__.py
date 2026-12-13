"""Replays of an analysis: which ones are the same, and what that implies.

* :func:`match_analyses` decides by computation whether analyses are the
  same function of the data.
* :func:`replay_correction` turns the matches into the corrected p-value
  of Gunsilius, Van Dijcke and Wüthrich [@gunsilius2026inference].
"""

from .correction import ReplayCorrection, replay_correction
from .matching import AnalysisMatches, match_analyses

__all__ = [
    "match_analyses",
    "AnalysisMatches",
    "replay_correction",
    "ReplayCorrection",
]
