"""
Post-estimation tools for StatsPAI.

Provides:
- margins(): Average Marginal Effects (AME), Marginal Effects at the Mean (MEM)
- marginsplot(): Visualize marginal effects
- test(): Wald / F test for linear restrictions (beta1 = beta2, joint significance)
- lincom(): Linear combinations of coefficients with inference
- nlcom(): Nonlinear combinations by the delta method
- predictions() / comparisons() / slopes() (+ avg_ versions) / hypotheses():
  marginaleffects-style quantities with delta-method inference

Equivalent to Stata's ``margins``, ``test``, ``lincom`` commands.

Also re-exported here (defined in ``statspai.regression``): ``anova``,
``mkspline``, ``fracpoly`` and ``cfregress``; and the model tests
``nnest``, ``xttest0`` and ``levpredict``.
"""

from ..regression.anova import anova
from ..regression.cfregress import cfregress
from ..regression.fracpoly import fracpoly
from ..regression.hetregress import hetprobit, hetregress
from ..regression.mle import mle
from ..regression.robust_reg import rreg
from ..regression.splines import mkspline
from ..regression.truncated_count import tnbreg, tpoisson
from .contract import postestimation_contract, postestimation_report
from .fitstat import fitstat
from .hypothesis import lincom, test
from .marginaleffects import (
    avg_comparisons,
    avg_predictions,
    avg_slopes,
    comparisons,
    hypotheses,
    predictions,
    slopes,
)
from .margins import (
    contrast,
    event_study_table,
    margins,
    margins_at,
    margins_at_plot,
    margins_table,
    marginsplot,
    pwcompare,
)
from .model_tests import levpredict, nnest, xttest0
from .nlcom import nlcom
from .standardize import standardize_coefs

__all__ = [
    "margins",
    "margins_table",
    "event_study_table",
    "marginsplot",
    "margins_at",
    "margins_at_plot",
    "contrast",
    "pwcompare",
    "test",
    "lincom",
    "nlcom",
    "standardize_coefs",
    "predictions",
    "avg_predictions",
    "comparisons",
    "avg_comparisons",
    "slopes",
    "avg_slopes",
    "hypotheses",
    "postestimation_contract",
    "postestimation_report",
    "anova",
    "cfregress",
    "fracpoly",
    "fitstat",
    "hetprobit",
    "hetregress",
    "mle",
    "rreg",
    "tnbreg",
    "tpoisson",
    "mkspline",
    "levpredict",
    "nnest",
    "xttest0",
]
