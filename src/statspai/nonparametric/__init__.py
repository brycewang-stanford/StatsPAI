"""
Nonparametric estimation methods.

Provides local polynomial regression (lpoly), kernel density estimation (kdensity),
nonparametric regression (npregress), conditional inference trees (ctree)
and lowess scatterplot smoothing (Stata and R conventions).
"""

from .conditional_tree import CTreeResult, ctree
from .histogram import HistogramResult, histogram
from .kdensity import KDensityResult, kdensity
from .lowess import LowessResult, lowess
from .lpoly import LPolyResult, lpoly
from .lprobust import (
    LProbustPoint,
    lpbwselect_ce_dpi,
    lpbwselect_ce_rot,
    lpbwselect_imse_dpi,
    lpbwselect_imse_rot,
    lpbwselect_mse_dpi,
    lpbwselect_mse_rot,
    lprobust_at_point,
)

__all__ = [
    "ctree",
    "CTreeResult",
    "lpoly",
    "LPolyResult",
    "kdensity",
    "KDensityResult",
    "histogram",
    "HistogramResult",
    "lowess",
    "LowessResult",
    "lprobust_at_point",
    "lpbwselect_mse_dpi",
    "lpbwselect_mse_rot",
    "lpbwselect_imse_dpi",
    "lpbwselect_imse_rot",
    "lpbwselect_ce_rot",
    "lpbwselect_ce_dpi",
    "LProbustPoint",
]
