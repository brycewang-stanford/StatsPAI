"""Spatial panel econometrics (R ``splm`` / ``spreg.ML_LagFE`` etc.)."""

from .estimator import SpatialPanelResult, spatial_panel
from .rwtest import RWTestResult, rwtest

__all__ = ["spatial_panel", "SpatialPanelResult", "rwtest", "RWTestResult"]
