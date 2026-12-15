"""Spatial econometrics — StatsPAI's answer to R's ``spatialreg + spdep + mgwr``
and Python's PySAL.

Three layers, flat-imported for convenience:

Weights
-------
``W``, ``queen_weights``, ``rook_weights``, ``knn_weights``,
``distance_band``, ``kernel_weights``, ``block_weights``.

Exploratory spatial data analysis (ESDA)
---------------------------------------
``moran``, ``moran_local``, ``geary``, ``getis_ord_g``, ``getis_ord_local``,
``join_counts``, ``moran_plot``, ``lisa_cluster_map``, ``eb_rates``,
``eb_moran``, ``moran_local_residuals``.

Regression
----------
- ML estimators: ``sar``, ``sem``, ``sdm``, ``slx``, ``sac``,
  ``spautolm`` (SAR / CAR / SMA errors with weights)
- Diagnostics: ``lm_tests``, ``moran_residuals``, ``aple``, ``spatial_hettest``
- Effects: ``impacts`` (LeSage-Pace direct / indirect / total)

All regression estimators accept a :class:`W` object, a ``scipy.sparse``
matrix, or an ``(n, n)`` ndarray for the weights argument.

Examples
--------
>>> import numpy as np
>>> import pandas as pd
>>> import statspai as sp
>>> rng = np.random.default_rng(0)
>>> n = 100
>>> coords = rng.uniform(0, 10, size=(n, 2))
>>> df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
>>> df["y"] = 1 + 0.5 * df["x1"] - 0.3 * df["x2"] + rng.normal(size=n)
>>> w = sp.knn_weights(coords, k=6); w.transform = "R"
>>> moran = sp.moran(df["y"], w, permutations=99, seed=0)
>>> result = sp.sar(w, data=df, formula='y ~ x1 + x2')
>>> list(result.params.index)
['const', 'x1', 'x2', 'rho']
>>> eff = sp.impacts(result, n_sim=200, seed=0)
>>> list(eff.columns)
['Direct', 'SE_Direct', 'Indirect', 'SE_Indirect', 'Total', 'SE_Total']
>>> lms = sp.lm_tests("y ~ x1 + x2", df, w)
>>> sorted(lms)
['LM_err', 'LM_lag', 'Robust_LM_err', 'Robust_LM_lag', 'SARMA']
"""

from .did import SpatialDiDResult, spatial_did
from .esda import geary, getis_ord_g, getis_ord_local, join_counts, moran, moran_local
from .esda.correlogram import spatial_correlogram
from .esda.plots import lisa_cluster_map, moran_plot
from .esda.rates import EBRatesResult, eb_moran, eb_rates
from .esda.residual_moran import moran_local_residuals
from .gwr import GWRResult, MGWRResult, gwr, gwr_bandwidth, mgwr
from .iv import SpatialIVResult, spatial_iv
from .models import SpatialModel, sar, sdm, sem
from .models.diagnostics import aple, lm_tests, moran_residuals
from .models.durbin_error import gns, sdem
from .models.gmm import sar_gmm, sarar_gmm, sem_gmm
from .models.hettest import SpatialHetTestResult, spatial_hettest
from .models.impacts import impacts
from .models.ml import sac, slx
from .models.spautolm import spautolm
from .panel import RWTestResult, SpatialPanelResult, rwtest, spatial_panel
from .pointpattern import (
    CentrographyResult,
    QuadratResult,
    RipleyResult,
    centrography,
    quadrat_test,
    ripley,
)
from .spatial_gini import SpatialGiniResult, spatial_gini
from .utils import distance_to_feature, line_length_in_polygon, share_within_buffer
from .weights import (
    W,
    block_weights,
    distance_band,
    kernel_weights,
    knn_weights,
    queen_weights,
    rook_weights,
)
from .weights.io import read_gal, read_gwt

__all__ = [
    # weights
    "W",
    "queen_weights",
    "rook_weights",
    "knn_weights",
    "distance_band",
    "kernel_weights",
    "block_weights",
    "read_gal",
    "read_gwt",
    # esda
    "moran",
    "moran_local",
    "geary",
    "getis_ord_g",
    "getis_ord_local",
    "join_counts",
    "spatial_correlogram",
    "spatial_gini",
    "SpatialGiniResult",
    # point patterns
    "centrography",
    "quadrat_test",
    "ripley",
    "CentrographyResult",
    "QuadratResult",
    "RipleyResult",
    "moran_plot",
    "lisa_cluster_map",
    "eb_rates",
    "eb_moran",
    "EBRatesResult",
    "moran_local_residuals",
    # models
    "sar",
    "sem",
    "sdm",
    "slx",
    "sac",
    "sdem",
    "gns",
    "sar_gmm",
    "sem_gmm",
    "sarar_gmm",
    "SpatialModel",
    "spautolm",
    # diagnostics / effects
    "lm_tests",
    "moran_residuals",
    "aple",
    "spatial_hettest",
    "SpatialHetTestResult",
    "impacts",
    # GWR
    "gwr",
    "mgwr",
    "gwr_bandwidth",
    "GWRResult",
    "MGWRResult",
    # panel
    "spatial_panel",
    "SpatialPanelResult",
    "rwtest",
    "RWTestResult",
    # DiD / IV
    "spatial_did",
    "SpatialDiDResult",
    "spatial_iv",
    "SpatialIVResult",
    # GIS pre-processing (optional geopandas extra)
    "line_length_in_polygon",
    "share_within_buffer",
    "distance_to_feature",
]
