"""
Time series methods: models for causal inference contexts and forecasting.

Provides VAR (vector autoregression), structural break tests,
Granger causality, unit-root tests and cointegration analysis; and a
forecasting toolkit -- ARIMA, exponential smoothing (ETS), benchmark
methods, STL decomposition, forecast accuracy, rolling-origin
cross-validation and hierarchical reconciliation.
"""

from typing import Any

from ._arma_utils import arma_acf, arma_roots, arma_spectrum, arma_to_ar, arma_to_ma
from ._lpx_state import StateDependentLPResult
from ._spectral_cross import CrossSpectrumResult, cross_spectrum
from ._spectral_longmemory import GPHResult, gph
from ._var_tests import var_autocov
from .acd import ACDResult, acd
from .ar_yw import ARYWResult, ar_yw
from .ardl import ARDLResult, ardl
from .arfima import ARFIMAResult, arfima
from .arima import ARIMAResult, arima
from .bagging import BaggedForecastResult, bagged_forecast, bootstrap_series
from .bds import bds
from .beveridge_nelson import BeveridgeNelsonResult, beveridge_nelson
from .boxcox_ar import BoxCoxARResult, boxcox_ar
from .bvar import BVARResult, bvar
from .chow import chow_test
from .clark_west import clark_west
from .cointegration import CointegrationResult, engle_granger, johansen
from .corrgram import corrgram
from .dlm import DLMResult, dlm
from .dm_test import dm_test
from .eacf import EACFResult, eacf
from .forecast_accuracy import TSCVResult, forecast_accuracy, tscv
from .forecast_stability import fluctuation_test, gw_test
from .garch import GARCHResult, garch
from .its import ITSResult, its
from .johansen_lrtest import JohansenLRTest, johansen_lrtest
from .local_projections import LocalProjectionsResult, local_projections
from .lrvar import LongRunVariance, lrvar
from .midas import MIDASResult, midas, midas_lags
from .mswitch import MarkovSwitchingResult, mswitch
from .mswitch_lrtest import MarkovSwitchingLRTest, mswitch_lrtest
from .mts_tests import march_test, mq
from .nonlinear_tests import NonlinearityTestResult, keenan_test, tsay_test
from .panel_var import PanelVARResult, panel_var
from .phillips_ouliaris import PhillipsOuliarisResult, phillips_ouliaris
from .reconcile import Hierarchy, ReconcileResult, hierarchy, reconcile
from .runtest import RunsTestResult, runtest
from .simple_forecast import SimpleForecastResult, simple_forecast
from .spectral import (
    CumulativePeriodogramResult,
    SpectrumResult,
    cumulative_periodogram_test,
    periodogram,
)
from .statespace import KalmanResult, StateSpaceResult, kalman_filter, statespace
from .stl import DecompositionResult, classical_decompose, stl
from .structural_break import StructuralBreakResult, cusum_test, structural_break
from .svar import SVARResult, svar
from .threshold_var import TVARResult, tvar
from .ts_features import ts_features
from .ts_tools import (
    boxcox_lambda,
    fourier_terms,
    ljungbox,
    ndiffs,
    nsdiffs,
    seasonal_dummies,
)
from .tsfilter import FilterResult, tsfilter
from .tssmooth import TSSmoothResult, tssmooth
from .tvp_var import TVPVARResult, tvp_var
from .ucm import UCMResult, ucm
from .unit_root import UnitRootResult, unitroot
from .var import VARResult, granger_causality, irf, var
from .var_diagnostics import varsoc
from .vecm import VECResult, vec
from .xcorr import CrossCorrelogram, xcorr
from .zivot_andrews import ZivotAndrewsResult, zivot_andrews

__all__ = [
    "var",
    "VARResult",
    "gw_test",
    "fluctuation_test",
    "midas",
    "midas_lags",
    "MIDASResult",
    "panel_var",
    "PanelVARResult",
    "tvar",
    "TVARResult",
    "svar",
    "SVARResult",
    "granger_causality",
    "irf",
    "structural_break",
    "StructuralBreakResult",
    "cusum_test",
    "chow_test",
    "dm_test",
    "clark_west",
    "runtest",
    "RunsTestResult",
    "acd",
    "ACDResult",
    "keenan_test",
    "tsay_test",
    "NonlinearityTestResult",
    "phillips_ouliaris",
    "mq",
    "march_test",
    "var_autocov",
    "PhillipsOuliarisResult",
    "tssmooth",
    "TSSmoothResult",
    "bds",
    "engle_granger",
    "johansen",
    "CointegrationResult",
    "local_projections",
    "LocalProjectionsResult",
    "StateDependentLPResult",
    "garch",
    "GARCHResult",
    "arima",
    "arma_acf",
    "arma_roots",
    "arma_to_ar",
    "arma_to_ma",
    "ARIMAResult",
    "bvar",
    "dlm",
    "DLMResult",
    "BVARResult",
    "its",
    "ITSResult",
    "unitroot",
    "UnitRootResult",
    "ardl",
    "ARDLResult",
    "corrgram",
    "varsoc",
    "vec",
    "VECResult",
    "ets",
    "ETSResult",
    "simple_forecast",
    "SimpleForecastResult",
    "forecast_accuracy",
    "tscv",
    "TSCVResult",
    "stl",
    "classical_decompose",
    "DecompositionResult",
    "ljungbox",
    "ndiffs",
    "nsdiffs",
    "boxcox_lambda",
    "fourier_terms",
    "hierarchy",
    "Hierarchy",
    "reconcile",
    "ReconcileResult",
    "ts_features",
    "bootstrap_series",
    "bagged_forecast",
    "BaggedForecastResult",
    "seasonal_dummies",
    "beveridge_nelson",
    "BeveridgeNelsonResult",
    "johansen_lrtest",
    "JohansenLRTest",
    "lrvar",
    "LongRunVariance",
    "periodogram",
    "ar_yw",
    "ARYWResult",
    "arma_spectrum",
    "boxcox_ar",
    "BoxCoxARResult",
    "eacf",
    "EACFResult",
    "arfima",
    "ARFIMAResult",
    "cross_spectrum",
    "CrossSpectrumResult",
    "gph",
    "GPHResult",
    "ucm",
    "UCMResult",
    "SpectrumResult",
    "cumulative_periodogram_test",
    "CumulativePeriodogramResult",
    "tsfilter",
    "FilterResult",
    "xcorr",
    "CrossCorrelogram",
    "zivot_andrews",
    "ZivotAndrewsResult",
    "kalman_filter",
    "KalmanResult",
    "statespace",
    "StateSpaceResult",
    "tvp_var",
    "TVPVARResult",
    "mswitch",
    "MarkovSwitchingResult",
    "tvp_var_sv",
    "TVPVARSVResult",
    "mswitch_lrtest",
    "MarkovSwitchingLRTest",
]


def __getattr__(name: str) -> Any:
    # ``ets`` compiles its recursions with numba; importing it on first use
    # keeps ``import statspai`` free of that import.
    if name in ("ets", "ETSResult"):
        from . import _ets

        return getattr(_ets, name)
    # the stochastic-volatility TVP-VAR pulls in the MCMC kernels
    if name in ("tvp_var_sv", "TVPVARSVResult"):
        from . import _tvp_var_sv

        return getattr(_tvp_var_sv, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
