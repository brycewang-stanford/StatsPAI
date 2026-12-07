"""
Inference module for StatsPAI.

Provides robust inference methods for supported estimator results:
- Wild Cluster Bootstrap (Cameron, Gelbach & Miller 2008)
- Randomization Inference (Fisher 1935; Young 2019)
"""

from .aipw import aipw
from .basic_tests import ci, prtest, sktest, swilk
from .bitest import BiTestResult, bitest
from .bootstrap import BootstrapResult, bootstrap
from .conley import conley
from .conley_sensitivity import ConleySensitivityResult, conley_sensitivity
from .cronbach import CronbachAlphaResult, cronbach_alpha
from .difference_in_means import difference_in_means
from .effect_size import cor_test, esize
from .fisher_test import fisher_test
from .front_door import front_door
from .g_computation import g_computation
from .huber_location import HuberLocationResult, huber_location
from .ibragimov_mueller import IbragimovMuellerResult, ibragimov_mueller
from .ipw import ipw
from .iv_wild import iv_wild_bootstrap
from .jackknife import cr2_se, jackknife_se, wild_cluster_boot
from .jarque_bera import JarqueBeraResult, jarque_bera
from .lm_lin import lm_lin
from .loneway import loneway
from .meta_analysis import MetaAnalysisResult, meta_analysis
from .meta_regression import (
    MetaRegressionResult,
    TrimFillResult,
    meta_regression,
    trim_and_fill,
)
from .moulton import moulton
from .multiway_cluster import (
    cluster_robust_se,
    cr3_jackknife_vcov,
    multiway_cluster_vcov,
)
from .pate import PATEEstimator, pate
from .ppi import ppi_mean, ppi_ols
from .randomization import FisherResult, RITestResult, fisher_exact, ri_test
from .rank_tests import (
    ClassicTestResult,
    ksmirnov,
    ktau,
    kwallis,
    median_test,
    oneway,
    ranksum,
    robvar,
    signrank,
    spearman,
)
from .sdtest import SDTestResult, sdtest, ztest
from .suest import SuestResult, suest
from .ttest import TTestResult, ttest
from .twoway_cluster import twoway_cluster
from .vcov_refit import vcov, vcov_compare
from .wild_bootstrap import wild_cluster_bootstrap
from .wild_subcluster import subcluster_wild_bootstrap, wild_cluster_ci_inv

__all__ = [
    "wild_cluster_bootstrap",
    "iv_wild_bootstrap",
    "aipw",
    "ri_test",
    "suest",
    "SuestResult",
    "fisher_exact",
    "fisher_test",
    "FisherResult",
    "RITestResult",
    "ipw",
    "g_computation",
    "front_door",
    "bootstrap",
    "BootstrapResult",
    "twoway_cluster",
    "vcov",
    "vcov_compare",
    "conley",
    "conley_sensitivity",
    "ConleySensitivityResult",
    "ibragimov_mueller",
    "IbragimovMuellerResult",
    "pate",
    "PATEEstimator",
    "jackknife_se",
    "cr2_se",
    "wild_cluster_boot",
    "subcluster_wild_bootstrap",
    "wild_cluster_ci_inv",
    "multiway_cluster_vcov",
    "cluster_robust_se",
    "cr3_jackknife_vcov",
    "meta_analysis",
    "MetaAnalysisResult",
    "meta_regression",
    "MetaRegressionResult",
    "trim_and_fill",
    "TrimFillResult",
    "ppi_mean",
    "ppi_ols",
    "ttest",
    "sdtest",
    "ztest",
    "prtest",
    "ClassicTestResult",
    "ranksum",
    "signrank",
    "huber_location",
    "HuberLocationResult",
    "kwallis",
    "spearman",
    "cor_test",
    "esize",
    "ktau",
    "ksmirnov",
    "median_test",
    "robvar",
    "oneway",
    "loneway",
    "cronbach_alpha",
    "CronbachAlphaResult",
    "moulton",
    "sktest",
    "swilk",
    "jarque_bera",
    "JarqueBeraResult",
    "ci",
    "SDTestResult",
    "TTestResult",
    "bitest",
    "BiTestResult",
    "difference_in_means",
    "lm_lin",
]
