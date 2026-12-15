"""Multivariate methods: principal components, factor analysis, cluster
analysis, discriminant analysis, robust covariance and the skew-t
distribution."""

from .cluster import HClustResult, KMeansResult, hclust, kmeans
from .discriminant import DiscrimResult, discrim
from .factor import FactorResult, factor
from .pca import PCAResult, pca
from .robust_cov import RobustCovResult, robust_cov
from .skew_t import SkewTFitResult, SkewTModel, skew_t, skew_t_fit

__all__ = [
    "pca",
    "PCAResult",
    "factor",
    "FactorResult",
    "kmeans",
    "KMeansResult",
    "hclust",
    "HClustResult",
    "discrim",
    "DiscrimResult",
    "robust_cov",
    "RobustCovResult",
    "skew_t",
    "skew_t_fit",
    "SkewTModel",
    "SkewTFitResult",
]
