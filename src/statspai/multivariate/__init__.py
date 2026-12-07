"""Multivariate methods: principal components, factor analysis, cluster
analysis and discriminant analysis."""

from .cluster import HClustResult, KMeansResult, hclust, kmeans
from .discriminant import DiscrimResult, discrim
from .factor import FactorResult, factor
from .pca import PCAResult, pca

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
]
