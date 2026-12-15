"""Heteroskedasticity- and autocorrelation-consistent middle matrix of
``sp.glm``: the three kernels of Stata's ``vce(hac kernel #)``.

``M = G_0 + sum_j w(j / (L + 1)) (G_j + G_j')`` with ``G_j = sum_t s_t
s_{t-j}'`` the sums of the score products. The Bartlett and Parzen weights
are zero beyond lag ``L``; the quadratic-spectral ones never are, and the sum
then runs over every lag of the sample. No small-sample factor.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..exceptions import MethodIncompatibility

__all__ = ["HAC_KERNELS", "hac_kernel_name", "hac_meat"]

#: spelling -> kernel (Stata's names are nwest, gallant and anderson)
HAC_KERNELS: Dict[str, str] = {
    "nwest": "bartlett",
    "bartlett": "bartlett",
    "gallant": "parzen",
    "parzen": "parzen",
    "anderson": "qs",
    "quadratic_spectral": "qs",
    "qs": "qs",
}


def hac_kernel_name(kernel: Any) -> str:
    """``'bartlett'``, ``'parzen'`` or ``'qs'`` for any accepted spelling."""
    key = str(kernel).strip().lower().replace(" ", "_")
    if key not in HAC_KERNELS:
        raise MethodIncompatibility(
            f"glm: the HAC kernel {kernel!r} is not available; use 'nwest' "
            "(Bartlett), 'gallant' (Parzen) or 'anderson' (quadratic spectral).",
            recovery_hint="Write robust='hac nwest 4' or robust='hac', lags=4.",
            diagnostics={"kernel": repr(kernel), "valid": sorted(HAC_KERNELS)},
        )
    return HAC_KERNELS[key]


def _weights(kernel: str, z: np.ndarray) -> np.ndarray:
    if kernel == "bartlett":
        return np.clip(1.0 - z, 0.0, None)
    if kernel == "parzen":
        inner = 1.0 - 6.0 * z**2 + 6.0 * z**3
        return np.where(z <= 0.5, inner, 2.0 * np.clip(1.0 - z, 0.0, None) ** 3)
    a = 6.0 * np.pi * z / 5.0
    return np.asarray(3.0 / a**2 * (np.sin(a) / a - np.cos(a)))


def hac_meat(S: np.ndarray, lags: int, kernel: str = "bartlett") -> np.ndarray:
    """Middle matrix for the scores ``S`` in time order."""
    n = S.shape[0]
    M = S.T @ S
    last = n - 1 if kernel == "qs" and lags > 0 else min(lags, n - 1)
    if last < 1:
        return np.asarray(M)
    w = _weights(kernel, np.arange(1, last + 1) / (lags + 1.0))
    if last > 200:
        # all lags at once: s_t' (sum_j w_j s_{t-j}) is a convolution
        from scipy.signal import fftconvolve

        past = np.column_stack(
            [fftconvolve(S[:, c], np.r_[0.0, w])[:n] for c in range(S.shape[1])]
        )
        C = S.T @ past
    else:
        C = np.zeros_like(M)
        for j in range(1, last + 1):
            C += w[j - 1] * (S[j:].T @ S[:-j])
    return np.asarray(M + C + C.T)
