"""HAC (kernel) weight matrix for ``sp.iv(method='gmm', wmatrix='hac')``.

Stata ``ivregress gmm ..., wmatrix(hac kernel #)``: the moment covariance
is the kernel-weighted sum of the autocovariances of ``W_i e_i`` over the
rows in their data order, with kernel argument ``j / (# + 1)`` (so the
Bartlett weights are ``1 - j / (# + 1)``, Newey-West with ``#`` lags).
The kernels and the autocovariance sum are those of :func:`sp.lrvar`
(``timeseries/lrvar.py``); nothing is re-implemented here.
"""

from typing import Any, Optional, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility

#: ``hac_kernel=`` spellings -> the kernel name used by ``sp.lrvar``.
_HAC_KERNELS = {
    "bartlett": "bartlett",
    "nwest": "bartlett",
    "newey-west": "bartlett",
    "parzen": "parzen",
    "gallant": "parzen",
    "quadraticspectral": "qs",
    "quadratic-spectral": "qs",
    "qs": "qs",
    "andrews": "qs",
}


def resolve_hac_options(
    wmatrix: Optional[str],
    hac_kernel: Any,
    hac_lags: Any,
    cluster: Any,
) -> Tuple[Optional[str], Optional[int]]:
    """Validate ``hac_kernel=`` / ``hac_lags=``; return ``(kernel, lags)``.

    Both are ``None`` unless ``wmatrix == 'hac'``. ``hac_lags`` is required
    with ``wmatrix='hac'`` (an integer of at least 1, as in Stata, which
    refuses ``hac bartlett 0``) and refused otherwise.
    """
    if wmatrix != "hac":
        if hac_lags is not None or hac_kernel is not None:
            raise MethodIncompatibility(
                "hac_lags= / hac_kernel= set the HAC weight matrix and "
                "need wmatrix='hac'.",
                recovery_hint="Pass method='gmm', wmatrix='hac', hac_lags=<int>.",
                diagnostics={"wmatrix": wmatrix},
            )
        return None, None
    if cluster is not None:
        raise MethodIncompatibility(
            "wmatrix='hac' cannot be combined with cluster= (Stata "
            "ivregress gmm has no clustered HAC weight matrix).",
            recovery_hint="Drop cluster=, or use wmatrix='cluster'.",
            diagnostics={"wmatrix": "hac"},
        )
    kernel_key = "bartlett" if hac_kernel is None else str(hac_kernel).strip().lower()
    if kernel_key not in _HAC_KERNELS:
        raise MethodIncompatibility(
            f"Unknown hac_kernel={hac_kernel!r}.",
            recovery_hint="Use 'bartlett' (Newey-West), 'parzen' or "
            "'quadraticspectral'.",
            diagnostics={
                "hac_kernel": hac_kernel,
                "valid": ["bartlett", "parzen", "quadraticspectral"],
            },
        )
    if hac_lags is None:
        raise MethodIncompatibility(
            "wmatrix='hac' needs hac_lags= (the number of lags, as in "
            "Stata's wmatrix(hac bartlett #)).",
            recovery_hint="Pass hac_lags=<int>, e.g. hac_lags=2.",
            diagnostics={"wmatrix": "hac"},
        )
    if isinstance(hac_lags, bool) or not float(hac_lags).is_integer():
        raise MethodIncompatibility(
            f"hac_lags={hac_lags!r} must be a whole number of lags.",
            recovery_hint="Pass an integer of at least 1.",
            diagnostics={"hac_lags": hac_lags},
        )
    lags = int(hac_lags)
    if lags < 1:
        raise MethodIncompatibility(
            f"hac_lags={lags} must be at least 1 (with no lags the HAC "
            "matrix is the robust one: use wmatrix='robust').",
            recovery_hint="Pass hac_lags >= 1, or wmatrix='robust'.",
            diagnostics={"hac_lags": lags},
        )
    return _HAC_KERNELS[kernel_key], lags


def hac_meat(W: np.ndarray, resid: np.ndarray, kernel: str, lags: int) -> np.ndarray:
    """``(1/n) sum_j k(j / (lags + 1)) (G_j + G_j')`` of ``u_i = W_i e_i``.

    ``G_j = sum_t u_t u_{t-j}'`` over the rows in their order; ``G_0`` enters
    once. The Bartlett and Parzen weights vanish after ``lags``; the
    quadratic-spectral kernel uses every lag.
    """
    from ..timeseries.lrvar import _kernel_sum, _kernel_weights

    n = W.shape[0]
    if lags >= n:
        raise MethodIncompatibility(
            f"hac_lags={lags} needs more than {lags} observations; "
            f"the estimation sample has {n}.",
            recovery_hint="Use fewer lags.",
            diagnostics={"hac_lags": lags, "n": n},
        )
    u = W * resid[:, np.newaxis]
    n_w = n if kernel == "qs" else lags + 1
    weights = _kernel_weights(np.arange(n_w) / (lags + 1.0), kernel)
    meat: np.ndarray = _kernel_sum(u, weights) / n
    return meat
