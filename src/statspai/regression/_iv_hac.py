"""HAC (kernel) moment covariance for ``sp.iv``.

Two uses: the GMM weight matrix, Stata ``ivregress gmm ..., wmatrix(hac
kernel #)``, and the HAC variance of any k-class / GMM fit, ``sp.iv(...,
robust='hac', hac_lags=#)`` = ``ivregress ..., vce(hac kernel #)`` =
``ivreg2 ..., robust bw(# + 1)``. The moment covariance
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
    *,
    vce_hac: bool = False,
) -> Tuple[Optional[str], Optional[int]]:
    """Validate ``hac_kernel=`` / ``hac_lags=``; return ``(kernel, lags)``.

    Both are ``None`` unless ``wmatrix == 'hac'`` or the variance is HAC
    (``vce_hac``, i.e. ``robust='hac'``). ``hac_lags`` is then required (an
    integer of at least 1, as in Stata, which refuses ``hac bartlett 0``);
    otherwise it is refused.
    """
    what = "robust='hac'" if vce_hac and wmatrix != "hac" else "wmatrix='hac'"
    if wmatrix != "hac" and not vce_hac:
        if hac_lags is not None or hac_kernel is not None:
            raise MethodIncompatibility(
                "hac_lags= / hac_kernel= set the HAC weight matrix or "
                "variance and need wmatrix='hac' or robust='hac'.",
                recovery_hint="Pass robust='hac', hac_lags=<int> (HAC "
                "variance), or method='gmm', wmatrix='hac', hac_lags=<int>.",
                diagnostics={"wmatrix": wmatrix},
            )
        return None, None
    if cluster is not None:
        raise MethodIncompatibility(
            f"{what} cannot be combined with cluster= (Stata ivregress "
            "has no clustered HAC weight matrix or variance).",
            recovery_hint="Drop cluster=, or use robust='cluster' / "
            "wmatrix='cluster'.",
            diagnostics={"hac": what},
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
            f"{what} needs hac_lags= (the number of lags, as in "
            "Stata's vce(hac bartlett #) / wmatrix(hac bartlett #); "
            "ivreg2's bw() is # + 1).",
            recovery_hint="Pass hac_lags=<int>, e.g. hac_lags=2.",
            diagnostics={"hac": what},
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
            "matrix is the robust one: use robust='hc0' / wmatrix='robust').",
            recovery_hint="Pass hac_lags >= 1, or the robust option.",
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
