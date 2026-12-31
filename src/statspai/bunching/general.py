"""
Bunching ratio under two polynomial counterfactuals.

The module bins the running variable, fits a polynomial counterfactual
density that leaves out the two bins at the cutoff, and reports

    ratio = excess mass in those two bins / (n * density * bandwidth^2)

twice: with a quadratic counterfactual (``naive_elasticity``) and with
a polynomial of ``polynomial_order`` (``bias_corrected_elasticity``). The standard
error and interval of the second come from a bootstrap.

The ratio is this module's own summary. It is not the estimator of the
general bunching design of Song (2025, arXiv 2411.03625), which
motivated the comparison of counterfactual orders, and it is not an
elasticity in tax-rate units: no kink size enters it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._bootstrap import bootstrap_se as _bootstrap_se
from ..core._critical import level_label


@dataclass
class GeneralBunchingResult(ResultProtocolMixin):
    """Bunching ratio under two polynomial counterfactuals.

    ``naive_elasticity`` is the ratio with a quadratic counterfactual and
    ``bias_corrected_elasticity`` the one with a polynomial of
    ``polynomial_order``, with its bootstrap standard error and interval.
    The names are historical: neither is an elasticity.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> base = rng.normal(0.0, 1.0, size=2000)
    >>> bunchers = np.abs(rng.normal(0.0, 0.05, size=300))
    >>> df = pd.DataFrame({"earnings": np.concatenate([base, bunchers])})
    >>> res = sp.general_bunching(
    ...     df, running="earnings", cutoff=0.0, n_boot=50
    ... )
    >>> isinstance(res, sp.GeneralBunchingResult)
    True
    >>> res.n_obs
    2300
    """

    naive_elasticity: float
    bias_corrected_elasticity: float
    se: float
    ci: tuple
    polynomial_order: int
    n_obs: int
    #: the intervals have level ``1 - alpha``
    alpha: float = 0.05

    def summary(self) -> str:
        return (
            "Bunching ratio: excess mass / (n x density x bandwidth^2)\n"
            "=" * 42 + "\n"
            f"  N            : {self.n_obs}\n"
            f"  Poly order   : {self.polynomial_order}\n"
            f"  Order 2      : {self.naive_elasticity:+.4f}\n"
            f"  Order {self.polynomial_order:<7}: "
            f"{self.bias_corrected_elasticity:+.4f} (SE {self.se:.4f})\n"
            f"  {level_label(self.alpha)} CI       : [{self.ci[0]:+.4f}, {self.ci[1]:+.4f}]\n"
        )


def general_bunching(
    data: pd.DataFrame,
    running: str,
    cutoff: float = 0.0,
    bandwidth: float = 1.0,
    bin_width: Optional[float] = None,
    polynomial_order: int = 4,
    alpha: float = 0.05,
    n_boot: int = 200,
    seed: int = 0,
) -> GeneralBunchingResult:
    """
    Bunching ratio under a quadratic and a higher-order counterfactual.

    Reports excess mass in the two bins at the cutoff divided by
    ``n * density * bandwidth**2``, with the counterfactual density from
    a quadratic (``naive_elasticity``) and from a polynomial of
    ``polynomial_order`` (``bias_corrected_elasticity``) fitted to the other bins. The
    field names are historical: no kink size enters, so the ratio is not
    an elasticity in tax-rate units, and the function does not implement
    the estimator of Song (2025).

    Parameters
    ----------
    data : pd.DataFrame
    running : str
        Running variable (e.g. earnings).
    cutoff : float, default 0.0
    bandwidth : float, default 1.0
    bin_width : float, optional
        Defaults to bandwidth / 25.
    polynomial_order : int, default 4
        Order of the counterfactual polynomial fit.
    alpha : float
    n_boot : int
    seed : int

    Returns
    -------
    GeneralBunchingResult
        The quadratic-counterfactual ratio and the higher-order ratio,
        the latter with a bootstrap SE and confidence interval.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> base = rng.normal(0.0, 1.0, size=2000)
    >>> bunchers = np.abs(
    ...     rng.normal(0.0, 0.05, size=300)
    ... )  # mass near the kink
    >>> df = pd.DataFrame({"earnings": np.concatenate([base, bunchers])})
    >>> res = sp.general_bunching(
    ...     df, running="earnings", cutoff=0.0, n_boot=50
    ... )
    >>> res.n_obs
    2300
    >>> res.polynomial_order
    4
    >>> bool(np.isfinite(res.bias_corrected_elasticity))
    True
    """
    df = data[[running]].dropna().reset_index(drop=True)
    R = df[running].to_numpy(float)
    n = len(df)
    if bin_width is None:
        bin_width = bandwidth / 25.0
    rng = np.random.default_rng(seed)

    def _elasticity(running_values: np.ndarray, order: int) -> float:
        bins = np.arange(
            cutoff - bandwidth,
            cutoff + bandwidth + bin_width,
            bin_width,
        )
        counts, edges = np.histogram(running_values, bins=bins)
        centers = 0.5 * (edges[:-1] + edges[1:])
        excluded = (centers > cutoff - bin_width) & (centers < cutoff + bin_width)
        fit_mask = ~excluded
        if fit_mask.sum() < order + 1:
            return float("nan")
        coef = np.polyfit(centers[fit_mask], counts[fit_mask], order)
        cf = np.polyval(coef, centers)
        excess = float(np.sum(counts[excluded] - cf[excluded]))
        f_at = float(np.mean(counts[fit_mask]) / max(n * bin_width, 1e-9))
        if f_at == 0 or bandwidth == 0:
            return float("nan")
        eps_first = excess / (n * f_at * bandwidth**2)
        return float(eps_first)

    naive = _elasticity(R, order=2)
    corrected = _elasticity(R, order=polynomial_order)

    # Bootstrap SE on the corrected estimator
    boot = np.full(n_boot, np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            boot[b] = _elasticity(R[idx], order=polynomial_order)
        except (np.linalg.LinAlgError, ValueError):
            # The draw stays NaN; _bootstrap_se counts it and reports it.
            continue
    se = _bootstrap_se(boot, label="bunching.general")
    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    ci = (corrected - z_crit * se, corrected + z_crit * se)

    _result = GeneralBunchingResult(
        naive_elasticity=naive if naive == naive else corrected,
        bias_corrected_elasticity=corrected,
        se=se,
        ci=ci,
        polynomial_order=polynomial_order,
        n_obs=n,
        alpha=float(alpha),
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.bunching.general_bunching",
            params={
                "running": running,
                "cutoff": cutoff,
                "bandwidth": bandwidth,
                "bin_width": bin_width,
                "polynomial_order": polynomial_order,
                "alpha": alpha,
                "n_boot": n_boot,
                "seed": seed,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
