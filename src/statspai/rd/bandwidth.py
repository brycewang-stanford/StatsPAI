"""
Bandwidth selection for local polynomial RD estimation.

This module is the public entry point ``sp.rdbwselect``. The arithmetic
lives in :mod:`statspai.rd._cct_bandwidth`, which is the same
Calonico-Cattaneo-Titiunik three-stage cascade ``sp.rdrobust`` uses to
pick its own default bandwidth, so the two cannot disagree.

They did until 1.27.0. This file used to carry a complete second
implementation -- a single-step rule of thumb, roughly 600 lines of it --
and ``sp.rdbwselect`` called that one while the estimator called the
cascade. The rule of thumb returned bandwidths 2.8x to 4.8x too narrow and
did not vary with the polynomial order, because its exponent 1/5 equals
CCT's 1/(2p+3) only at p == 1. It has been removed rather than deprecated:
keeping a known-wrong implementation of a quantity that already has a
right one in the same subpackage is what produced the defect.

All ten selectors ``rdrobust`` offers are supported, including the
``sum`` forms that ``comb1`` / ``comb2`` are defined in terms of. Sharp
RD, covariate adjustment and cluster-robust variance are supported;
covariates collinear with the running variable are refused rather than
silently absorbed (see :func:`statspai.rd._core._check_covariate_rank`).

References
----------
Calonico, S., Cattaneo, M.D. and Farrell, M.H. (2020).
"Optimal Bandwidth Choice for Robust Bias-Corrected Inference in
Regression Discontinuity Designs." *Econometrics Journal*, 23(2),
192-210. [@calonico2020optimal]

Calonico, S., Cattaneo, M.D. and Titiunik, R. (2014).
"Robust Nonparametric Confidence Intervals for Regression-Discontinuity
Designs." *Econometrica*, 82(6), 2295-2326. [@calonico2014robust]
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from ..core._call_record import records_call
from ._cct_bandwidth import (
    BW_SELECTORS,
    announce_release_change,
    cct_bandwidth,
    masspoint_shares,
)
from ._core import _check_covariate_rank

# ======================================================================
# Public API
# ======================================================================

#: The ten selectors ``rdrobust::rdbwselect`` offers. ``msesum`` and
#: ``cersum`` were absent until the Track A module 88 sweep: they are the
#: sum-form cascades that ``*comb1`` / ``*comb2`` are *built from*, so the
#: public entry point could not reach a bandwidth its own combination rules
#: depend on.
_VALID_METHODS = set(BW_SELECTORS)


@records_call("rdbwselect")
@accepts_aliases(
    _strict=True, running="x", cutoff="c", covariates="covs", controls="covs"
)
def rdbwselect(
    data: pd.DataFrame,
    y: str,
    x: str,
    c: float = 0,
    fuzzy: Optional[str] = None,
    deriv: int = 0,
    p: int = 1,
    q: Optional[int] = None,
    covs: Optional[List[str]] = None,
    kernel: str = "triangular",
    bwselect: str = "mserd",
    cluster: Optional[str] = None,
    vce: str = "nn",
    all: bool = False,
    masspoints: str = "adjust",
    nnmatch: int = 3,
    scaleregul: float = 1.0,
    bwcheck: Optional[int] = None,
    bwrestrict: bool = True,
    stdvars: bool = False,
    rdrobust_version: Optional[str] = None,
) -> pd.DataFrame:
    """
    Bandwidth selection for local polynomial RD estimation.

    Runs the Calonico-Cattaneo-Titiunik three-stage cascade and returns all
    ten MSE-optimal and CER-optimal selectors ``rdrobust`` offers.
    MSE-optimal bandwidths minimize the mean squared error of the RD point
    estimator, while CER-optimal bandwidths minimize the coverage error
    rate of robust bias-corrected confidence intervals.

    This is the same code path ``sp.rdrobust`` uses to pick its own default
    bandwidth, so a value read here and passed back as ``h=`` reproduces
    ``sp.rdrobust``'s default fit exactly. Pinned against
    ``rdrobust::rdbwselect`` (R) and the ``rdbwselect`` ado (Stata) by Track
    A module ``88_rdbwselect`` to 1.8e-12 and 3.7e-9 respectively, across
    all ten selectors, polynomial orders 1-3, three kernels, covariate
    adjustment, clustering and the regression-kink derivative.

    .. versionchanged:: 1.27.0
       Both properties above are new. This function previously ran a
       separate single-step rule of thumb and returned bandwidths 2.8x-4.8x
       too narrow, and the four ``comb`` selectors resolved to the plain
       ``rd`` cascade. See MIGRATION.md — results should be recomputed.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.
    y : str
        Outcome variable column name.
    x : str
        Running variable column name.
    c : float, default 0
        RD cutoff value.
    fuzzy : str, optional
        Treatment variable name for fuzzy RD. The MSE being minimised is
        then the one for the Wald ratio rather than for the reduced form,
        so every stage of the cascade changes.

        .. versionchanged:: 1.27.0
           This argument was parsed and then discarded: it was never passed
           to the bandwidth cascade, so ``fuzzy=`` returned the sharp
           bandwidth while the docstring claimed otherwise. On a two-sided
           noncompliance replica of the Lee 2008 senate data that is a 9%
           to 16% error in ``h``. Designs with **one-sided** noncompliance
           were unaffected, because ``rdbwselect`` itself falls back to the
           sharp bandwidth there (R's ``perf_comp``) -- which is also why
           the defect survived: the fixture in the repository was one-sided.
    deriv : int, default 0
        Derivative order. 0 = standard RD (jump in level),
        1 = regression kink design (change in slope).
    p : int, default 1
        Polynomial order for point estimation (1 = local linear).
    q : int, optional
        Polynomial order for bias correction. Default is p + 1.
    covs : list of str, optional
        Covariate column names. When provided, the variance estimates
        used in bandwidth selection account for covariate adjustment,
        typically yielding narrower bandwidths.
    kernel : str, default 'triangular'
        Kernel function: 'triangular', 'uniform', or 'epanechnikov'.
    bwselect : str, default 'mserd'
        Bandwidth selection method. One of:

        - ``'mserd'`` : MSE-optimal common bandwidth (default)
        - ``'msetwo'`` : MSE-optimal separate left/right bandwidths
        - ``'msesum'`` : MSE-optimal for the sum of the two intercepts
        - ``'msecomb1'`` : ``min(mserd, msesum)``, per side
        - ``'msecomb2'`` : ``median(msetwo, mserd, msesum)``, per side
        - ``'cerrd'``, ``'certwo'``, ``'cersum'``, ``'cercomb1'``,
          ``'cercomb2'`` : the CER-optimal counterparts of the above

        The combination rules are applied to the finished ``h`` and ``b``
        of each cascade, element-wise per side -- not stage by stage.
    cluster : str, optional
        Cluster variable name for cluster-robust variance estimation.
    vce : {'nn', 'hc0', 'hc1', 'hc2', 'hc3', 'cr1', 'cr2', 'cr3'}, default 'nn'
        Variance estimator inside the bandwidth cascade, R
        ``rdbwselect(vce=)``: ``'nn'`` uses nearest-neighbour residuals,
        the ``hc*`` family regression residuals. With ``cluster=``,
        ``'nn'`` / ``'hc0'`` / ``'hc1'`` become R's ``'cr1'`` and
        ``'hc2'`` / ``'hc3'`` R 4.0.0's ``'cr2'`` / ``'cr3'``; ``'cr*'``
        without ``cluster=`` fall back to ``'hc*'`` (with a warning). The
        bandwidths equal ``sp.rdrobust``'s with the same ``vce``.
        Stata's spellings ``'cluster v'`` and ``'nncluster v'`` (also
        inside ``'vce(...)'``) are read as ``cluster='v'`` with that
        variance.
    all : bool, default False
        If True, compute and return all ten bandwidth types.
    masspoints : {'adjust', 'check', 'off'}, default 'adjust'
        R ``rdbwselect(masspoints=)``. When 20% or more of either side's
        observations are tied, ``'adjust'`` uses the count of unique
        running-variable values in the reference bandwidth and floors the
        pilot bandwidth at the 10th unique value from the cutoff;
        ``'check'`` only warns; ``'off'`` treats the data as continuous.
    nnmatch : int, default 3
        Minimum number of neighbours for the nearest-neighbour variance
        (``vce='nn'``); ties at the last neighbour's distance are all used.
    scaleregul : float, default 1.0
        Scale of the regularisation term in the denominator of the
        selectors; ``0`` removes it (wider bandwidths).
    bwcheck : int, optional
        Widen the preliminary bandwidths so that they hold at least this
        many distinct values of the running variable on each side: the
        pilot bandwidth and the first preliminary bandwidth are raised to
        the distance of the ``bwcheck``-th distinct value (the farther of
        the two sides for a common bandwidth). ``masspoints='adjust'`` sets
        10 by itself when it detects mass points.
    bwrestrict : bool, default True
        Cap the bandwidths at the range of the running variable (the wider
        side for a common bandwidth, each side's own for the ``two`` forms).
    stdvars : bool, default False
        Divide the outcome and the centred running variable by their
        standard deviations before selecting, and scale the bandwidths
        back. The selectors are scale equivariant, so without ties the
        result moves only by rounding error. With ties, under
        ``rdrobust_version='4.0.0'``, the nearest-neighbour distances are
        measured on the score divided by R's ``sd()`` of the sorted score,
        as R does, which can change the bandwidths. Mass-point counts stay
        on the original score. ``False`` is R ``rdrobust`` 4.0.0's
        default; 4.1.1 / Stata 11.1.1 default to on.
    rdrobust_version : {'4.0.0', '4.1.1', '4.1.4'}, optional
        Release of the reference package whose numerical conventions are
        followed; see ``sp.rdrobust``. Not given, it is ``'4.0.0'``, and
        ``'4.1.4'`` from StatsPAI 2.0. ``'4.1.1'`` (Stata ``'11.1.1'``,
        Python ``'2.1.1'``) reproduces the October 2026 releases, whose
        bandwidths differ from 4.0.0's by about 1e-7 to 1e-5 on a continuous
        score and by up to about 1e-3 on a score with mass points (see
        ``sp.rdrobust``). ``'4.1.4'`` selects the same bandwidths as
        ``'4.1.1'``.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``[method, h_left, h_right, b_left, b_right,
        n_left, n_right]``. When ``all=False``, contains a single row for
        the selected method. When ``all=True``, contains ten rows, one
        per method.

    Notes
    -----
    The CER-optimal bandwidth is related to the MSE-optimal bandwidth by:

        h_CER = h_MSE * n^{-1/((2p+3)(2p+5))}

    For p=1 (local linear), this gives h_CER ~ h_MSE * n^{-1/35}, which
    is strictly narrower than h_MSE. The narrower bandwidth yields
    confidence intervals with better coverage properties at the cost of
    slightly wider intervals.

    The MSE-optimal bandwidth has rate n^{-1/(2p+3)} while the CER rate
    is n^{-1/(2p+3) - 1/((2p+3)(2p+5))}. For large samples the
    difference is meaningful: CER bandwidths produce robust CIs that
    achieve their nominal coverage rate, whereas MSE bandwidths can
    exhibit substantial coverage distortion.

    References
    ----------
    Calonico, S., Cattaneo, M.D. and Farrell, M.H. (2020).
    "Optimal Bandwidth Choice for Robust Bias-Corrected Inference in
    Regression Discontinuity Designs." *Econometrics Journal*, 23(2),
    192-210. [@calonico2020optimal]

    Calonico, S., Cattaneo, M.D. and Titiunik, R. (2014).
    "Robust Nonparametric Confidence Intervals for Regression-Discontinuity
    Designs." *Econometrica*, 82(6), 2295-2326. [@calonico2014robust]

    Examples
    --------
    Basic MSE-optimal bandwidth:

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(42)
    >>> n = 2000
    >>> x = rng.uniform(-1, 1, n)
    >>> y = 0.5 * x + 3.0 * (x >= 0) + rng.normal(0, 0.3, n)
    >>> df = pd.DataFrame({'y': y, 'x': x})
    >>> bw = sp.rdbwselect(df, y='y', x='x', c=0)
    >>> bool('h_left' in bw.columns)  # DataFrame with bandwidth info
    True

    Compare all eight bandwidth methods:

    >>> bw_all = sp.rdbwselect(df, y='y', x='x', c=0, all=True)
    >>> bool(len(bw_all) >= 1)
    True

    CER-optimal bandwidth for better coverage:

    >>> bw_cer = sp.rdbwselect(df, y='y', x='x', c=0, bwselect='cerrd')
    >>> bool(bw_cer is not None)
    True

    Fuzzy RD with covariates:

    >>> treated = ((x >= 0) & (rng.uniform(0, 1, n) < 0.85)).astype(float)
    >>> df['treated'] = treated
    >>> df['age'] = rng.normal(40, 10, n)
    >>> df['gender'] = rng.integers(0, 2, n).astype(float)
    >>> bw_fuzzy = sp.rdbwselect(df, y='y', x='x', c=0,
    ...                          fuzzy='treated', covs=['age', 'gender'])
    >>> bool(bw_fuzzy is not None)
    True
    """
    # --- Validate inputs ---
    if kernel not in ("triangular", "uniform", "epanechnikov"):
        raise ValueError(  # pragma: no cover
            f"kernel must be 'triangular', 'uniform', or 'epanechnikov', "
            f"got '{kernel}'"
        )
    if bwselect not in _VALID_METHODS:
        raise ValueError(  # pragma: no cover
            f"bwselect must be one of {sorted(_VALID_METHODS)}, " f"got '{bwselect}'"
        )
    from ._cct_bandwidth import _VCE_KINDS, _cluster_vce_note, _split_rd_vce

    vce, cluster = _split_rd_vce(vce, cluster, "rdbwselect")
    if str(vce).lower() not in _VCE_KINDS:
        raise ValueError(f"vce must be one of {sorted(_VCE_KINDS)}, got {vce!r}.")
    vce = _cluster_vce_note(str(vce).lower(), cluster, "rdbwselect")
    if deriv < 0:
        raise ValueError(f"deriv must be non-negative, got {deriv}")  # pragma: no cover
    if p < 1:
        raise ValueError(f"p must be >= 1, got {p}")  # pragma: no cover
    if deriv > 0 and p < deriv + 1:
        p = deriv + 1
    if q is None:
        q = p + 1
    if q <= p:
        raise ValueError(f"q must be > p, got q={q}, p={p}")  # pragma: no cover
    from ..exceptions import MethodIncompatibility
    from ._cct_bandwidth import release_conventions

    if isinstance(nnmatch, bool) or int(nnmatch) != nnmatch or nnmatch < 1:
        raise MethodIncompatibility(
            f"rdbwselect: nnmatch must be a positive integer, got {nnmatch!r}."
        )
    if bwcheck is not None and (
        isinstance(bwcheck, bool) or int(bwcheck) != bwcheck or bwcheck < 1
    ):
        raise MethodIncompatibility(
            f"rdbwselect: bwcheck must be a positive integer or None, got {bwcheck!r}."
        )
    if not (np.isfinite(scaleregul) and scaleregul >= 0):
        raise MethodIncompatibility(
            f"rdbwselect: scaleregul must be finite and >= 0, got {scaleregul!r}."
        )
    release = release_conventions(rdrobust_version)["release"]

    # --- Parse data ---
    Y = data[y].values.astype(float)
    X_raw = data[x].values.astype(float)
    X_c = X_raw - c

    # Drop missing
    valid = np.isfinite(Y) & np.isfinite(X_c)
    if fuzzy is not None:
        D = data[fuzzy].values.astype(float)
        valid &= np.isfinite(D)
    else:
        D = None

    if covs is not None:
        covs_data = data[covs].values.astype(float)
        valid &= np.all(np.isfinite(covs_data), axis=1)
    else:
        covs_data = None

    if cluster is not None:
        cluster_vals = data[cluster].values
        # A row with no cluster is dropped, as in R and sp.rdrobust.
        valid &= pd.notna(data[cluster]).to_numpy()
    else:
        cluster_vals = None

    # Apply valid mask
    Y = Y[valid]
    X_c = X_c[valid]
    X_raw = X_raw[valid]
    if D is not None:
        D = D[valid]
    if covs_data is not None:
        covs_data = covs_data[valid]
    if cluster_vals is not None:
        cluster_vals = cluster_vals[valid]

    n = len(Y)
    if n < 20:
        raise ValueError(f"Need at least 20 observations, got {n}.")  # pragma: no cover
    if rdrobust_version is None:
        from .._default_change import called_directly

        if called_directly("rdbwselect"):
            announce_release_change("rdbwselect", X_raw)

    left = X_c < 0
    right = X_c >= 0
    n_left = int(left.sum())
    n_right = int(right.sum())
    mass = masspoint_shares(X_c, masspoints, "rdbwselect")

    if n_left < p + 2 or n_right < p + 2:
        raise ValueError(  # pragma: no cover
            f"Not enough observations on each side of the cutoff "
            f"(left={n_left}, right={n_right}, need >= {p + 2})."
        )

    # --- Compute bandwidths ---
    # The CCT three-stage cascade in ``rd/_cct_bandwidth.py``, which is the
    # same code path ``sp.rdrobust`` uses and which is pinned against
    # ``rdrobust::rdbwselect`` by Track A module 88.
    #
    # This entry point previously ran a single-step rule of thumb of its own
    # (``_compute_all_bandwidths``, now retired). That formula's exponent
    # 1/5 equals CCT's 1/(2p+3) only at p == 1, and it produced no separate
    # bias bandwidth b, so the published function returned h between 2.8x
    # and 4.8x too narrow -- 4.63 against R's 17.75 on the Lee 2008 senate
    # replica -- while its docstring advertised Calonico, Cattaneo and
    # Farrell (2020). A user who took a bandwidth from sp.rdbwselect and
    # passed it to sp.rdrobust(h=...) got a materially different estimate
    # from sp.rdrobust's own default, with nothing to signal the mismatch.
    _check_covariate_rank(X_c, covs_data, p, names=covs, where="rdbwselect")

    def _bw_for(method: str) -> Tuple[float, float, float, float]:
        out = cct_bandwidth(
            Y,
            X_raw,  # centred inside: the same X_c, bit for bit
            c=c,
            p=p,
            q=q,
            deriv=deriv,
            kernel=kernel,
            bwselect=method,
            covs=covs_data,
            cluster=cluster_vals,
            vce=vce,
            fuzzy=D,
            masspoints=masspoints,
            nnmatch=int(nnmatch),
            scaleregul=float(scaleregul),
            bwcheck=None if bwcheck is None else int(bwcheck),
            bwrestrict=bool(bwrestrict),
            stdvars=bool(stdvars),
            release=release,
        )
        return out["h_left"], out["h_right"], out["b_left"], out["b_right"]

    # --- Count effective observations for each bandwidth ---
    def _count_effective(h_l: float, h_r: float) -> Tuple[int, int]:
        n_eff_l = int(np.sum((X_c[left] >= -h_l)))
        n_eff_r = int(np.sum((X_c[right] <= h_r)))
        return n_eff_l, n_eff_r

    # --- Build output ---
    # Bandwidths are returned at full precision. They used to be rounded to
    # six decimals here, which capped any downstream agreement at ~1e-6
    # relative and silently perturbed sp.rdrobust(h=...) when a user fed one
    # back in -- a rounded selector output is not the selector's answer.
    methods = list(BW_SELECTORS) if all else [bwselect]
    rows = []
    for method in methods:
        h_l, h_r, b_l, b_r = _bw_for(method)
        n_eff_l, n_eff_r = _count_effective(h_l, h_r)
        rows.append(
            {
                "method": method,
                "h_left": h_l,
                "h_right": h_r,
                "b_left": b_l,
                "b_right": b_r,
                "n_left": n_eff_l,
                "n_right": n_eff_r,
            }
        )
    out = pd.DataFrame(rows)
    out.attrs.update(mass)
    # The options behind the numbers, for sp.validation_scope.
    out.attrs["function"] = "rdbwselect"
    out.attrs["options"] = {
        "p": int(p),
        "q": int(q),
        "deriv": int(deriv),
        "kernel": kernel,
        "vce": vce,
        "cluster": cluster,
        "covs": list(covs) if covs is not None else None,
        "fuzzy": fuzzy,
        "masspoints": masspoints,
        "nnmatch": int(nnmatch),
        "scaleregul": float(scaleregul),
        "bwcheck": None if bwcheck is None else int(bwcheck),
        "bwrestrict": bool(bwrestrict),
        "stdvars": bool(stdvars),
        "rdrobust_version": release,
    }
    return out
