"""MSE- and CER-optimal bandwidths for local polynomial RD estimators.

Clean-room rewrite (2026-10-20). The selector follows the direct plug-in
procedure of Calonico, Cattaneo and Titiunik (2014, bib key
``calonico2014robust``, Supplemental Appendix S.2.6) as extended in
Calonico, Cattaneo, Farrell and Titiunik (2019, Review of Economics and
Statistics 101(3), Supplemental Appendix Part IV: covariates, clustering,
one bandwidth per side) and, for the CER rules, Calonico, Cattaneo and
Farrell (2020, bib key ``calonico2020optimal``). R ``rdrobust`` 4.0.0
(GPL-3) was used only as a black box: its outputs on committed data fixed
the implementation choices the papers leave open. The specification, with
the black-box evidence for each convention, is
``docs/dev/cleanroom/rd_cct.md``.

The procedure, for a target of derivative order ``nu`` estimated with a
local polynomial of order ``o`` (CCFT 2019 SA §12):

* a pilot bandwidth ``c = C_K * min(sd(x), IQR(x)/1.349) * N^(-1/5)``
  (§12.1) gives the variance ``V`` of the target and the factor
  multiplying the unknown ``(o+1)``-th derivative in its bias;
* that derivative is estimated by a fit of order ``o_B`` on a preliminary
  bandwidth, which gives the bias ``B`` and the variance ``R`` of the bias
  estimate (the regularisation term of Imbens and Kalyanaraman);
* the bandwidth is ``c * [(1+2nu) V / (2(o+1-nu) (B^2 + 3 s^2 R))]^(1/(2o+3))``
  where ``s`` is ``scaleregul``.

Three such stages run in sequence: the bias bandwidth's own preliminary
bandwidth ``d`` (order ``q+1``, bias from a global order-``q+2`` fit), the
bias bandwidth ``b`` (order ``q``, target ``p+1``, bias on ``d``) and the
main bandwidth ``h`` (order ``p``, target ``deriv``, bias on ``b``). Each
stage is combined across the sides as the RD difference (``rd``), the sum
(``sum``) or side by side (``two``).
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..exceptions import (
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
    StatsPAIWarning,
)
from ._cct_side import (
    Side,
    complete_rows,
    kernel_name,
    partial_out_covariates,
    residual_rows,
    variance_of,
)

__all__ = [
    "cct_bandwidth",
    "cct_bias_corrected",
    "BW_SELECTORS",
    "masspoint_shares",
    "release_conventions",
]

#: The ten selectors of CCFT (2017, Stata Journal) / rdrobust.
BW_SELECTORS = (
    "mserd",
    "msetwo",
    "msesum",
    "msecomb1",
    "msecomb2",
    "cerrd",
    "certwo",
    "cersum",
    "cercomb1",
    "cercomb2",
)

MASSPOINTS = ("adjust", "check", "off")

_VCE_KINDS = frozenset({"nn", "hc0", "hc1", "hc2", "hc3", "cr1", "cr2", "cr3"})

#: Pilot-bandwidth constants C_K (CCT 2014 SA S.2.6 / CCFT 2019 SA §12.1:
#: 2.576 triangular, 1.843 uniform); 2.34 for the Epanechnikov kernel was
#: fixed by black-box comparison with rdrobust 4.0.0.
_PILOT_CONSTANT = {"triangular": 2.576, "uniform": 1.843, "epanechnikov": 2.34}

#: Share of tied running-variable values above which a side counts as having
#: mass points (black box: no adjustment at a tied share of 0.19996, the
#: ``bwcheck`` floor at 0.2002).
_MASS_SHARE = 0.2

#: Unique values the pilot window must contain when mass points are
#: detected under ``masspoints='adjust'`` (rdrobust documentation).
_DEFAULT_BWCHECK = 10

#: Added to the distance of the ``bwcheck``-th unique value so that value
#: gets positive kernel weight (black box).
_FLOOR_EPS = 1e-8

#: Numerical conventions of the rdrobust releases, keyed by the R version.
#: ``'4.0.0'`` (R; Stata 10.0.0, Python 2.0.0) is the default. Track A
#: 06 / 88 / 89 follow ``'4.1.1'`` since 2026-12-16. ``'4.1.1'`` (R; Stata 11.1.1, Python
#: 2.1.1; 1 October 2026) differs in three ways, each fixed by black box on
#: Stata 11.1.1 and Python 2.1.1 after the package changelog named them:
#:
#: * ``edge_pad``: a window that ends exactly on an observation is opened so
#:   that the observation keeps a positive kernel weight. 4.0.0 adds ``1e-8``
#:   to the ``bwcheck`` distance and leaves the first preliminary bandwidth
#:   at the range of the side (the farthest observation then has zero
#:   triangular weight); 4.1.1 multiplies both by ``1 + sqrt(eps)``.
#: * ``nn_tie_tol``: relative tolerance of a tie between the distances to the
#:   next value on the left and on the right in the nearest-neighbour
#:   variance: exact in 4.0.0, ``sqrt(eps)`` in 4.1.1.
#: * ``nn_on_score``: 4.0.0 measures those distances on the running variable
#:   as supplied, not on its distance from the cutoff. ``x_j - x_i`` and
#:   ``(x_j - c) - (x_i - c)`` are the same number in exact arithmetic and
#:   can differ in the last bit, which decides whether two neighbours of a
#:   grid point are tied [BB: R rdrobust 4.0.0 on a score rounded to three
#:   decimals with ``c = 75`` against the same call on ``x - 75`` with
#:   ``c = 0``, 45 of 200 samples apart by up to 3e-3; StatsPAI equalled the
#:   second call and now equals both]. With the 4.1.1 tolerance the two
#:   scales give the same neighbours, so the choice is not observable there
#:   and the centred score is kept.
#: * ``std_on_score``: ``stdvars = TRUE`` in 4.0.0 divides the running
#:   variable as supplied, and the cutoff, by R's ``sd()`` of the score
#:   sorted ascending, and measures the neighbour distances on that
#:   quotient (see :func:`_r_sd`). Exact ties make the last bit of the
#:   standard deviation observable. 4.1.1 is left as it was: its tolerance
#:   hides the last bit, and Track A 06 / 88 / 89 run on it.
#:
#: ``'4.1.4'`` (R; Python 2.1.3 and later; 21 December 2026) is 4.1.1 with
#: one change, ``conv_dof_at_h``: the small-sample factor of the
#: *conventional* variance under hc1 and CR1 counts the observations (and
#: clusters) with ``|x - c| <= h``, not those inside the larger of ``h`` and
#: ``b`` [BB: R 4.1.4 against 4.0.0 at given bandwidths: only hc1 / CR1 move,
#: only for ``b > h``, and the robust standard error never does].
_SQRT_EPS = math.sqrt(np.finfo(float).eps)
_RELEASES: Dict[str, Dict[str, Any]] = {
    "4.0.0": {
        "edge_pad": None,
        "nn_tie_tol": 0.0,
        "nn_on_score": True,
        "std_on_score": True,
        "conv_dof_at_h": False,
    },
    "4.1.1": {
        "edge_pad": 1.0 + _SQRT_EPS,
        "nn_tie_tol": _SQRT_EPS,
        "nn_on_score": False,
        "std_on_score": False,
        "conv_dof_at_h": False,
    },
}
_RELEASES["4.1.4"] = dict(_RELEASES["4.1.1"], conv_dof_at_h=True)


def _fma(a: float, b: float, c: float) -> float:
    """``a * b + c`` rounded once (``math.fma`` exists from Python 3.13)."""
    fma = getattr(math, "fma", None)
    if fma is not None:
        return float(fma(a, b, c))
    from fractions import Fraction

    return float(Fraction(a) * Fraction(b) + Fraction(c))


def _r_sd(v: np.ndarray) -> float:
    """R's ``sd(v)``, bit for bit, as R 4.5 computes it on arm64 macOS.

    The mean takes two passes, ``m = sum(v) / n`` then
    ``m + sum(v - m) / n``, each sum taken in order. The squared deviations
    are added in order, each product rounded on its own, except for the
    last ``n % 8`` terms, where the product and the addition are rounded
    once (fused multiply-add). The variance divides by ``n - 1``.

    [BB: R 4.5.2 on arm64 macOS, where ``long double`` is ``double``.
    ``var()`` and ``sd()`` equalled this on 20,000 random vectors of length
    2 to 12 and on 3,200 sorted samples of 200 to 2,000 values rounded to
    0 to 3 decimals; ``mean()`` equalled the two-pass mean on the 20,000.
    Without the fused tail 14 of the 3,000 differed; numpy's ``np.std``
    differed on 179 of the first 200.] R's ``?sum`` says it accumulates in
    extended precision where the platform has it (80 bits on x86_64), so R
    elsewhere need not give the same last bit (not checked); the R golden
    files of this package are produced on arm64 macOS.
    """
    v = np.asarray(v, dtype=float)
    n = v.size
    m = float(np.cumsum(v)[-1]) / n
    if math.isfinite(m):
        m = m + float(np.cumsum(v - m)[-1]) / n
    d = v - m
    body = n - n % 8
    s = float(np.cumsum(d[:body] * d[:body])[-1]) if body else 0.0
    for a in d[body:]:
        s = _fma(float(a), float(a), s)
    return math.sqrt(s / (n - 1))


#: Stata and Python version numbers of the same releases.
_RELEASE_ALIASES = {
    "10.0.0": "4.0.0",
    "2.0.0": "4.0.0",
    "11.1.1": "4.1.1",
    "2.1.1": "4.1.1",
    "2.1.3": "4.1.4",
    "11.1.3": "4.1.4",
    "2.1.4": "4.1.4",
}


#: The release followed when ``rdrobust_version`` is not given, and the one
#: StatsPAI 2.0 follows.
DEFAULT_RELEASE = "4.0.0"
_NEXT_DEFAULT_RELEASE = "4.1.4"


def announce_release_change(function: str, score: np.ndarray) -> None:
    """Say that ``rdrobust_version`` gets another default, where it matters.

    Without repeated values of the score the two releases agree to about
    1e-7, so only a score with ties is worth a warning.
    """
    score = np.asarray(score, dtype=float)
    if np.unique(score).size == score.size:
        return
    from .._default_change import announce_default_change

    announce_default_change(
        function,
        "rdrobust_version",
        today=repr(DEFAULT_RELEASE),
        later=repr(_NEXT_DEFAULT_RELEASE),
        why="That is the current release of rdrobust in R (Stata 11.1.3). "
        "The running variable has repeated values, and there the two releases "
        "can differ by about 0.1% to 1%.",
    )


def release_conventions(release: Any) -> Dict[str, Any]:
    """Conventions of an rdrobust release (``'4.0.0'``, ``'4.1.1'`` or
    ``'4.1.4'``; the Stata and Python numbers of the same releases are
    accepted). ``None`` is the default release."""
    key = DEFAULT_RELEASE if release is None else str(release).strip()
    key = _RELEASE_ALIASES.get(key, key)
    if key not in _RELEASES:
        raise MethodIncompatibility(
            f"rdrobust_version={release!r} is not a release StatsPAI reproduces; "
            "use '4.0.0' (default; Stata 10.0.0, Python 2.0.0), '4.1.1' "
            "(Stata 11.1.1, Python 2.1.1) or '4.1.4' (Stata 11.1.3, Python 2.1.3).",
            recovery_hint="Pass rdrobust_version='4.0.0', '4.1.1' or '4.1.4'.",
            diagnostics={"rdrobust_version": release},
        )
    return dict(_RELEASES[key], release=key)


# --------------------------------------------------------------------------- #
#  Option handling
# --------------------------------------------------------------------------- #


def masspoint_shares(x_c: np.ndarray, masspoints: str, where: str) -> Dict[str, Any]:
    """Validate ``masspoints`` and report the tied share on each side.

    The tied share of a side is ``1 - (unique values) / (observations)``.
    ``detected`` is True when either share reaches 0.2. Under
    ``masspoints='check'`` a detection is reported as a ``UserWarning``.
    """
    if masspoints not in MASSPOINTS:
        raise MethodIncompatibility(
            f"{where}: masspoints={masspoints!r}; use 'adjust', 'check' or 'off'.",
            recovery_hint="Pass masspoints='adjust' (default), 'check' or 'off'.",
            diagnostics={"masspoints": masspoints},
        )
    x_c = np.asarray(x_c, dtype=float)

    def share(v: np.ndarray) -> float:
        return 1.0 - np.unique(v).size / v.size if v.size else 0.0

    left, right = share(x_c[x_c < 0]), share(x_c[x_c >= 0])
    detected = max(left, right) >= _MASS_SHARE
    if detected and masspoints == "check":
        warnings.warn(
            f"{where}: mass points detected in the running variable (tied share "
            f"{left:.2f} left, {right:.2f} right); masspoints='adjust' applies "
            "R rdrobust's correction.",
            UserWarning,
            stacklevel=3,
        )
    return {
        "mass_left": float(left),
        "mass_right": float(right),
        "detected": bool(detected),
        "masspoints": masspoints,
    }


def _split_rd_vce(vce: Any, cluster: Any, function: str) -> Tuple[Any, Any]:
    """Read Stata's ``vce(cluster v)`` / ``vce(nncluster v)`` spellings.

    ``'cluster v'`` means plug-in residuals clustered on ``v`` (``hc1`` +
    ``cluster='v'``); ``'nncluster v'`` means nearest-neighbour residuals
    clustered on ``v``. Anything else is returned unchanged for the caller
    to validate.
    """
    if not isinstance(vce, str):
        return vce, cluster
    text = vce.strip()
    if text.lower().startswith("vce(") and text.endswith(")"):
        text = text[4:-1]
    words = text.split()
    if len(words) != 2 or words[0].lower() not in ("cluster", "nncluster"):
        return vce, cluster
    kind = "hc1" if words[0].lower() == "cluster" else "nn"
    var = words[1]
    if cluster is not None and cluster != var:
        raise MethodIncompatibility(
            f"{function}: vce={vce!r} clusters on {var!r} but cluster={cluster!r} "
            "was also passed.",
            recovery_hint="Name the cluster variable once, in vce= or cluster=.",
            diagnostics={"vce": vce, "cluster": cluster},
        )
    return kind, var


def _cluster_vce_note(vce: str, cluster: Any, function: str) -> str:
    """R rdrobust 4.0.0's cluster mapping of ``vce``, with its warnings.

    With clusters ``hc2`` / ``hc3`` are CR2 / CR3 (and ``nn`` / ``hc0`` /
    ``hc1`` CR1, silently, as before). ``cr1`` / ``cr2`` / ``cr3`` without
    clusters fall back to ``hc1`` / ``hc2`` / ``hc3``, as R does.
    """
    has_cluster = cluster is not None and not (isinstance(cluster, str) and not cluster)
    if has_cluster and vce in ("hc2", "hc3"):
        warnings.warn(
            f"{function}: with cluster=, vce={vce!r} is the cluster-robust "
            f"CR{vce[2]} variance (R rdrobust 4.0.0 maps it the same way; "
            "earlier StatsPAI releases used HC-scaled residuals with the CR1 "
            "factor).",
            StatsPAIWarning,
            stacklevel=3,
        )
    if not has_cluster and vce in ("cr1", "cr2", "cr3"):
        warnings.warn(
            f"{function}: vce={vce!r} needs cluster=; using vce='hc{vce[2]}' "
            "(as R rdrobust does).",
            StatsPAIWarning,
            stacklevel=3,
        )
        return "hc" + vce[2]
    return vce


# --------------------------------------------------------------------------- #
#  One stage of the plug-in cascade
# --------------------------------------------------------------------------- #


def _combination(
    gamma: np.ndarray, core_coef: np.ndarray, nu: int, fuzzy: bool
) -> np.ndarray:
    """Weights on the columns that define one side's target statistic.

    Sharp: ``(1, -gamma_Y)``. Fuzzy: the delta-method weights of
    ``Y_nu / T_nu`` on that side, where ``(Y_nu, T_nu)`` are the
    covariate-adjusted ``nu``-th coefficients of the stage's own fit
    (black box: rdrobust's fuzzy cascade linearises a per-side ratio).
    """
    if not fuzzy:
        return np.r_[1.0, -gamma[:, 0]]
    y_nu, t_nu = core_coef[nu, 0], core_coef[nu, 1]
    head = np.r_[1.0 / t_nu, -y_nu / t_nu**2]
    if gamma.shape[0] == 0:
        return head
    return np.r_[head, -(gamma[:, 0] / t_nu - y_nu * gamma[:, 1] / t_nu**2)]


def _stage(
    side: Side,
    order: int,
    nu: int,
    bias_order: int,
    pilot: float,
    bias_bw: float,
    kernel: str,
    vce: str,
    nnmatch: int,
    n_core: int,
    fuzzy: bool,
) -> Dict[str, float]:
    """``V``, signed ``B`` and regularisation ``R`` for one side and stage."""
    fit = side.fit(pilot, order, kernel)
    gamma, core = partial_out_covariates(side, fit, n_core)
    s = _combination(gamma, core, nu, fuzzy)
    ell = np.zeros(order + 1)
    ell[nu] = math.factorial(nu)
    rho = residual_rows(side, fit, vce, nnmatch)
    var = variance_of(side, fit.mask, fit.weights_for(ell), rho, s, order + 1, vce)
    factor = fit.bias_factor(ell)

    bias_fit = side.fit(bias_bw, bias_order, kernel)
    pick = np.zeros(bias_order + 1)
    pick[order + 1] = 1.0
    deriv_coef = float(bias_fit.coef[order + 1] @ s)
    rho_b = residual_rows(side, bias_fit, vce, nnmatch)
    var_coef = variance_of(
        side, bias_fit.mask, bias_fit.weights_for(pick), rho_b, s, bias_order + 1, vce
    )
    if fit.singular or bias_fit.singular:
        bad = fit if fit.singular else bias_fit
        raise DataInsufficient(
            "rdbwselect: a preliminary local polynomial of order "
            f"{bad.order} has fewer than {bad.order + 1} distinct values of the "
            f"running variable inside its window (bandwidth {bad.h:.4g}); the "
            "plug-in bandwidth is not identified.",
            recovery_hint=(
                "Pass h= yourself, lower p / q, or use a method built for a "
                "discrete running variable (sp.rd_discrete)."
            ),
            diagnostics={"order": bad.order, "bandwidth": bad.h},
            alternative_functions=["sp.rd_discrete", "sp.rdrandinf"],
        )
    return {"V": var, "B": factor * deriv_coef, "R": factor**2 * var_coef}


def _plug_in(
    V: float, B2: float, R: float, order: int, nu: int, pilot: float, scale: float
) -> float:
    """``pilot * [(1+2nu) V / (2(o+1-nu)(B^2 + 3 scale^2 R))]^(1/(2o+3))``.

    ``scale`` enters squared (black box; ``scaleregul=2`` quadruples the
    regularisation term in rdrobust 4.0.0).
    """
    denom = 2.0 * (order + 1 - nu) * (B2 + 3.0 * scale**2 * R)
    ratio = (1.0 + 2.0 * nu) * V / denom if denom > 0 else math.inf
    if not (np.isfinite(ratio) and ratio > 0):
        raise NumericalInstability(
            "rdbwselect: the plug-in bandwidth is not defined on this sample "
            f"(variance {V:.3g}, squared bias plus regularisation "
            f"{denom / (2.0 * (order + 1 - nu)):.3g}).",
            recovery_hint=(
                "The running variable is too coarse for the selector: pass h= "
                "yourself, use masspoints='adjust', or use sp.rd_discrete."
            ),
            diagnostics={"variance": V, "denominator": denom, "order": order},
            alternative_functions=["sp.rd_discrete", "sp.rdrandinf"],
        )
    return pilot * ratio ** (1.0 / (2 * order + 3))


def _combine(
    left: Dict[str, float],
    right: Dict[str, float],
    form: str,
    order: int,
    nu: int,
    pilot: float,
    scale: float,
) -> Tuple[float, float]:
    if form == "two":
        return (
            _plug_in(left["V"], left["B"] ** 2, left["R"], order, nu, pilot, scale),
            _plug_in(right["V"], right["B"] ** 2, right["R"], order, nu, pilot, scale),
        )
    sign = -1.0 if form == "rd" else 1.0
    bw = _plug_in(
        left["V"] + right["V"],
        (right["B"] + sign * left["B"]) ** 2,
        left["R"] + right["R"],
        order,
        nu,
        pilot,
        scale,
    )
    return bw, bw


# --------------------------------------------------------------------------- #
#  Public selector
# --------------------------------------------------------------------------- #


def _pilot_bandwidth(
    x: np.ndarray,
    kernel: str,
    masspoints: str,
    bwcheck: Optional[int],
    edge_pad: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Rule-of-thumb pilot ``c`` (CCFT 2019 SA §12.1) with the mass-point rules.

    Returns ``(pilot, floor_left, floor_right)``: the pilot, already raised
    to the larger of the two sides' ``bwcheck`` lower bounds, and each side's
    bound (0 when none applies), which the cascade also applies to the first
    preliminary bandwidth.

    Under ``masspoints='adjust'`` the sample size is the number of distinct
    values of ``x``, and when a side's tied share reaches 0.2 the window is
    widened to contain ``bwcheck`` (default 10) distinct values on each
    side. An explicit ``bwcheck`` always applies. The IQR uses the
    inverse-CDF sample quantile with averaging at the jumps (Hyndman and
    Fan's type 2, the SAS / Stata definition): when ``N / 4`` is an integer
    the quartile is the mean of two adjacent order statistics [BB: R
    rdrobust 4.0.0 on N = 1000 with the IQR binding; the type-1 quantile
    used through 1.47.0 put ``h`` off by 5e-6 there and is the same number
    for every other N].
    """
    sd = float(np.std(x, ddof=1))
    iqr = float(
        np.quantile(x, 0.75, method="averaged_inverted_cdf")
        - np.quantile(x, 0.25, method="averaged_inverted_cdf")
    )
    n_eff = x.size
    left, right = x[x < 0], x[x >= 0]
    if masspoints == "adjust":
        n_eff = np.unique(x).size
        shares = [1.0 - np.unique(v).size / v.size for v in (left, right) if v.size]
        if bwcheck is None and shares and max(shares) >= _MASS_SHARE:
            bwcheck = _DEFAULT_BWCHECK
    pilot = _PILOT_CONSTANT[kernel] * min(sd, iqr / 1.349) * n_eff ** (-0.2)
    floors = [0.0, 0.0]
    if bwcheck is not None and bwcheck > 0:
        for j, dist in enumerate((np.unique(-left), np.unique(right))):
            if dist.size:
                kth = float(dist[min(int(bwcheck), dist.size) - 1])
                floors[j] = kth + _FLOOR_EPS if edge_pad is None else kth * edge_pad
    return max(pilot, floors[0], floors[1]), floors[0], floors[1]


def _build_sides(
    y: np.ndarray,
    x: np.ndarray,
    covs: Optional[np.ndarray],
    fuzzy: Optional[np.ndarray],
    weights: Optional[np.ndarray],
    cluster: Optional[np.ndarray],
    x_nn: Optional[np.ndarray] = None,
    nn_tie_tol: float = 0.0,
) -> Tuple[Side, Side, int]:
    cols: List[np.ndarray] = [np.asarray(y, dtype=float)]
    if fuzzy is not None:
        cols.append(np.asarray(fuzzy, dtype=float))
    n_core = len(cols)
    if covs is not None:
        z = np.asarray(covs, dtype=float)
        z = z[:, None] if z.ndim == 1 else z
        cols.extend(z[:, j] for j in range(z.shape[1]))
    mat = np.column_stack(cols)
    w = None if weights is None else np.asarray(weights, dtype=float)
    cl = None if cluster is None else np.asarray(cluster)
    left = x < 0
    sides = []
    for m in (left, ~left):
        sides.append(
            Side(
                x[m],
                mat[m],
                None if w is None else w[m],
                None if cl is None else cl[m],
                None if x_nn is None else x_nn[m],
                nn_tie_tol,
            )
        )
    return sides[0], sides[1], n_core


def _drop_incomplete(y, x, covs, fuzzy, weights, cluster):
    """Keep the rows where the outcome, score, covariates, treatment and
    weights are all finite (the same complete-case rule as the callers)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    keep = complete_rows(y, x, covs, fuzzy, weights)
    if keep.all():
        return y, x, covs, fuzzy, weights, cluster

    def sub(a):
        return None if a is None else np.asarray(a)[keep]

    return y[keep], x[keep], sub(covs), sub(fuzzy), sub(weights), sub(cluster)


def _perfect_compliance(fuzzy: np.ndarray, x: np.ndarray) -> bool:
    """True when the treatment is constant on either side of the cutoff."""
    t = np.asarray(fuzzy, dtype=float)
    return any(np.unique(t[m]).size <= 1 for m in (x < 0, x >= 0) if m.any())


def cct_bandwidth(
    y: np.ndarray,
    x: np.ndarray,
    c: float = 0.0,
    p: int = 1,
    q: Optional[int] = None,
    deriv: int = 0,
    kernel: str = "triangular",
    bwselect: str = "mserd",
    scaleregul: float = 1.0,
    nnmatch: int = 3,
    masspoints: str = "adjust",
    bwrestrict: bool = True,
    covs: Optional[np.ndarray] = None,
    vce: str = "nn",
    cluster: Optional[np.ndarray] = None,
    fuzzy: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    bwcheck: Optional[int] = None,
    stdvars: bool = False,
    release: str = "4.0.0",
) -> Dict[str, float]:
    """MSE- or CER-optimal ``(h, b)`` on each side of the cutoff.

    Parameters
    ----------
    y, x : array
        Outcome and running variable.
    c : float
        Cutoff.
    p, q, deriv : int
        Order of the point estimator, of the bias correction (default
        ``p + 1``) and of the derivative of interest.
    kernel : {'triangular', 'uniform', 'epanechnikov'}
    bwselect : one of :data:`BW_SELECTORS`
    scaleregul : float
        Scale of the regularisation term (0 removes it).
    nnmatch : int
        Neighbours for ``vce='nn'``.
    masspoints : {'adjust', 'check', 'off'}
    bwrestrict : bool
        Cap every bandwidth at the range of the running variable (common
        bandwidths: the wider side's range; per-side bandwidths: that side's).
    covs, cluster, fuzzy, weights : array, optional
        Covariates (adjusted per side, CCFT 2019), cluster ids (CR1-type
        variance), treatment indicator (fuzzy design) and observation weights
        (multiplying the kernel).
    vce : {'nn', 'hc0', 'hc1', 'hc2', 'hc3', 'cr1', 'cr2', 'cr3'}
    bwcheck : int, optional
        Minimum number of distinct running-variable values in the pilot
        window on each side.
    stdvars : bool
        Divide the outcome and the centred running variable by their
        standard deviations before selecting, and scale the bandwidths
        back. The selectors are scale equivariant, so this changes the
        result only through floating point.
    release : {'4.0.0', '4.1.1', '4.1.4'}
        rdrobust release whose numerical conventions are followed, see
        :func:`release_conventions`.

    Returns
    -------
    dict
        ``h_left``, ``h_right``, ``b_left``, ``b_right``.

    References
    ----------
    calonico2014robust, calonico2020optimal
    """
    if bwselect not in BW_SELECTORS:
        raise ValueError(f"bwselect must be one of {BW_SELECTORS}, got {bwselect!r}")
    vce = str(vce).lower()
    if vce not in _VCE_KINDS:
        raise ValueError(f"vce must be one of {sorted(_VCE_KINDS)}, got {vce!r}")
    if cluster is None and vce in ("cr1", "cr2", "cr3"):
        vce = "hc" + vce[2]
    kernel = kernel_name(kernel)
    q = p + 1 if q is None else int(q)
    y, x, covs, fuzzy, weights, cluster = _drop_incomplete(
        y, x, covs, fuzzy, weights, cluster
    )
    xc = x - c
    conv = release_conventions(release)
    edge_pad = conv["edge_pad"]
    x_scale, x_original = 1.0, xc
    # Scale of the nearest-neighbour distances, when it is not ``xc``.
    x_nn = x if conv["nn_on_score"] and c != 0 else None
    if stdvars and conv["std_on_score"]:
        # R's sd() of the score and of the outcome, both in the order of the
        # sorted score (see _RELEASES["4.0.0"] and _r_sd).
        by_x = np.argsort(x, kind="stable")
        sd_x, sd_y = _r_sd(x[by_x]), _r_sd(np.asarray(y, dtype=float)[by_x])
        if sd_x > 0 and sd_y > 0:  # a constant column is refused below
            x_std = x / sd_x
            x_scale, xc, y, x_nn = sd_x, x_std - c / sd_x, y / sd_y, x_std
    elif stdvars:
        sd_x, sd_y = float(np.std(xc, ddof=1)), float(np.std(y, ddof=1))
        if sd_x > 0 and sd_y > 0:  # a constant column is refused below
            x_scale, xc, y = sd_x, xc / sd_x, y / sd_y
            if x_nn is None:
                x_nn = x_original
    if fuzzy is not None and _perfect_compliance(fuzzy, xc):
        fuzzy = None  # sharp bandwidth under one-sided compliance (CCFT 2017)
    left, right, n_core = _build_sides(
        y,
        xc,
        covs,
        fuzzy,
        weights,
        cluster,
        x_nn=x_nn,
        nn_tie_tol=conv["nn_tie_tol"],
    )
    if min(left.n, right.n) < q + 2:
        raise ValueError("rdbwselect: too few observations on a side of the cutoff.")
    is_fuzzy = fuzzy is not None
    yv = np.asarray(y, dtype=float)
    if np.ptp(yv) <= 1e-12 * max(1.0, float(np.max(np.abs(yv)))):
        raise DataInsufficient(
            "rdbwselect: the outcome is constant, so the plug-in bandwidth "
            "(variance over squared bias) is not defined.",
            recovery_hint="Pass h= yourself; the RD effect of a constant is zero.",
            diagnostics={"outcome_range": float(np.ptp(yv))},
        )

    # Counted on the original score: two values a rounding error apart can
    # share a standardised value, which would change the mass-point counts.
    pilot, floor_l, floor_r = _pilot_bandwidth(
        x_original, kernel, masspoints, bwcheck, edge_pad
    )
    if x_scale != 1.0:
        pilot, floor_l, floor_r = pilot / x_scale, floor_l / x_scale, floor_r / x_scale
    range_l, range_r = -float(xc.min()), float(xc.max())
    cap = max(range_l, range_r)
    # The first preliminary bandwidth spans each side.
    span_pad = 1.0 if edge_pad is None else edge_pad

    def restrict(pair: Tuple[float, float], form: str) -> Tuple[float, float]:
        if not bwrestrict:
            return pair
        if form == "two":
            return min(pair[0], range_l), min(pair[1], range_r)
        common = min(pair[0], cap)
        return common, common

    def stage(order, nu, bias_order, bias_l, bias_r):
        args = (kernel, vce, nnmatch, n_core, is_fuzzy)
        return (
            _stage(left, order, nu, bias_order, pilot, bias_l, *args),
            _stage(right, order, nu, bias_order, pilot, bias_r, *args),
        )

    prefix, rule = bwselect[:3], bwselect[3:]
    forms = {
        "rd": ("rd",),
        "two": ("two",),
        "sum": ("sum",),
        "comb1": ("rd", "sum"),
        "comb2": ("rd", "sum", "two"),
    }[rule]

    d_left, d_right = stage(q + 1, q + 1, q + 2, range_l * span_pad, range_r * span_pad)
    results: Dict[str, Tuple[float, float, float, float]] = {}
    for form in forms:
        d = restrict(_combine(d_left, d_right, form, q + 1, q + 1, pilot, 0.0), form)
        # The ``bwcheck`` bound holds for this preliminary bandwidth too,
        # after the range restriction: the larger side's bound for a common
        # bandwidth, each side's own for the ``two`` form. ``b`` and ``h``
        # are not bounded. [BB: R rdrobust 4.0.0, ``bwcheck`` above the
        # 10th distinct value, with unequal distances on the two sides.]
        if form == "two":
            d = (max(d[0], floor_l), max(d[1], floor_r))
        else:
            d = (max(d[0], floor_l, floor_r),) * 2
        b_left, b_right = stage(q, p + 1, q + 1, d[0], d[1])
        b = restrict(_combine(b_left, b_right, form, q, p + 1, pilot, scaleregul), form)
        h_left, h_right = stage(p, deriv, q, b[0], b[1])
        h = restrict(_combine(h_left, h_right, form, p, deriv, pilot, scaleregul), form)
        results[form] = (h[0], h[1], b[0], b[1])

    if rule == "comb1":
        chosen = tuple(min(a, b) for a, b in zip(results["rd"], results["sum"]))
    elif rule == "comb2":
        chosen = tuple(
            float(np.median(v))
            for v in zip(results["rd"], results["sum"], results["two"])
        )
    else:
        chosen = results[forms[0]]
    h_l, h_r, b_l, b_r = chosen

    if prefix == "cer":
        # CCF (2020): h_cer = h_mse * m^(-p/((3+p)(3+2p))), with m the sample
        # size, or the clusters counted on each side and added (black box).
        if left.cluster is not None and right.cluster is not None:
            m = np.unique(left.cluster).size + np.unique(right.cluster).size
        else:
            m = xc.size
        shrink = float(m) ** (-p / ((3.0 + p) * (3.0 + 2.0 * p)))
        h_l, h_r = h_l * shrink, h_r * shrink

    return {
        "h_left": float(h_l) * x_scale,
        "h_right": float(h_r) * x_scale,
        "b_left": float(b_l) * x_scale,
        "b_right": float(b_r) * x_scale,
        # 4.0.0 under stdvars: the estimation step after selection sees the
        # score multiplied back, x / s * s, whose last bit can differ from x
        # (see sp.rdrobust).
        "score_scale": x_scale if (stdvars and conv["std_on_score"]) else None,
    }


def cct_bias_corrected(*args: Any, **kwargs: Any) -> Tuple[float, float, float, float]:
    """Conventional and robust bias-corrected RD estimate and SEs.

    Thin re-export of :func:`statspai.rd._cct_inference.cct_bias_corrected`,
    kept here because callers and tests reach it through this module.
    """
    from ._cct_inference import cct_bias_corrected as _impl

    return _impl(*args, **kwargs)
