"""
Rosenbaum (2002, 2010) sensitivity analysis for matched observational studies.

Given matched pairs (treated, control), the Rosenbaum framework asks:
how large an unmeasured confounder (odds ratio Gamma) would be needed
to render the p-value non-significant?

Under the null of no effect, if treatment assignment within matched
pair i has odds ratio bounded by Gamma, the signed-rank (Wilcoxon) or
sign-test p-value is bounded between a lower and an upper extremum.
The smallest Gamma >= 1 at which the upper-bound p-value exceeds alpha
is the *critical* Gamma — higher Gamma means the study is more robust
to hidden bias.

Two flavours are implemented:

* ``method="wilcoxon"`` — Rosenbaum (2002, §4) Wilcoxon signed-rank
  bounds. Works for continuous outcomes.
* ``method="sign"`` — Binomial / sign-test bounds. Works for binary
  or any paired data; simpler and distribution-free.
* ``method="t"`` — the permutational t-test on the pair differences
  [@rosenbaum2007sensitivity], the sensitivity analysis of the mean
  difference.

References
----------
Rosenbaum, P. R. (2002). *Observational Studies*, 2nd ed. Springer.
Rosenbaum, P. R. (2010). *Design of Observational Studies*. Springer. [@rosenbaum2002observational]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import MethodIncompatibility


@dataclass
class RosenbaumResult(ResultProtocolMixin):
    """Result container for :func:`rosenbaum_bounds`.

    Examples
    --------
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> treated = rng.normal(1.0, 1.0, 80)
    >>> control = rng.normal(0.0, 1.0, 80)
    >>> res = sp.rosenbaum_bounds(treated, control)
    >>> type(res).__name__
    'RosenbaumResult'
    >>> res.n_pairs
    80
    """

    _citation_keys = ("rosenbaum2002observational",)

    gamma_grid: np.ndarray
    pvalue_lower: np.ndarray
    pvalue_upper: np.ndarray
    gamma_critical: float
    method: str
    alpha: float
    n_pairs: int
    statistic: float
    alternative: str
    detail: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_dict(self) -> dict:
        """JSON-safe dict of every field (agent-native serialization)."""
        from .._result_serialize import result_to_dict

        return result_to_dict(self)

    def summary(self) -> str:  # pragma: no cover - thin formatter
        lines = [
            "Rosenbaum Sensitivity Bounds",
            "============================",
            f"Method           : {self.method}",
            f"Alternative      : {self.alternative}",
            f"Pairs (n)        : {self.n_pairs}",
            f"Statistic        : {self.statistic:.4f}",
            f"Critical Gamma*  : {self.gamma_critical:.4f}  (alpha={self.alpha})",
            "",
            "Gamma    p_lower   p_upper",
        ]
        for g, lo, hi in zip(self.gamma_grid, self.pvalue_lower, self.pvalue_upper):
            lines.append(f"{g:7.3f}  {lo:8.4f}  {hi:8.4f}")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"RosenbaumResult(gamma*={self.gamma_critical:.3f}, "
            f"method={self.method}, n_pairs={self.n_pairs})"
        )


# --------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------


def _normal_sf(z: float) -> float:
    """One-sided upper-tail probability for a standard normal."""
    return float(stats.norm.sf(z))


def _sign_test_bound(T_plus: int, n: int, p: float) -> float:
    """Upper-tail Binomial(n, p) p-value P(X >= T_plus)."""
    if n == 0:
        return 1.0
    return float(stats.binom.sf(T_plus - 1, n, p))


def _wilcoxon_z(ranks: np.ndarray, positive: np.ndarray, p: float) -> float:
    """Rosenbaum's standardized signed-rank deviate at assignment probability ``p``.

    ``T = sum(ranks[positive])`` against the moments of a sum of independent
    ``Bernoulli(p) * rank`` terms: ``E = p * sum(ranks)``,
    ``Var = p (1 - p) * sum(ranks**2)``. No continuity correction -- none of
    ``DOS2::senWilcox`` (Rosenbaum's own implementation), ``rbounds::psens``
    or Stata ``rbounds`` applies one.
    """
    ranks = np.asarray(ranks, dtype=float)
    T_obs = float(np.sum(ranks[positive]))
    mean = p * float(ranks.sum())
    var = p * (1.0 - p) * float(np.sum(ranks**2))
    if var <= 0:
        return 0.0 if T_obs == mean else float(np.sign(T_obs - mean) * np.inf)
    return (T_obs - mean) / float(np.sqrt(var))


def _wilcoxon_ranks(diffs: np.ndarray, zero_method: str) -> np.ndarray:
    """Mid-ranks of ``|diffs|`` with zero differences carrying rank 0.

    ``zero_method="pratt"`` ranks the zeros together with the non-zero
    differences and then drops them (``rank(|d|) * (|d| > 0)``), as
    ``DOS2::senWilcox`` and Stata ``rbounds`` do; ``"wilcox"`` discards the
    zeros before ranking, as ``rbounds::psens`` does. The two agree when no
    difference is exactly zero.
    """
    ad = np.abs(diffs)
    if zero_method == "pratt":
        _ret: np.ndarray = stats.rankdata(ad, method="average") * (ad > 0)
        return _ret
    ranks = np.zeros_like(ad)
    nz = ad > 0
    ranks[nz] = stats.rankdata(ad[nz], method="average")
    _ret = ranks
    return _ret


def _shift_solving(
    diffs: np.ndarray, p: float, z_target: float, zero_method: str
) -> float:
    """The shift ``tau`` at which the signed-rank deviate of ``diffs - tau``,
    taken at assignment probability ``p``, equals ``z_target``.

    The deviate is a step function of ``tau`` that only goes down, so it
    rarely equals the target at one point: it either jumps across it or
    sits on it over a stretch. Both ends are found by bisection -- the last
    shift with the deviate above the target and the last with it not below
    -- and their midpoint is returned, which is the Hodges-Lehmann
    convention (the median of the Walsh averages when ``p = 1/2``).

    Beyond the search bracket every shifted difference has the same sign,
    so the deviate is constant there. When it does not cross the target
    inside the bracket there is no finite solution, and ``-inf`` (deviate
    never above the target) or ``inf`` (never below it) is returned.
    """

    def deviate(tau: float) -> float:
        shifted = diffs - tau
        ranks = _wilcoxon_ranks(shifted, zero_method)
        return _wilcoxon_z(ranks, shifted > 0, p)

    span = float(np.max(diffs) - np.min(diffs))
    lo0 = float(np.min(diffs)) - 1.0 - span
    hi0 = float(np.max(diffs)) + 1.0 + span
    dev_lo, dev_hi = deviate(lo0), deviate(hi0)
    ends = []
    for strict in (True, False):
        lo, hi = lo0, hi0
        if (dev_lo <= z_target) if strict else (dev_lo < z_target):
            ends.append(float("-inf"))
            continue
        if (dev_hi > z_target) if strict else (dev_hi >= z_target):
            ends.append(float("inf"))
            continue
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            value = deviate(mid)
            if (value > z_target) if strict else (value >= z_target):
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-13 * max(1.0, abs(lo), abs(hi)):
                break
        ends.append(0.5 * (lo + hi))
    if np.isinf(ends[0]) and np.isinf(ends[1]) and ends[0] != ends[1]:
        # The deviate sits on the target everywhere: no information.
        return float("nan")
    if np.isinf(ends[0]):
        return ends[0]
    if np.isinf(ends[1]):
        return ends[1]
    return 0.5 * (ends[0] + ends[1])


def _exact_shift(diffs: np.ndarray, p: float, level: float, zero_method: str) -> float:
    """Lower end of the exact interval: the shift ``tau`` at which the exact
    upper-tail probability of the signed-rank statistic of ``diffs - tau``,
    at assignment probability ``p``, rises above ``level``."""
    from ._wilcoxon_exact import boundary, exact_upper_tail

    def rejected(tau: float) -> bool:
        shifted = diffs - tau
        ranks = _wilcoxon_ranks(shifted, zero_method)
        return exact_upper_tail(ranks, shifted > 0, p) <= level

    span = float(np.max(diffs) - np.min(diffs))
    lo = float(np.min(diffs)) - 1.0 - span
    hi = float(np.max(diffs)) + 1.0 + span
    return boundary(rejected, lo, hi)


# --------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------


def rosenbaum_bounds(
    treated: Optional[Sequence[float]] = None,
    control: Optional[Sequence[float]] = None,
    *,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    treat: Optional[str] = None,
    pair_id: Optional[str] = None,
    method: str = "wilcoxon",
    alternative: str = "greater",
    gamma_grid: Optional[Sequence[float]] = None,
    alpha: float = 0.05,
    zero_method: str = "pratt",
    estimates: bool = False,
    exact: bool = False,
) -> RosenbaumResult:
    """
    Compute Rosenbaum bounds on a paired observational study.

    You can pass either two parallel arrays ``(treated, control)`` of
    matched outcomes, or a long-format ``DataFrame`` with columns
    ``y``, ``treat``, ``pair_id``.

    Parameters
    ----------
    treated, control : array-like, optional
        Outcome in the treated / control unit of each matched pair
        (same length). Ignored if ``data`` is provided.
    data : pd.DataFrame, optional
        Long-format data. Must contain exactly two rows per ``pair_id``,
        one with ``treat=1`` and one with ``treat=0``.
    method : {"wilcoxon", "sign", "t"}, default "wilcoxon"
        Wilcoxon signed-rank bound (continuous), binomial sign test
        (robust / binary), or ``"t"``, the permutational t-test: the
        statistic is the sum of the positive pair differences, whose
        null distribution under bias ``Gamma`` has mean
        ``p * sum(|d|)`` and variance ``p (1 - p) * sum(d**2)`` with
        ``p = Gamma / (1 + Gamma)``. It is the test of the mean difference
        (R ``sensitivitymw::senmw(method="t")`` on pairs) and, unlike the
        rank tests, is driven by the largest differences.
    alternative : {"greater", "less", "two-sided"}, default "greater"
        Direction of the alternative hypothesis for the treatment effect.
    gamma_grid : sequence of float, optional
        Gamma values (>= 1) over which to compute bounding p-values.
        Default: ``np.arange(1.0, 3.01, 0.1)``.
    alpha : float, default 0.05
        Significance level used to report ``gamma_critical``.
    zero_method : {"pratt", "wilcox"}, default "pratt"
        Treatment of pairs with a zero difference in the Wilcoxon bound.
        ``"pratt"`` ranks them with the other pairs and gives them no weight
        (Rosenbaum's ``DOS2::senWilcox``, Stata ``rbounds``); ``"wilcox"``
        drops them before ranking (``rbounds::psens``). Identical when no
        difference is zero. Ignored by the sign test, which always drops
        zeros.

    estimates : bool, default False
        Also bound the effect itself (``method="wilcoxon"`` only). For each
        Gamma the ``detail`` table gains the range of the Hodges-Lehmann
        point estimate of an additive effect, ``hl_lower`` to ``hl_upper``,
        and the outer ends of its ``1 - alpha`` confidence interval,
        ``ci_lower`` and ``ci_upper``. At ``Gamma = 1`` these are the usual
        Hodges-Lehmann estimate and interval. They are the columns
        ``t-hat+``, ``t-hat-``, ``CI+`` and ``CI-`` of Stata ``rbounds``;
        where the signed-rank statistic equals its target over a stretch
        of shifts, the middle of the stretch is reported, as there. An end
        that no shift reaches (the test cannot reject however far the
        differences are moved, because there are too few pairs for the
        Gamma) is reported as ``-inf`` / ``inf`` with a warning; Stata
        prints ``-99`` / ``99`` there.
    exact : bool, default False
        Compute the Wilcoxon bounds from the exact distribution of the
        signed-rank statistic instead of its normal approximation: under
        the bias ``Gamma`` the statistic is bounded by a sum of independent
        ``rank * Bernoulli(Gamma / (1 + Gamma))`` terms, whose distribution
        is obtained by convolution (R's ``DOS2::senWilcoxExact``). With
        ``estimates=True`` the confidence limits are the shifts at which
        the exact bound crosses ``alpha / 2``; the Hodges-Lehmann columns
        are unchanged. The sign test is exact already, so ``exact`` does
        not change it; ``method="t"`` has no exact version here.

    Returns
    -------
    RosenbaumResult
        ``gamma_critical`` is the smallest Gamma in the grid at which the
        upper-bound p-value exceeds ``alpha``. It is ``inf`` if the study
        is insensitive across the grid, and ``1.0`` if already sensitive.

    See Also
    --------
    weighted_rank : matched sets with several controls or several treated
        individuals, weights with higher design sensitivity, and the exact
        Gamma at which the bound crosses ``alpha``.
    rosenbaum_stratified : strata of any size.
    noether_test : sign test on the pairs with the largest differences.
    amplify : reading Gamma as two odds ratios.

    Notes
    -----
    ``DOS2::senWilcoxExact`` drops zero differences before ranking and
    refuses ties among the absolute differences. Use
    ``zero_method="wilcox"`` to drop zeros as it does; with tied absolute
    differences the exact distribution is computed for the mid-ranks,
    which is still the exact permutation distribution given the data.
    The work grows with the number of pairs times the sum of the ranks,
    about ``n**3 / 2`` operations.

    Examples
    --------
    Two parallel arrays of matched-pair outcomes (Wilcoxon bound):

    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> treated = rng.normal(1.0, 1.0, 80)
    >>> control = rng.normal(0.0, 1.0, 80)
    >>> res = sp.rosenbaum_bounds(treated, control)
    >>> res.gamma_critical >= 1.0
    True

    A binary / robust sign-test bound on an insensitive example:

    >>> import numpy as np
    >>> t = np.array([2.0, 3.0, 4.0, 5.0])
    >>> c = np.array([1.0, 1.0, 1.0, 1.0])
    >>> bounds = sp.rosenbaum_bounds(t, c, method="sign", gamma_grid=[1.0, 2.0])
    >>> bool(np.all(bounds.pvalue_upper >= bounds.pvalue_lower))
    True
    """
    if method not in {"wilcoxon", "sign", "t"}:
        raise ValueError("method must be 'wilcoxon', 'sign' or 't'")
    if zero_method not in {"pratt", "wilcox"}:
        raise MethodIncompatibility("zero_method must be 'pratt' or 'wilcox'")
    if alternative not in {"greater", "less", "two-sided"}:
        raise ValueError("alternative must be 'greater', 'less', or 'two-sided'")
    if exact and method == "t":
        raise MethodIncompatibility(
            "rosenbaum_bounds: exact=True is available for method='wilcoxon' "
            "(and the sign test, which is exact anyway), not for method='t'.",
            recovery_hint="Use method='wilcoxon', or drop exact=True.",
            diagnostics={"method": method},
        )

    # ---- Build paired differences -----------------------------------
    if data is not None:
        if not all([y, treat, pair_id]):
            raise MethodIncompatibility(
                "When `data` is given, y, treat and pair_id are all required.",
                recovery_hint=(
                    "Pass y=<outcome>, treat=<0/1 column> and pair_id=<column "
                    "naming each matched pair>, or pass the two aligned "
                    "vectors as treated= and control= without data."
                ),
                diagnostics={
                    "missing": [
                        k
                        for k, v in (("y", y), ("treat", treat), ("pair_id", pair_id))
                        if not v
                    ]
                },
            )
        check_columns(
            data,
            {"y": y, "treat": treat, "pair_id": pair_id},
            function="sp.rosenbaum_bounds",
        )
        from ..core._validate import require_binary_treatment

        d = data[[y, treat, pair_id]].dropna().copy()
        require_binary_treatment(d[treat], function="rosenbaum_bounds", argument=treat)
        cell_size = d.groupby([pair_id, treat]).size()
        crowded = cell_size[cell_size > 1]
        if len(crowded):
            bad_pairs = pd.Index(pd.unique(crowded.index.get_level_values(0))).tolist()
            raise MethodIncompatibility(
                f"rosenbaum_bounds: pair_id={pair_id!r} must hold exactly one "
                f"treated and one control row per pair; {len(bad_pairs)} "
                f"pair(s) hold more than one row in an arm, e.g. "
                f"{[repr(v) for v in bad_pairs[:5]]}.",
                recovery_hint=(
                    "Fix the pair identifiers, or for matched sets with "
                    "several treated or several controls use "
                    "sp.weighted_rank (Rosenbaum's matched-set statistic)."
                ),
                diagnostics={
                    "n_bad_pairs": int(len(bad_pairs)),
                    "bad_pairs": [repr(v) for v in bad_pairs[:20]],
                },
                alternative_functions=["sp.weighted_rank"],
            )
        wide = d.pivot(index=pair_id, columns=treat, values=y)
        if 0 not in wide.columns or 1 not in wide.columns:
            raise ValueError("treat column must contain both 0 and 1 values")
        n_incomplete = int(wide.isna().any(axis=1).sum())
        wide = wide.dropna()
        if n_incomplete:
            import warnings

            warnings.warn(
                f"rosenbaum_bounds: {n_incomplete} pair(s) have no complete "
                "treated or control row and are dropped.",
                UserWarning,
                stacklevel=2,
            )
        diffs = (wide[1].values - wide[0].values).astype(float)
    else:
        if treated is None or control is None:
            raise ValueError("Provide either (treated, control) or `data`")
        t = np.asarray(treated, dtype=float)
        c = np.asarray(control, dtype=float)
        if t.shape != c.shape:
            raise ValueError("treated/control must have the same length")
        diffs = t - c

    n_pairs = int(diffs.size)
    if n_pairs == 0:
        raise ValueError("No matched pairs after cleaning")

    if gamma_grid is None:
        gamma_grid_arr = np.round(np.arange(1.0, 3.01, 0.1), 3)
    else:
        gamma_grid_arr = np.asarray(gamma_grid, dtype=float)
    if np.any(gamma_grid_arr < 1.0):
        raise ValueError("gamma_grid must be >= 1")

    # ---- Compute bounds per Gamma ----------------------------------
    lowers = np.empty_like(gamma_grid_arr)
    uppers = np.empty_like(gamma_grid_arr)

    # Bounding p-values (Rosenbaum 2002, ch. 4). Under hidden bias of at most
    # Gamma the chance that the treated unit of a pair is the one with the
    # larger response lies in [1/(1+Gamma), Gamma/(1+Gamma)]; the upper bound
    # on the one-sided p-value evaluates the statistic's null distribution at
    # the end of that interval least favourable to the alternative, the lower
    # bound at the other end. "less" is the "greater" computation applied to
    # the negated differences, and the two-sided bound is twice the smaller
    # one-sided bound, capped at 1 (DOS2::senWilcox).
    def _one_sided(d: np.ndarray, p: float) -> tuple:
        if method == "wilcoxon":
            ranks = _wilcoxon_ranks(d, zero_method)
            if exact:
                from ._wilcoxon_exact import exact_upper_tail

                p_exact = exact_upper_tail(ranks, d > 0, p)
                return p_exact, float(np.sum(ranks[d > 0]))
            z = _wilcoxon_z(ranks, d > 0, p)
            return float(stats.norm.sf(z)), float(np.sum(ranks[d > 0]))
        if method == "t":
            # The signed-rank computation with the absolute differences
            # themselves as scores: T = sum of the positive differences.
            scores = np.abs(d)
            z = _wilcoxon_z(scores, d > 0, p)
            return float(stats.norm.sf(z)), float(np.sum(scores[d > 0]))
        nonzero = d[d != 0]
        t_plus = int(np.sum(nonzero > 0))
        return _sign_test_bound(t_plus, int(nonzero.size), p), float(t_plus)

    for i, gamma in enumerate(gamma_grid_arr):
        p_high = gamma / (1.0 + gamma)
        p_low = 1.0 / (1.0 + gamma)
        if alternative == "greater":
            uppers[i], statistic = _one_sided(diffs, p_high)
            lowers[i], _ = _one_sided(diffs, p_low)
        elif alternative == "less":
            uppers[i], statistic = _one_sided(-diffs, p_high)
            lowers[i], _ = _one_sided(-diffs, p_low)
        else:
            up_g, statistic = _one_sided(diffs, p_high)
            up_l, _ = _one_sided(-diffs, p_high)
            lo_g, _ = _one_sided(diffs, p_low)
            lo_l, _ = _one_sided(-diffs, p_low)
            uppers[i] = min(1.0, 2.0 * min(up_g, up_l))
            lowers[i] = min(1.0, 2.0 * min(lo_g, lo_l))

    # ---- Critical Gamma --------------------------------------------
    above = np.where(uppers > alpha)[0]
    if above.size == 0:
        gamma_crit = float("inf")
    else:
        gamma_crit = float(gamma_grid_arr[above[0]])

    detail = pd.DataFrame(
        {
            "Gamma": gamma_grid_arr,
            "p_lower": lowers,
            "p_upper": uppers,
            "reject_upper": uppers <= alpha,
        }
    )
    if estimates:
        if method != "wilcoxon":
            raise MethodIncompatibility(
                "rosenbaum_bounds: estimates=True bounds the Hodges-Lehmann "
                "estimate, which belongs to the signed-rank test.",
                recovery_hint="Use method='wilcoxon', or drop estimates=True.",
                diagnostics={"method": method},
            )
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        columns: dict = {
            k: [] for k in ("hl_lower", "hl_upper", "ci_lower", "ci_upper")
        }
        for gamma in gamma_grid_arr:
            p_high = gamma / (1.0 + gamma)
            p_low = 1.0 / (1.0 + gamma)
            columns["hl_lower"].append(_shift_solving(diffs, p_high, 0.0, zero_method))
            columns["hl_upper"].append(_shift_solving(diffs, p_low, 0.0, zero_method))
            if exact:
                # The upper end is the lower end of the interval for -d.
                columns["ci_lower"].append(
                    _exact_shift(diffs, p_high, alpha / 2.0, zero_method)
                )
                columns["ci_upper"].append(
                    -_exact_shift(-diffs, p_high, alpha / 2.0, zero_method)
                )
            else:
                columns["ci_lower"].append(
                    _shift_solving(diffs, p_high, z_crit, zero_method)
                )
                columns["ci_upper"].append(
                    _shift_solving(diffs, p_low, -z_crit, zero_method)
                )
        for name, values in columns.items():
            detail[name] = values
        open_ends = detail.loc[
            ~np.isfinite(detail["ci_lower"]) | ~np.isfinite(detail["ci_upper"]),
            "Gamma",
        ]
        if len(open_ends):
            import warnings

            warnings.warn(
                "rosenbaum_bounds: the confidence interval has no finite end "
                f"at Gamma = {[float(g) for g in open_ends]}: no shift of the "
                "differences is rejected in that direction, so ci_lower / "
                "ci_upper are -inf / inf there.",
                UserWarning,
                stacklevel=2,
            )

    return RosenbaumResult(
        gamma_grid=gamma_grid_arr,
        pvalue_lower=lowers,
        pvalue_upper=uppers,
        gamma_critical=gamma_crit,
        method=method,
        alpha=alpha,
        n_pairs=n_pairs,
        statistic=float(statistic),
        alternative=alternative,
        detail=detail,
    )


# Convenience alias matching the Γ naming in Rosenbaum's textbook.
rosenbaum_gamma = rosenbaum_bounds


__all__ = ["rosenbaum_bounds", "rosenbaum_gamma", "RosenbaumResult"]
