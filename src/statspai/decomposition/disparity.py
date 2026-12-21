"""Causal decomposition of a disparity through a mediator.

:func:`disparity_decompose` asks how much of the outcome disparity between
a comparison group (``group = 1``) and a reference group (``group = 0``)
would remain if the comparison group's mediator distribution were made
equal to the reference group's, given the covariates (Jackson and
VanderWeele 2018). The estimators are those of R ``causal.decomp``
(Park, Kang and Lee 2024) for a continuous mediator and outcome; see
:mod:`statspai.decomposition._disparity`.

References
----------
Jackson, J.W. & VanderWeele, T.J. (2018). "Decomposition Analysis to
Identify Intervention Targets for Reducing Disparities." *Epidemiology*,
29(6), 825-835. [@jackson2018decomposition]

Park, S., Kang, S., & Lee, C. (2024). "Choosing an Optimal Method for
Causal Decomposition Analysis with Continuous Outcomes: A Review and
Simulation Study." *Sociological Methodology*, 54(1), 92-117.
[@park2024choosing]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _disparity
from ._common import add_constant, prepare_frame, wls
from ._results import DecompResultMixin

_METHOD_LABELS = {
    "pocr": "product of coefficients (causal.decomp::pocr)",
    "smi": "single-mediator imputation (causal.decomp::smi)",
    "fixed_level": "mediator fixed at one level (pre-1.62 default)",
}


@dataclass
class DisparityDecompResult(DecompResultMixin):
    """Result of :func:`disparity_decompose`.

    ``total_disparity`` is the initial disparity, ``disparity_reduction``
    the part removed by equalising the mediator, ``disparity_remaining``
    the rest. The older names ``initial_disparity`` (= remaining) and
    ``mediator_attributable`` (= reduction) hold the same numbers.
    """

    method_name: ClassVar[str] = "Causal Disparity Decomposition"
    bib_keys: ClassVar[Tuple[str, ...]] = (
        "jackson2018decomposition",
        "park2024choosing",
    )

    total_disparity: float
    initial_disparity: float
    mediator_attributable: float
    propn_mediator: float
    target_mediator_level: Optional[float]
    se: Optional[Dict[str, float]] = None
    ci: Optional[Dict[str, Tuple[float, float]]] = None
    method: str = "fixed_level"
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def disparity_reduction(self) -> float:
        """Initial disparity minus what remains after equalising."""
        return self.mediator_attributable

    @property
    def disparity_remaining(self) -> float:
        """Disparity left after equalising the mediator."""
        return self.initial_disparity

    def summary(self) -> str:
        lines = [
            "━" * 62,
            "  Causal Disparity Decomposition",
            f"  Method: {_METHOD_LABELS.get(self.method, self.method)}",
            "━" * 62,
            f"  Initial disparity:                 {self.total_disparity: .4f}",
            f"  Disparity reduction:               {self.disparity_reduction: .4f}",
            f"  Disparity remaining:               {self.disparity_remaining: .4f}",
            f"  Proportion reduced:                {self.propn_mediator:.1%}",
        ]
        if self.method == "fixed_level":
            lines += [
                "  Mediator fixed at:                 "
                f"{self.target_mediator_level: .4f}",
                "  Note: sets the mediator to one value, not to the reference",
                "  group's distribution given covariates; method='pocr' or",
                "  'smi' estimates the latter.",
            ]
        else:
            lines.append("  Conditional on the covariates at their sample means.")
        if self.method == "smi":
            lines.append(f"  One imputation draw (seed={self.details.get('seed')}).")
        lines.append("━" * 62)
        text = "\n".join(lines)
        print(text)
        return text

    def plot(self, **kwargs: Any) -> Any:
        from .plots import detailed_waterfall

        df = pd.DataFrame(
            {
                "component": ["Disparity remaining", "Disparity reduction"],
                "effect": [self.disparity_remaining, self.disparity_reduction],
            }
        )
        return detailed_waterfall(
            df,
            value_col="effect",
            label_col="component",
            title="Causal Disparity Decomposition",
            **kwargs,
        )

    def to_latex(
        self,
        *,
        caption: str | None = None,
        label: str | None = None,
        digits: int | None = None,
        fmt: Any = None,
    ) -> str:
        d = 4 if digits is None else int(digits)
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{%s}" % (caption or "Causal Disparity Decomposition"),
        ]
        if label:
            lines.append(r"\label{%s}" % label)
        lines += [
            r"\begin{tabular}{lc}",
            r"\toprule",
            r"Component & Estimate \\",
            r"\midrule",
            f"Initial disparity & {self.total_disparity:.{d}f} \\\\",
            f"Disparity reduction & {self.disparity_reduction:.{d}f} \\\\",
            f"Disparity remaining & {self.disparity_remaining:.{d}f} \\\\",
            f"Proportion reduced & {self.propn_mediator:.1%} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        return (
            "<div style='font-family:monospace;'>"
            "<h3>Causal Disparity Decomposition</h3>"
            f"<p>Initial = {self.total_disparity:.4f}, "
            f"reduction = {self.disparity_reduction:.4f}, "
            f"remaining = {self.disparity_remaining:.4f} "
            f"({self.propn_mediator:.1%} reduced; method {self.method})</p></div>"
        )

    def __repr__(self) -> str:
        return (
            f"DisparityDecompResult(method={self.method!r}, "
            f"initial={self.total_disparity:.4f}, "
            f"remaining={self.disparity_remaining:.4f})"
        )


def _fixed_level(
    G: np.ndarray, M: np.ndarray, Y: np.ndarray, C: np.ndarray, m_star: float
) -> Tuple[float, float]:
    """The pre-1.62 default: Y ~ G + M + G M + C, mediator of the
    comparison group set to ``m_star``."""
    GM = G * M
    X = add_constant(np.column_stack([G, M, GM] + ([C] if C.shape[1] else [])))
    beta, _, _ = wls(Y, X)
    n1 = int((G == 1).sum())
    cols = [np.ones(n1), np.ones(n1), np.full(n1, m_star), np.full(n1, m_star)]
    if C.shape[1]:
        cols.append(C[G == 1])
    y_b_cf = float((np.column_stack(cols) @ beta).mean())
    total = float(Y[G == 1].mean() - Y[G == 0].mean())
    remaining = y_b_cf - float(Y[G == 0].mean())
    return total, remaining


def disparity_decompose(
    data: pd.DataFrame,
    y: str,
    group: str,
    mediator: str,
    covariates: Optional[Sequence[str]] = None,
    target_level: Optional[float] = None,
    method: Optional[Literal["pocr", "smi", "fixed_level"]] = None,
    intermediates: Optional[Sequence[str]] = None,
    seed: Optional[int] = None,
) -> DisparityDecompResult:
    """
    Causal decomposition of a group disparity through a mediator.

    Splits the disparity in ``y`` between the comparison group
    (``group = 1``, e.g. the disadvantaged group) and the reference group
    (``group = 0``) into

    - the **disparity reduction**: how much the disparity would shrink if
      the comparison group's mediator distribution were made equal to the
      reference group's, among people with the same covariates, and
    - the **disparity remaining** after that intervention

    (Jackson and VanderWeele 2018; the estimands of R ``causal.decomp``,
    Park, Kang and Lee 2024). ``covariates`` are the baseline variables
    the comparison is made within; ``intermediates`` are confounders of
    the mediator-outcome relation that may themselves differ by group
    (they enter the outcome model only, so the mediator is equalised
    across their levels).

    Methods (continuous mediator and outcome, linear models):

    * ``"pocr"`` (default) -- product of coefficients. Fits
      ``M ~ G + C`` and ``Y ~ G + S + M + G:M + C``; the reduction is the
      group coefficient of the mediator model times the mediator slope in
      the comparison group, the initial disparity the group coefficient
      in ``Y ~ G + C``. Deterministic; matches ``causal.decomp::pocr`` to
      1e-9.
    * ``"smi"`` -- single-mediator imputation. Draws each comparison-group
      unit's mediator from the fitted mediator model with ``G = 0``,
      predicts its outcome, and takes all group means at the covariate
      means (intercepts of within-group regressions on the centred
      covariates). One random draw per unit, as ``causal.decomp::smi``
      (``conditional = TRUE``); use ``seed`` to fix it. Its initial
      disparity is the difference of the two groups' intercepts, which
      differs from pocr's pooled coefficient when the covariates' slopes
      differ by group.
    * ``"fixed_level"`` -- the estimator of StatsPAI before 1.62: one
      outcome model with a group-by-mediator interaction, the comparison
      group's mediator set to the single value ``target_level`` (default:
      the reference group's mean). It does not equalise the mediator's
      distribution given the covariates, and its total is the raw
      difference in means.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome.
    group : str
        Binary group indicator: 1 = comparison (disadvantaged) group,
        0 = reference group.
    mediator : str
        Mediator to be equalised (treated as continuous).
    covariates : list of str, optional
        Baseline covariates (numeric). The decomposition is conditional on
        them, at their sample means.
    target_level : float, optional
        ``method="fixed_level"`` only: the value the mediator is set to.
        Passing it without ``method`` selects ``"fixed_level"``, as before.
    method : {'pocr', 'smi', 'fixed_level'}, optional
        Default ``"pocr"``, or ``"fixed_level"`` when ``target_level`` is
        given.
    intermediates : list of str, optional
        Intermediate confounders (numeric), included in the outcome model
        (``pocr`` and ``smi``).
    seed : int, optional
        ``method="smi"``: seed of the imputation draw.

    Returns
    -------
    DisparityDecompResult
        ``total_disparity`` (initial disparity), ``disparity_reduction``,
        ``disparity_remaining``, ``propn_mediator`` (reduction over
        initial), ``method`` and ``details`` (model pieces). The older
        fields ``initial_disparity`` and ``mediator_attributable`` hold
        the remaining disparity and the reduction.

    Notes
    -----
    .. versionchanged:: 1.62.0
        ⚠️ correctness fix: the default is ``method="pocr"``, the
        decomposition the function documented (equalising the mediator's
        distribution given the covariates). Before, it set the mediator to
        one level and reported an unconditional total;
        ``method="fixed_level"`` (or passing ``target_level``) returns
        those numbers.

    No standard errors yet; ``causal.decomp`` reports percentile bootstrap
    intervals.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 600
    >>> g = rng.integers(0, 2, n)                  # 1 = disadvantaged
    >>> c = rng.normal(size=n)
    >>> m = rng.normal(2.0 - 0.8 * g + 0.5 * c, 1.0)   # mediator
    >>> y = 50.0 + 5.0 * m + 3.0 * g + c + rng.normal(0, 2.0, n)
    >>> df = pd.DataFrame({'y': y, 'group': g, 'med': m, 'c': c})
    >>> res = sp.disparity_decompose(df, y='y', group='group',
    ...                              mediator='med', covariates=['c'])
    >>> res.method
    'pocr'
    >>> # initial = reduction + remaining
    >>> round(res.total_disparity - (res.disparity_reduction
    ...                              + res.disparity_remaining), 8)
    0.0

    References
    ----------
    jackson2018decomposition; park2024choosing
    """
    if method is None:
        method = "fixed_level" if target_level is not None else "pocr"
    if method not in _METHOD_LABELS:
        raise MethodIncompatibility(
            f"Unknown method {method!r}.",
            recovery_hint="Use method='pocr', 'smi' or 'fixed_level'.",
            diagnostics={"method": method, "valid": sorted(_METHOD_LABELS)},
            alternative_functions=["sp.disparity_decompose"],
        )
    if target_level is not None and method != "fixed_level":
        raise MethodIncompatibility(
            f"target_level applies to method='fixed_level' only, not {method!r}.",
            recovery_hint="Drop target_level, or pass method='fixed_level'.",
            diagnostics={"method": method, "target_level": target_level},
            alternative_functions=["sp.disparity_decompose"],
        )
    if intermediates and method == "fixed_level":
        raise MethodIncompatibility(
            "intermediates apply to method='pocr' and 'smi' only.",
            recovery_hint="Use method='pocr' or 'smi' with intermediates.",
            diagnostics={"method": method},
            alternative_functions=["sp.disparity_decompose"],
        )

    cov = list(covariates) if covariates else []
    inter = list(intermediates) if intermediates else []
    df, _ = prepare_frame(data, [y, group, mediator] + cov + inter)
    G = df[group].to_numpy(dtype=float)
    if not np.isin(G, (0.0, 1.0)).all():
        raise MethodIncompatibility(
            f"group {group!r} must be coded 0 (reference) and 1 (comparison).",
            recovery_hint="Recode the group indicator to 0/1.",
            diagnostics={"values": sorted(map(float, np.unique(G)))[:10]},
            alternative_functions=["sp.disparity_decompose"],
        )
    n = len(df)
    n1 = int(G.sum())
    min_cell = 2 + len(cov)
    if n1 < min_cell or n - n1 < min_cell:
        raise DataInsufficient(
            f"Each group needs more than {len(cov) + 1} complete rows; got "
            f"{n - n1} in the reference group and {n1} in the comparison group.",
            recovery_hint="Use fewer covariates or more data.",
            diagnostics={"n_reference": n - n1, "n_comparison": n1},
            alternative_functions=["sp.gap_closing"],
        )
    M = df[mediator].to_numpy(dtype=float)
    Y = df[y].to_numpy(dtype=float)
    C = df[cov].to_numpy(dtype=float) if cov else np.empty((n, 0))
    S = df[inter].to_numpy(dtype=float) if inter else np.empty((n, 0))

    details: Dict[str, Any] = {"n": n, "n_comparison": n1}
    m_star: Optional[float] = None
    if method == "fixed_level":
        m_star = (
            float(M[G == 0].mean()) if target_level is None else float(target_level)
        )
        total, remaining = _fixed_level(G, M, Y, C, m_star)
        reduction = total - remaining
    elif method == "pocr":
        out = _disparity.pocr(Y, G, M, C, S)
        total, reduction, remaining = out["initial"], out["reduction"], out["remaining"]
        details.update(
            mediator_gap=out["mediator_gap"],
            mediator_slope_comparison=out["mediator_slope_comparison"],
        )
    else:
        out = _disparity.smi(Y, G, M, C, S, np.random.default_rng(seed))
        total, reduction, remaining = out["initial"], out["reduction"], out["remaining"]
        details.update(seed=seed, mediator_sigma=out["mediator_sigma"])

    pm = (
        reduction / total
        if abs(total) > 1e-12 * max(1.0, float(np.abs(Y).max()))
        else float("nan")
    )
    if not np.isfinite(pm):
        details["propn_note"] = "initial disparity is zero; proportion undefined"
    return DisparityDecompResult(
        total_disparity=float(total),
        initial_disparity=float(remaining),
        mediator_attributable=float(reduction),
        propn_mediator=float(pm),
        target_mediator_level=m_star,
        method=method,
        details=details,
    )
