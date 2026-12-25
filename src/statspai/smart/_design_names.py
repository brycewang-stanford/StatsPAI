"""One reading of ``design=`` for the functions that choose an estimator."""

from __future__ import annotations

from typing import Dict, Optional

from ..exceptions import MethodIncompatibility

#: The designs with their own recommendations or checks.
DESIGNS = (
    "rct",
    "did",
    "rd",
    "iv",
    "synth",
    "observational",
    "panel",
    "cross-section",
    "ddd",
    "rkd",
    "bunching",
    "bartik",
    "decomposition",
)

_ALIASES: Dict[str, str] = {
    "randomized": "rct",
    "randomised": "rct",
    "experiment": "rct",
    "diff_in_diff": "did",
    "difference_in_differences": "did",
    "event_study": "did",
    "staggered": "did",
    "sdid": "did",
    "regression_discontinuity": "rd",
    "instrumental_variables": "iv",
    "instrumental_variable": "iv",
    "natural_experiment": "iv",
    "synthetic_control": "synth",
    "selection_on_observables": "observational",
    "cross_section": "cross-section",
    "triple_difference": "ddd",
    "regression_kink": "rkd",
    "shift_share": "bartik",
}


def resolve_design(design: Optional[str], function: str) -> Optional[str]:
    """The design a name stands for; an unknown name is refused.

    ``sp.causal(design="DID")`` matched no branch until December 2026 and
    fitted OLS on a staggered panel.
    """
    if design is None:
        return None
    key = str(design).strip().lower().replace("-", "_").replace(" ", "_")
    known = {d.replace("-", "_"): d for d in DESIGNS}
    out = known.get(key) or _ALIASES.get(key)
    if out is None:
        listed = ", ".join(repr(d) for d in DESIGNS)
        raise MethodIncompatibility(
            f"{function}: design must be one of {listed}; got {design!r}.",
            recovery_hint="Leave design= out to have it read from the data.",
        )
    return out
