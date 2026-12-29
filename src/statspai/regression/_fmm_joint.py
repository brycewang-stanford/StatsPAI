"""Several responses in one finite mixture (Stata ``gsem (y1 y2 <- x),
lclass(C k)``).

Given the class the responses are independent, each with its own family, its
own coefficients on the common right-hand side and its own ancillary
parameters. :class:`Joint` presents the product of their densities as one
class density with one linear predictor per response.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import missing_named_columns
from ..core._linalg import lstsq as _lstsq
from ..exceptions import ColumnNotFound, MethodIncompatibility
from ._complex_special import expit, gammaln, softplus
from ._fmm_families import Family, Parts, make_family

_LOG_SQRT_2PI = 0.5 * float(np.log(2.0 * np.pi))
#: families with one linear predictor and a numeric outcome
JOINT_FAMILIES = (
    "gaussian",
    "logit",
    "probit",
    "cloglog",
    "poisson",
    "nbreg",
    "gamma",
    "tobit",
)


class _Plain(Family):
    """Gaussian, logit and Poisson, which :class:`MixtureModel` otherwise
    writes out itself."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name  # type: ignore[misc]
        self.aux = ["var"] if name == "gaussian" else []

    def check(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> None:
        from ._fmm_inference import _check_outcome

        _check_outcome(y, self.name)

    def split_variable(self, y: np.ndarray) -> np.ndarray:
        return np.log1p(y) if self.name == "poisson" else y

    def start_aux(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> np.ndarray:
        return np.full(len(self.aux), float(np.log(max(np.std(y), 1e-12))))

    def parts(
        self,
        eta: np.ndarray,
        aux: np.ndarray,
        y: np.ndarray,
        extra: Dict[str, Any],
        grad: bool = True,
    ) -> Parts:
        yc = y[:, None]
        if self.name == "gaussian":
            z = (yc - eta) * np.exp(-aux[0])[None, :]
            logf = -_LOG_SQRT_2PI - aux[0][None, :] - 0.5 * z * z
            return logf, (z * np.exp(-aux[0]))[:, :, None], [z * z - 1.0]
        if self.name == "logit":
            return yc * eta - softplus(eta), (yc - expit(eta))[:, :, None], []
        mu = np.exp(eta)
        logf = yc * eta - mu - gammaln(y + 1.0)[:, None]
        return logf, (yc - mu)[:, :, None], []

    def mean(self, eta: np.ndarray, aux: np.ndarray) -> np.ndarray:
        if self.name == "gaussian":
            return eta
        return np.asarray(expit(eta) if self.name == "logit" else np.exp(eta))


class Joint(Family):
    """Product of the densities of several responses. ``extra['ys']`` holds
    the responses, one column each; ``y`` is the first of them."""

    name: ClassVar[str] = "joint"

    def __init__(self, names: Sequence[str], parts: Sequence[Family]) -> None:
        super().__init__()
        self.members = list(parts)
        self.outcomes = list(names)
        self.m = len(self.members)
        self.aux, self._at = [], []
        #: positions of log standard deviations among the ancillaries
        self.variances: List[int] = []
        for nm, fam in zip(names, parts):
            self._at.append(slice(len(self.aux), len(self.aux) + len(fam.aux)))
            for a in fam.aux:
                if a == "var" or fam.name == "tobit":
                    self.variances.append(len(self.aux))
                    self.aux.append(f"var(e.{nm})")
                else:
                    self.aux.append(f"{nm}:{a}")

    @property
    def label(self) -> str:
        return ", ".join(dict.fromkeys(f.name for f in self.members))

    def check(self, y: np.ndarray, extra: Dict[str, np.ndarray]) -> None:
        for r, fam in enumerate(self.members):
            fam.check(extra["ys"][:, r], {})

    def split_matrix(self, extra: Dict[str, np.ndarray]) -> np.ndarray:
        """The standardised split variable of every response."""
        S = np.column_stack(
            [f.split_variable(extra["ys"][:, r]) for r, f in enumerate(self.members)]
        )
        return np.asarray((S - S.mean(axis=0)) / np.maximum(S.std(axis=0), 1e-12))

    def start(
        self, X: np.ndarray, w: np.ndarray, extra: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """Least squares of each response on its split scale."""
        Xw = X.T * w
        b = []
        for r, f in enumerate(self.members):
            t = f.split_variable(extra["ys"][:, r])
            if f.name in ("logit", "probit", "cloglog"):
                t = 2.0 * t - 1.0
            b.append(_lstsq(Xw @ X, Xw @ t, rcond=None)[0])
        aux = [f.start_aux(extra["ys"][:, r], {}) for r, f in enumerate(self.members)]
        return np.concatenate(b + aux)

    def parts(
        self,
        eta: np.ndarray,
        aux: np.ndarray,
        y: np.ndarray,
        extra: Dict[str, Any],
        grad: bool = True,
    ) -> Parts:
        total: Any = 0.0
        dE, dA = [], []
        for r, f in enumerate(self.members):
            logf, u, v = f.parts(
                eta[:, :, r], aux[self._at[r]], extra["ys"][:, r], {}, grad
            )
            total = total + logf
            dE.append(u)
            dA += v
        D = np.concatenate(dE, axis=2) if grad else dE[0]
        return total, D, dA

    def mean(self, eta: np.ndarray, aux: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                f.mean(eta[:, :, r], aux[self._at[r]])
                for r, f in enumerate(self.members)
            ],
            axis=2,
        )


def joint_setup(
    responses: List[str],
    family: Union[str, Mapping[str, str]],
    columns: Any,
    dispersion: str,
    ll: Optional[float],
    ul: Optional[float],
) -> Joint:
    """The joint density of ``responses`` after checking names and families."""
    lost = missing_named_columns({"formula": responses}, columns)
    if lost:
        raise ColumnNotFound(
            f"fmm: with several responses each must be a column of data; "
            f"{sorted(map(str, lost.values()))} not found.",
            recovery_hint="Create transformed responses as columns first.",
        )
    if len(set(responses)) < len(responses):
        raise MethodIncompatibility(
            "fmm: a response is listed twice.",
            recovery_hint="List each response once on the left of '~'.",
        )
    if isinstance(family, str):
        fams = {r: family.lower() for r in responses}
    else:
        unknown = [r for r in family if r not in responses]
        if unknown:
            raise MethodIncompatibility(
                f"fmm: family= names {unknown}, not responses of the formula.",
                recovery_hint=f"Use keys among {responses}.",
            )
        fams = {r: str(family.get(r, "gaussian")).lower() for r in responses}
    bad = {f for f in fams.values() if f not in JOINT_FAMILIES}
    if bad:
        raise MethodIncompatibility(
            f"fmm: family {sorted(bad)} is not available with several responses.",
            recovery_hint=f"Use one of {list(JOINT_FAMILIES)} for each response.",
        )
    if "tobit" in fams.values() and ll is None and ul is None:
        raise MethodIncompatibility(
            "fmm with several responses: family='tobit' needs a censoring limit.",
            recovery_hint="Pass ll=0 for a response censored from below at 0.",
        )
    parts = [
        make_family(fams[r], dispersion, None, ll, ul, None, None) or _Plain(fams[r])
        for r in responses
    ]
    return Joint(responses, parts)


def split_responses(formula: str) -> Tuple[List[str], str]:
    """``"y1 + y2 ~ x"`` to ``(["y1", "y2"], "x")``; one name otherwise."""
    lhs, _, rhs = formula.partition("~")
    names = [p.strip().strip("`") for p in lhs.split("+")]
    plain = all(n.isidentifier() for n in names)
    return (names if plain else [lhs.strip()]), rhs.strip()


def stack_responses(names: List[str], sub: pd.DataFrame) -> np.ndarray:
    return np.column_stack([sub[c].to_numpy(dtype=float) for c in names])
