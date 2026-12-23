"""Margins and prediction adapter for ``sp.count_reg`` results.

The equations are those of the fit (log mean, ancillary parameters,
inflation or heaping), plus one that holds the offset with a coefficient
fixed at 1, so that every statistic is a function of the indices and
:mod:`._ldv_margins` can average and differentiate it. The options and their
meaning are those of ``CountRegResults.predict``.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..exceptions import ColumnNotFound, MethodIncompatibility
from ._design import _simple_part, _TermDesign
from ._ldv_count import _PR_RE, _CountOption
from ._ldv_models import _LDVModel, _Option

__all__ = ["CountRegModel"]


class _OffsetDesign:
    """``offset + ln(exposure)`` as a one-column design without variables."""

    backend = "terms"
    is_offset = True
    variables: List[str] = []
    factors: dict = {}

    def __init__(self, offset: Optional[str], exposure: Optional[str]) -> None:
        self.offset, self.exposure = offset, exposure

    def is_factor(self, var: str) -> bool:
        return False

    def build(self, frame: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(frame))
        for col in (self.offset, self.exposure):
            if col is not None and col not in frame.columns:
                raise ColumnNotFound.from_missing(
                    [col],
                    list(frame.columns),
                    message=f"predict: the model's {col!r} is not in the data.",
                )
        if self.offset is not None:
            out = out + frame[self.offset].to_numpy(dtype=float)
        if self.exposure is not None:
            out = out + np.log(frame[self.exposure].to_numpy(dtype=float))
        return out[:, None]


class IndexModel(_LDVModel):
    """A fit written in named linear indices, read from ``_count_terms``.

    ``_count_terms`` holds, per index, the columns kept (``eqs``), the terms
    as written, the positions of the coefficients in ``params``, the formula
    of each index that has one and the ``(offset, exposure)`` pairs. One
    equation per pair is added at the end, with a coefficient fixed at 1.
    """

    def __init__(self, result: Any) -> None:
        info = result.model_info
        state = result._count_terms
        pairs = state.get("offsets", [(info.get("offset"), info.get("exposure"))])
        self.offset_pairs = [tuple(p) for p in pairs]
        m = len(self.offset_pairs)
        self.formulas = state.get("formulas", {"mean": info.get("formula")})
        k = len(result.params)
        theta = np.r_[result.params.to_numpy(dtype=float), np.ones(m)]
        V = np.zeros((theta.size, theta.size))
        own = np.asarray(result.data_info["var_cov"], dtype=float)
        # a dispersion at its boundary has no variance: hold it fixed
        V[:k, :k] = np.where(np.isnan(own), 0.0, own)
        eqs = state["eqs"]
        self.index_names: List[str] = list(state["index_names"])
        self.written = state["written"]
        super().__init__(
            result,
            theta=theta,
            V=V,
            eq_terms=[list(eqs.get(e, ["Intercept"])) for e in self.index_names]
            + [["offset"]] * m,
            eq_pos=list(state["positions"]) + [np.array([k + j]) for j in range(m)],
            formula=info.get("formula"),
            nobs=result.data_info["nobs"],
        )

    def designs(self, frame: pd.DataFrame) -> List[Any]:
        out: List[Any] = []
        for name, terms in zip(self.index_names, self.eq_terms):
            if all(_simple_part(p) for t in terms for p in t.split(":")):
                out.append(_TermDesign(terms, frame))
            elif self.formulas.get(name) is not None:
                from ._design import equation_design

                text = str(self.formulas[name])
                out.append(equation_design(self.result, text, terms, frame))
            else:
                out.append(self._listed(name, terms, frame))
        return out + [_OffsetDesign(*pair) for pair in self.offset_pairs]

    def _listed(self, name: str, terms: Sequence[str], frame: pd.DataFrame) -> Any:
        from ..regression._zi_design import record_levels
        from ._ldv_twopart import _ListDesign

        written = self.written[name]
        columns = ["const" if t == "Intercept" else t for t in terms]
        return _ListDesign(frame, written, columns, record_levels(frame, written))

    def sample_mask(self, frame: pd.DataFrame, variables: Sequence[str]) -> np.ndarray:
        mask = super().sample_mask(frame, variables)
        for col in [c for pair in self.offset_pairs for c in pair]:
            if col is not None and col in frame.columns:
                mask &= frame[col].notna().to_numpy()
        return mask


class CountRegModel(IndexModel):
    """Adapter for one ``count_reg`` fit."""

    kind = "count_reg"
    default = "n"

    def __init__(self, result: Any) -> None:
        super().__init__(result)
        self.ob = result._count
        options = ["n", "ir", "mu", "xb", "pr", "var"]
        if self.ob.truncate is not None or self.ob.inflate_link is None:
            options += ["cm", "cpr"]
        if self.ob.inflate_link is not None:
            options += ["pinfl"]
        self.options = tuple(options)

    def parse(self, predict: Optional[str]) -> _Option:
        text = self.default if predict is None else str(predict).strip().lower()
        m = _PR_RE.match(text)
        if m is not None and m.group(1) in self.options:
            a = float(m.group(2))
            b_txt = m.group(3)
            b = a if b_txt is None else (np.inf if b_txt == "." else float(b_txt))
            if b < a:
                raise MethodIncompatibility(
                    f"predict={predict!r} has an empty count range.",
                    recovery_hint="Write pr(a,b) with a <= b.",
                )
            return _CountOption(m.group(1), a, b)
        if text in ("pr", "cpr") or text not in self.options:
            raise MethodIncompatibility(
                f"predict={predict!r} is not available after "
                f"{self.result.model_info['model_type']}; options are "
                f"{list(self.options)} (pr / cpr take a count: pr(2), pr(1,3), "
                "pr(4,.)).",
                recovery_hint="Use 'n' (expected count) or 'pr(0)'.",
            )
        return _CountOption(text)

    def expression(self, opt: _Option) -> str:
        return {
            "n": "Predicted number of events",
            "ir": "Predicted incidence rate",
            "mu": "Mean of the count distribution",
            "xb": "Linear prediction",
            "var": "Variance of the count",
            "pinfl": "Probability of a structural zero",
            "cm": "Conditional mean E(y | y in the truncation range)",
            "pr": f"Pr(y), predict({opt!r})",
            "cpr": f"Pr(y | y in the truncation range), predict({opt!r})",
        }[opt.name]

    def predict(self, theta: np.ndarray, idx: List[np.ndarray], opt: _Option) -> Any:
        etas = list(idx[:-1])
        if opt.name not in ("ir", "mu"):
            etas[0] = etas[0] + idx[-1]
        a = int(opt.a) if opt.name in ("pr", "cpr") else 0
        b = opt.b if opt.name in ("pr", "cpr") else 0.0
        with np.errstate(all="ignore"):
            value = self.ob.statistic(opt.name, a, b, etas)
        return np.broadcast_to(np.asarray(value, dtype=float), etas[0].shape)[:, None]


class QCountModel(IndexModel):
    """Adapter for one ``qcount`` fit (the quantile of the jittered count)."""

    kind = "qcount"
    default = "qz"
    options = ("qz", "xb", "qy")

    def parse(self, predict: Optional[str]) -> _Option:
        text = self.default if predict is None else str(predict).strip().lower()
        if text not in self.options:
            raise MethodIncompatibility(
                f"predict={predict!r} is not available after qcount; options are "
                f"{list(self.options)}.",
                recovery_hint="Use 'qz' (quantile of the jittered count).",
            )
        return _CountOption(text)

    def expression(self, opt: _Option) -> str:
        tau = self.result.model_info["quantile"]
        return {
            "qz": f"Q_Z({tau:g} | x), jittered count",
            "qy": f"Q_Y({tau:g} | x)",
            "xb": "Linear prediction",
        }[opt.name]

    def predict(self, theta: np.ndarray, idx: List[np.ndarray], opt: _Option) -> Any:
        eta = idx[0] + idx[-1]
        if opt.name != "xb":
            eta = float(self.result.model_info["quantile"]) + np.exp(eta)
        if opt.name == "qy":
            eta = np.ceil(eta - 1.0)
        return eta[:, None]


_PAIR_RE = re.compile(r"^pr\(\s*(\d+)\s*,\s*(\d+)\s*\)$")


class BivariateCountModel(IndexModel):
    """Adapter for one ``bivariate_count`` fit."""

    kind = "bivariate_count"
    default = "n1"
    options = ("n1", "n2", "xb1", "xb2", "corr", "cov", "pr(j,k)")

    def __init__(self, result: Any) -> None:
        super().__init__(result)
        self.joint = result._joint

    def parse(self, predict: Optional[str]) -> _Option:
        text = self.default if predict is None else str(predict).strip().lower()
        m = _PAIR_RE.match(text)
        if m is not None:
            return _CountOption("pr", float(m.group(1)), float(m.group(2)))
        if text not in self.options[:-1]:
            raise MethodIncompatibility(
                f"predict={predict!r} is not available after a bivariate count "
                f"model; options are {list(self.options)}.",
                recovery_hint="Use 'n1', 'n2' or a joint probability 'pr(0,0)'.",
            )
        return _CountOption(text)

    def expression(self, opt: _Option) -> str:
        return {
            "n1": "Mean of the first count",
            "n2": "Mean of the second count",
            "xb1": "Linear prediction, first equation",
            "xb2": "Linear prediction, second equation",
            "corr": "Corr(y1, y2 | x)",
            "cov": "Cov(y1, y2 | x)",
            "pr": f"Pr(y1 = {getattr(opt, 'a', 0):g}, y2 = {getattr(opt, 'b', 0):g})",
        }[opt.name]

    def predict(self, theta: np.ndarray, idx: List[np.ndarray], opt: _Option) -> Any:
        etas = list(idx[:-2])
        second = self.index_names.index("mean2")
        etas[0] = etas[0] + idx[-2]
        etas[second] = etas[second] + idx[-1]
        if opt.name in ("xb1", "xb2"):
            return etas[0 if opt.name == "xb1" else second][:, None]
        if opt.name == "pr":
            n = etas[0].shape
            pair = np.full(n, float(opt.a)), np.full(n, float(opt.b))
            return np.exp(self.joint.log_lik(*pair, etas))[:, None]
        m1, m2, v1, v2 = self.joint.margins(etas)
        if opt.name in ("n1", "n2"):
            return np.asarray(m1 if opt.name == "n1" else m2)[:, None]
        cov = self.joint.covariance(etas)
        return np.asarray(cov if opt.name == "cov" else cov / np.sqrt(v1 * v2))[:, None]
