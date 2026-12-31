"""Predictions and marginal effects after :func:`statspai.gsem`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from ..exceptions import ColumnNotFound, MethodIncompatibility
from ._complex_special import expit
from ._design_rebuild import columns_of, rebuild
from ._erm_build import _words
from ._fmm_margins import _is_factor
from ._gsem_build import Layout, Response
from ._latent_ml import LatentFit, LatentModel, jacobian
from ._latent_result import effects_table
from ._optim_helpers import se_from_vcov

_KINDS = ("mu", "fixedonly", "marginal", "xb")


class GsemPredictor:
    """``predictor(kind)`` is the table of predictions on the sample."""

    def __init__(
        self,
        layout: Layout,
        engine: LatentModel,
        fit: LatentFit,
        V: np.ndarray,
        index: pd.Index,
        alpha: float,
        codes: np.ndarray,
        frame: pd.DataFrame,
        latent_rhs: Dict[str, Tuple[str, Any]],
    ) -> None:
        self.layout, self.engine, self.fit, self.V = layout, engine, fit, V
        self.index, self.alpha, self.codes = index, alpha, codes
        self.frame, self.latent_rhs = frame, latent_rhs
        z, v = np.polynomial.hermite_e.hermegauss(30)
        self._gh = (z, v / v.sum())

    def latent_table(self, units: pd.Index) -> pd.DataFrame:
        """Empirical Bayes means and standard deviations per group."""
        s = self.layout.structure(self.layout.natural(self.fit.theta))
        out = effects_table(
            self.engine, self.fit, self.layout.lat, np.real(s["mix"]), units
        )
        if self.layout.wterms:
            first = np.unique(self.codes, return_index=True)[1]
            shift = self.layout.W[first] @ np.real(s["Pi"]).T
            for j, nm in enumerate(self.layout.lat):
                out[nm] += shift[:, j]
        return out

    # ------------------------------------------------------------------
    def _mean(self, resp: Response, eta: np.ndarray, aux: np.ndarray) -> np.ndarray:
        """``n x M`` (``n x M x J`` categories) means at ``n x M x m``."""
        E = eta if len(resp.tags) > 1 else eta[:, :, 0]
        if resp.density is not None:
            A = np.repeat(aux[:, None], E.shape[1], axis=1)
            return resp.density.mean(E, A)
        if resp.family == "gaussian":
            return E
        return np.asarray(expit(E) if resp.family == "logit" else np.exp(E))

    def _response(
        self,
        r: int,
        theta: np.ndarray,
        kind: str,
        X: np.ndarray,
        W: np.ndarray,
    ) -> np.ndarray:
        """Prediction of response ``r``: ``n`` or ``n x J``."""
        L = self.layout
        resp = L.responses[r]
        s = L.structure(L.natural(theta))
        ks = [k for k, (rr, _) in enumerate(L.index) if rr == r]
        eta = np.column_stack([X @ s["b"][k] for k in ks])
        lam = s["Lam"][ks]
        if L.wterms:
            eta = eta + W @ (lam @ s["Pi"]).T
        if kind == "xb":
            return np.asarray(eta)
        load = lam @ s["mix"]
        if kind == "mu":
            eta = eta + self.fit.centre[self.codes[resp.rows]] @ load.T
            kind = "fixedonly"
        if kind == "fixedonly":
            return np.asarray(self._mean(resp, eta[:, None, :], s["aux"][r])[:, 0])
        z, v = self._gh
        if len(ks) == 1:
            sd = np.sqrt(np.sum(load * load))
            mu = self._mean(
                resp, eta[:, None, :] + (sd * z)[None, :, None], s["aux"][r]
            )
        else:
            q = self.engine.q
            grid = np.meshgrid(*([z] * q), indexing="ij")
            u = np.column_stack([g.ravel() for g in grid])
            wg = np.meshgrid(*([v] * q), indexing="ij")
            v = np.prod([g.ravel() for g in wg], axis=0)
            mu = self._mean(resp, eta[:, None, :] + (u @ load.T)[None], s["aux"][r])
        return np.asarray(np.tensordot(mu, v, axes=([1], [0])))

    def _outcomes(self, resp: Response) -> List[Any]:
        return list(resp.density.outcomes) if resp.density is not None else []

    def __call__(self, kind: str) -> pd.DataFrame:
        if kind not in _KINDS:
            raise MethodIncompatibility(
                f"gsem.predict: type must be one of {list(_KINDS)}; got {kind!r}.",
                recovery_hint="Use 'mu' for the mean at the empirical Bayes means.",
            )
        cols: Dict[Any, np.ndarray] = {}
        for r, resp in enumerate(self.layout.responses):
            val = np.real(
                self._response(
                    r, self.fit.theta, kind, resp.X, self.layout.W[resp.rows]
                )
            )
            val = val if val.ndim == 2 else val[:, None]
            outs = self._outcomes(resp)
            if kind == "xb":
                outs = [t.strip("[]") for t in resp.tags] if len(resp.tags) > 1 else []
            for j in range(val.shape[1]):
                full = np.full(len(self.index), np.nan)
                full[resp.rows] = val[:, j]
                cols[(resp.name, outs[j]) if outs else (resp.name, "")] = full
        out = pd.DataFrame(cols, index=self.index)
        if all(c[1] == "" for c in out.columns):
            out.columns = pd.Index([c[0] for c in out.columns])
        return out

    # ------------------------------------------------------------------
    def _designs(self, frame: pd.DataFrame) -> Tuple[List[np.ndarray], np.ndarray]:
        X = [
            columns_of(
                rebuild(r.rhs, r.info, frame.iloc[r.rows], "gsem.margins"),
                r.terms,
                "gsem.margins",
            )
            for r in self.layout.responses
        ]
        W = self.layout.W.copy()
        for rhs, info in self.latent_rhs.values():
            D = rebuild(rhs, info, frame, "gsem.margins")
            for c in D.columns:
                if str(c) in self.layout.wterms:
                    W[:, self.layout.wterms.index(str(c))] = D[c].to_numpy(dtype=float)
        return X, W

    def margins(
        self, dydx: Union[str, Sequence[str]], kind: str, equation: Optional[str]
    ) -> pd.DataFrame:
        L = self.layout
        if kind not in ("fixedonly", "marginal"):
            raise MethodIncompatibility(
                f"gsem.margins: predict must be 'marginal' or 'fixedonly'; "
                f"got {kind!r}.",
                recovery_hint="'marginal' integrates the latent variables out.",
            )
        text = " + ".join([r.rhs for r in L.responses])
        text += " + " + " + ".join(rhs for rhs, _ in self.latent_rhs.values())
        covs = [c for c in dict.fromkeys(_words(text)) if c in self.frame.columns]
        names = (
            (covs if dydx in ("*", "all") else [dydx])
            if isinstance(dydx, str)
            else list(dydx)
        )
        lost = [v for v in names if v not in covs]
        if lost:
            raise ColumnNotFound(
                f"gsem.margins: {lost} are not covariates of the model.",
                recovery_hint=f"Use some of {covs}, or '*'.",
            )
        which = [
            r
            for r, resp in enumerate(L.responses)
            if equation is None or resp.name == equation
        ]
        if not which:
            raise MethodIncompatibility(
                f"gsem.margins: {equation!r} is not a response.",
                recovery_hint=f"Use one of {[r.name for r in L.responses]}.",
            )
        crit = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
        rows = []
        for v in names:
            for label, up, dn, div in self._moves(v):
                A, B = self._designs(up), self._designs(dn)
                for r in which:
                    resp = L.responses[r]
                    wt = self.engine.w[self.codes[resp.rows]]
                    wt = wt / wt.sum()

                    def f(th: np.ndarray) -> np.ndarray:
                        hi = self._response(r, th, kind, A[0][r], A[1][resp.rows])
                        lo = self._response(r, th, kind, B[0][r], B[1][resp.rows])
                        return np.atleast_1d(wt @ (hi - lo) / div)

                    est = np.real(f(self.fit.theta))
                    J = np.atleast_2d(jacobian(f, self.fit.theta))
                    se = se_from_vcov(J @ self.V @ J.T)
                    outs = self._outcomes(resp) or [None]
                    for o, b, s in zip(outs, est, se):
                        z = b / s if s > 0 else np.nan
                        rows.append(
                            {
                                "response": resp.name,
                                "outcome": o,
                                "term": label,
                                "estimate": float(b),
                                "std_error": float(s),
                                "statistic": float(z),
                                "p_value": float(2.0 * stats.norm.sf(abs(z))),
                                "conf_low": float(b - crit * s),
                                "conf_high": float(b + crit * s),
                            }
                        )
        out = pd.DataFrame(rows)
        return out.drop(columns="outcome") if out["outcome"].isna().all() else out

    def _moves(self, name: str) -> List[Tuple[str, pd.DataFrame, pd.DataFrame, float]]:
        col = self.frame[name]
        text = " ".join(r.rhs for r in self.layout.responses)
        if _is_factor(text, name, col):
            lev = sorted(col.dropna().unique())
            base = self.frame.assign(**{name: lev[0]})
            return [
                (f"{name}={v}", self.frame.assign(**{name: v}), base, 1.0)
                for v in lev[1:]
            ]
        x = col.astype(float)
        h = 1e-5 * max(float(x.abs().max()), 1e-3)
        up = self.frame.assign(**{name: x + h})
        return [(name, up, self.frame.assign(**{name: x - h}), 2.0 * h)]
