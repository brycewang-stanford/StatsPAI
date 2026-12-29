"""Parameter layout of :func:`statspai.gsem`: designs, loadings, the latent
covariance structure, and the map from the free parameters to the reduced
vector of :class:`._latent_ml.LatentModel`.

With the latent variables ``xi = B xi + G w + zeta``, ``zeta ~ N(0, Psi)``,
and an index ``eta_k = x_k' b_k + l_k' xi``, the reduced form is

    eta_k = x_k' b_k + w' (A G)' l_k + u' (A C)' l_k,   u ~ N(0, I),

``A = (I - B)^{-1}`` and ``C`` the Cholesky factor of ``Psi``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._collinear import drop_collinear
from ..core._linalg import lstsq as _lstsq
from ..exceptions import DataInsufficient, MethodIncompatibility
from . import _fmm_families as fams
from ._erm_build import _design, _words
from ._fmm_core import MixtureModel, _class_newton, pooled_start
from ._gsem_parse import GsemSpec, Mod
from ._latent_ml import (
    Block,
    Density,
    cholesky_small,
    family_density,
    gaussian_density,
    logit_density,
    poisson_density,
)

FAMILIES = (
    "gaussian",
    "logit",
    "probit",
    "cloglog",
    "poisson",
    "nbreg",
    "gamma",
    "tobit",
    "ologit",
    "oprobit",
    "mlogit",
)


@dataclass
class Response:
    """One observed response and its equation."""

    name: str
    family: str
    density: Optional[fams.Family]
    rows: np.ndarray
    y: np.ndarray
    X: np.ndarray
    terms: List[str]
    mods: Dict[str, Mod]
    tags: List[str]  # one per linear index: "" or "[level]"
    aux: List[str]
    fn: Density
    rhs: str
    info: Any  # patsy design information, to rebuild the design


def make_response(
    name: str,
    family: str,
    terms: List[Tuple[str, Mod]],
    frame: pd.DataFrame,
    need: np.ndarray,
    options: Dict[str, Any],
    who: str = "gsem",
) -> Response:
    """Design and density of ``name`` on the rows where it is observed and
    ``need`` holds."""
    rhs = " + ".join(t for t, _ in terms if not t.startswith("-")) or "1"
    rhs += "".join(f" - {t[1:].strip()}" for t, _ in terms if t.startswith("-"))
    cols = [c for c in _words(rhs) if c in frame.columns] + [name]
    ok = need & frame[cols].notna().all(axis=1).to_numpy()
    rows = np.flatnonzero(ok)
    if rows.size < 3:
        raise DataInsufficient(
            f"{who}: {rows.size} complete rows for the response {name!r}.",
            recovery_hint="Check for missing values.",
        )
    sub = frame.iloc[rows]
    levels: Optional[np.ndarray] = None
    if family in fams.CATEGORICAL:
        coded, levels = fams.code_categories(f"{name} ~ 1", sub)
        y = coded[name].to_numpy(dtype=float)
    else:
        y = pd.to_numeric(sub[name]).to_numpy(dtype=float)
    own = options if family in ("tobit",) else {"ll": None, "ul": None}
    fam = fams.make_family(
        family,
        options["dispersion"] if family == "nbreg" else None,
        None,
        own["ll"],
        own["ul"],
        levels,
        options.get("base_value") if family == "mlogit" else None,
    )
    _check(name, family, fam, y, who)
    X, names, info = _design(rhs, sub, family not in ("ologit", "oprobit"), who)
    X, names, _, _ = drop_collinear(X, names, who)
    mods: Dict[str, Mod] = {t.strip("`"): m for t, m in terms if m is not None}
    lost = [t for t in mods if t not in names]
    if lost:
        raise MethodIncompatibility(
            f"{who}: the modifier on {lost[0]!r} in the equation of {name!r} needs "
            "a covariate with one column.",
            recovery_hint="Build the indicator column first.",
        )
    if fam is not None:
        fn = family_density(fam, y)
    else:
        fn = {
            "gaussian": gaussian_density,
            "logit": logit_density,
            "poisson": poisson_density,
        }[family](y)
    tags = [""]
    if isinstance(fam, fams.Multinomial):
        tags = [f"[{fam.outcomes[j]}]" for j in fam.eqs]
    return Response(
        name=name,
        family=family,
        density=fam,
        rows=rows,
        y=y,
        X=X,
        terms=list(names),
        mods=mods,
        tags=tags,
        aux=["var"] if family == "gaussian" else (list(fam.aux) if fam else []),
        fn=fn,
        rhs=rhs,
        info=info,
    )


def _check(
    name: str, family: str, fam: Optional[fams.Family], y: np.ndarray, who: str
) -> None:
    problem = ""
    if np.unique(y).size < 2:
        problem = "is constant in the estimation sample"
    elif family == "logit" and not np.isin(y, (0.0, 1.0)).all():
        problem = "must be 0 / 1 for family='logit'"
    elif family == "poisson" and (y < 0).any():
        problem = "must be non-negative for family='poisson'"
    elif fam is not None:
        try:
            fam.check(y, {})
        except MethodIncompatibility as exc:
            problem = str(exc.args[0]).split("\n")[0].replace("fmm: ", "- ")
    if problem:
        raise MethodIncompatibility(
            f"{who}: the response {name!r} {problem}.",
            recovery_hint="Set the family of each response with "
            "family={'y1': 'poisson', 'y2': 'logit'}.",
        )


class Layout:
    """Natural parameters, their names and constraints.

    ``natural = p0 + S theta``; natural parameters are coefficients, loadings,
    ancillaries (log scales), latent paths, log standard deviations and
    inverse hyperbolic tangents of the latent correlations.
    """

    def __init__(
        self,
        spec: GsemSpec,
        responses: List[Response],
        W: np.ndarray,
        wterms: List[str],
        gamma: List[Tuple[str, str, Mod]],
    ) -> None:
        self.spec, self.responses = spec, responses
        self.W, self.wterms = W, wterms
        self.lat = spec.latent
        self.Q = len(self.lat)
        q_of = {nm: i for i, nm in enumerate(self.lat)}
        self.names: List[str] = []
        self.kind: List[Tuple[Any, ...]] = []
        mods: List[Mod] = []

        def add(name: str, kind: Tuple[Any, ...], mod: Mod) -> None:
            self.names.append(name)
            self.kind.append(kind)
            mods.append(mod)

        self.index: List[Tuple[int, int]] = []  # (response, tag position)
        load_of: Dict[str, List[Tuple[int, Mod]]] = {}
        for dep, lat, mod in spec.paths:
            if dep in q_of:
                continue
            load_of.setdefault(dep, []).append((q_of[lat], mod))
        self._anchor(spec)
        for r, resp in enumerate(responses):
            for j, tag in enumerate(resp.tags):
                k = len(self.index)
                self.index.append((r, j))
                for c, t in enumerate(resp.terms):
                    add(f"{resp.name}:{tag}{t}", ("b", k, c), resp.mods.get(t))
                for q, mod in load_of.get(resp.name, []):
                    m = mod
                    if (resp.name, self.lat[q]) in self.unit and j == 0:
                        m = ("fix", 1.0)
                    add(f"{resp.name}:{tag}{self.lat[q]}", ("lam", k, q), m)
        for lat, term, mod in gamma:
            add(f"{lat}:{term}", ("gam", q_of[lat], wterms.index(term)), mod)
        for dep, lat, mod in spec.paths:
            if dep in q_of:
                m = ("fix", 1.0) if (dep, lat) in self.unit else mod
                add(f"{dep}:{lat}", ("beta", q_of[dep], q_of[lat]), m)
        for r, resp in enumerate(responses):
            for j_aux, aux in enumerate(resp.aux):
                if aux == "var":
                    mod = spec.variances.get(resp.name)
                    add(f"/var(e.{resp.name})", ("aux", r, j_aux), mod)
                else:
                    add(f"/{resp.name}:{aux}", ("aux", r, j_aux), None)
        extra = [
            v
            for v in spec.variances
            if v not in q_of
            and not any(p.name == v and p.aux == ["var"] for p in responses)
        ]
        if extra:
            raise MethodIncompatibility(
                f"gsem: {extra[0]!r} has no error variance to constrain.",
                recovery_hint="Only a gaussian response or a latent variable has.",
            )
        self.endo = {dep for dep, _, _ in spec.paths if dep in q_of} | {
            lat for lat, _, _ in gamma
        }
        for q, nm in enumerate(self.lat):
            tag = f"e.{nm}" if nm in self.endo else nm
            add(f"/var({tag})", ("lnsd", q), spec.variances.get(nm))
        given = {frozenset(k): v for k, v in spec.covariances.items()}
        for q, p in itertools.combinations(range(self.Q), 2):
            a, b = self.lat[q], self.lat[p]
            pair = frozenset((a, b))
            mod = given.get(pair)
            if mod == ("fix", 0.0):
                continue
            if pair in given or not ({a, b} & self.endo):
                add(f"/cov({a},{b})", ("atr", q, p), None)
        self._free(mods)

    def _anchor(self, spec: GsemSpec) -> None:
        """The path fixed at one for each latent variable that has no scale:
        its first one, as Stata and lavaan do."""
        self.unit = set()
        for nm in spec.latent:
            var = spec.variances.get(nm)
            fixed_var = var is not None and var[0] == "fix"
            mine = [(dep, lat, mod) for dep, lat, mod in spec.paths if lat == nm]
            fixed = any(mod is not None and mod[0] == "fix" for _, _, mod in mine)
            first = mine[0]
            freed = first[2] is not None and first[2][0] in ("free", "label")
            if not (fixed_var or fixed or freed):
                self.unit.add((first[0], nm))

    def _free(self, mods: List[Mod]) -> None:
        n = len(self.names)
        self.p0 = np.zeros(n)
        owner: List[Optional[int]] = []
        labels: Dict[str, int] = {}
        self.free_names: List[str] = []
        for i, mod in enumerate(mods):
            scale = self.kind[i][0]
            if mod is not None and mod[0] == "fix":
                v = float(mod[1])
                if scale == "lnsd" or self.names[i].startswith("/var(e."):
                    if v <= 0:
                        raise MethodIncompatibility(
                            f"gsem: {self.names[i][1:]} must be fixed at a positive "
                            f"value; got {v:g}.",
                            recovery_hint="Drop the latent variable for a zero "
                            "variance.",
                        )
                    v = 0.5 * float(np.log(v))
                self.p0[i] = v
                owner.append(None)
                continue
            key = mod[1] if mod is not None and mod[0] == "label" else None
            if key is not None and key in labels:
                first = labels[key]
                if (self.kind[first][0] in ("lnsd", "aux")) != (
                    scale in ("lnsd", "aux")
                ):
                    raise MethodIncompatibility(
                        f"gsem: the label {key!r} ties a variance to a coefficient.",
                        recovery_hint="Use different labels.",
                    )
                owner.append(owner[first])
                continue
            if key is not None:
                labels[key] = i
            owner.append(len(self.free_names))
            self.free_names.append(self.names[i])
        self.S = np.zeros((n, len(self.free_names)))
        for i, o in enumerate(owner):
            if o is not None:
                self.S[i, o] = 1.0

    # ------------------------------------------------------------------
    def natural(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(self.p0 + self.S @ theta)

    def structure(self, p: np.ndarray) -> Dict[str, Any]:
        """Matrices at the natural parameters ``p``."""
        K, Q, nw = len(self.index), self.Q, len(self.wterms)
        b = [
            np.zeros(self.responses[r].X.shape[1], dtype=p.dtype) for r, _ in self.index
        ]
        aux = [np.zeros(len(r.aux), dtype=p.dtype) for r in self.responses]
        Lam = np.zeros((K, Q), dtype=p.dtype)
        G = np.zeros((Q, nw), dtype=p.dtype)
        B = np.zeros((Q, Q), dtype=p.dtype)
        lnsd = np.zeros(Q, dtype=p.dtype)
        R = np.eye(Q, dtype=p.dtype)
        for v, k in zip(p, self.kind):
            if k[0] == "b":
                b[k[1]][k[2]] = v
            elif k[0] == "lam":
                Lam[k[1], k[2]] = v
            elif k[0] == "gam":
                G[k[1], k[2]] = v
            elif k[0] == "beta":
                B[k[1], k[2]] = v
            elif k[0] == "aux":
                aux[k[1]][k[2]] = v
            elif k[0] == "lnsd":
                lnsd[k[1]] = v
            else:
                R[k[1], k[2]] = R[k[2], k[1]] = np.tanh(v)
        sd = np.exp(lnsd)
        Psi = R * np.outer(sd, sd)
        A = np.eye(Q) if not np.any(B) else np.linalg.inv(np.eye(Q) - B)
        return {
            "b": b,
            "aux": aux,
            "Lam": Lam,
            "Pi": A @ G,
            "mix": A @ cholesky_small(Psi),
            "Psi": Psi,
        }

    def has_w(self, k: int) -> bool:
        """Whether index ``k`` loads on a latent variable with covariates."""
        if not self.wterms:
            return False
        probe = np.where(self.p0 == 0, 0.7, self.p0) * (
            1.0 - 0.01 * np.arange(self.p0.size) / self.p0.size
        )
        s = self.structure(probe)
        return bool(np.any(np.abs(s["Lam"][k] @ s["Pi"]) > 0))

    def blocks(self) -> List[Block]:
        self._w = [self.has_w(k) for k in range(len(self.index))]
        out = []
        for r, resp in enumerate(self.responses):
            X = []
            for k, (rr, _) in enumerate(self.index):
                if rr == r:
                    extra = self.W[resp.rows] if self._w[k] else None
                    X.append(resp.X if extra is None else np.hstack([resp.X, extra]))
            out.append(Block(resp.name, resp.rows, X, resp.fn, resp.aux))
        return out

    def reduced(self, theta: np.ndarray) -> np.ndarray:
        s = self.structure(self.natural(theta))
        parts = []
        for k, b in enumerate(s["b"]):
            parts.append(b)
            if self._w[k]:
                parts.append(s["Lam"][k] @ s["Pi"])
        parts.append((s["Lam"] @ s["mix"]).ravel())
        return np.concatenate(parts + s["aux"])

    def report(self, theta: np.ndarray) -> np.ndarray:
        """Natural parameters on the scale they are reported: variances and
        covariances in place of log standard deviations and Fisher's z."""
        p = self.natural(theta)
        out = p.copy()
        sd = {k[1]: np.exp(v) for v, k in zip(p, self.kind) if k[0] == "lnsd"}
        for i, (v, k) in enumerate(zip(p, self.kind)):
            if self.names[i].startswith("/var("):
                out[i] = np.exp(2.0 * v)
            elif k[0] == "atr":
                out[i] = np.tanh(v) * sd[k[1]] * sd[k[2]]
        return np.asarray(out)

    def start(self, w: np.ndarray) -> np.ndarray:
        """Each response on its own, then loadings from the sizes of the
        residuals and the signs of their correlations."""
        p = self.p0.copy()
        fixed = self.S.sum(axis=1) == 0
        res: Dict[int, np.ndarray] = {}
        size: Dict[int, float] = {}
        for r, resp in enumerate(self.responses):
            b, aux, e, sc = _single_fit(resp, w[resp.rows])
            e_all = np.zeros(self.W.shape[0])
            e_all[resp.rows] = e
            for i, k in enumerate(self.kind):
                if fixed[i]:
                    continue
                if k[0] == "b" and self.index[k[1]][0] == r:
                    j = self.index[k[1]][1]
                    p[i] = b[j * resp.X.shape[1] + k[2]]
                elif k[0] == "aux" and k[1] == r:
                    p[i] = aux[k[2]] + (np.log(0.8) if resp.aux == ["var"] else 0.0)
            res[r], size[r] = e_all, sc
        for q in range(self.Q):
            mine = [
                (i, self.index[k[1]][0])
                for i, k in enumerate(self.kind)
                if k[0] == "lam" and k[2] == q
            ]
            lnsd = next(i for i, k in enumerate(self.kind) if k == ("lnsd", q))
            if mine:
                unit = [r for i, r in mine if fixed[i]] or [mine[0][1]]
                ref = unit[0]
                if not fixed[lnsd]:
                    p[lnsd] = np.log(0.6 * size[ref])
                sd = np.exp(p[lnsd])
                for i, r in mine:
                    if fixed[i]:
                        continue
                    both = (res[r] != 0) & (res[ref] != 0)
                    sign = -1.0 if res[r][both] @ res[ref][both] < 0 else 1.0
                    p[i] = sign * 0.6 * size[r] / sd
            elif not fixed[lnsd]:
                p[lnsd] = -0.3
        for i, k in enumerate(self.kind):
            if k[0] == "beta" and not fixed[i]:
                p[i] = 0.3
        # average over parameters tied by a label
        count = np.maximum(self.S.sum(axis=0), 1.0)
        return np.asarray(self.S.T @ (p - self.p0) / count)


def _single_fit(
    resp: Response, w: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Coefficients and ancillaries without latent variables, a residual and
    the scale of the index."""
    model = MixtureModel(
        resp.y,
        resp.X,
        np.ones((len(resp.y), 1)),
        1,
        resp.family,
        w,
        resp.density,
        {},
    )
    if resp.density is not None:
        par = pooled_start(model)
    else:
        par = np.zeros(model.size)
        if resp.family == "gaussian":
            target = resp.y
        elif resp.family == "poisson":
            target = np.log(resp.y + 0.5)
        else:
            target = 2.0 * resp.y - 1.0
        par[: model.p] = _lstsq(resp.X, target, rcond=None)[0]
        if resp.family == "gaussian":
            e = target - resp.X @ par[: model.p]
            par[-1] = 0.5 * np.log(max(float(np.average(e * e, weights=w)), 1e-12))
        par = _class_newton(model, w, par, 50)
    b, aux = par[: model.pm], par[model.pm :]
    mu = np.real(model.class_mean(par))
    if mu.ndim == 3:
        mu = mu @ np.arange(mu.shape[2], dtype=float)
    e = resp.y - mu[:, 0]
    scale = 1.0
    if resp.family in ("gaussian", "tobit"):
        scale = float(np.exp(aux[0]))
    elif resp.family in ("poisson", "nbreg", "gamma"):
        scale = 0.7
    return b, aux, e / max(float(np.std(e)), 1e-12), scale
