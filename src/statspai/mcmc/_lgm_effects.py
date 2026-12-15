"""Reading ``effects=`` of ``sp.inla`` into blocks of a latent field."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ..exceptions import MethodIncompatibility
from ._lgm import (
    Effect,
    _null_space,
    ar1_effect,
    intrinsic_effect,
    leroux_effect,
    random_walk,
)

MODELS = ("iid", "rw1", "rw2", "ar1", "besag", "leroux", "generic")
_KEYS = {
    "model",
    "column",
    "prior",
    "graph",
    "precision",
    "weight",
    "scale",
    "constraint",
    "rank_deficiency",
}
DEFAULT_PRIOR = ("gamma", 1.0, 5e-5)


def _plain(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v


def grid_levels(values: pd.Series, label: str) -> Tuple[List[Any], np.ndarray]:
    """Equally spaced levels of an ordered effect and the code of every row.

    Integers fill the gaps between the smallest and the largest value; other
    numbers must already be equally spaced."""
    if isinstance(values.dtype, pd.CategoricalDtype) and values.cat.ordered:
        return list(values.cat.categories), np.asarray(values.cat.codes)
    if not pd.api.types.is_numeric_dtype(values):
        raise MethodIncompatibility(
            f"effects: '{label}' needs an order; give a numeric or an ordered "
            "categorical column.",
            recovery_hint="Use pd.Categorical(values, ordered=True).",
        )
    v = values.to_numpy(dtype=float)
    u = np.unique(v)
    if np.all(u == np.round(u)):
        gaps = np.diff(u).astype(np.int64)
        step = int(np.gcd.reduce(gaps)) if gaps.size else 1
        levels = np.arange(int(u[0]), int(u[-1]) + 1, step)
        if len(levels) > 20 * len(u) + 100:
            raise MethodIncompatibility(
                f"effects: '{label}' has {len(u)} distinct values spread over "
                f"{len(levels)} integers; an evenly spaced random walk needs a "
                "coarser grid.",
                recovery_hint="Bin the column first.",
            )
        return [int(a) for a in levels], ((v - u[0]) / step).astype(int)
    gaps = np.diff(u)
    if gaps.max() - gaps.min() > 1e-6 * gaps.max():
        raise MethodIncompatibility(
            f"effects: the values of '{label}' are not equally spaced, and the "
            "random-walk and AR(1) models here are for equal steps.",
            recovery_hint="Bin the column on an even grid, or use sp.bayes_gam "
            "for a smooth of a continuous regressor.",
        )
    return [float(a) for a in u], np.searchsorted(u, v)


def graph_structure(graph: Any, label: str) -> Tuple[List[Any], sparse.csr_matrix]:
    """Levels and symmetric 0/1 adjacency of a neighbourhood structure."""
    if isinstance(graph, pd.DataFrame):
        if list(graph.index) != list(graph.columns):
            raise MethodIncompatibility(
                f"effects: graph of '{label}' must have the same labels on rows "
                "and columns."
            )
        levels = list(graph.index)
        W = sparse.csr_matrix((graph.to_numpy(dtype=float) != 0).astype(float))
    else:
        nb = graph if isinstance(graph, Mapping) else getattr(graph, "neighbors", None)
        if not isinstance(nb, Mapping):
            raise MethodIncompatibility(
                f"effects: graph of '{label}' must be a square DataFrame of "
                "adjacencies, a dict of neighbour lists, or a spatial weights "
                "object.",
                recovery_hint="Pass {'a': ['b'], 'b': ['a', 'c'], ...}.",
            )
        levels = list(nb)
        at = {lv: i for i, lv in enumerate(levels)}
        rows, cols = [], []
        for lv, others in nb.items():
            for o in others:
                if o not in at:
                    raise MethodIncompatibility(
                        f"effects: graph of '{label}' lists {o!r} as a neighbour "
                        f"of {lv!r} but has no entry for it."
                    )
                rows.append(at[lv])
                cols.append(at[o])
        m = len(levels)
        W = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, m))
        W.data[:] = 1.0
    W.setdiag(0.0)
    W.eliminate_zeros()
    if abs(W - W.T).sum() != 0:
        raise MethodIncompatibility(
            f"effects: the graph of '{label}' is not symmetric: some unit is a "
            "neighbour of another that does not list it back.",
            recovery_hint="Symmetrise it (k-nearest-neighbour graphs are not "
            "symmetric).",
        )
    return levels, W


def _component_constraints(W: Any, label: str) -> Tuple[int, np.ndarray]:
    n_comp, lab = connected_components(W, directed=False)
    C = np.zeros((n_comp, W.shape[0]))
    for c in range(n_comp):
        own = lab == c
        if own.sum() < 2:
            raise MethodIncompatibility(
                f"effects: '{label}' has a unit without neighbours; the "
                "intrinsic model gives it no distribution.",
                recovery_hint="Connect it, drop it, or use model='leroux'.",
            )
        C[c, own] = 1.0 / np.sqrt(own.sum())
    return n_comp, C


def _codes(values: pd.Series, levels: Sequence[Any], label: str) -> np.ndarray:
    at = {_plain(lv): i for i, lv in enumerate(levels)}
    codes = np.array([at.get(_plain(v), -1) for v in values], dtype=int)
    if (codes < 0).any():
        bad = values[codes < 0].unique()[:5].tolist()
        raise MethodIncompatibility(
            f"effects: values {bad} of '{label}' are not in its graph or "
            "precision matrix.",
            recovery_hint="Give the graph every label that occurs in the data.",
        )
    return codes


def build_effect(
    label: str, spec: Any, data: pd.DataFrame
) -> Tuple[Effect, sparse.csr_matrix]:
    """One entry of ``effects=`` on the estimation rows."""
    if isinstance(spec, str):
        spec = {"model": spec}
    if not isinstance(spec, Mapping):
        raise MethodIncompatibility(
            f"effects['{label}'] must be a model name or a dict; got {spec!r}.",
            recovery_hint="{'region': 'iid'} or {'region': {'model': 'besag', "
            "'graph': W}}.",
        )
    unknown = sorted(set(spec) - _KEYS)
    model = str(spec.get("model", "iid"))
    if unknown or model not in MODELS:
        raise MethodIncompatibility(
            f"effects['{label}']: "
            + (
                f"unknown option(s) {unknown}"
                if unknown
                else f"model {model!r} is not one of {list(MODELS)}"
            )
            + f". Options: {sorted(_KEYS)}.",
            recovery_hint=f"Choose a model from {list(MODELS)}.",
        )
    col = spec.get("column", label)
    prior = spec.get("prior", DEFAULT_PRIOR)
    scale = bool(spec.get("scale", False))
    values = data[col]
    constraint = spec.get("constraint", "sum")
    if constraint not in ("sum", "trend", None):
        raise MethodIncompatibility(
            f"effects['{label}']: constraint must be 'sum', 'trend' (zero sum "
            f"and zero linear trend) or None; got {constraint!r}."
        )
    n = len(data)
    if model in ("rw1", "rw2", "ar1"):
        levels, codes = grid_levels(values, label)
        m = len(levels)
        if model == "ar1":
            eff = ar1_effect(label, levels, prior)
        else:
            order = 1 if model == "rw1" else 2
            if m < order + 2:
                raise MethodIncompatibility(
                    f"effects['{label}']: {model} needs at least {order + 2} "
                    f"levels; got {m}."
                )
            degree = {"sum": 1, "trend": 2, None: 0}[constraint]
            C = _null_space(m, degree) if degree else None
            R = random_walk(m, order)
            eff = intrinsic_effect(
                label, levels, R, order, prior, C, model, scale=scale
            )
    elif model in ("besag", "leroux"):
        if spec.get("graph") is None:
            raise MethodIncompatibility(
                f"effects['{label}']: model='{model}' needs graph=.",
                recovery_hint="Pass a dict of neighbour lists, a DataFrame of "
                "adjacencies or a weights object from sp.queen_weights.",
            )
        levels, W = graph_structure(spec["graph"], label)
        codes = _codes(values, levels, label)
        R = sparse.diags(np.asarray(W.sum(axis=1)).ravel()) - W
        if model == "leroux":
            eff = leroux_effect(label, levels, R, prior)
        else:
            nc, C = _component_constraints(W, label)
            eff = intrinsic_effect(label, levels, R, nc, prior, C, model, scale=scale)
    elif model == "generic":
        P = spec.get("precision")
        if P is None:
            raise MethodIncompatibility(
                f"effects['{label}']: model='generic' needs precision=, a "
                "DataFrame labelled by the levels of the column."
            )
        if not isinstance(P, pd.DataFrame) or list(P.index) != list(P.columns):
            raise MethodIncompatibility(
                f"effects['{label}']: precision must be a DataFrame with the "
                "same labels on rows and columns."
            )
        levels = list(P.index)
        codes = _codes(values, levels, label)
        M = P.to_numpy(dtype=float)
        if not np.allclose(M, M.T, rtol=1e-8, atol=1e-10):
            raise MethodIncompatibility(
                f"effects['{label}']: the precision matrix is not symmetric."
            )
        defect = int(spec.get("rank_deficiency", 0))
        C = None
        if defect:
            C = np.linalg.eigh(0.5 * (M + M.T))[1][:, :defect].T
        eff = intrinsic_effect(
            label, levels, 0.5 * (M + M.T), defect, prior, C, model, scale=scale
        )
    else:
        codes, uniques = pd.factorize(values, sort=True)
        levels = [_plain(u) for u in uniques]
        if len(levels) < 2:
            raise MethodIncompatibility(
                f"effects['{label}']: an iid effect needs at least two levels."
            )
        eff = intrinsic_effect(
            label, levels, sparse.eye(len(levels)), 0, prior, None, model
        )
    w = np.ones(n)
    if spec.get("weight") is not None:
        w = data[spec["weight"]].to_numpy(dtype=float)
    Z = sparse.csr_matrix((w, (np.arange(n), np.asarray(codes))), shape=(n, eff.size))
    return eff, Z


def effect_columns(effects: Optional[Mapping[str, Any]]) -> Dict[str, List[str]]:
    """Data columns every entry of ``effects=`` reads."""
    out: Dict[str, List[str]] = {}
    for label, spec in (effects or {}).items():
        cols = [label]
        if isinstance(spec, Mapping):
            cols = [spec.get("column", label)]
            if spec.get("weight") is not None:
                cols.append(spec["weight"])
        out[str(label)] = cols
    return out


__all__ = [
    "DEFAULT_PRIOR",
    "MODELS",
    "build_effect",
    "effect_columns",
    "grid_levels",
    "graph_structure",
]
