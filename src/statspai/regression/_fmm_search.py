"""Starts, labelling and sanity checks of the mixture fit of ``sp.fmm``."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..exceptions import (
    AssumptionWarning,
    ConvergenceFailure,
    ConvergenceWarning,
    IdentificationFailure,
    NumericalInstability,
)
from . import _fmm_core as core


def _ll_tol(ll: float) -> float:
    return 1e-6 * max(1.0, abs(ll))


def _multistart(
    model: core.MixtureModel,
    n_starts: int,
    seed: Optional[int],
    em_iter: int,
    max_iter: int,
    tol: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, str]]]:
    rngs = (
        np.random.default_rng(seed).spawn(max(n_starts - 1, 0)) if n_starts > 1 else []
    )
    starts: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []
    floor = 1e-10 * model.y_scale
    pooled = core.pooled_start(model) if model.density is not None else None
    for s in range(n_starts):
        rng = None if s == 0 else rngs[s - 1]
        try:
            R = core.initial_posterior(model, rng)
            with np.errstate(all="ignore"):
                th, it_em = core.em(model, R, em_iter, 1e-6, pooled)
            th, ll = core.bfgs(model, th, 20 * max_iter)
        except (NumericalInstability, np.linalg.LinAlgError, FloatingPointError) as exc:
            failures.append(
                {"start": str(s), "error_type": type(exc).__name__, "message": str(exc)}
            )
            continue
        if model.has_variance and np.any(model.min_variance(th) <= floor):
            failures.append(
                {
                    "start": str(s),
                    "error_type": "NumericalInstability",
                    "message": "a class variance collapsed to zero",
                }
            )
            continue
        if not np.isfinite(ll):
            failures.append(
                {
                    "start": str(s),
                    "error_type": "ConvergenceFailure",
                    "message": "non-finite log-likelihood",
                }
            )
            continue
        starts.append({"start": s, "theta": th, "ll": float(ll), "iterations": it_em})
    if not starts:
        kinds = sorted({f["error_type"] for f in failures})
        exc_cls = (
            NumericalInstability
            if "NumericalInstability" in kinds
            else ConvergenceFailure
        )
        raise exc_cls(
            f"fmm: none of the {n_starts} starts reached a non-degenerate maximum "
            f"({'; '.join(f['message'] for f in failures[:3])}).",
            recovery_hint="Use fewer classes, more starts (n_starts), or a "
            "different seed; a class that collapses onto a few points means "
            "the data do not support that many classes.",
            diagnostics={"failed_starts": failures},
        )
    # Newton-Raphson from the best start. A start whose Newton iteration
    # fails does not end the fit while another start is left: the next
    # best is tried, and the fit fails only when every start has failed.
    # A winner that is not the start with the highest quasi-Newton
    # log-likelihood is reported, never passed off silently.
    ranked = sorted(starts, key=lambda d: d["ll"], reverse=True)
    first_error: Optional[Exception] = None
    skipped: List[Dict[str, Any]] = []
    for cand in ranked:
        try:
            th, ll, _, it_nr, info = core.newton(model, cand["theta"], max_iter, tol)
            core.require_converged(info["nr"])
        except (NumericalInstability, ConvergenceFailure) as exc:
            if first_error is None:
                first_error = exc
            skipped.append(cand)
            failures.append(
                {
                    "start": str(cand["start"]),
                    "error_type": type(exc).__name__,
                    "message": f"Newton-Raphson: {exc}",
                }
            )
            continue
        best = dict(cand, theta=th, ll=float(ll), iterations=cand["iterations"] + it_nr)
        higher = [d for d in skipped if d["ll"] > float(ll) + _ll_tol(ll)]
        if higher:
            warnings.warn(
                f"fmm: Newton-Raphson failed from {len(higher)} start(s) with a "
                "higher quasi-Newton log-likelihood (up to "
                f"{max(d['ll'] for d in higher):.6f}) than the reported maximum "
                f"{float(ll):.6f}; the reported fit may be a local maximum.",
                ConvergenceWarning,
                stacklevel=3,
            )
        return best, starts, failures
    assert first_error is not None
    if isinstance(first_error, NumericalInstability):
        raise NumericalInstability(
            f"fmm: the best start is degenerate ({first_error}).",
            recovery_hint="Use fewer classes or more starts.",
            diagnostics={"start_logliks": [d["ll"] for d in starts]},
        ) from first_error
    raise first_error


def _class_stat(model: core.MixtureModel, theta: np.ndarray, key: str) -> np.ndarray:
    if key == "share":
        wn = model.w / model.w.sum()
        return np.asarray(wn @ np.exp(np.real(model.class_log_prior(theta))))
    return model.class_location(theta)


#: families whose coefficients can diverge under separation
_SEPARABLE = ("logit", "probit", "cloglog", "ologit", "oprobit", "mlogit") + (
    "poisson",
    "nbreg",
)


def _canonical(
    model: core.MixtureModel, theta: np.ndarray, key: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Relabel classes by the documented rule; returns (theta, order)."""
    if key == "none" or model.K == 1:
        return theta, np.arange(model.K)
    if key == "share":
        order = np.argsort(-_class_stat(model, theta, "share"), kind="stable")
    else:
        m = _class_stat(model, theta, "mean")
        s = _class_stat(model, theta, "share")
        order = np.lexsort((-s, m))
    return model.permute(theta, order), order


def _check_starts(starts: List[Dict[str, Any]], ll: float, n_starts: int) -> None:
    if n_starts < 2:
        return
    tol = _ll_tol(ll)
    n_best = sum(abs(s["ll"] - ll) <= tol for s in starts)
    if n_best < 2:
        warnings.warn(
            f"fmm: only one of {len(starts)} converged starts reached the best "
            f"log-likelihood {ll:.6f}; the maximum is not replicated. "
            f"Start log-likelihoods: {sorted(round(s['ll'], 4) for s in starts)}.",
            ConvergenceWarning,
            stacklevel=3,
        )


def _check_agreement(
    model: core.MixtureModel,
    starts: List[Dict[str, Any]],
    theta: np.ndarray,
    ll: float,
    order_key: str,
    Ainv: np.ndarray,
) -> float:
    """Largest gap, in OIM standard errors, between the final estimate and
    any start that reached the same log-likelihood (after relabelling).

    Starts that tie on the maximum but sit far apart mean a flat or
    non-identified maximum; a gap above half a standard error is reported.
    Each start's point is its quasi-Newton endpoint, within about 0.05 SE
    of its own maximum at the log-likelihood tolerance used here.
    """
    se = np.sqrt(np.maximum(np.diag(Ainv), 1e-300))
    gap = 0.0
    for s in starts:
        if abs(s["ll"] - ll) > _ll_tol(ll):
            continue
        th, _ = _canonical(
            model, s["theta"], order_key if order_key != "none" else "mean"
        )
        ref, _ = _canonical(model, theta, order_key if order_key != "none" else "mean")
        gap = max(gap, float(np.max(np.abs(th - ref) / se)))
    if gap > 0.5:
        warnings.warn(
            f"fmm: starts that reach the best log-likelihood {ll:.6f} disagree "
            f"on the estimates by up to {gap:.2g} standard errors after "
            "relabelling; the maximum is flat or not identified.",
            ConvergenceWarning,
            stacklevel=3,
        )
    return gap


def _check_degenerate(
    model: core.MixtureModel, theta: np.ndarray, xnames: List[str]
) -> None:
    with np.errstate(all="ignore"):
        post = np.real(model.joint(theta)[2])
    nk = model.w @ post
    n_class_params = model.pm + model.n_aux
    small = np.where(nk < n_class_params)[0]
    if small.size:
        raise IdentificationFailure(
            f"fmm: class {int(small[0]) + 1} is empty at the maximum (posterior "
            f"count {float(nk[small[0]]):.3g} for {n_class_params} class "
            "parameters); its share has gone to zero.",
            recovery_hint="Use fewer classes (compare BIC across k).",
            diagnostics={"posterior_counts": nk.tolist()},
        )
    share = nk / model.w.sum()
    if share.min() < 0.01:
        warnings.warn(
            f"fmm: class {int(np.argmin(share)) + 1} holds {share.min():.2%} of the "
            "sample; its estimates rest on very few observations.",
            AssumptionWarning,
            stacklevel=3,
        )
    if model.family in _SEPARABLE:
        _, B, _ = model.unpack(theta)
        if B.size and np.max(np.abs(B)) > 25.0:
            warnings.warn(
                "fmm: a class coefficient exceeds 25 in absolute value; the "
                "outcome is (quasi-)separated within a class and the "
                "estimate may not exist.",
                ConvergenceWarning,
                stacklevel=3,
            )
