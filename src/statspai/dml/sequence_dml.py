"""Debiased machine learning for sequences of treatments (``sp.dml_sequence``).

For a treatment given in periods ``1..K``, the mean outcome had everyone
followed the sequence ``d = (d_1, ..., d_K)`` is identified when each
period's treatment is as good as random given the covariates observed up to
that period and the treatments before it. Its efficient influence function is

    Q_1 + sum_t  prod_{s <= t} 1{D_s = d_s} / p_s(H_s) (Q_{t+1} - Q_t)

with ``H_t`` the covariates observed by period ``t``, ``p_s`` the probability
of ``d_s`` among units that followed the sequence before ``s``,
``Q_{K+1} = Y`` and ``Q_t = E[Q_{t+1} | D_1..D_t = d, H_t]``. The average of
the uncentred score, with cross-fitted nuisances, is the estimator of
[@bodory2022evaluating] (R ``causalweight::dyntreatDML``), here for any
number of periods and any discrete treatment.

``sp.dynamic_dml`` estimates blip functions of a (possibly continuous)
treatment under a linear structural model; this function contrasts whole
sequences and imposes no model on how the effects combine.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._input_validation import check_columns, weight_rule
from ..core._covariates import expand_covariate_list
from ..core.results import CausalResult
from ..exceptions import (
    AssumptionWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)

__all__ = ["dml_sequence"]

_FN = "dml_sequence"


class _Nuisances:
    """Cross-fitted ``p_t`` and ``Q_t`` of one sequence."""

    def __init__(
        self,
        y: np.ndarray,
        D: np.ndarray,
        H: List[np.ndarray],
        w: np.ndarray,
        folds: Optional[np.ndarray],
        outcome_learner: Any,
        treat_learner: Any,
        nested_learner: Any,
        nested_folds: int,
        seed: int,
    ) -> None:
        self.y, self.D, self.H, self.w = y, D, H, w
        self.outcome_learner = outcome_learner
        self.treat_learner, self.nested_learner = treat_learner, nested_learner
        self.nested_folds, self.seed = nested_folds, seed
        rows = np.arange(len(y))
        self.splits = (
            [(rows, rows)]
            if folds is None
            else [
                (np.flatnonzero(folds != k), np.flatnonzero(folds == k))
                for k in np.unique(folds)
            ]
        )

    def _regress(
        self, X: np.ndarray, r: np.ndarray, rows: np.ndarray, learner: Any
    ) -> Any:
        from ..mediation import _med_core as mc
        from ..mediation import _nuisance as nu

        if learner is None:
            Z = nu.cons(X)
            mc.check_rank(Z[rows], "outcome model", _FN)
            b = mc.wls(Z[rows], r, self.w[rows])
            return lambda at: Z[at] @ b
        mod = nu.fit_learner(learner, X[rows], r, self.w[rows], _FN)
        binary = learner is self.outcome_learner and nu.is_classifier_like(learner)
        return lambda at: nu.predict_learner(mod, X[at], binary)

    def _probability(self, X: np.ndarray, v: np.ndarray, rows: np.ndarray) -> Any:
        from ..mediation import _med_core as mc
        from ..mediation import _nuisance as nu

        if self.treat_learner is None:
            Z = nu.cons(X)
            b = mc.logit_fit(Z[rows], v[rows], self.w[rows], _FN)
            return lambda at: mc.expit(Z[at] @ b)
        mod = nu.fit_learner(self.treat_learner, X[rows], v[rows], self.w[rows], _FN)
        return lambda at: nu.predict_learner(mod, X[at], True)

    def scores(self, seq: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``Q_1..Q_K`` (rows x K), cumulative propensities, followed so far."""
        n, K = len(self.y), len(seq)
        on = np.ones((n, K + 1), dtype=bool)
        for t in range(K):
            on[:, t + 1] = on[:, t] & (self.D[:, t] == seq[t])
        Q, P = np.empty((n, K)), np.empty((n, K))
        rng = np.random.default_rng(self.seed)
        learned = self.outcome_learner is not None
        for tr, te in self.splits:
            for t in range(K):
                rows = tr[on[tr, t]]
                v = on[:, t + 1].astype(float)
                if len(np.unique(v[rows])) < 2:
                    raise IdentificationFailure(
                        f"{_FN}: in period {t + 1} every unit that followed "
                        f"the sequence {tuple(seq)} so far has the same "
                        "treatment.",
                        recovery_hint="Pick sequences that occur in the data, or "
                        "use fewer folds.",
                        diagnostics={"sequence": list(seq), "period": t + 1},
                    )
                P[te, t] = self._probability(self.H[t], v, rows)(te)
            inner = np.arange(len(tr)) % max(self.nested_folds, 1)
            rng.shuffle(inner)
            resp = np.full(n, np.nan)
            resp[tr] = self.y[tr]
            for t in reversed(range(K)):
                rows = tr[on[tr, t + 1]]
                learner = self.outcome_learner if t == K - 1 else self.nested_learner
                if len(rows) < self.H[t].shape[1] + 2 and not learned:
                    raise DataInsufficient(
                        f"{_FN}: only {len(rows)} units follow {tuple(seq)} "
                        f"through period {t + 1}.",
                        recovery_hint="Use fewer covariates or shorter sequences.",
                    )
                f = self._regress(self.H[t], resp[rows], rows, learner)
                Q[te, t] = f(te)
                if t == 0:
                    break
                # the response of the period before, at the training rows that
                # followed the sequence until then
                need = tr[on[tr, t]]
                nxt = np.full(n, np.nan)
                if learned and self.nested_folds > 1:
                    part = np.full(n, -1)
                    part[tr] = inner
                    for k in range(self.nested_folds):
                        fit_on = rows[part[rows] != k]
                        hit = need[part[need] == k]
                        g = self._regress(self.H[t], resp[fit_on], fit_on, learner)
                        nxt[hit] = g(hit)
                else:
                    nxt[need] = f(need)
                resp = nxt
        return Q, np.cumprod(P, axis=1), on[:, 1:]


def _period_lists(covariates: Any, K: int, data: pd.DataFrame) -> List[List[str]]:
    """``covariates`` as one list per period."""
    if covariates is None:
        raise MethodIncompatibility(
            f"{_FN}: covariates are required.",
            recovery_hint="Pass one list of columns per period: " "[['x0'], ['x1']].",
        )
    items = list(covariates)
    if all(isinstance(c, str) for c in items):
        items = [items] + [[] for _ in range(K - 1)]
    out = [[c] if isinstance(c, str) else list(c or []) for c in items]
    if len(out) != K:
        raise MethodIncompatibility(
            f"{_FN}: {len(out)} covariate lists for {K} treatment periods.",
            recovery_hint="Give one list per period (the variables first "
            "observed in that period); an empty list is allowed.",
        )
    if not out[0]:
        raise MethodIncompatibility(
            f"{_FN}: the first period needs at least one covariate.",
            recovery_hint="Put the baseline covariates in the first list.",
        )
    flat = [c for b in out for c in b]
    if len(set(flat)) != len(flat):
        raise MethodIncompatibility(
            f"{_FN}: a covariate appears in two periods.",
            recovery_hint="List each variable in the period it is first "
            "observed; later periods condition on it automatically.",
        )
    return out


@weight_rule("dml_sequence", rows=("fold_indices",))
def dml_sequence(
    data: pd.DataFrame,
    y: str,
    treats: Sequence[str],
    covariates: Sequence[Any],
    sequences: Optional[Sequence[Sequence[float]]] = None,
    outcome_learner: Any = None,
    treat_learner: Any = None,
    nested_learner: Any = None,
    n_folds: Optional[int] = None,
    fold_indices: Any = None,
    nested_folds: int = 2,
    normalize: bool = True,
    trim: float = 0.01,
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    seed: int = 42,
) -> CausalResult:
    """Mean outcomes and effects of treatment sequences, doubly robust.

    Treatment in several periods, confounders that earlier treatment may
    have moved: the estimator of R ``causalweight::dyntreatDML``, for any
    number of periods.

    Parameters
    ----------
    data : pd.DataFrame
        One row per unit (wide format).
    y : str
        Outcome, measured after the last treatment.
    treats : sequence of str
        Treatment columns in time order. Values are discrete; they need not
        be 0/1.
    covariates : sequence of list of str
        One list per period: the confounders first observed in that period,
        before its treatment. Later periods condition on all earlier lists.
        A flat list is read as baseline covariates.
    sequences : sequence of tuples, optional
        The treatment sequences to compare; the last one is the reference.
        Default: always treated ``(1, ..., 1)`` against never ``(0, ..., 0)``.
    outcome_learner : scikit-learn estimator, optional
        Learner of the outcome among units that followed the sequence.
        Default: least squares.
    treat_learner : scikit-learn classifier, optional
        Learner of each period's treatment. Default: logit.
    nested_learner : scikit-learn regressor, optional
        Learner of the earlier-period regressions, whose response is the
        prediction of the period after. Default: ``outcome_learner``;
        required when that is a classifier.
    n_folds : int, optional
        Cross-fitting folds: 5 with a learner, 1 without, by default.
    fold_indices : array-like of int, optional
        Fold of every row of ``data``.
    nested_folds : int, default 2
        With a learner, the response of an earlier-period regression is
        predicted out of fold inside the training rows.
    normalize : bool, default True
        Divide the weights of each period by their mean
        (``normalized = TRUE`` in ``dyntreatDML``).
    trim : float, default 0.01
        Drop units whose estimated probability of following one of the
        sequences is below this value; 0 keeps everyone.
    weights : str, optional
        Sampling-weight column.
    cluster : str, optional
        Cluster column for the standard errors and the folds.
    alpha : float, default 0.05
    seed : int, default 42

    Returns
    -------
    CausalResult
        ``estimate`` is the first sequence against the reference. ``detail``
        lists the mean outcome of every sequence and every contrast with the
        reference; ``model_info['vcov']`` is their covariance.

    Notes
    -----
    Each mean is consistent when, in every period, either the treatment
    model or the outcome regression is right. Truth, coverage and double
    robustness are checked in ``tests/test_dml_sequence.py``; the comparison
    with ``dyntreatDML`` on the same rows is
    ``tests/reference_parity/test_dml_sequence_parity.py``.

    References
    ----------
    [@bodory2022evaluating]

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 3000
    >>> x0 = rng.normal(size=n)
    >>> d1 = (0.5 * x0 + rng.logistic(size=n) > 0).astype(int)
    >>> x1 = 0.4 * x0 + 0.5 * d1 + rng.normal(size=n)
    >>> d2 = (0.5 * x1 + rng.logistic(size=n) > 0).astype(int)
    >>> y = d1 + d2 + x0 + x1 + rng.normal(size=n)
    >>> df = pd.DataFrame(dict(y=y, d1=d1, d2=d2, x0=x0, x1=x1))
    >>> r = sp.dml_sequence(df, "y", ["d1", "d2"], [["x0"], ["x1"]])
    >>> bool(abs(r.estimate - 2.5) < 0.3)
    True
    """
    from ..core._validate import treatment_as_float
    from ..mediation import _med_core as mc
    from ..mediation import _nuisance as nu

    treats = [treats] if isinstance(treats, str) else list(treats)
    K = len(treats)
    if K < 1 or len(set(treats)) != K:
        raise MethodIncompatibility(
            f"{_FN}: treats must list distinct treatment columns in time order."
        )
    blocks = _period_lists(covariates, K, data)
    for t, names in enumerate(blocks):
        if names:
            data, blocks[t], _ = expand_covariate_list(data, names, function=_FN)
    flat = [c for b in blocks for c in b]
    check_columns(
        data,
        {
            "y": y,
            "treats": treats,
            "covariates": flat,
            "weights": weights,
            "cluster": cluster,
        },
        function=f"sp.{_FN}",
    )
    roles = [y] + treats + flat
    twice = sorted({c for c in roles if roles.count(c) > 1})
    if twice:
        raise MethodIncompatibility(
            f"{_FN}: {twice} is used in more than one role.",
            recovery_hint="Earlier treatments are conditioned on by "
            "construction; do not list them among the covariates.",
        )
    cols = roles + [c for c in (weights, cluster) if c and c not in roles]
    keep = data[cols].notna().all(axis=1).to_numpy()
    used = data.loc[keep, cols]
    D = np.column_stack(
        [treatment_as_float(used[t], function=f"sp.{_FN}") for t in treats]
    )
    seqs = _sequences(sequences, K, D)
    try:
        X = [used[b].to_numpy(dtype=float).reshape(len(used), -1) for b in blocks]
        yv = used[y].to_numpy(dtype=float)
        w = used[weights].to_numpy(dtype=float) if weights else np.ones(len(used))
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"{_FN}: the outcome, covariates and weights must be numeric.",
            recovery_hint="Encode text columns as indicators.",
        ) from exc
    if not np.isfinite(w).all() or (w < 0).any() or not (w > 0).any():
        raise MethodIncompatibility(f"{_FN}: weights must be finite and non-negative.")
    w = w / w.mean()
    H = [np.column_stack(X[: t + 1]) for t in range(K)]
    cl = pd.factorize(used[cluster])[0] if cluster else None
    learned = outcome_learner is not None or treat_learner is not None
    nested_learner = nu.nested_default(outcome_learner, nested_learner, _FN)
    md = mc.MedData(
        y=yv,
        # folds are drawn within the two groups of the first period
        d=(D[:, 0] == seqs[0][0]).astype(float),
        C=H[0],
        M=H[0][:, :0],
        L=H[0][:, :0],
        w=w,
        c_names=[],
        m_names=[],
        l_names=[],
        blocks=[],
        cluster=cl,
        index=np.flatnonzero(keep),
    )
    folds = nu.resolve_folds(md, len(data), n_folds, fold_indices, learned, seed, _FN)
    fit = _Nuisances(
        yv,
        D,
        H,
        w,
        folds,
        outcome_learner,
        treat_learner,
        nested_learner,
        int(nested_folds),
        seed,
    )
    parts = [fit.scores(s) for s in seqs]
    ok = np.ones(len(yv), dtype=bool)
    for _, P, _ in parts:
        ok &= P[:, -1] >= max(trim, 1e-12)
    n_trim = int((~ok).sum())
    if n_trim:
        warnings.warn(
            AssumptionWarning(
                f"{_FN}: dropped {n_trim} of {len(ok)} units whose estimated "
                f"probability of following a sequence is below {trim:g}; the "
                "estimates describe the remaining units.",
                recovery_hint="Report the share dropped, or compare sequences "
                "that more units could follow.",
                diagnostics={"n_trimmed": n_trim, "trim": trim},
            ),
            stacklevel=2,
        )
        if ok.sum() < 10:
            raise IdentificationFailure(
                f"{_FN}: fewer than 10 units are left after trimming."
            )
    wk = w[ok] / w[ok].mean()
    means, phis, followers = [], [], []
    for Q, P, on in parts:
        nxt = np.column_stack([Q[:, 1:], yv])
        score = Q[:, 0].copy()
        for t in range(K):
            r = np.where(on[:, t], 1.0 / P[:, t], 0.0)[ok]
            if normalize:
                r = r / mc.wmean(r, wk)
            score[ok] += r * np.where(on[:, t], nxt[:, t] - Q[:, t], 0.0)[ok]
        level = mc.wmean(score[ok], wk)
        means.append(level)
        phis.append((score[ok] - level) * wk)
        followers.append(int(on[ok, -1].sum()))
    J = len(seqs)
    phi = np.column_stack(phis + [phis[j] - phis[-1] for j in range(J - 1)])
    est = np.array(means + [means[j] - means[-1] for j in range(J - 1)])
    labels = ["(" + ", ".join(f"{v:g}" for v in s) + ")" for s in seqs]
    names = [f"E[Y{s}]" for s in labels] + [f"{s} vs {labels[-1]}" for s in labels[:-1]]
    cov = mc.influence_cov(phi, None if cl is None else pd.factorize(cl[ok])[0])
    detail = mc.effect_table(names, est, alpha, cov=cov)
    info: Dict[str, Any] = {
        "sequences": [tuple(s) for s in seqs],
        "followers": dict(zip(labels, followers)),
        "treats": treats,
        "covariates": blocks,
        "n_folds": 1 if folds is None else int(len(np.unique(folds))),
        "n_trimmed": n_trim,
        "trim": trim,
        "normalize": bool(normalize),
        "vcov": pd.DataFrame(cov, index=names, columns=names),
        "influence_functions": pd.DataFrame(phi, index=used.index[ok], columns=names),
        "propensities": {
            s: pd.DataFrame(p[1], index=used.index, columns=treats)
            for s, p in zip(labels, parts)
        },
    }
    result = mc.make_result(
        detail,
        names[J],
        method="Debiased machine learning for treatment sequences",
        estimand=f"E[Y{labels[0]} - Y{labels[-1]}]",
        alpha=alpha,
        n_obs=int(ok.sum()),
        model_info=info,
        citation_key="dml_sequence",
    )
    return mc.provenance(
        result,
        data,
        _FN,
        {
            "y": y,
            "treats": treats,
            "covariates": blocks,
            "sequences": info["sequences"],
            "n_folds": info["n_folds"],
            "normalize": bool(normalize),
            "trim": trim,
            "weights": weights,
            "cluster": cluster,
            "alpha": alpha,
            "seed": seed,
        },
    )


def _sequences(
    sequences: Optional[Sequence[Sequence[float]]], K: int, D: np.ndarray
) -> List[Tuple[float, ...]]:
    if sequences is None:
        sequences = [(1.0,) * K, (0.0,) * K]
    out: List[Tuple[float, ...]] = []
    for s in sequences:
        s = tuple(float(v) for v in np.atleast_1d(np.asarray(s, dtype=float)))
        if len(s) != K:
            raise MethodIncompatibility(
                f"{_FN}: sequence {s} has {len(s)} entries for {K} periods.",
                recovery_hint="Give one treatment value per period.",
            )
        for t, v in enumerate(s):
            if not (D[:, t] == v).any():
                raise IdentificationFailure(
                    f"{_FN}: value {v:g} does not occur in period {t + 1}.",
                    recovery_hint="Use values that the treatment columns take.",
                    diagnostics={"values": np.unique(D[:, t])[:10].tolist()},
                )
        out.append(s)
    if len(out) < 2 or len(set(out)) != len(out):
        raise MethodIncompatibility(
            f"{_FN}: give at least two different sequences.",
            recovery_hint="The last one is the reference, e.g. [(1, 1), (0, 0)].",
        )
    return out


CausalResult._CITATIONS["dml_sequence"] = (
    "@article{bodory2022evaluating,\n"
    "  title={Evaluating (weighted) dynamic treatment effects by double "
    "machine learning},\n"
    "  author={Bodory, Hugo and Huber, Martin and Laff{\\'e}rs, "
    "Luk{\\'a}{\\v{s}}},\n"
    "  journal={The Econometrics Journal},\n"
    "  volume={25},\n"
    "  number={3},\n"
    "  pages={628--648},\n"
    "  year={2022},\n"
    "  doi={10.1093/ectj/utac018}\n"
    "}"
)
