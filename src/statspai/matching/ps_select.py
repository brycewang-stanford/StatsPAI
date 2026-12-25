"""The propensity-score specification and blocking rules of Imbens and Rubin.

:func:`ps_select` chooses the terms of a logistic propensity score by the
stepwise likelihood-ratio procedure of Imbens and Rubin (2015, ch. 13):
start from covariates that are always included, add linear terms one at a
time while the best likelihood-ratio statistic exceeds ``c_lin``, then add
squares and products of the selected covariates while the best statistic
exceeds ``c_qua`` [@imbens2015causal].

:func:`ps_blocks` subclassifies the sample on the linearized propensity
score by the same authors' rule: a block is split at its median while the
treated and control means of the linearized score differ by a
t-statistic above ``t_max`` and both halves keep enough treated units,
controls and units in all [@imbens2015causal].
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._input_validation import require_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    StatsPAIWarning,
)
from ._binary_fit import fit_binary_index

__all__ = ["ps_select", "PSSelectResult", "ps_blocks", "PSBlocksResult"]


@dataclass
class PSSelectResult(ResultProtocolMixin):
    """Result of :func:`ps_select`.

    Attributes
    ----------
    linear_terms : list of str
        The basic covariates followed by the linear terms selected, in the
        order they entered.
    quadratic_terms : list of str
        Second-order terms selected, in the order they entered: ``a_sq`` is
        the square of ``a`` and ``a_x_b`` the product of ``a`` and ``b``.
    terms : list of str
        ``linear_terms + quadratic_terms``.
    path : pandas.DataFrame
        One row per step: ``stage`` (``'linear'`` or ``'quadratic'``), the
        best candidate ``term``, its likelihood-ratio statistic ``lr``,
        the ``threshold`` and whether it ``entered``. The last row of a
        stage is the candidate that failed the threshold, if any.
    design : pandas.DataFrame
        The treatment and every selected term, for the rows used.
    pscore, lin_pscore : pandas.Series
        Fitted propensity score and its log-odds, indexed like ``data``.
    loglik : float
        Log-likelihood of the final model.
    model : EconometricResults
        The final logit, ``sp.logit(y=treat, x=terms, data=design,
        perfect_prediction="keep")``: every row and every term is in it.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.datasets.nsw_dw(simulated=False)
    >>> sel = sp.ps_select(df, "treat", basic=["re75"],
    ...                    candidates=["age", "black", "married"],
    ...                    quadratic=False)
    >>> sel.linear_terms[0]
    're75'
    >>> bool(sel.path["lr"].iloc[0] > 1)
    True
    """

    linear_terms: List[str]
    quadratic_terms: List[str]
    terms: List[str]
    path: pd.DataFrame
    design: pd.DataFrame
    pscore: pd.Series
    lin_pscore: pd.Series
    loglik: float
    model: Any
    model_info: Dict[str, Any] = field(default_factory=dict)

    _citation_keys = ("imbens2015causal",)

    def summary(self) -> str:
        lines = [
            "Propensity-score specification (Imbens-Rubin stepwise)",
            "-" * 56,
            f"Basic covariates : {', '.join(self.model_info['basic']) or '(none)'}",
            f"Linear terms     : {', '.join(self.linear_terms) or '(none)'}",
            f"Second-order     : {', '.join(self.quadratic_terms) or '(none)'}",
            f"Log-likelihood   : {self.loglik:.4f}",
            f"Observations     : {len(self.design)}",
            "",
            self.path.to_string(index=False),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _loglik(X: np.ndarray, t: np.ndarray) -> float:
    return float(fit_binary_index(X, t, "logit")["loglik"])


def _forward(
    columns: Dict[str, np.ndarray],
    t: np.ndarray,
    current: List[str],
    candidates: List[str],
    threshold: float,
    stage: str,
    path: List[Dict[str, Any]],
) -> List[str]:
    """Add the candidate with the largest LR statistic while it exceeds
    ``threshold``."""
    current = list(current)
    candidates = list(candidates)
    n = len(t)

    def design(names: Sequence[str]) -> np.ndarray:
        if not names:
            return np.zeros((n, 0))
        return np.column_stack([columns[c] for c in names])

    base = _loglik(design(current), t)
    while candidates:
        # The fits of the candidates only rank them; warnings about their
        # fits (scores of 0 or 1 in a sample with poor overlap) would repeat
        # once per candidate. The final model is refitted with warnings on.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lr = [2.0 * (_loglik(design(current + [c]), t) - base) for c in candidates]
        failed = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
        if failed:
            warnings.warn(
                f"ps_select: {len(failed)} candidate fit(s) of the {stage} "
                "stage did not converge; their likelihood-ratio statistics "
                "are not maximum-likelihood ones.",
                ConvergenceWarning,
                stacklevel=3,
            )
        for w in caught:
            if not issubclass(w.category, StatsPAIWarning):
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        best = int(np.argmax(lr))
        entered = bool(lr[best] > threshold)
        path.append(
            {
                "stage": stage,
                "step": len(path) + 1,
                "term": candidates[best],
                "lr": float(lr[best]),
                "threshold": float(threshold),
                "entered": entered,
            }
        )
        if not entered:
            break
        current.append(candidates.pop(best))
        base = _loglik(design(current), t)
    return current


def ps_select(
    data: pd.DataFrame,
    treat: str,
    basic: Optional[Sequence[str]] = None,
    candidates: Optional[Sequence[str]] = None,
    *,
    c_lin: float = 1.0,
    c_qua: float = 2.71,
    quadratic: bool = True,
) -> PSSelectResult:
    """Choose a logistic propensity score by stepwise likelihood ratios.

    The procedure of Imbens and Rubin (2015, ch. 13). The ``basic``
    covariates are always in the model. Among the ``candidates`` not yet
    in, the one whose addition raises the log-likelihood most enters if
    its likelihood-ratio statistic ``2 (ll_new - ll_old)`` exceeds
    ``c_lin``; this repeats until no candidate passes. Then the
    second-order terms of the covariates now in the model (squares of
    those with more than two distinct values, and products of every pair,
    except products that are constant) are added the same way with
    threshold ``c_qua``.

    Parameters
    ----------
    data : DataFrame
    treat : str
        0/1 treatment indicator.
    basic : list of str, optional
        Covariates always included.
    candidates : list of str, optional
        Covariates that may enter linearly.
    c_lin, c_qua : float, default 1.0 and 2.71
        Thresholds of the linear and the second-order stage.
    quadratic : bool, default True
        Run the second-order stage.

    Returns
    -------
    PSSelectResult

    Notes
    -----
    Each step refits the logit once per remaining candidate, so the search
    takes seconds to a minute on a few thousand rows with dozens of
    second-order candidates.

    Every fit uses the same rows: those with no missing value in
    ``treat``, ``basic`` and ``candidates``. A candidate that is a linear
    combination of terms already in the model has a likelihood-ratio
    statistic of zero and does not enter. Ties are broken by the order of
    ``candidates`` (for the second-order stage: squares in the order of
    the linear terms, then products in the order of the pairs).

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.datasets.nsw_dw(simulated=False)
    >>> sel = sp.ps_select(df, "treat", basic=["re75"],
    ...                    candidates=["education", "black", "married"],
    ...                    quadratic=False)
    >>> sel.linear_terms
    ['re75', 'married', 'black']
    >>> sel.path[["term", "entered"]].values.tolist()
    [['married', True], ['black', True], ['education', False]]

    References
    ----------
    [@imbens2015causal]
    """
    basic = [basic] if isinstance(basic, str) else list(basic or [])
    candidates = [candidates] if isinstance(candidates, str) else list(candidates or [])
    if not basic and not candidates:
        raise MethodIncompatibility(
            "ps_select: give basic= or candidates=.",
            recovery_hint="For instance candidates=['age', 'education'].",
        )
    overlap = set(basic) & set(candidates)
    if (
        overlap
        or len(set(basic)) < len(basic)
        or len(set(candidates)) < len(candidates)
    ):
        raise MethodIncompatibility(
            "ps_select: a covariate is listed twice "
            f"({sorted(overlap) or 'within one list'}).",
            recovery_hint="List each covariate once, in basic or in candidates.",
        )
    if not c_lin >= 0 or not c_qua >= 0:
        raise MethodIncompatibility(
            "ps_select: c_lin and c_qua must be non-negative.",
            recovery_hint="Use the defaults c_lin=1, c_qua=2.71.",
        )
    require_columns(data, [treat] + basic + candidates, function="sp.ps_select")
    frame = data[[treat] + basic + candidates].dropna()
    t = pd.to_numeric(frame[treat], errors="coerce").to_numpy(dtype=float)
    if not np.isin(t, (0.0, 1.0)).all():
        raise MethodIncompatibility(
            "ps_select: treat must be coded 0/1.",
            recovery_hint="Recode the treatment to a 0/1 indicator.",
        )
    if t.min() == t.max():
        raise DataInsufficient(
            "ps_select: need both treated and control units.",
            recovery_hint="Check the treatment column and the missing values.",
        )
    columns: Dict[str, np.ndarray] = {}
    for c in basic + candidates:
        try:
            columns[c] = frame[c].to_numpy(dtype=float)
        except (TypeError, ValueError):
            raise MethodIncompatibility(
                f"ps_select: covariate {c!r} is not numeric.",
                recovery_hint="Code it as dummies first.",
            ) from None

    path: List[Dict[str, Any]] = []
    linear = _forward(columns, t, basic, candidates, c_lin, "linear", path)
    chosen = list(linear)
    if quadratic and linear:
        second: List[str] = []
        for a in linear:
            if np.unique(columns[a]).size > 2:
                name = f"{a}_sq"
                columns[name] = columns[a] ** 2
                second.append(name)
        for a, b in combinations(linear, 2):
            prod = columns[a] * columns[b]
            if np.ptp(prod) > 0:
                name = f"{a}_x_{b}"
                columns[name] = prod
                second.append(name)
        clash = [s for s in second if s in frame.columns]
        if clash:
            raise MethodIncompatibility(
                f"ps_select: data already has columns named {clash}, the names "
                "of generated second-order terms.",
                recovery_hint="Rename those columns.",
            )
        chosen = _forward(columns, t, linear, second, c_qua, "quadratic", path)

    design = pd.DataFrame({treat: t}, index=frame.index)
    for c in chosen:
        design[c] = columns[c]
    from ..regression.logit_probit import logit

    # "keep": the score covers every row and every chosen term, so the model
    # behind it must too.
    model = (
        logit(data=design, y=treat, x=chosen, perfect_prediction="keep")
        if chosen
        else None
    )
    fit = fit_binary_index(
        (
            np.column_stack([columns[c] for c in chosen])
            if chosen
            else np.zeros((len(t), 0))
        ),
        t,
        "logit",
    )
    X1 = np.column_stack([np.ones(len(t))] + [columns[c] for c in chosen])
    index = X1 @ np.asarray(fit["beta"], dtype=float)
    pscore = pd.Series(1.0 / (1.0 + np.exp(-index)), index=frame.index, name="pscore")
    lin = pd.Series(index, index=frame.index, name="lin_pscore")
    return PSSelectResult(
        linear_terms=list(linear),
        quadratic_terms=[c for c in chosen if c not in linear],
        terms=list(chosen),
        path=pd.DataFrame(
            path, columns=["stage", "step", "term", "lr", "threshold", "entered"]
        ),
        design=design,
        pscore=pscore,
        lin_pscore=lin,
        loglik=float(fit["loglik"]),
        model=model,
        model_info={
            "basic": basic,
            "candidates": candidates,
            "c_lin": float(c_lin),
            "c_qua": float(c_qua),
            "n_obs": int(len(t)),
        },
    )


# ----------------------------------------------------------------------
# Blocking on the linearized propensity score
# ----------------------------------------------------------------------


@dataclass
class PSBlocksResult(ResultProtocolMixin):
    """Result of :func:`ps_blocks`.

    Attributes
    ----------
    blocks : pandas.Series
        Block of every row with a score, ``0, 1, ...`` in increasing order
        of the score.
    table : pandas.DataFrame
        One row per block: ``n_treated``, ``n_control``, the range of the
        (linearized) score and the ``t_stat`` of its treated-control
        difference within the block.
    n_blocks : int

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=600)
    >>> d = rng.binomial(1, 1 / (1 + np.exp(-x)))
    >>> df = pd.DataFrame({"d": d, "ps": 1 / (1 + np.exp(-x))})
    >>> res = sp.ps_blocks(df, "d", "ps")
    >>> int(res.table["n_treated"].sum()) == int(d.sum())
    True
    """

    blocks: pd.Series
    table: pd.DataFrame
    n_blocks: int
    model_info: Dict[str, Any] = field(default_factory=dict)

    _citation_keys = ("imbens2015causal",)

    def summary(self) -> str:
        info = self.model_info
        return "\n".join(
            [
                "Propensity-score blocks (Imbens-Rubin splitting rule)",
                "-" * 52,
                f"Blocks : {self.n_blocks}   (t_max = {info['t_max']}, "
                f"min treated / control / units = {info['n_min_treated']} / "
                f"{info['n_min_control']} / {info['n_min']})",
                "",
                self.table.to_string(),
            ]
        )

    def __repr__(self) -> str:
        return self.summary()


def _t_stat(a: np.ndarray, b: np.ndarray, pooled: bool = False) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    if pooled:
        s2 = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (
            len(a) + len(b) - 2
        )
        se = np.sqrt(s2 * (1.0 / len(a) + 1.0 / len(b)))
    else:
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    if not se > 0:
        return float("nan")
    return float((a.mean() - b.mean()) / se)


def _snap_ties(v: np.ndarray, rtol: float = 1e-12) -> np.ndarray:
    """Give scores that agree to ``rtol`` one common value.

    Units with the same covariates have the same score in exact
    arithmetic, but a BLAS may sum the rows of ``X @ b`` in different
    orders and leave them an ulp apart. The median split puts a tie on
    the upper side, so an ulp would move a unit between blocks on one
    platform and not on another.
    """
    v = np.asarray(v, dtype=float).copy()
    order = np.argsort(v, kind="stable")
    sv = v[order]
    for i in range(1, sv.size):
        if sv[i] - sv[i - 1] <= rtol * max(1.0, abs(sv[i])):
            sv[i] = sv[i - 1]
    v[order] = sv
    return v


def ps_blocks(
    data: pd.DataFrame,
    treat: str,
    ps: Union[str, Sequence[float], np.ndarray, pd.Series, PSSelectResult],
    *,
    t_max: float = 1.96,
    n_min_treated: int = 3,
    n_min_control: int = 3,
    n_min: Optional[int] = None,
    linearize: bool = True,
    pooled: bool = False,
) -> PSBlocksResult:
    """Subclassify on the propensity score by the Imbens-Rubin rule.

    Starting from one block, a block is split at the median of the
    linearized propensity score ``log(e / (1 - e))`` (units below the
    median go to the lower half) when both of the following hold
    [@imbens2015causal]:

    * the t-statistic of the difference between the treated and the
      control mean of the linearized score in the block,
      ``(m_1 - m_0) / sqrt(s_1^2 / N_1 + s_0^2 / N_0)``, exceeds ``t_max``
      in absolute value;
    * each half keeps at least ``n_min_treated`` treated units,
      ``n_min_control`` controls and ``n_min`` units.

    Splitting continues within the new blocks until no block qualifies.

    Parameters
    ----------
    data : DataFrame
    treat : str
        0/1 treatment indicator.
    ps : str, array-like or PSSelectResult
        The propensity score: a column of ``data``, one value per row, or
        the result of :func:`statspai.ps_select` (its fitted score).
    t_max : float, default 1.96
    n_min_treated, n_min_control : int, default 3
    n_min : int, optional
        Least number of units in a new block. Imbens and Rubin use
        ``K + 2`` with ``K`` the number of covariates of the regression
        run within blocks; this is the default when ``ps`` is a
        :class:`PSSelectResult` (``K`` its number of terms), and
        ``n_min_treated + n_min_control`` otherwise.
    linearize : bool, default True
        Block on the log-odds of the score. ``False`` uses the score as
        given (which then need not lie in (0, 1)).
    pooled : bool, default False
        Use the pooled-variance two-sample t-statistic,
        ``(m_1 - m_0) / sqrt(s_p^2 (1 / N_1 + 1 / N_0))``, in place of the
        unequal-variance one above. With ``n_min_treated=1`` and
        ``n_min_control=1`` this gives the blocks of Stata's ``psreg ...,
        ate`` (SSC), which tests with the pooled variance and sets no
        three-unit minimum.

    Returns
    -------
    PSBlocksResult

    Notes
    -----
    [@imbens2015matching, section 5.3] states the size rule with strict
    inequalities: a block is split only if each half keeps more than 3 treated
    units, more than 3 controls and more than ``K + 2`` units. Pass
    ``n_min_treated=4, n_min_control=4, n_min=K + 3`` for that version.

    The blocks can be handed to a blocking estimator, for instance
    ``sp.difference_in_means(df, y, treat, blocks=...)`` after adding
    ``res.blocks`` as a column. Rows without a score get no block.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=600)
    >>> d = rng.binomial(1, 1 / (1 + np.exp(-x)))
    >>> df = pd.DataFrame({"d": d, "ps": 1 / (1 + np.exp(-x))})
    >>> res = sp.ps_blocks(df, "d", "ps")
    >>> res.n_blocks > 1
    True
    >>> bool((res.table[["n_treated", "n_control"]] >= 3).all().all())
    True

    References
    ----------
    [@imbens2015causal]; [@imbens2015matching]
    """
    require_columns(data, [treat], function="sp.ps_blocks")
    if isinstance(ps, PSSelectResult):
        score = ps.pscore.reindex(data.index)
        if n_min is None:
            n_min = len(ps.terms) + 2
    elif isinstance(ps, str):
        require_columns(data, [ps], function="sp.ps_blocks")
        score = pd.to_numeric(data[ps], errors="coerce")
    else:
        arr = np.asarray(ps, dtype=float)
        if arr.shape != (len(data),):
            raise MethodIncompatibility(
                f"ps_blocks: ps has {arr.size} values for {len(data)} rows.",
                recovery_hint="Pass one score per row, or a column name.",
            )
        score = pd.Series(arr, index=data.index)
    if n_min is None:
        n_min = int(n_min_treated) + int(n_min_control)
    if not t_max >= 0:
        raise MethodIncompatibility(
            "ps_blocks: t_max must be non-negative.",
            recovery_hint="Use t_max=1.96.",
        )
    if min(int(n_min_treated), int(n_min_control)) < 1 or int(n_min) < 2:
        raise MethodIncompatibility(
            "ps_blocks: each block needs at least one treated unit and one "
            "control (n_min_treated, n_min_control >= 1, n_min >= 2).",
            recovery_hint="Use the defaults of 3 treated and 3 controls.",
        )
    d = pd.to_numeric(data[treat], errors="coerce")
    ok = score.notna().to_numpy() & d.notna().to_numpy()
    s = score.to_numpy(dtype=float)[ok]
    w = d.to_numpy(dtype=float)[ok]
    if not np.isin(w, (0.0, 1.0)).all():
        raise MethodIncompatibility(
            "ps_blocks: treat must be coded 0/1.",
            recovery_hint="Recode the treatment to a 0/1 indicator.",
        )
    if linearize:
        if np.any((s <= 0) | (s >= 1)):
            raise MethodIncompatibility(
                "ps_blocks: a propensity score outside (0, 1) has no " "log-odds.",
                recovery_hint="Trim the sample (sp.trimming), or pass "
                "linearize=False with a score on another scale.",
            )
        lps = np.log(s / (1.0 - s))
    else:
        if not np.all(np.isfinite(s)):
            raise MethodIncompatibility(
                "ps_blocks: the score has non-finite values.",
                recovery_hint="Drop those rows.",
            )
        lps = s
    if (w == 1).sum() < n_min_treated or (w == 0).sum() < n_min_control:
        raise DataInsufficient(
            "ps_blocks: fewer treated units or controls than one block needs.",
            recovery_hint="Lower n_min_treated / n_min_control.",
        )

    lps = _snap_ties(lps)
    todo, done = [np.arange(len(lps))], []
    while todo:
        idx = todo.pop()
        tstat = _t_stat(lps[idx][w[idx] == 1], lps[idx][w[idx] == 0], bool(pooled))
        med = np.median(lps[idx])
        halves = (idx[lps[idx] < med], idx[lps[idx] >= med])
        big = all(
            (w[h] == 1).sum() >= n_min_treated
            and (w[h] == 0).sum() >= n_min_control
            and len(h) >= n_min
            for h in halves
        )
        if abs(tstat) > t_max and big:
            todo.extend(halves)
        else:
            done.append(idx)
    done.sort(key=lambda h: lps[h].min())
    labels = np.empty(len(lps), dtype=np.int64)
    rows = []
    for j, h in enumerate(done):
        labels[h] = j
        rows.append(
            {
                "n_treated": int((w[h] == 1).sum()),
                "n_control": int((w[h] == 0).sum()),
                "score_min": float(lps[h].min()),
                "score_max": float(lps[h].max()),
                "t_stat": _t_stat(lps[h][w[h] == 1], lps[h][w[h] == 0], bool(pooled)),
            }
        )
    table = pd.DataFrame(rows)
    table.index.name = "block"
    blocks = pd.Series(labels, index=data.index[ok], name="block")
    return PSBlocksResult(
        blocks=blocks,
        table=table,
        n_blocks=len(done),
        model_info={
            "t_max": float(t_max),
            "n_min_treated": int(n_min_treated),
            "n_min_control": int(n_min_control),
            "n_min": int(n_min),
            "linearize": bool(linearize),
            "pooled": bool(pooled),
            "n_obs": int(ok.sum()),
        },
    )
