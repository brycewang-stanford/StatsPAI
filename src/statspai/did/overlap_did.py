"""
Overlap-weighted Difference-in-Differences.

Standard DID weights every unit equally; this amplifies extreme-propensity
units that barely overlap with the opposite group. **Overlap weighting**
tilts both groups to the same target population, with density
proportional to ``e(X) * (1 - e(X))``: a treated unit gets weight
``1 - e(X_i)`` and a control unit ``e(X_i)``. That population is the
one where treatment assignment is most uncertain, the same sub-group
where RCTs pay the most attention.

The weights are those of Li, Morgan & Zaslavsky (2018)
[@li2018balancing]. Kim & Lee (2025) [@kim2025overlap] study overlap
weighting for difference-in-differences. Two entry points:

- :func:`overlap_weighted_did` is a 2x2 DID with overlap weights on the
  propensity score.
- :func:`dl_propensity_score` is a multi-layer perceptron classifier for the
  propensity score, for use with any weighting method.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import missing_named_columns, require_columns
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core.results import CausalResult
from ..exceptions import (
    ColumnNotFound,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from ._dr_common import logit_fit, logit_influence

# sklearn is imported lazily inside ``_fit_scores`` /
# ``dl_propensity_score`` so ``import statspai`` does not pull
# ~245 sklearn submodules through this file when the user never
# touches overlap-weighted DID.


__all__ = ["overlap_weighted_did", "dl_propensity_score"]


_PS_MODELS = ("logit", "gbm", "dl")
_SE_METHODS = ("auto", "sandwich", "bootstrap")


def _scaled(X: np.ndarray) -> np.ndarray:
    """Columns in deviations from their mean, over their SD."""
    sd = X.std(axis=0)
    return np.asarray((X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0))


def _ml_logit(X: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Fitted scores of the maximum-likelihood logit with an intercept.

    The columns are standardised first, which changes neither the fit nor
    the influence function and keeps the Newton steps well conditioned. ``X`` has no
    collinear columns (the caller removed them).
    """
    Z = np.column_stack([np.ones(len(X)), _scaled(X)])
    d = T.astype(float)
    try:
        with np.errstate(over="ignore"):
            _, e = logit_fit(d, Z, np.ones(len(Z)))
    except np.linalg.LinAlgError:
        e = d
    # At a separated fit every e is at 0 or 1 and no weight is left.
    if not np.isfinite(e).all() or float(np.mean(e * (1.0 - e))) < 1e-8:
        raise IdentificationFailure(
            "overlap_weighted_did: the covariates separate treated from "
            "control rows perfectly, so there is no overlap population.",
            recovery_hint="Use fewer or coarser covariates, or a design that "
            "does not need overlap.",
            diagnostics={"n": int(len(T)), "n_treated": int(T.sum())},
        )
    return np.asarray(e, dtype=float)


def _fit_scores(
    ps_model: Any, X: np.ndarray, T: np.ndarray, X_new: np.ndarray
) -> np.ndarray:
    """Fit a learner of P(T = 1 | X) on ``(X, T)``, score ``X_new``."""
    from ..core._learners import positive_class_proba

    if isinstance(ps_model, str) and ps_model == "gbm":
        from sklearn.ensemble import GradientBoostingClassifier

        from ..core._unit_learners import tree_units

        clf: Any = tree_units(
            GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=0)
        )
    elif isinstance(ps_model, str) and ps_model == "dl":
        from sklearn.neural_network import MLPClassifier

        from ..core._unit_learners import standardized

        clf = standardized(
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=300,
                solver="lbfgs",
                random_state=0,
            )
        )
    else:
        clf = ps_model
    clf.fit(X, T)
    return np.asarray(
        positive_class_proba(clf, X_new, context="overlap_did(ps_model=)"), dtype=float
    )


@_expands_categorical("covariates")
def overlap_weighted_did(
    data: pd.DataFrame,
    *,
    y: str,
    treat: str,
    time: str,
    covariates: Optional[Sequence[str]] = None,
    ps_model: Any = "logit",
    alpha: float = 0.05,
    id: Optional[str] = None,
    se_method: str = "auto",
    n_boot: int = 200,
    seed: int = 0,
) -> CausalResult:
    """Overlap-weighted 2x2 DID.

    Parameters
    ----------
    data : DataFrame
        Two-period panel with a binary ``treat`` indicator and a binary
        post/pre ``time`` indicator.
    y, treat, time : str
    covariates : sequence of str, optional
        Pre-treatment covariates for the propensity score. If omitted,
        reduces to standard (unweighted) 2x2 DID.
    ps_model : {'logit', 'gbm', 'dl'} or sklearn estimator, default 'logit'
        How to estimate e(X) = P(treat=1 | X). ``'logit'`` is the
        maximum-likelihood logit, ``'gbm'`` scikit-learn's gradient
        boosting, ``'dl'`` the network of :func:`dl_propensity_score`
        (without its clipping).
    alpha : float, default 0.05
    id : str, optional
        Unit identifier. Give it for a panel, where the same units appear
        in both periods: the standard error then treats a unit, not a row,
        as the independent observation. Leave it out for repeated
        cross-sections.
    se_method : {'auto', 'sandwich', 'bootstrap'}, default 'auto'
        ``'sandwich'`` is the influence-function variance that accounts for
        the estimated logit score. It needs ``ps_model='logit'`` (or no
        covariates). ``'bootstrap'`` resamples units (rows without ``id``)
        and fits the score again in every draw. ``'auto'`` is the sandwich
        where it exists and the bootstrap for the other score models.
    n_boot : int, default 200
        Bootstrap draws, at least 20.
    seed : int, default 0
        Seed of the bootstrap.

    Returns
    -------
    CausalResult
        ``estimand = 'ATT (overlap)'``: the difference of the weighted
        pre-to-post changes, with weight ``1 - e(X)`` on treated rows and
        ``e(X)`` on control rows (Li, Morgan and Zaslavsky's overlap
        weights). With the maximum-likelihood logit these weights balance
        the covariate means exactly between the two groups. On a two-period
        panel with ``id`` this is the overlap-weighted (ATO) contrast of
        the outcome change: estimate and standard error equal R
        ``PSweight(weight = "overlap")`` on ``y_post - y_pre``.

    Notes
    -----
    Without ``id`` a panel is treated as two independent cross-sections.
    The estimate is the same. The standard error is too large when units
    differ persistently, because the unit effect no longer cancels.

    .. versionchanged:: 1.61.0
        Three corrections. Every row was weighted by ``e(X) * (1 - e(X))``
        before, treated and control alike, which does not balance the
        covariates, so the estimate was biased whenever the outcome trend
        depended on ``X``. ``ps_model='logit'`` was a ridge-penalised logit
        with scores clipped to [0.02, 0.98]; it is now the
        maximum-likelihood logit, without clipping for any score model
        (the overlap weights are bounded). The standard error was a
        bootstrap with the weights held fixed, which ignores that the score
        is estimated; on the reference panel it was 1.7 times the sandwich.

    References
    ----------
    Li, Morgan & Zaslavsky (2018). [@li2018balancing]

    Kim & Lee (2025). Overlap-weighted difference-in-differences: A simple
    way to overcome poor propensity score overlap. Economics Letters, 250,
    112301. doi:10.1016/j.econlet.2025.112301. [@kim2025overlap]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 150
    >>> x = rng.normal(0, 1, n)
    >>> treat = rng.binomial(1, 1 / (1 + np.exp(-x)))
    >>> base = 1.0 + 0.5 * x + rng.normal(0, 1, n)
    >>> post = base + 0.4 + 1.5 * treat + rng.normal(0, 1, n)
    >>> df = pd.DataFrame({
    ...     "y": np.concatenate([base, post]),
    ...     "treat": np.tile(treat, 2),
    ...     "time": np.repeat([0, 1], n),
    ...     "x": np.tile(x, 2),
    ... })
    >>> res = sp.overlap_weighted_did(
    ...     df, y="y", treat="treat", time="time",
    ...     covariates=["x"],
    ... )
    >>> round(res.estimate, 2)  # true effect = 1.5
    1.77
    >>> res.estimand
    'ATT (overlap)'
    """
    if isinstance(ps_model, str) and ps_model not in _PS_MODELS:
        raise MethodIncompatibility(
            f"overlap_weighted_did: unknown ps_model {ps_model!r}.",
            recovery_hint=f"Use one of {list(_PS_MODELS)} or pass a "
            "scikit-learn classifier.",
        )
    if se_method not in _SE_METHODS:
        raise MethodIncompatibility(
            f"overlap_weighted_did: unknown se_method {se_method!r}.",
            recovery_hint=f"Use one of {list(_SE_METHODS)}.",
        )
    has_sandwich = not covariates or (isinstance(ps_model, str) and ps_model == "logit")
    if se_method == "sandwich" and not has_sandwich:
        raise MethodIncompatibility(
            "overlap_weighted_did: the sandwich standard error is derived for "
            "the maximum-likelihood logit score only.",
            recovery_hint="Use se_method='bootstrap' with this ps_model, or "
            "ps_model='logit'.",
        )
    use_sandwich = has_sandwich if se_method == "auto" else se_method == "sandwich"
    if int(n_boot) < 20:
        raise MethodIncompatibility(
            f"overlap_weighted_did: n_boot must be at least 20; got {n_boot}.",
            recovery_hint="The default is 200.",
        )
    missing = missing_named_columns(
        {
            "y": y,
            "treat": treat,
            "time": time,
            "id": id,
            "covariates": None if not covariates else list(covariates),
        },
        data.columns,
    )
    if missing:
        raise ColumnNotFound.from_missing(
            missing,
            list(data.columns),
            message=f"Missing columns: {set(missing.values())}",
        )
    # Drop incomplete rows up front: an all-NaN / partially-missing outcome
    # otherwise collapses the weighted cell means to a silent 0.0 (the
    # groupby's NaN-sum), returning estimate=0.0 with no warning.
    needed = [y, treat, time] + (list(covariates) if covariates else [])
    if id is not None and id not in needed:
        needed.append(id)
    df = data.dropna(subset=needed).copy()
    if len(df) < 4:
        raise DataInsufficient(
            "overlap_weighted_did: fewer than 4 complete rows after dropping "
            "missing values — a 2x2 overlap-weighted DID needs both treatment "
            "groups in both periods.",
            recovery_hint="Provide more complete observations across the "
            "treated/control x pre/post cells.",
            diagnostics={"n_complete": int(len(df))},
        )
    # Validate 0/1 treat + time
    for col in (treat, time):
        vals = set(pd.Series(df[col]).dropna().unique())
        if not vals.issubset({0, 1, 0.0, 1.0, True, False}):
            raise ValueError(f"{col!r} must be binary 0/1; got {vals}.")
    df[treat] = df[treat].astype(int)
    df[time] = df[time].astype(int)

    yv = df[y].to_numpy(dtype=float)
    tv = df[treat].to_numpy()
    pv = df[time].to_numpy()
    n_rows = len(df)
    cells = [(tv == a) & (pv == b) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))]
    signs = (1.0, -1.0, -1.0, 1.0)
    empty = [
        lab
        for lab, cell in zip(((1, 1), (1, 0), (0, 1), (0, 0)), cells)
        if not cell.any()
    ]
    if empty:
        raise DataInsufficient(
            "Need all 4 (treat, time) cells populated for 2x2 DID; "
            f"missing {empty}.",
            recovery_hint="Provide treated and control rows in both periods.",
            diagnostics={"empty_cells": [str(c) for c in empty]},
        )

    X: Optional[np.ndarray] = None
    if covariates:
        from ..core._collinear import drop_collinear_names

        use = list(covariates)
        if isinstance(ps_model, str) and ps_model == "logit":
            # A maximum-likelihood fit needs independent columns; the fitted
            # scores do not depend on which member of a set is left out.
            use, _ = drop_collinear_names(
                df, use, "overlap_weighted_did propensity score"
            )
        if use:
            X = df[use].to_numpy(dtype=float)

    def _scores(mult: Optional[np.ndarray]) -> np.ndarray:
        """Scores of all rows, fitted on the rows drawn (``None``: all)."""
        assert X is not None
        if mult is None:
            rows = np.arange(n_rows)
            model = ps_model
        else:
            rows = np.repeat(np.arange(n_rows), mult)
            model = ps_model if isinstance(ps_model, str) else copy.deepcopy(ps_model)
        if isinstance(model, str) and model == "logit":
            if mult is None:
                return _ml_logit(X, tv)
            z = np.column_stack([np.ones(n_rows), _scaled(X)])
            return logit_fit(tv.astype(float), z, mult.astype(float))[1]
        return _fit_scores(model, X[rows], tv[rows], X)

    def _contrast(w: np.ndarray) -> Tuple[float, List[float]]:
        m = []
        for cell in cells:
            total = float(w[cell].sum())
            m.append(float(w[cell] @ yv[cell]) / total if total > 0 else float("nan"))
        return float(sum(sg * v for sg, v in zip(signs, m))), m

    # Overlap (ATO) weights: tilting function h = e (1 - e), so a treated
    # row gets h / e = 1 - e and a control row h / (1 - e) = e. Both groups
    # are then weighted to the same covariate distribution.
    e = _scores(None) if X is not None else None
    w = np.ones(n_rows) if e is None else np.where(tv == 1, 1.0 - e, e)
    tilt = np.ones(n_rows) if e is None else e * (1.0 - e)
    att, means = _contrast(w)

    if id is not None:
        unit_codes, uniques = pd.factorize(df[id])
        n_units = len(uniques)

    info: Dict[str, Any] = {}
    if use_sandwich:
        # Influence function of the four weighted means, plus the effect of
        # estimating the logit coefficients on them.
        infl = np.zeros(n_rows)
        grad_rows = np.zeros(n_rows)
        for sign, cell, m in zip(signs, cells, means):
            total = w[cell].sum()
            dev = sign * (yv[cell] - m) / total
            infl[cell] = w[cell] * dev
            # dw / d(x'b) is -h for treated rows and +h for control rows
            grad_rows[cell] = np.where(tv[cell] == 1, -1.0, 1.0) * tilt[cell] * dev
        if X is not None and e is not None:
            Z = np.column_stack([np.ones(n_rows), _scaled(X)])
            psi_b = logit_influence(Z, tv.astype(float), np.ones(n_rows), e)
            infl = infl + psi_b @ (Z.T @ grad_rows) / n_rows
        if id is not None:
            infl = pd.Series(infl).groupby(unit_codes).sum().to_numpy()
        se = float(np.sqrt(infl @ infl))
        info["se_method"] = "sandwich"
    else:
        # A draw is a vector of row multiplicities: rows drawn
        # independently, or (with ``id``) units drawn and every row of a
        # drawn unit carried along. The score is fitted again in each draw.
        rng = np.random.default_rng(seed)
        boots = np.full(int(n_boot), np.nan)
        mult: np.ndarray
        for b in range(int(n_boot)):
            if id is None:
                mult = np.bincount(
                    rng.integers(0, n_rows, size=n_rows), minlength=n_rows
                )
            else:
                mult = np.bincount(
                    rng.integers(0, n_units, size=n_units), minlength=n_units
                )[unit_codes]
            if any(not mult[cell].any() for cell in cells):
                continue
            if X is None:
                wb = mult.astype(float)
            else:
                try:
                    eb = _scores(mult)
                except np.linalg.LinAlgError:  # a separated draw
                    continue
                wb = mult * np.where(tv == 1, 1.0 - eb, eb)
            boots[b] = _contrast(wb)[0]
        n_boot_failed = int(np.isnan(boots).sum())
        if n_boot_failed:
            from ..core._fallback import warn_fallback

            warn_fallback(
                f"{n_boot_failed} of {n_boot} overlap_weighted_did bootstrap "
                "draws (an empty treatment-by-period cell or a separated score)",
                None,
                "the standard error uses the remaining draws",
            )
        boots = boots[~np.isnan(boots)]
        se = float(boots.std(ddof=1)) if boots.size > 10 else float("nan")
        info["se_method"] = "bootstrap"
        info["bootstrap"] = "units" if id is not None else "rows"
        info["n_boot"] = int(n_boot)
        info["n_boot_failed"] = n_boot_failed
    z = stats.norm.ppf(1 - alpha / 2)
    ci = (att - z * se, att + z * se)
    pval = 2 * stats.norm.sf(abs(att) / se) if se > 0 else float("nan")
    return CausalResult(
        method="overlap_weighted_did",
        estimand="ATT (overlap)",
        estimate=att,
        se=se,
        pvalue=pval,
        ci=ci,
        alpha=alpha,
        n_obs=int(len(df)),
        model_info={
            "ps_model": str(ps_model),
            "mean_overlap_weight": float(tilt.mean()),
            "se_unit": "units" if id is not None else "rows",
            **info,
            "reference": (
                "Li, Morgan & Zaslavsky (2018); Kim & Lee (2025), "
                "Economics Letters 250, 112301"
            ),
        },
    )


@accepts_aliases(treat="treatment", seed="random_state")
def dl_propensity_score(
    data: pd.DataFrame,
    *,
    treatment: str,
    covariates: Sequence[str],
    hidden_sizes: Sequence[int] = (64, 32),
    max_iter: int = 300,
    random_state: int = 0,
) -> np.ndarray:
    """Neural-net propensity score from scikit-learn's ``MLPClassifier``.

    Fits a small multi-layer perceptron ``e(X) = P(T=1 | X)`` by penalised
    maximum likelihood (lbfgs optimiser, ReLU). The loss does not target
    covariate balance or calibration, so this is not the LBC-Net method of
    Peng, Li, Wu & Li (2024), whose loss does. Check balance after
    weighting. The covariates are standardised before the fit, so the score
    does not depend on their units.

    Parameters
    ----------
    data : DataFrame
    treatment : str
    covariates : sequence of str
    hidden_sizes : sequence of int, default (64, 32)
    max_iter : int, default 300
    random_state : int, default 0

    Returns
    -------
    ndarray of shape (n,)
        Estimated propensity scores clipped to (0.02, 0.98).

    Notes
    -----
    .. versionchanged:: 1.62.0
        The covariates are standardised. The network used to be trained on the
        raw columns.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> treat = rng.binomial(1, 1 / (1 + np.exp(-(0.5 * x1 + 0.3 * x2))))
    >>> df = pd.DataFrame({"treat": treat, "x1": x1, "x2": x2})
    >>> e = sp.dl_propensity_score(df, treatment="treat",
    ...                            covariates=["x1", "x2"], random_state=0)
    >>> e.shape == (n,)
    True
    >>> bool(((e >= 0.02) & (e <= 0.98)).all())
    True

    References
    ----------
    Related work, not implemented here: Peng, Li, Wu & Li (2024),
    arXiv:2404.04794. [@peng2024local]
    """
    from sklearn.neural_network import MLPClassifier

    from ..core._unit_learners import standardized

    # Validate columns (clear error instead of a bare KeyError). No dropna:
    # the returned score must stay row-aligned with ``data``.
    require_columns(data, [treatment, *covariates], function="dl_propensity_score")
    X = data[list(covariates)].to_numpy(dtype=float)
    T = data[treatment].to_numpy(dtype=int)
    n = len(data)
    if n < max(2, len(covariates) + 1) or len(np.unique(T)) < 2:
        raise DataInsufficient(
            "dl_propensity_score: need at least 2 rows spanning both "
            f"treatment classes to fit a propensity model; got {n} row(s) "
            f"with treatment value(s) {sorted(set(T.tolist()))}.",
            recovery_hint="Provide more observations with both treated and "
            "control units.",
            diagnostics={
                "n": int(n),
                "n_treatment_classes": int(len(np.unique(T))),
            },
        )
    if not np.isfinite(X).all():
        raise DataInsufficient(
            "dl_propensity_score: covariates contain NaN/inf — the neural "
            "propensity model cannot fit missing values.",
            recovery_hint="Impute or drop missing covariate rows first.",
            diagnostics={"n_nonfinite": int((~np.isfinite(X)).sum())},
        )
    clf = standardized(
        MLPClassifier(
            hidden_layer_sizes=tuple(hidden_sizes),
            max_iter=max_iter,
            solver="lbfgs",
            random_state=random_state,
        )
    )
    clf.fit(X, T)
    probs = clf.predict_proba(X)[:, 1]
    return np.asarray(np.clip(probs, 0.02, 0.98), dtype=float)
