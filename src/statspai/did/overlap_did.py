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

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .._aliases import accepts_aliases
from .._input_validation import missing_named_columns, require_columns
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core.results import CausalResult
from ..exceptions import ColumnNotFound, DataInsufficient

# sklearn is imported lazily inside ``overlap_weighted_did`` /
# ``dl_propensity_score`` so ``import statspai`` does not pull
# ~245 sklearn submodules through this file when the user never
# touches overlap-weighted DID.


__all__ = ["overlap_weighted_did", "dl_propensity_score"]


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
        How to estimate e(X) = P(treat=1 | X). ``'dl'`` uses
        :func:`dl_propensity_score`.
    alpha : float, default 0.05
    id : str, optional
        Unit identifier. Give it for a panel, where the same units appear
        in both periods: the bootstrap then resamples units and keeps a
        unit's two observations together. Leave it out for repeated
        cross-sections.

    Returns
    -------
    CausalResult
        ``estimand = 'ATT (overlap)'``: the difference of the weighted
        pre-to-post changes, with weight ``1 - e(X)`` on treated rows and
        ``e(X)`` on control rows (Li, Morgan and Zaslavsky's overlap
        weights, which balance the covariates between the two groups). On
        a two-period panel this is the overlap-weighted (ATO) contrast of
        the outcome change, as R ``PSweight(weight = "overlap")`` computes
        on ``y_post - y_pre`` when given the same propensity score. The
        default ``ps_model='logit'`` is scikit-learn's ridge-penalised
        logit (``C = 1``); pass ``LogisticRegression(C=np.inf)`` for the
        maximum-likelihood fit. Scores are clipped to [0.02, 0.98].

        .. versionchanged:: 1.61.0
           Every row was weighted by ``e(X) * (1 - e(X))`` before, treated
           and control alike. Those weights do not balance the covariates
           between the groups, so the estimate was biased whenever the
           outcome trend depended on ``X``, the case the weighting is for.

        The SE is a bootstrap of the
        weighted cell means with the propensity weights held fixed. Without
        ``id`` the rows are resampled independently, which is right for
        repeated cross-sections and conservative on a panel: about 1.9
        times the sampling standard deviation in a simulation with a unit
        effect of the size of the noise. With ``id`` the unit effect
        differences out of the bootstrap as it does out of the estimate.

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

    # Overlap weights
    if covariates:
        X = df[list(covariates)].to_numpy(dtype=float)
        T = df[treat].to_numpy(dtype=int)
        if ps_model == "logit":
            from sklearn.linear_model import LogisticRegression

            clf = LogisticRegression(max_iter=1000, solver="lbfgs")
            clf.fit(X, T)
            e = clf.predict_proba(X)[:, 1]
        elif ps_model == "gbm":
            from sklearn.ensemble import GradientBoostingClassifier

            clf = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=3,
                random_state=0,
            )
            clf.fit(X, T)
            e = clf.predict_proba(X)[:, 1]
        elif ps_model == "dl":
            e = dl_propensity_score(df, treatment=treat, covariates=list(covariates))
        else:
            from ..core._learners import positive_class_proba

            ps_model.fit(X, T)
            e = positive_class_proba(ps_model, X, context="overlap_did(ps_model=)")
        e = np.clip(e, 0.02, 0.98)
        # Overlap (ATO) weights: tilting function h = e (1 - e), so a
        # treated row gets h / e = 1 - e and a control row h / (1 - e) = e.
        # Both groups are then weighted to the same covariate distribution.
        w = np.where(T == 1, 1.0 - e, e)
        tilt = e * (1.0 - e)
    else:
        w = np.ones(len(df))
        tilt = w

    df["_w"] = w
    # Weighted means per (treat, time)
    grouped = df.groupby([treat, time])[[y, "_w"]]
    means = grouped.apply(lambda g: np.sum(g[y] * g["_w"]) / g["_w"].sum())
    try:
        att = float(
            (means.loc[(1, 1)] - means.loc[(1, 0)])
            - (means.loc[(0, 1)] - means.loc[(0, 0)])
        )
    except KeyError as exc:
        raise ValueError(
            "Need all 4 (treat, time) cells populated for 2x2 DID; " f"missing {exc}."
        ) from exc

    # Bootstrap SE with the weights held fixed. A draw is a vector of row
    # multiplicities: rows drawn independently, or (with ``id``) units
    # drawn and every row of a drawn unit carried along.
    rng = np.random.default_rng(0)
    n_boot = 200
    n_rows = len(df)
    yv = df[y].to_numpy(dtype=float)
    wv = df["_w"].to_numpy(dtype=float)
    tv = df[treat].to_numpy()
    pv = df[time].to_numpy()
    cells = [(tv == a) & (pv == b) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))]
    signs = (1.0, -1.0, -1.0, 1.0)
    if id is not None:
        unit_codes, uniques = pd.factorize(df[id])
        n_units = len(uniques)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        if id is None:
            mult = np.bincount(rng.integers(0, n_rows, size=n_rows), minlength=n_rows)
        else:
            drawn = np.bincount(
                rng.integers(0, n_units, size=n_units), minlength=n_units
            )
            mult = drawn[unit_codes]
        mw = mult * wv
        val = 0.0
        for sign, cell in zip(signs, cells):
            denom = mw[cell].sum()
            if denom <= 0:
                val = np.nan
                break
            val += sign * float(np.sum(mw[cell] * yv[cell]) / denom)
        boots[b] = val
    n_boot_failed = int(np.isnan(boots).sum())
    if n_boot_failed:
        from ..core._fallback import warn_fallback

        warn_fallback(
            f"{n_boot_failed} of {n_boot} overlap_weighted_did bootstrap draws "
            "(an empty treatment-by-period cell)",
            None,
            "the standard error uses the remaining draws",
        )
    boots = boots[~np.isnan(boots)]
    se = float(boots.std(ddof=1)) if boots.size > 10 else float("nan")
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
            "bootstrap": "units" if id is not None else "rows",
            "reference": (
                "Li, Morgan, Zaslavsky (JASA 2018); " "Econ Letters 2025 overlap DID"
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
    weighting. The covariates are used as given; scale them first if their
    units differ much.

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
    clf = MLPClassifier(
        hidden_layer_sizes=tuple(hidden_sizes),
        max_iter=max_iter,
        solver="lbfgs",
        random_state=random_state,
    )
    clf.fit(X, T)
    probs = clf.predict_proba(X)[:, 1]
    return np.asarray(np.clip(probs, 0.02, 0.98), dtype=float)
