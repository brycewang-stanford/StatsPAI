"""Policy-relevant weight builders for :meth:`BayesianMTEResult.policy_effect`.

Each builder returns a vectorised ``weight_fn(u) -> weights`` usable
directly by :meth:`policy_effect`. The design goal is "common H-V
policy objects in one line":

- :func:`policy_weight_ate` — uniform weights (for parity with ``.ate``).
- :func:`policy_weight_subsidy` — weight = 1 on ``[u_lo, u_hi]``,
  elsewhere 0; use when a subsidy expands treatment within a band.
- :func:`policy_weight_prte` — with ``propensity=``, the
  Carneiro-Heckman-Vytlacil (2011) PRTE weight for a shift of the
  propensity score (Stata ``mtefe, prte()``); without it a stylised
  window around 0.5.
- :func:`policy_weight_marginal` — with ``propensity=``, the marginal
  PRTE weights of Carneiro-Heckman-Vytlacil (2010) (Stata ``mtefe``
  MPRTE1-3) and Zhou-Xie (2019) (R ``localIV``); without it a stylised
  window around ``u_star``.
- :func:`policy_weight_observed_prte` — the PRTE weight with a
  kernel-smoothed propensity distribution.

The stylised builders carry a ``policy_weight_info`` attribute that
says so, and :meth:`policy_effect` repeats it in its summary.

All builders validate their arguments up-front so misuse raises
immediately rather than silently producing zero-weight grids at
call time.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Literal, Optional, Tuple, Union

import numpy as np

from ..exceptions import DataInsufficient, MethodIncompatibility


def policy_weight_ate() -> Callable[[np.ndarray], np.ndarray]:
    """Uniform weight = 1 on every grid point.

    Equivalent to calling ``policy_effect`` and getting back the
    ATE from the current grid; provided for API parity.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> w = sp.policy_weight_ate()
    >>> w(np.linspace(0, 1, 5))
    array([1., 1., 1., 1., 1.])
    >>> # Pass to BayesianMTEResult.policy_effect to recover the ATE:
    >>> # res.policy_effect(sp.policy_weight_ate())
    """

    def _w(u: np.ndarray) -> np.ndarray:
        return np.ones_like(u, dtype=float)

    return _w


def policy_weight_subsidy(
    u_lo: float,
    u_hi: float,
) -> Callable[[np.ndarray], np.ndarray]:
    """Weight = 1 on ``[u_lo, u_hi]``; 0 elsewhere.

    Use when the counterfactual policy is "subsidise treatment for
    units whose propensity-to-treat lies in this band". The returned
    weights reach the compliers induced by the subsidy.

    Parameters
    ----------
    u_lo, u_hi : float
        Band endpoints on the propensity (``U_D``) scale. Both must
        lie in ``[0, 1]`` and ``u_lo < u_hi``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> w = sp.policy_weight_subsidy(0.2, 0.6)
    >>> w(np.array([0.1, 0.3, 0.5, 0.7]))
    array([0., 1., 1., 0.])
    >>> # Use with a fitted MTE result to target the subsidy band:
    >>> # res.policy_effect(sp.policy_weight_subsidy(0.2, 0.6))
    """
    if not (0.0 <= u_lo < u_hi <= 1.0):
        raise ValueError(
            f"Expected 0 <= u_lo < u_hi <= 1; got u_lo={u_lo}, u_hi={u_hi}"
        )

    def _w(u: np.ndarray) -> np.ndarray:
        return ((u >= u_lo) & (u <= u_hi)).astype(float)

    return _w


_STYLISED_PRTE_NOTE = (
    "Stylised weight: the indicator of a window of width |shift| around "
    "u = 0.5. It is not the Carneiro-Heckman-Vytlacil PRTE weight, which "
    "depends on the distribution of the propensity score; pass "
    "propensity= for that weight."
)
_STYLISED_MARGINAL_NOTE = (
    "Stylised weight: the indicator of a window of half-width bandwidth "
    "around u_star, a local average of the MTE. It is not a marginal "
    "policy-relevant treatment effect weight (Stata mtefe MPRTE1-3, R "
    "localIV mprte), which depends on the distribution of the propensity "
    "score; pass propensity= for those weights."
)
_MTEFE_NAMES = {"index": "mprte1", "additive": "mprte2", "proportional": "mprte3"}


def _tag(
    fn: Callable[[np.ndarray], np.ndarray], **info: Any
) -> Callable[[np.ndarray], np.ndarray]:
    """Attach a description of the weight to the returned function.

    :meth:`BayesianMTEResult.policy_effect` copies it into its summary
    under ``"weight"``, so a stylised weight is labelled as such next to
    the number it produced.
    """
    fn.policy_weight_info = dict(info)  # type: ignore[attr-defined]
    return fn


def _propensity_sample(propensity: Any) -> np.ndarray:
    sample = np.asarray(propensity, dtype=float).ravel()
    if sample.size == 0:
        raise DataInsufficient(
            "propensity must contain at least one score.",
            recovery_hint="Pass one estimated propensity score per unit.",
            alternative_functions=[
                "sp.policy_weight_marginal",
                "sp.policy_weight_prte",
            ],
        )
    if not np.all(np.isfinite(sample)):
        raise MethodIncompatibility(
            "propensity contains NaN or infinite values.",
            recovery_hint="Drop or impute the units without a finite score.",
            alternative_functions=[
                "sp.policy_weight_marginal",
                "sp.policy_weight_prte",
            ],
        )
    if np.any((sample < 0.0) | (sample > 1.0)):
        raise MethodIncompatibility(
            "propensity values must all lie in [0, 1]; a linear probability "
            "first stage can predict outside the unit interval.",
            recovery_hint="Use probit or logit first-stage probabilities.",
            alternative_functions=[
                "sp.policy_weight_marginal",
                "sp.policy_weight_prte",
            ],
        )
    return sample


def policy_weight_prte(
    shift: float,
    *,
    propensity: Optional[Any] = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Policy-relevant treatment effect weight for a shift of the
    propensity score.

    With ``propensity`` (the estimated propensity scores of the sample)
    the weight is the one of Carneiro, Heckman and Vytlacil (2011) for
    the policy that moves every score by ``shift``,

    .. code-block:: text

        w(u) = [F_P(u) - F_{P + shift}(u)] / shift
             = [F_n(u) - F_n(u - shift)] / shift

    with ``F_n`` the empirical distribution function of the scores. This
    is what Stata ``mtefe, prte(p + shift)`` stores in ``e(weightsprte)``:
    ``w`` at its support points divided by their number (99 by default),
    reproduced to 1e-9 in both directions
    (``tests/reference_parity/test_dec22_policy_weight_parity.py``).

    Without ``propensity`` the function keeps its earlier, **stylised**
    weight: the indicator of a window of width ``|shift|`` around
    ``u = 0.5``,

    .. code-block:: text

        weight(u) = 1 if u in [0.5 - |shift|/2, 0.5 + |shift|/2], 0 otherwise

    which is not a PRTE weight for any propensity distribution but a
    rough picture of "units near the margin". The returned function says
    so in its ``policy_weight_info`` attribute, and
    :meth:`BayesianMTEResult.policy_effect` repeats that note in its
    summary.

    Parameters
    ----------
    shift : float
        Size of the propensity-scale shift. Must be in ``(-1, 1)`` and
        non-zero. Positive expands take-up, negative contracts it.
    propensity : array-like, optional
        Estimated propensity scores in ``[0, 1]``, one per unit (for
        example the first-stage fitted probabilities). Gives the
        Carneiro-Heckman-Vytlacil weight above. ``None`` (default) keeps
        the stylised window.

    Returns
    -------
    callable
        ``weight_fn(u) -> weights``, with a ``policy_weight_info`` dict
        attribute (``kind`` is ``"chv_prte"`` or ``"stylised"``). The
        weights are non-negative in both directions and are not
        normalised; :meth:`BayesianMTEResult.policy_effect` divides by
        their integral.

    Notes
    -----
    .. versionchanged:: 1.62.0
        ``propensity=`` added. Without it the weight is unchanged.

    :func:`policy_weight_observed_prte` is the same formula with a
    Gaussian-kernel estimate of ``F_P`` in place of ``F_n``.

    References
    ----------
    Carneiro, P., Heckman, J. J., & Vytlacil, E. J. (2011). Estimating
    marginal returns to education. *AER*, 101(6), 2754-2781.
    [@carneiro2011estimating]

    Andresen, M. E. (2018). Exploring marginal treatment effects:
    Flexible estimation using Stata. *Stata Journal*, 18(1), 118-158.
    [@andresen2018exploring]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> # Stylised rectangle of half-width |shift|/2 around u = 0.5.
    >>> w = sp.policy_weight_prte(0.4)
    >>> w(np.array([0.2, 0.5, 0.8]))
    array([0., 1., 0.])
    >>> w.policy_weight_info["kind"]
    'stylised'
    >>> # The CHV-2011 weight from the sample's propensity scores:
    >>> p = np.array([0.2, 0.3, 0.45, 0.6])
    >>> w = sp.policy_weight_prte(0.1, propensity=p)
    >>> w(np.array([0.25, 0.35, 0.5]))  # share of scores in (u - 0.1, u]
    array([2.5, 2.5, 2.5])
    """
    if not (-1.0 < shift < 1.0):
        raise ValueError(f"shift must be in (-1, 1); got {shift}")
    if shift == 0.0:
        raise ValueError(
            "shift must be non-zero; shift=0 produces zero-weight "
            "grids which are degenerate."
        )

    if propensity is None:
        half = abs(shift) / 2.0
        u_lo = max(0.0, 0.5 - half)
        u_hi = min(1.0, 0.5 + half)

        def _w(u: np.ndarray) -> np.ndarray:
            return ((u >= u_lo) & (u <= u_hi)).astype(float)

        return _tag(_w, kind="stylised", shift=float(shift), note=_STYLISED_PRTE_NOTE)

    sample = np.sort(_propensity_sample(propensity))
    n = sample.size
    delta = float(shift)

    def _w_chv(u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=float)
        # F_n(x) = #{p <= x} / n; numerator and denominator change sign
        # together, so the weight is non-negative for either direction.
        upper = np.searchsorted(sample, u_arr, side="right")
        lower = np.searchsorted(sample, u_arr - delta, side="right")
        return (upper - lower) / (n * delta)

    return _tag(
        _w_chv,
        kind="chv_prte",
        shift=delta,
        n_propensity=int(n),
        distribution="empirical distribution function of the propensity scores",
        reference="Stata mtefe prte(): e(weightsprte) = w(support) / n_support",
    )


def _lambda_fn(
    policy: Any, link: str
) -> Tuple[Callable[[np.ndarray], np.ndarray], str]:
    """The policy direction ``lambda(p)``: ``P -> P + alpha * lambda(P)``."""
    if callable(policy):
        return policy, "custom"
    if policy == "additive":
        return (lambda p: np.ones_like(np.asarray(p, dtype=float))), "additive"
    if policy == "proportional":
        return (lambda p: np.asarray(p, dtype=float)), "proportional"
    if policy == "index":
        if link == "probit":
            from scipy.stats import norm

            return (lambda p: norm.pdf(norm.ppf(np.asarray(p, dtype=float)))), "index"
        if link == "logit":
            return (
                lambda p: np.asarray(p, dtype=float)
                * (1.0 - np.asarray(p, dtype=float))
            ), "index"
        raise MethodIncompatibility(
            f"link must be 'probit' or 'logit'; got {link!r}",
            recovery_hint="Pass link='probit' or link='logit'.",
            alternative_functions=[
                "sp.policy_weight_marginal",
                "sp.policy_weight_prte",
            ],
        )
    raise MethodIncompatibility(
        "policy must be 'index', 'additive', 'proportional' or a callable "
        f"lambda(p); got {policy!r}",
        recovery_hint="Pass one of the three names or a function of the score.",
        alternative_functions=["sp.policy_weight_marginal", "sp.policy_weight_prte"],
    )


def _cell_density(sample: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Share of scores nearest to each grid point, per unit of ``u``.

    The cell of ``u_j`` runs from the midpoint with its left neighbour to
    the midpoint with its right neighbour (right-closed, as
    ``iv/_local_iv_core.py``), and the end cells extend half a step beyond
    the end points. On mtefe's support 0.01, ..., 0.99 these are its bins
    ``(u_j - 0.005, u_j + 0.005]``.
    """
    grid, inverse = np.unique(u, return_inverse=True)
    if grid.size < 2:
        raise DataInsufficient(
            "the marginal policy weight needs at least two distinct grid "
            "points to form cells",
            recovery_hint="Evaluate on a grid of two or more points, or pass "
            "bandwidth= for a window around each point.",
            alternative_functions=[
                "sp.policy_weight_marginal",
                "sp.policy_weight_prte",
            ],
        )
    mids = (grid[1:] + grid[:-1]) / 2.0
    edges = np.concatenate(
        [
            [grid[0] - (grid[1] - grid[0]) / 2.0],
            mids,
            [grid[-1] + (grid[-1] - grid[-2]) / 2.0],
        ]
    )
    counts = np.diff(np.searchsorted(sample, edges, side="right"))
    dens = counts / (sample.size * np.diff(edges))
    return np.asarray(dens[inverse].reshape(np.shape(u)))


def policy_weight_marginal(
    u_star: Optional[float] = None,
    bandwidth: Optional[float] = None,
    *,
    propensity: Optional[Any] = None,
    policy: Union[Literal["index", "additive", "proportional"], Callable] = "additive",
    link: Literal["probit", "logit"] = "probit",
) -> Callable[[np.ndarray], np.ndarray]:
    """Marginal policy-relevant treatment effect (MPRTE) weight.

    With ``propensity`` (the estimated propensity scores of the sample)
    the weight is the marginal PRTE weight of Carneiro, Heckman and
    Vytlacil (2010) for a policy that moves every score by a small
    ``alpha`` in the direction ``lambda(P)``, ``P -> P + alpha *
    lambda(P)``:

    .. code-block:: text

        w(u) = lambda(u) f_P(u) / E[lambda(P)]

    ``policy`` picks ``lambda``. The three policies of Stata ``mtefe``:

    * ``"index"`` -- shift of the first-stage index ``Z gamma + alpha``
      (``mtefe`` MPRTE1): ``lambda(p) = f_V(F_V^{-1}(p))``, the density
      of the first-stage error at the score's quantile; ``link`` says
      which (``"probit"``: ``phi(Phi^{-1}(p))``, ``"logit"``:
      ``p (1 - p)``).
    * ``"additive"`` -- ``P + alpha`` (``mtefe`` MPRTE2):
      ``lambda(p) = 1``. Also the default policy of R ``localIV``.
    * ``"proportional"`` -- ``P (1 + alpha)`` (``mtefe`` MPRTE3):
      ``lambda(p) = p``.

    A callable ``lambda(p)`` gives the general policy of Zhou and Xie
    (2019), which R ``localIV::ace(estimand = "mprte", policy = )``
    estimates.

    ``f_P`` is estimated as in ``mtefe``: at each point of the grid the
    weight function is evaluated on, the share of scores nearer to that
    point than to its neighbours, per unit of ``u``. On ``mtefe``'s
    support 0.01, ..., 0.99 this reproduces ``e(weightsmprte1)`` to
    ``e(weightsmprte3)`` to 1e-9 for a probit first stage (``mtefe``
    divides by the number of scores on the support and multiplies by the
    step). A positive ``bandwidth`` replaces the cells by the window
    ``(u - bandwidth, u + bandwidth]``.

    The returned function also carries ``observation_weights``,
    ``lambda(p_i) / sum_j lambda(p_j)`` in the order of ``propensity``:
    the weight each unit gets in the marginal PRTE of Zhou and Xie
    (2019), ``sum_i w_i MTE(x_i, p_i)``. With R ``localIV``'s own MTE
    these weights reproduce ``ace(estimand = "mprte", policy = )`` to
    1e-9 (``tests/reference_parity/test_dec22_policy_weight_parity.py``).

    Without ``propensity`` the function keeps its earlier, **stylised**
    weight: the indicator of ``[u_star - bandwidth, u_star + bandwidth]``
    (``bandwidth`` defaults to 0.05), a local average of the MTE around
    ``u_star``. It is not a marginal PRTE weight; the returned function's
    ``policy_weight_info`` says so, and
    :meth:`BayesianMTEResult.policy_effect` repeats the note.

    Parameters
    ----------
    u_star : float, optional
        Stylised form only: the centre of the window, in ``[0, 1]``.
        Required without ``propensity``; not allowed with it.
    bandwidth : float, optional
        Half-width of the window. Stylised form: default 0.05. With
        ``propensity``: ``None`` (default) uses the grid cells described
        above, a positive number a window of that half-width around each
        grid point.
    propensity : array-like, optional
        Estimated propensity scores in ``[0, 1]``, one per unit.
    policy : {'index', 'additive', 'proportional'} or callable, default 'additive'
        Direction of the marginal policy (with ``propensity`` only). A
        callable maps an array of scores to non-negative values.
    link : {'probit', 'logit'}, default 'probit'
        First-stage link, used by ``policy='index'`` only.

    Returns
    -------
    callable
        ``weight_fn(u) -> weights`` with a ``policy_weight_info`` dict
        attribute (``kind`` is ``"mprte"`` or ``"stylised"``) and, with
        ``propensity``, ``observation_weights``.

    Notes
    -----
    .. versionchanged:: 1.62.0
        ``propensity=``, ``policy=`` and ``link=`` added; ``u_star`` and
        ``bandwidth`` became optional. Calls without ``propensity``
        return the same weight as before.

    For a logit first stage ``mtefe`` 20190513 evaluates the logistic
    density at ``invlogit(u)`` instead of at ``logit(u)`` in the
    numerator of MPRTE1 (its normalising constant uses the density at
    the index). StatsPAI keeps the formula; passing that function as a
    callable ``policy`` reproduces ``mtefe``'s normalised weights.

    References
    ----------
    Andresen, M. E. (2018). Exploring marginal treatment effects:
    Flexible estimation using Stata. *Stata Journal*, 18(1), 118-158.
    [@andresen2018exploring]

    Carneiro, P., Heckman, J. J., & Vytlacil, E. J. (2010). Evaluating
    marginal policy changes and the average effect of treatment for
    individuals at the margin. *Econometrica*, 78(1), 377-394.
    [@carneiro2010evaluating]

    Zhou, X., & Xie, Y. (2019). Marginal treatment effects from a
    propensity score perspective. *Journal of Political Economy*,
    127(6), 3070-3084. [@zhou2019marginal]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> # Stylised: narrow band around u_star = 0.5 (half-width 0.1).
    >>> w = sp.policy_weight_marginal(0.5, bandwidth=0.1)
    >>> w(np.array([0.3, 0.45, 0.55, 0.7]))
    array([0., 1., 1., 0.])
    >>> # MPRTE for P -> P(1 + alpha) from the sample's scores:
    >>> p = np.array([0.12, 0.31, 0.33, 0.58, 0.74])
    >>> w = sp.policy_weight_marginal(propensity=p, policy="proportional")
    >>> w.policy_weight_info["mtefe"]
    'mprte3'
    >>> np.round(w.observation_weights, 4)
    array([0.0577, 0.149 , 0.1587, 0.2788, 0.3558])
    """
    if propensity is None:
        if u_star is None:
            raise MethodIncompatibility(
                "u_star is required for the stylised window",
                recovery_hint="Pass u_star, or propensity= for the marginal "
                "PRTE weight.",
                alternative_functions=[
                    "sp.policy_weight_marginal",
                    "sp.policy_weight_prte",
                ],
            )
        if callable(policy) or policy != "additive":
            raise MethodIncompatibility(
                "policy= needs propensity=: the marginal PRTE weight is "
                "built from the distribution of the propensity score.",
                recovery_hint="Pass the estimated propensity scores as propensity=.",
                alternative_functions=[
                    "sp.policy_weight_marginal",
                    "sp.policy_weight_prte",
                ],
            )
        if link != "probit":
            raise MethodIncompatibility(
                "link= needs propensity= and policy='index'.",
                recovery_hint="Drop link=, or pass propensity= and policy='index'.",
                alternative_functions=[
                    "sp.policy_weight_marginal",
                    "sp.policy_weight_prte",
                ],
            )
        if not (0.0 <= u_star <= 1.0):
            raise MethodIncompatibility(
                f"u_star must be in [0, 1]; got {u_star}",
                recovery_hint="Pass u_star as a point of the unit interval.",
            )
        bw = 0.05 if bandwidth is None else float(bandwidth)
        if bw <= 0:
            raise MethodIncompatibility(
                f"bandwidth must be positive; got {bandwidth}",
                recovery_hint="Pass a positive bandwidth or leave it None (0.05).",
            )

        u_lo = max(0.0, u_star - bw)
        u_hi = min(1.0, u_star + bw)

        def _w(u: np.ndarray) -> np.ndarray:
            return ((u >= u_lo) & (u <= u_hi)).astype(float)

        return _tag(
            _w,
            kind="stylised",
            u_star=float(u_star),
            bandwidth=bw,
            note=_STYLISED_MARGINAL_NOTE,
        )

    if u_star is not None:
        raise MethodIncompatibility(
            "u_star applies to the stylised window only; with propensity= "
            "the weight is set by policy=.",
            recovery_hint="Drop u_star when passing propensity=.",
            alternative_functions=[
                "sp.policy_weight_marginal",
                "sp.policy_weight_prte",
            ],
        )
    if bandwidth is not None and not bandwidth > 0:
        raise MethodIncompatibility(
            f"bandwidth must be positive; got {bandwidth}",
            recovery_hint="Pass a positive bandwidth or leave it None to select it from the scores.",
        )
    sample = _propensity_sample(propensity)
    lam, policy_name = _lambda_fn(policy, link)
    lam_p = np.asarray(lam(sample), dtype=float)
    if lam_p.shape != sample.shape or not np.all(np.isfinite(lam_p)):
        raise MethodIncompatibility(
            "policy(p) must return one finite value per propensity score.",
            recovery_hint="Make the policy function vectorised and finite on [0, 1].",
            alternative_functions=[
                "sp.policy_weight_marginal",
                "sp.policy_weight_prte",
            ],
        )
    if np.any(lam_p < 0):
        raise MethodIncompatibility(
            "policy(p) must be non-negative.",
            recovery_hint="A marginal policy moves scores in one direction; "
            "use a non-negative lambda(p).",
            alternative_functions=[
                "sp.policy_weight_marginal",
                "sp.policy_weight_prte",
            ],
        )
    mean_lam = float(lam_p.mean())
    if mean_lam <= 0:
        raise MethodIncompatibility(
            "policy(p) is zero at every propensity score.",
            recovery_hint="Use a policy that moves at least some scores.",
            alternative_functions=[
                "sp.policy_weight_marginal",
                "sp.policy_weight_prte",
            ],
        )
    obs_w = lam_p / lam_p.sum()
    sorted_p = np.sort(sample)
    n = sorted_p.size

    def _w_mprte(u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=float)
        if bandwidth is None:
            dens = _cell_density(sorted_p, u_arr)
        else:
            h = float(bandwidth)
            dens = (
                np.searchsorted(sorted_p, u_arr + h, side="right")
                - np.searchsorted(sorted_p, u_arr - h, side="right")
            ) / (n * 2.0 * h)
        return np.asarray(np.asarray(lam(u_arr), dtype=float) * dens / mean_lam)

    _w_mprte.observation_weights = obs_w  # type: ignore[attr-defined]
    info: Dict[str, Any] = {
        "kind": "mprte",
        "policy": policy_name,
        "n_propensity": int(n),
        "density": (
            "share of scores nearest each grid point (mtefe bins)"
            if bandwidth is None
            else f"share of scores in (u - {bandwidth}, u + {bandwidth}]"
        ),
    }
    if policy_name in _MTEFE_NAMES:
        info["mtefe"] = _MTEFE_NAMES[policy_name]
    if policy_name == "index":
        info["link"] = link
    return _tag(_w_mprte, **info)


def policy_weight_observed_prte(
    propensity_sample: np.ndarray,
    shift: float,
    *,
    bw_method: Any = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """True **CHV-2011 PRTE** weights from the observed propensity
    distribution via Gaussian KDE.

    Implements the policy-relevant treatment effect weighting
    (Carneiro-Heckman-Vytlacil 2011, Theorem 1):

    .. code-block:: text

        w(u) ∝ [F_P(u) - F_{P + Δ}(u)] / Δ
             = [F_P(u) - F_P(u - Δ)] / Δ
             = ∫_{u - Δ}^{u} f_P(s) ds / Δ

    where ``F_P`` is the CDF of the observed propensity sample, ``f_P``
    is its density (Gaussian KDE here), and ``Δ = shift`` is the
    scalar propensity-scale policy shift. Intuition: ``w(u)`` is the
    population density of policy-induced compliers at propensity
    level ``u``.

    Compared to :func:`policy_weight_prte` (a stylised rectangle),
    this uses the *actual* sample distribution of propensity, which is
    what CHV 2011 describes as the correct weighting kernel.

    Parameters
    ----------
    propensity_sample : np.ndarray
        1-D array of observed propensity scores in ``[0, 1]``.
        Typical source: ``sp.bayes_mte(...).model_info['propensity']``
        or a direct logit fit on your sample.
    shift : float
        Policy-scale propensity shift. Must be non-zero and in
        ``(-1, 1)``. Positive = expand treatment uptake by ``shift``
        at every propensity level; negative = contraction.
    bw_method : str | float | callable | None, default ``None``
        Passed to :class:`scipy.stats.gaussian_kde`. ``None`` uses
        Scott's rule, which is a good default for smooth propensity
        densities. The kernel smooths the distribution function: with
        a few hundred scores the bandwidth is of the order of 0.1 and
        single weights move by a quarter of the largest one relative
        to the empirical distribution function. A very small factor
        (``bw_method=1e-7``) gives the empirical distribution function,
        the weights Stata ``mtefe, prte()`` stores in
        ``e(weightsprte)`` (times the number of its support points).

    Returns
    -------
    callable
        A function ``weight_fn(u: np.ndarray) -> np.ndarray`` that
        returns the PRTE weight at each grid point. The weights are
        non-negative for an expansion and for a contraction: numerator
        and denominator change sign together. They are not normalised;
        :meth:`BayesianMTEResult.policy_effect` divides by their
        integral.

    Notes
    -----
    .. versionchanged:: 1.61.0
        A negative ``shift`` returns non-negative weights, as the formula
        above, Carneiro, Heckman and Vytlacil (2011) and Stata ``mtefe``
        have them. Earlier versions divided the positive mass by the
        negative shift. Effects from ``policy_effect`` are unchanged,
        because the sign cancels there.

    References
    ----------
    Carneiro, P., Heckman, J. J., & Vytlacil, E. J. (2011).
    Estimating marginal returns to education. *AER*, 101(6),
    2754-2781. [@carneiro2011estimating]

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> propensity = rng.uniform(0.1, 0.9, size=500)
    >>> w = sp.policy_weight_observed_prte(propensity, shift=0.1)
    >>> weights = w(np.linspace(0.1, 0.9, 5))
    >>> weights.shape
    (5,)
    >>> bool(np.all(weights >= 0))  # non-negative for a positive shift
    True
    >>> # Then pass to a fitted MTE result for the CHV-2011 PRTE:
    >>> # res.policy_effect(w, label='chv_prte')
    """
    from scipy.stats import gaussian_kde

    sample = np.asarray(propensity_sample, dtype=float).ravel()
    if sample.size < 2:
        raise ValueError(
            "propensity_sample must contain at least 2 values to "
            "estimate a density; got size "
            f"{sample.size}."
        )
    if np.any((sample < 0.0) | (sample > 1.0)):
        raise ValueError("propensity_sample values must all lie in [0, 1].")
    if not (-1.0 < shift < 1.0):
        raise ValueError(f"shift must be in (-1, 1); got {shift}")
    if shift == 0.0:
        raise ValueError("shift must be non-zero; shift=0 yields zero-weight " "grids.")

    kde = gaussian_kde(sample, bw_method=bw_method)
    # Force lazy covariance precomputation so subsequent calls from
    # multiple threads (e.g. PyMC's post-processing) don't race on
    # ``_compute_covariance``.
    kde(np.array([0.5]))

    def _w(u: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=float)
        # CHV-2011 weight:
        #     w(u) = [F_P(u) - F_P(u - Δ)] / Δ
        #          = ∫_{u - Δ}^{u} f_P(s) ds / Δ
        #
        # For Δ > 0 the numerator is non-negative (CDF non-decreasing)
        # so w(u) ≥ 0 — the density of compliers at propensity level
        # u induced by the uniform policy shift.
        #
        # For Δ < 0 we integrate over ``[u - Δ, u] = [u + |Δ|, u]``
        # so numerator and denominator are both negative and the weight
        # is the mass between u and u + |Δ| over |Δ|.
        out = np.empty_like(u_arr)
        for i, u_val in enumerate(u_arr):
            lo, hi = (u_val - shift, u_val) if shift > 0 else (u_val, u_val - shift)
            integral = kde.integrate_box_1d(float(lo), float(hi))
            out[i] = integral / abs(shift)
        return out

    return _w


__all__ = [
    "policy_weight_ate",
    "policy_weight_subsidy",
    "policy_weight_prte",
    "policy_weight_marginal",
    "policy_weight_observed_prte",
]
