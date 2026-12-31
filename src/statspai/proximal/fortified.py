"""
Fortified proximal causal inference (Yu, Shi & Tchetgen Tchetgen 2025).

Proximal inference needs treatment proxies ``Z`` that touch the outcome and
the outcome proxies only through the unmeasured confounder. This estimator
takes ``K`` candidate proxies and stays valid when only ``gamma`` of them
are, without being told which.

The idea is to use only variation in ``(Z, A)`` that is mean zero given
every subset of ``Z`` that might collect the invalid proxies. The set of
such functions is ``H_gamma`` in the paper. With linear working models for
the conditional means, the projection that the authors compute by alternating
regressions is the residual from one regression on

    B = (1, X, products of up to K - gamma distinct proxies),

so no iteration is needed and the standard error has a closed form.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import clean_frame
from ..core._bootstrap import bootstrap_se as _bootstrap_se
from ..core.results import CausalResult
from ..exceptions import (
    ConvergenceFailure,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from . import _bridges as _br
from .pci_regression import ByArm, _as_list, _check_binary, _check_by_arm, _report_fit


def fortified_pci(
    data: pd.DataFrame,
    y: str,
    treat: str,
    proxy_z: List[str],
    proxy_w: List[str],
    covariates: Optional[List[str]] = None,
    alpha: float = 0.05,
    n_boot: int = 0,
    seed: int = 0,
    gamma: int = 1,
    by_arm: ByArm = "none",
) -> CausalResult:
    """
    Proximal ATE when only some of the treatment proxies are valid.

    The fortified proximal multiply robust estimator of Yu, Shi & Tchetgen
    Tchetgen (2025). It needs at least ``gamma`` valid proxies among
    ``proxy_z`` and does not need to know which. An invalid proxy may affect
    the outcome, the outcome proxies or the treatment directly. The outcome
    proxies ``proxy_w`` must all be valid.

    Parameters
    ----------
    data : pd.DataFrame
    y, treat : str
        Outcome and binary treatment (0/1).
    proxy_z : list of str
        Candidate treatment proxies Z, ``K`` of them.
    proxy_w : list of str
        Outcome proxies W.
    covariates : list of str, optional
    alpha : float, default 0.05
    n_boot : int, default 0
        With 0 the standard error is the sandwich of the stacked estimating
        equations. A positive number gives a row bootstrap with that many
        draws, which is what the authors use.
    seed : int, default 0
        Seed of the bootstrap.
    gamma : int, default 1
        Number of proxies assumed valid, between 1 and ``K``. 1 is the
        weakest assumption. ``K`` trusts every proxy and is the ordinary
        proximal estimator. Smaller values use less of the variation in the
        data, so the interval is wider.
    by_arm : {'none', 'outcome', 'treatment', 'both'}, default 'none'
        Which bridge gets separate coefficients for treated and control rows.

    Returns
    -------
    CausalResult
        ``estimate`` is the multiply robust estimate. ``detail`` has one row
        for each estimator of the paper: ``fPMR``, ``fPOR`` (outcome bridge
        only) and ``fPIPW`` (treatment bridge only). ``model_info`` has the
        bridge coefficients and the diagnostics.

    Examples
    --------
    ``z2`` is not a valid proxy. It affects the outcome and ``w`` directly:

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(1)
    >>> n = 4000
    >>> u = rng.normal(size=n)                          # unmeasured
    >>> d = (rng.random(n) < 1 / (1 + np.exp(-u))).astype(float)
    >>> z1 = (2 * d - 1) * u + 0.5 * rng.normal(size=n)
    >>> z2 = 0.5 * u + rng.normal(size=n)
    >>> w = u + 0.5 * z2 + 0.5 * rng.normal(size=n)
    >>> y = 2.0 * d + 1.5 * u + 1.0 * z2 + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d, "z1": z1, "z2": z2, "w": w})
    >>> res = sp.fortified_pci(df, y="y", treat="d", proxy_z=["z1", "z2"],
    ...                        proxy_w=["w"], gamma=1, by_arm="treatment")
    >>> bool(abs(res.estimate - 2.0) < 4 * res.se)
    True

    Notes
    -----
    Write ``s = (-1)^(1 - A)`` and ``B`` for the columns
    ``(1, X, products of up to K - gamma distinct proxies)``.

    * Outcome bridge: ``Y = b_a A + b_w'W + r'B + e``. The slopes come from
      two-stage least squares with ``B`` included and, as instruments,
      ``A`` and ``A x Z`` (``A`` and ``Z`` when ``gamma = K``).
      ``r'B`` absorbs the direct effects of invalid proxies.
    * Treatment bridge: ``q = 1 + exp{s (t_0 + t_z'Z + t_a A + t_x'X)}``. Its
      coefficients solve ``E[s q B] = 0``, the condition that puts ``s q`` in
      ``H_gamma``, together with ``E[s q W] = 0`` and ``E[s q A] = 1``, which
      are equation (2.9) of the paper for functions of ``W`` and ``A``.
      Moments in ``A x W``, ``A x X`` and then ``W^2`` are added when these
      are fewer than the coefficients. With more moments than coefficients
      the fit is two-step GMM.
    * The estimate is equation (3.5). It is consistent when the outcome
      bridge and ``r'B`` are right, or when the treatment bridge is.

    The estimator of ``gamma < K`` learns from how the proxies shift with the
    treatment. A proxy with the same relation to the confounder in both arms
    identifies the outcome bridge only weakly. Read
    ``model_info['first_stage_F']``; a value below 10 also raises a warning.

    When only the treatment bridge is right the estimate rests on its
    weights, which are large when the proxies nearly determine the treatment.
    The sandwich interval is then too short. In the simulation design of the
    paper, changed so that the outcome bridge is wrong, the bias is a fifth
    of a standard deviation and the 95 percent interval covers about 90
    percent of the time, with 3,000 rows and with 12,000. With half the
    confounding in the treatment the bias is nil and it covers 94 percent.

    .. versionchanged:: 1.61.0
        This is the estimator of the paper. The function used to return the
        average of proximal two-stage least squares and OLS, which is biased
        under unmeasured confounding. ``gamma`` and ``by_arm`` are new,
        ``n_boot`` defaults to 0, and the treatment must be binary.

    References
    ----------
    Yu, Shi & Tchetgen Tchetgen (2025). Fortified Proximal Causal Inference
    with Many Invalid Proxies. arXiv 2506.13152. [@yu2025fortified]
    """
    h_by_arm, q_by_arm = _check_by_arm(by_arm, "fortified_pci")
    z_cols, w_cols, X_cols = _as_list(proxy_z), _as_list(proxy_w), _as_list(covariates)
    K = len(z_cols)
    if not z_cols or not w_cols:
        raise IdentificationFailure(
            "fortified_pci: at least one proxy_z and one proxy_w are needed.",
            recovery_hint="Name the proxy columns, or use sp.sensemakr without them.",
        )
    if not isinstance(gamma, (int, np.integer)) or not 1 <= gamma <= K:
        raise MethodIncompatibility(
            f"fortified_pci: gamma={gamma!r} must be an integer between 1 and "
            f"the number of proxy_z columns ({K}).",
            recovery_hint="gamma is how many of the proxies you trust to be valid.",
        )
    df = clean_frame(
        data,
        [y, treat] + z_cols + w_cols + X_cols,
        function="fortified_pci",
        n_params=2 + K + len(w_cols) + len(X_cols),
    )
    n = len(df)
    Y = df[y].to_numpy(dtype=float)
    D = df[treat].to_numpy(dtype=float)
    Z = df[z_cols].to_numpy(dtype=float)
    W = df[w_cols].to_numpy(dtype=float)
    X = df[X_cols].to_numpy(dtype=float)
    _check_binary(D, treat, "fortified_pci")

    def design(
        Di: np.ndarray, Zi: np.ndarray, Wi: np.ndarray, Xi: np.ndarray
    ) -> Tuple[_br.BridgeDesign, np.ndarray, np.ndarray]:
        return _fortified_design(
            Di,
            Zi,
            Wi,
            Wi,
            Zi,
            Xi,
            int(gamma),
            h_by_arm,
            q_by_arm,
            z_cols,
            w_cols,
            X_cols,
        )

    parts, excluded, exog = design(D, Z, W, X)
    fit = _br.fit_bridges(Y, D, parts, "fortified_pci")
    info = _report_fit(fit, D, _br.cragg_donald(W, excluded, exog), "fortified_pci")

    se, inference = fit.pdr_se, "sandwich"
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        boot = np.full(n_boot, np.nan)
        for b in range(n_boot):
            i = rng.integers(0, n, size=n)
            try:
                draw, _, _ = design(D[i], Z[i], W[i], X[i])
                boot[b] = _br.fit_bridges(Y[i], D[i], draw, "fortified_pci").pdr
            except (ConvergenceFailure, IdentificationFailure, DataInsufficient):
                continue  # counted and reported by bootstrap_se
        se, inference = _bootstrap_se(boot, label="fortified_pci"), "bootstrap"
        info["n_boot"] = int(n_boot)
        info["n_boot_failed"] = int(np.isnan(boot).sum())

    crit = float(stats.norm.ppf(1 - alpha / 2))
    table: Dict[str, Tuple[float, float]] = {
        "fPMR": (fit.pdr, se),
        "fPOR": (fit.por, fit.por_se),
        "fPIPW": (fit.pipw, fit.pipw_se),
    }
    detail = pd.DataFrame(
        [
            {
                "estimator": name,
                "estimate": est,
                "se": s,
                "ci_lower": est - crit * s,
                "ci_upper": est + crit * s,
            }
            for name, (est, s) in table.items()
        ]
    )
    model_info: Dict[str, Any] = {
        "estimator": "fortified_pci",
        "gamma": int(gamma),
        "n_candidate_proxies": K,
        "by_arm": by_arm,
        "inference": inference,
        "outcome_bridge": _br.named(parts.h_names, fit.b),
        "treatment_bridge": _br.named(parts.q_names, fit.t),
        "reference": "Yu, Shi & Tchetgen Tchetgen (2025), arXiv 2506.13152",
        **info,
    }
    tau = fit.pdr
    return CausalResult(
        method=f"Fortified proximal multiply robust (gamma = {int(gamma)} of {K})",
        estimand="ATE",
        estimate=tau,
        se=se,
        pvalue=float(2 * stats.norm.sf(abs(tau) / se)) if se > 0 else float("nan"),
        ci=(tau - crit * se, tau + crit * se),
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=model_info,
        _citation_key="fortified_pci",
    )


def _fortified_design(
    D: np.ndarray,
    Z: np.ndarray,
    Wh: np.ndarray,
    W: np.ndarray,
    Zq: np.ndarray,
    X: np.ndarray,
    gamma: int,
    h_by_arm: bool,
    q_by_arm: bool,
    z_names: Sequence[str],
    w_names: Sequence[str],
    x_names: Sequence[str],
) -> Tuple[_br.BridgeDesign, np.ndarray, np.ndarray]:
    """Matrices of the fortified bridges; see the Notes of the public function.

    ``Wh`` enters ``h`` and ``Zq`` enters the index of ``q``. The public
    function passes the same proxies twice; the tests distort one copy.
    Also returns the excluded instruments and the included exogenous columns.
    """
    n, K = Z.shape
    one, a = np.ones(n), D[:, None]
    P, p_names = _br.z_products(_br.standardize(Z)[0], z_names, K - gamma)
    Praw, _ = _br.z_products(Z, z_names, K - gamma)
    B = np.column_stack([one, Praw, X])
    kb = B.shape[1]
    if n <= kb + K + 2 * W.shape[1] + 2:
        raise DataInsufficient(
            f"fortified_pci: gamma={gamma} with {K} proxies needs {kb} control "
            f"columns, too many for {n} rows.",
            recovery_hint="Raise gamma or name fewer candidate proxies.",
        )
    zero_b = np.zeros_like(B)
    H, dH = [D, Wh], [one, 0 * Wh]
    h_names = ["D", *w_names]
    included = [D]
    if h_by_arm:
        H += [a * Wh, a * X]
        dH += [Wh, X]
        included.append(a * X)
        h_names += [f"D:{m}" for m in (*w_names, *x_names)]
    h_names += ["intercept", *p_names, *x_names]
    excluded = [Z] if gamma == K else [a * Z]
    if gamma == K and h_by_arm:
        excluded.append(a * Z)
    Gx = np.column_stack(excluded)
    exog = np.column_stack([*included, B])

    V, q_names, back = _br.treatment_bridge_design(D, Zq, X, q_by_arm, z_names, x_names)
    Ws, Xs = _br.standardize(W)[0], X
    if X.shape[1]:
        Xs = _br.standardize(X)[0]
    Bs = np.column_stack([one, P, Xs])
    N = [Bs, D, Ws]
    C = [zero_b, one, 0 * Ws]
    # Further implications of equation (2.9), only while they are needed.
    for extra, target in (
        (np.column_stack([a * Ws, a * Xs]), np.column_stack([Ws, Xs])),
        (np.column_stack([Ws**2, a * Ws**2]), np.column_stack([0 * Ws, Ws**2])),
    ):
        if np.column_stack(N).shape[1] < V.shape[1]:
            N.append(extra)
            C.append(target)
    Nm, Cm = np.column_stack(N), np.column_stack(C)
    if Nm.shape[1] < V.shape[1]:
        raise IdentificationFailure(
            f"fortified_pci: the treatment bridge has {V.shape[1]} coefficients "
            f"and only {Nm.shape[1]} moments.",
            recovery_hint=(
                "Use by_arm='none', add an outcome proxy, or name fewer "
                "candidate treatment proxies."
            ),
        )
    design = _br.BridgeDesign(
        H=np.column_stack([*H, B]),
        dH=np.column_stack([*dH, zero_b]),
        G=np.column_stack([*included, Gx, B]),
        V=V,
        N=Nm,
        C=Cm,
        h_names=h_names,
        q_names=q_names,
        q_to_raw=back,
        B=B,
    )
    return design, Gx, exog


CausalResult._CITATIONS["fortified_pci"] = (
    "@article{yu2025fortified,\n"
    "  title={Fortified Proximal Causal Inference with "
    "Many Invalid Proxies},\n"
    "  author={Yu, Myeonghun and Shi, Xu and "
    "Tchetgen Tchetgen, Eric J.},\n"
    "  journal={arXiv preprint arXiv:2506.13152},\n"
    "  year={2025}\n"
    "}"
)
