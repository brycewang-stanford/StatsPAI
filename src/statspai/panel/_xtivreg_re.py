"""Variance components and instruments of ``sp.xtivreg(method='re')``
beyond Stata's: the plm ``random.method`` family on 2SLS residuals and the
Baltagi / Amemiya-MaCurdy / Breusch-Mizon-Schmidt instrument sets."""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility
from ._ec_instruments import INSTRUMENT_METHODS, between_set, split_exogeneity
from ._re_variants import anova_traces

__all__ = [
    "RANDOM_METHODS",
    "check_re_options",
    "ec_instruments",
    "iv_components",
    "warn_within_constant",
]

RANDOM_METHODS = ("swar", "walhus", "amemiya", "nerlove")


def check_re_options(
    method: str,
    ec2sls: bool,
    nosa: bool,
    inst_method: Optional[str],
    within_instruments: Sequence[str],
    random_method: str,
    time: Optional[str],
) -> str:
    """Validate the ``method='re'`` options; return the instrument set."""
    if random_method not in RANDOM_METHODS:
        raise MethodIncompatibility(
            f"xtivreg: random_method must be one of {list(RANDOM_METHODS)}; "
            f"got {random_method!r}.",
        )
    if inst_method is not None and inst_method not in INSTRUMENT_METHODS:
        raise MethodIncompatibility(
            f"xtivreg: inst_method must be one of {list(INSTRUMENT_METHODS)}; "
            f"got {inst_method!r}.",
        )
    asked = bool(inst_method or within_instruments or random_method != "swar")
    if method != "re":
        if asked:
            raise MethodIncompatibility(
                "xtivreg: inst_method=, within_instruments= and random_method= "
                "apply to method='re' only.",
            )
        return "bvk"
    if ec2sls and inst_method not in (None, "baltagi"):
        raise MethodIncompatibility(
            f"xtivreg: ec2sls=True is inst_method='baltagi'; got "
            f"inst_method={inst_method!r} as well.",
            recovery_hint="Pass inst_method= alone.",
        )
    if nosa and random_method != "swar":
        raise MethodIncompatibility(
            "xtivreg: nosa=True selects the Baltagi-Chang components; it does "
            f"not combine with random_method={random_method!r}.",
            recovery_hint="Drop one of nosa= and random_method=.",
        )
    chosen = inst_method or ("baltagi" if ec2sls else "bvk")
    if within_instruments and chosen == "bvk":
        raise MethodIncompatibility(
            "xtivreg: within_instruments= needs an estimator that uses the "
            "within and the between variation of the instruments separately; "
            "the G2SLS instruments mix the two.",
            recovery_hint="Add inst_method='baltagi' (EC2SLS), 'am' or 'bms'.",
        )
    if chosen in ("am", "bms") and time is None:
        raise MethodIncompatibility(
            f"xtivreg: inst_method={chosen!r} uses the value of the instruments "
            "in every period and needs time=.",
            recovery_hint="Pass time='<time column>'.",
        )
    return chosen


def warn_within_constant(
    names: Sequence[str], random_method: str, function: str = "sp.xtivreg"
) -> None:
    warnings.warn(
        f"{function}: random_method={random_method!r} takes sigma_u from the "
        f"within fit, which cannot estimate the effect of {list(names)} "
        "(constant within units), so that effect is counted in sigma_u and the "
        "GLS weights are not the efficient ones. Use random_method='swar' or "
        "'walhus' with such regressors; R's plm refuses the combination.",
        UserWarning,
        stacklevel=3,
    )


def ec_instruments(
    X: np.ndarray,
    Xbar: np.ndarray,
    codes: np.ndarray,
    period: Optional[pd.Series],
    names: List[str],
    within_only: Sequence[str],
    method: str,
    theta: np.ndarray,
) -> Tuple[np.ndarray, List[str]]:
    """Instruments of the quasi-demeaned equation and their labels.

    ``X`` ends with the constant. For ``'baltagi'`` the columns are those of
    Stata's ``xtivreg, ec2sls``: the deviations from the panel means *plus the
    mean over the sample*, the panel means, and the GLS-transformed constant
    ``1 - theta_i``. On a balanced panel this spans the same space as the
    textbook set. On an unbalanced one it does not contain a constant column
    unless an instrument is constant within panels (found by testing
    instrument sets against Stata's output, which it matches to 1e-14). R's
    ``plm`` leaves out ``1 - theta_i``.
    """
    double, single = split_exogeneity(names, within_only, "xtivreg")
    t_codes = None
    if period is not None:
        t_codes, _ = pd.factorize(period, sort=True)
    B = between_set(
        X[:, :-1], Xbar[:, :-1], codes, t_codes, double, single, method, "xtivreg"
    )
    dev = (X - Xbar[codes])[:, :-1]
    if method == "baltagi":
        dev = dev + X[:, :-1].mean(axis=0)
        labels = [v + "_d" for v in names] + [names[j] + "_m" for j in double]
        columns = [dev, B[codes], 1.0 - theta[codes]]
        return np.column_stack(columns), labels + ["Intercept"]
    labels = [v + "_d" for v in names] + [names[j] + "_m" for j in double]
    extra = B.shape[1] - len(double)
    labels += [f"period_{j + 1}" for j in range(extra)] + ["_cons_m", "Intercept"]
    ones = np.ones(len(codes))
    return np.column_stack([dev, B[codes], ones, 1.0 - theta[codes]]), labels


def iv_components(
    random_method: str,
    resid: np.ndarray,
    codes: np.ndarray,
    Ti: np.ndarray,
    ssr_within: float,
    Z: np.ndarray,
) -> Tuple[float, float]:
    """``(sigma2_nu, sigma2_mu)`` from one vector of 2SLS residuals.

    ``resid`` are the pooled 2SLS residuals (``'walhus'``) or ``y`` minus
    the within 2SLS fit of the regressors that vary within units
    (``'amemiya'``, ``'nerlove'``), up to a constant, and ``Z`` the
    regressors, the constant last. On an unbalanced panel the expectations
    of the two sums of squares are those of OLS on ``Z``, as in ``plm``.
    """
    N, n = len(codes), len(Ti)
    if random_method != "walhus":
        resid = resid - resid.mean()
    mean = np.bincount(codes, weights=resid, minlength=n) / Ti
    if random_method == "nerlove":
        s2_mu = float(Ti @ mean**2) / N * n / (n - 1)
        return ssr_within / N, s2_mu
    if N <= n:
        raise DataInsufficient(
            "xtivreg: the variance components need panels with two or more "
            "observations.",
        )
    within = resid - mean[codes]
    forms = [float(within @ within), float(Ti @ mean**2)]
    if np.ptp(Ti) == 0:
        s2_nu = forms[0] / (N - n)
        return s2_nu, (forms[1] - n * s2_nu) / N
    A = anova_traces(random_method, Z[:, :-1], Z, codes, Ti)
    s2_nu, s2_mu = np.linalg.solve(A, forms)
    return float(s2_nu), float(s2_mu)
