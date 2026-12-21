"""rdpower's robust bias-corrected power from user-supplied quantities.

The no-data mode of ``rdpower`` (Cattaneo, Titiunik and Vazquez-Bare 2019):
the power of the robust bias-corrected RD test at variance constants,
bandwidths and sample sizes the user states, typically read off a pilot
``rdrobust`` fit. Written from the rdpower help files and checked against
black-box runs of Stata ``rdpow`` and R ``rdpower``
(``tests/reference_parity/test_power_rd_parity.py``).

Each side's robust variance constant ``V`` is ``N h`` times the variance of
that side's bias-corrected intercept, ``N`` the total sample size and ``h``
the side's bandwidth. Moving to ``s`` observations inside the bandwidth on a
side scales that side's share of the total by ``s / N_h``, so the total
becomes ``N~ = N_l s_l / N_hl + N_r s_r / N_hr`` and

    se^2 = V_l / (N~ h_l) + V_r / (N~ h_r),

and the power against ``tau`` is the two-sided normal power at ``tau / se``.
The robust statistic is centred, so no bias term enters.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility


def _positive_tuple(value: Any, size: int, name: str, hint: str) -> Tuple[float, ...]:
    try:
        arr = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"power_rd: `{name}` must be {size} positive numbers.",
            recovery_hint=hint,
            diagnostics={"argument": name},
        ) from exc
    if arr.size != size or not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise MethodIncompatibility(
            f"power_rd: `{name}` must be {size} positive finite numbers, got "
            f"{arr.tolist()}.",
            recovery_hint=hint,
            diagnostics={"argument": name, "value": arr.tolist()},
        )
    return tuple(float(v) for v in arr)


def rbc_standard_error(
    n: Any,
    bandwidth: Any,
    variance: Sequence[float],
    nsamples: Optional[Sequence[float]],
    sampsi: Optional[Sequence[float]],
) -> Tuple[Any, Dict[str, Any]]:
    """Standard error of the robust bias-corrected RD estimate.

    Returns ``(se, info)`` with ``info`` the resolved sample description
    (bandwidths, variances, ``n_effective`` = ``N~`` above).
    """
    v_l, v_r = _positive_tuple(
        variance,
        2,
        "variance",
        "Pass variance=(V_left, V_right): rdrobust's robust variance "
        "constants, N h times each side's variance.",
    )
    if bandwidth is None:
        raise MethodIncompatibility(
            "power_rd(variance=...) needs the bandwidth the variances refer to.",
            recovery_hint="Pass bandwidth=h or bandwidth=(h_left, h_right) "
            "(rdpower's samph).",
            diagnostics={"argument": "bandwidth"},
        )
    bw = np.asarray(bandwidth, dtype=float).ravel()
    h_l, h_r = _positive_tuple(
        bw if bw.size == 2 else np.repeat(bw, 2),
        2,
        "bandwidth",
        "Pass bandwidth=h or bandwidth=(h_left, h_right).",
    )
    info: Dict[str, Any] = {
        "variance": (v_l, v_r),
        "samph": (h_l, h_r),
    }
    if nsamples is None:
        if sampsi is not None:
            raise MethodIncompatibility(
                "power_rd: `sampsi` rescales the sample through `nsamples`; "
                "pass both, or neither (then `n` is the total sample size).",
                recovery_hint="Add nsamples=(N_left, N_h_left, N_right, "
                "N_h_right), or drop sampsi.",
                diagnostics={"argument": "sampsi"},
            )
        if n is None:
            raise MethodIncompatibility(
                "power_rd(variance=...) needs `n` (the total sample size) or "
                "`nsamples`.",
                recovery_hint="Pass n=..., or nsamples=(N_left, N_h_left, "
                "N_right, N_h_right) and sampsi=(n_left, n_right).",
                diagnostics={"argument": "n"},
            )
        n_eff = np.asarray(n, dtype=float)
        if not np.all(np.isfinite(n_eff)) or np.any(n_eff <= 0):
            raise MethodIncompatibility(
                "power_rd: `n` must be positive.",
                recovery_hint="Pass the total sample size.",
                diagnostics={"argument": "n"},
            )
    else:
        if n is not None:
            raise MethodIncompatibility(
                "power_rd: with `nsamples` the sample is described by "
                "`nsamples` and `sampsi`; pass n=None.",
                recovery_hint="Drop n, or drop nsamples and give the total "
                "sample size as n.",
                diagnostics={"argument": "n"},
            )
        n_l, nh_l, n_r, nh_r = _positive_tuple(
            nsamples,
            4,
            "nsamples",
            "Pass nsamples=(N_left, N_h_left, N_right, N_h_right): total and "
            "in-bandwidth sample sizes of the pilot data on each side.",
        )
        if nh_l > n_l or nh_r > n_r:
            raise MethodIncompatibility(
                "power_rd: the in-bandwidth sample sizes in `nsamples` exceed "
                "the totals.",
                recovery_hint="nsamples is (N_left, N_h_left, N_right, N_h_right).",
                diagnostics={"nsamples": [n_l, nh_l, n_r, nh_r]},
            )
        s_l, s_r = (
            (nh_l, nh_r)
            if sampsi is None
            else _positive_tuple(
                sampsi,
                2,
                "sampsi",
                "Pass sampsi=(n_left, n_right): observations inside the "
                "bandwidth on each side at which to evaluate the power.",
            )
        )
        n_eff = np.asarray(n_l * s_l / nh_l + n_r * s_r / nh_r)
        info.update(nsamples=(n_l, nh_l, n_r, nh_r), sampsi=(s_l, s_r))
    se = np.sqrt(v_l / (n_eff * h_l) + v_r / (n_eff * h_r))
    info["n_effective"] = n_eff
    return se, info
