"""Small-sample-correction presets that reproduce Stata's commands.

``sp.feols`` (pyfixest backend) takes an ``ssc=`` dictionary whose four
switches decide the finite-sample factor of the variance. Matching a Stata
table meant knowing, per command, which switches Stata implies -- ``areg``
counts fixed effects nested in the cluster, ``reghdfe`` and ``xtreg, fe`` do
not, ``ivregress`` applies no factor unless ``small`` is given. The presets
below were read off Stata 18 on ``tests/reference_parity/_fixtures/
ssc_presets.csv`` (firm effects nested in industry clusters), where each
reproduces the command's standard error to 1e-12.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from typing import Any, Dict

from ..exceptions import MethodIncompatibility

_PRESETS: Dict[str, Dict[str, Any]] = {
    # regress, vce(robust | cluster): (n-1)/(n-k) and G/(G-1)
    "regress": {"k_adj": True, "k_fixef": "full", "G_adj": True},
    # areg ..., absorb(): absorbed levels count in k even when nested
    "areg": {"k_adj": True, "k_fixef": "full", "G_adj": True},
    # reghdfe / xtreg, fe: levels nested in the cluster are not counted
    "reghdfe": {"k_adj": True, "k_fixef": "nonnested", "G_adj": True},
    "xtreg": {"k_adj": True, "k_fixef": "nonnested", "G_adj": True},
    # ivregress 2sls without `small`: no finite-sample factor at all
    "ivregress": {"k_adj": False, "k_fixef": "nonnested", "G_adj": False},
    # ivregress 2sls, small
    "ivregress_small": {"k_adj": True, "k_fixef": "full", "G_adj": True},
    # xtpoisson, fe: no finite-sample factor, neither after oim (vcov='iid')
    # nor after vce(robust) (vcov={'CRV1': panel id}); for sp.fepois
    "xtpoisson": {"k_adj": False, "k_fixef": "nonnested", "G_adj": False},
    # poisson with i.fe dummies: vce(oim) has no factor, vce(cluster g) has
    # G/(G-1). vce(robust) is n/(n-1): cluster on a row id; for sp.fepois
    "poisson": {"k_adj": False, "k_fixef": "nonnested", "G_adj": True},
    # pyfixest / fixest default
    "fixest": {"k_adj": True, "k_fixef": "nonnested", "G_adj": True},
}

_SWITCHES = ("k_adj", "k_fixef", "G_adj", "G_df")


def ssc(preset: str = "fixest", **overrides: Any) -> Dict[str, Any]:
    """Small-sample correction for ``sp.feols(..., ssc=...)`` by Stata command.

    Parameters
    ----------
    preset : str, default 'fixest'
        ``'regress'``, ``'areg'``, ``'reghdfe'``, ``'xtreg'`` (``xtreg, fe``),
        ``'ivregress'`` (``ivregress 2sls`` without ``small``),
        ``'ivregress_small'``, ``'xtpoisson'`` (``xtpoisson, fe`` with the
        default or ``vce(robust)`` variance, for ``sp.fepois``: no
        finite-sample factor), ``'poisson'`` (``poisson y x i.fe``, for
        ``sp.fepois``: ``G/(G - 1)`` after ``vce(cluster g)`` and no factor
        after the default variance; Stata's ``vce(robust)`` there carries
        ``n/(n - 1)``, which is ``vcov={'CRV1': <a unique row id>}`` with
        this preset) or ``'fixest'`` (the backend default). Stata spellings
        with a ``stata_`` prefix are accepted.
    **overrides
        Any of pyfixest's switches (``k_adj``, ``k_fixef``, ``G_adj``,
        ``G_df``) to change on top of the preset.

    Returns
    -------
    dict
        Pass as ``sp.feols(..., ssc=sp.ssc('areg'))``. With pyfixest
        installed this is pyfixest's resolved ``ssc``; without it, the same
        four switches as a plain dict (``G_df`` defaults to ``'min'``).
        ``sp.feols`` (OLS) and ``sp.fepois`` apply the dict on the native
        engine, so ``sp.feols(..., ssc=sp.ssc('areg'))`` and
        ``sp.fepois(..., ssc=sp.ssc('xtpoisson'))`` need no pyfixest.

    Examples
    --------
    >>> import statspai as sp
    >>> sp.ssc("areg")["k_fixef"]
    'full'
    >>> sp.ssc("ivregress")["k_adj"]
    False
    >>> sp.ssc("xtpoisson")["k_adj"]
    False
    """
    key = str(preset).lower().replace("-", "_")
    if key.startswith("stata_"):
        key = key[len("stata_") :]
    if key not in _PRESETS:
        raise MethodIncompatibility(
            f"Unknown ssc preset {preset!r}.",
            recovery_hint=f"Use one of {sorted(_PRESETS)}.",
            diagnostics={"preset": preset},
        )
    cfg = dict(_PRESETS[key])
    cfg.update(overrides)
    if not _pyfixest_available():
        # The presets are plain data: no need for pyfixest to build them.
        unknown = sorted(set(cfg) - set(_SWITCHES))
        if unknown:
            raise MethodIncompatibility(
                f"Unknown ssc switch(es) {unknown}.",
                recovery_hint=f"Use any of {list(_SWITCHES)}.",
                diagnostics={"unknown": unknown},
            )
        cfg.setdefault("G_df", "min")
        return cfg
    import pyfixest as pf

    resolved = pf.ssc(**cfg)
    # pyfixest 0.70 returns an ``Ssc`` dataclass (it still accepts the dict
    # form as ``ssc=``); 0.60 returned a dict.
    if dataclasses.is_dataclass(resolved):
        return dataclasses.asdict(resolved)
    return dict(resolved)


def complete_for_pyfixest(ssc: Any) -> Any:
    """A partial ``ssc`` dict with pyfixest's defaults filled in.

    The docs accept any subset of the four switches; pyfixest 0.60 reads
    all four and raises ``KeyError`` on a missing one. A preset given by name
    is refused; anything else is passed through unchanged.
    """
    if isinstance(ssc, str):
        raise MethodIncompatibility(
            f"ssc={ssc!r}: ssc= takes the small-sample switches, not a name.",
            recovery_hint="Pass sp.ssc('areg') (or 'reghdfe', 'xtreg', "
            "'ivregress', 'xtpoisson' ...), or a dict of the switches "
            f"{list(_SWITCHES)}.",
            diagnostics={"ssc": ssc},
        )
    if not isinstance(ssc, dict) or not ssc or not set(ssc) <= set(_SWITCHES):
        return ssc
    if set(ssc) == set(_SWITCHES):
        return ssc
    import pyfixest as pf

    try:
        resolved = pf.ssc(**ssc)
    except TypeError:  # a pyfixest without these switch names
        return ssc
    if dataclasses.is_dataclass(resolved) and not isinstance(resolved, type):
        return dataclasses.asdict(resolved)
    return dict(resolved)


def _pyfixest_available() -> bool:
    try:
        return importlib.util.find_spec("pyfixest") is not None
    except (ImportError, ValueError):
        return False
