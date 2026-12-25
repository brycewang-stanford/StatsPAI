"""Datasets that other packages already maintain, behind ``sp.load_dataset``.

``sp.load_dataset("<provider>:<name>")`` loads a dataset from a package that
already distributes it and stamps where it came from. StatsPAI ships none of
these files and adds no dependency: ``wooldridge`` and ``causaldata`` are
imported only when asked for, and Rdatasets is read through statsmodels.

Providers
---------
``wooldridge:<name>``
    Python package ``wooldridge`` (data of Wooldridge's *Introductory
    Econometrics*), e.g. ``wooldridge:wage1``.
``causaldata:<name>``
    Python package ``causaldata`` (data of *The Effect* and *Causal
    Inference: The Mixtape*), e.g. ``causaldata:castle``.
``rdatasets:<package>/<item>``
    The Rdatasets CSV mirror of R package data, read through
    ``statsmodels.datasets.get_rdataset`` and cached under the StatsPAI data
    directory, e.g. ``rdatasets:AER/CPS1985``. Needs network on first use.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib
import importlib.metadata as _md
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import pandas as pd

from ..exceptions import DataInsufficient, MethodIncompatibility, MissingDependencyError

#: Copyright in textbook and replication data stays with its original source;
#: the licence a provider package declares covers that package's code.
LICENCE_NOTE = (
    "The licence of the provider package covers its code, not the data. "
    "Copyright in the data stays with its original source; check it before "
    "redistributing."
)

#: paper.bib key of the book a provider's data come from, where one book
#: covers the whole provider. causaldata and Rdatasets mix many sources,
#: so they get none rather than a guess.
BIB_KEYS: Dict[str, str] = {"wooldridge": "wooldridge2020introductory"}

PROVIDERS: Dict[str, str] = {
    "wooldridge": "wooldridge:<name>, from the Python package wooldridge",
    "causaldata": "causaldata:<name>, from the Python package causaldata",
    "rdatasets": "rdatasets:<package>/<item>, from the Rdatasets mirror",
}


def is_external(name: Any) -> bool:
    """True when ``name`` has the ``provider:dataset`` form."""
    return isinstance(name, str) and ":" in name


def frame_sha256(df: pd.DataFrame) -> str:
    """Full SHA-256 of a frame's content, column names and index included."""
    h = hashlib.sha256()
    h.update(repr(list(map(str, df.columns))).encode("utf-8"))
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()


def check_sha256(df: pd.DataFrame, expected: str, name: str) -> None:
    """Raise unless the frame's content hash starts with ``expected``."""
    want = str(expected).strip().lower()
    if len(want) < 12 or any(c not in "0123456789abcdef" for c in want):
        raise ValueError(
            "sha256 must be a hex string of at least 12 characters, "
            f"got {expected!r}"
        )
    got = df.attrs.get("sha256") or frame_sha256(df)
    if not got.startswith(want):
        raise DataInsufficient(
            f"{name}: the loaded data do not match the pinned hash.",
            recovery_hint=(
                "The upstream copy changed, or a different version of the "
                "provider package is installed. Compare "
                "df.attrs['provider_version'] with the version the hash was "
                "pinned on before updating the pin."
            ),
            diagnostics={"dataset": name, "expected": want, "actual": got},
        )


def _require(module: str, purpose: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingDependencyError.for_package(module, purpose=purpose) from exc


def _version(dist: str) -> str:
    try:
        return _md.version(dist)
    except _md.PackageNotFoundError:
        return "unknown"


def _declared_licence(dist: str) -> str:
    try:
        # an email.message.Message at runtime; the stub type lacks .get
        meta: Any = _md.metadata(dist)
    except _md.PackageNotFoundError:
        return "unknown"
    for field in ("License-Expression", "License"):
        value = str(meta.get(field) or "").strip()
        if not value or value.upper() == "UNKNOWN":
            continue
        first = value.splitlines()[0]
        # Some packages put a file name ("LICENSE") in the field.
        if re.fullmatch(r"(see\s+)?licen[cs]e(\.\w+)?", first, flags=re.I):
            continue
        return first
    classifiers = [c for c in (meta.get_all("Classifier") or []) if "License" in c]
    if classifiers:
        return str(classifiers[0]).split("::")[-1].strip()
    return "not stated in the package metadata; see the LICENSE file at origin"


def _unknown(name: str, provider: str, available: List[str]) -> MethodIncompatibility:
    close = difflib.get_close_matches(name, available, n=3, cutoff=0.5)
    hint = f"Did you mean {provider}:{close[0]}? " if close else ""
    return MethodIncompatibility(
        f"{provider} has no dataset {name!r}.",
        recovery_hint=hint + f"sp.datasets.list_external({provider!r}) lists them.",
        diagnostics={"provider": provider, "name": name, "did_you_mean": close},
        alternative_functions=["sp.datasets.list_external"],
    )


# ---------------------------------------------------------------------------
# wooldridge
# ---------------------------------------------------------------------------


def _wooldridge_names() -> List[str]:
    mod = _require("wooldridge", "load wooldridge:<name> datasets")
    root = Path(mod.__file__).parent
    return sorted(p.name[: -len(".csv.bz2")] for p in root.rglob("*.csv.bz2"))


def _wooldridge(name: str) -> Tuple[pd.DataFrame, str]:
    mod = _require("wooldridge", "load wooldridge:<name> datasets")
    names = _wooldridge_names()
    if name not in names:
        raise _unknown(name, "wooldridge", names)
    return mod.data(name), "https://github.com/spring-haru/wooldridge"


# ---------------------------------------------------------------------------
# causaldata
# ---------------------------------------------------------------------------


def _causaldata_names() -> List[str]:
    mod = _require("causaldata", "load causaldata:<name> datasets")
    import pkgutil

    return sorted(m.name for m in pkgutil.iter_modules(mod.__path__))


def _causaldata(name: str) -> Tuple[pd.DataFrame, str]:
    _require("causaldata", "load causaldata:<name> datasets")
    names = _causaldata_names()
    if name not in names:
        raise _unknown(name, "causaldata", names)
    sub = importlib.import_module(f"causaldata.{name}")
    return sub.load_pandas().data, "https://pypi.org/project/causaldata/"


# ---------------------------------------------------------------------------
# Rdatasets
# ---------------------------------------------------------------------------


def _rdatasets(name: str) -> Tuple[pd.DataFrame, str]:
    package, sep, item = name.partition("/")
    if not (sep and package and item):
        raise MethodIncompatibility(
            f"rdatasets names have the form <package>/<item>, got {name!r}.",
            recovery_hint="For example sp.load_dataset('rdatasets:AER/CPS1985').",
            diagnostics={"provider": "rdatasets", "name": name},
        )
    from statsmodels.datasets import get_rdataset

    from ._fetch import cache_dir

    cache = cache_dir() / "rdatasets"
    origin = f"https://vincentarelbundock.github.io/Rdatasets/doc/{package}/{item}.html"
    try:
        cache.mkdir(parents=True, exist_ok=True)
        ds = get_rdataset(item, package, cache=str(cache))
    except (ValueError, OSError) as exc:  # urllib errors are OSError
        # statsmodels raises ValueError for an unknown package or item (it
        # turns the HTTP 404 into one); anything else is the network.
        if isinstance(exc, ValueError):
            raise MethodIncompatibility(
                f"Rdatasets has no item {item!r} in package {package!r}.",
                recovery_hint=(
                    "Names are case sensitive. The index is at "
                    "https://vincentarelbundock.github.io/Rdatasets/articles/data.html"
                ),
                diagnostics={"provider": "rdatasets", "name": name},
            ) from exc
        raise DataInsufficient(
            f"Could not fetch rdatasets:{name}: {type(exc).__name__}: {exc}",
            recovery_hint=(
                "Rdatasets needs network on first use; later calls read the "
                f"cache in {cache}. Retry online."
            ),
            diagnostics={
                "provider": "rdatasets",
                "name": name,
                "cache": str(cache),
                "reason": "download_failed",
                "dataset_file": f"rdatasets:{name}",
                "url": origin,
                "error": f"{type(exc).__name__}: {exc}",
            },
        ) from exc
    return ds.data, origin


_LOADERS: Dict[str, Tuple[Callable[[str], Tuple[pd.DataFrame, str]], str]] = {
    "wooldridge": (_wooldridge, "wooldridge"),
    "causaldata": (_causaldata, "causaldata"),
    "rdatasets": (_rdatasets, "statsmodels"),
}


def list_external(provider: str) -> List[str]:
    """Names a provider offers (``rdatasets`` is not listed: see its index).

    Parameters
    ----------
    provider : str
        ``"wooldridge"`` or ``"causaldata"``.

    Returns
    -------
    list of str
        Names to pass as ``sp.load_dataset("<provider>:<name>")``.

    Examples
    --------
    >>> import statspai as sp
    >>> "wage1" in sp.datasets.list_external("wooldridge")  # doctest: +SKIP
    True
    """
    if provider == "wooldridge":
        return _wooldridge_names()
    if provider == "causaldata":
        return _causaldata_names()
    if provider == "rdatasets":
        raise MethodIncompatibility(
            "Rdatasets has thousands of items and no offline index.",
            recovery_hint=(
                "Browse https://vincentarelbundock.github.io/Rdatasets/articles/"
                "data.html and load with sp.load_dataset('rdatasets:<package>/<item>')."
            ),
            diagnostics={"provider": provider},
        )
    raise _unknown_provider(provider)


def _unknown_provider(provider: str) -> MethodIncompatibility:
    close = difflib.get_close_matches(provider, list(PROVIDERS), n=1, cutoff=0.5)
    hint = f"Did you mean {close[0]!r}? " if close else ""
    return MethodIncompatibility(
        f"Unknown dataset provider {provider!r}.",
        recovery_hint=hint + "Providers: " + "; ".join(PROVIDERS.values()) + ".",
        diagnostics={"provider": provider, "available": list(PROVIDERS)},
    )


def load_external(full_name: str) -> pd.DataFrame:
    """Load ``provider:name`` and stamp its provenance in ``df.attrs``."""
    provider, _, name = full_name.partition(":")
    provider = provider.strip().lower()
    name = name.strip()
    if provider not in _LOADERS:
        raise _unknown_provider(provider)
    if not name:
        raise MethodIncompatibility(
            f"No dataset name after {provider!r}:.",
            recovery_hint=PROVIDERS[provider],
            diagnostics={"provider": provider},
        )
    loader, dist = _LOADERS[provider]
    df, origin = loader(name)
    df = df.copy()
    df.attrs.update(
        {
            "dataset": f"{provider}:{name}",
            "simulated": False,
            "data_source": "real",
            "provider": provider,
            "provider_package": dist,
            "provider_version": _version(dist),
            "provider_licence": _declared_licence(dist),
            "licence_note": LICENCE_NOTE,
            "origin": origin,
            "bib_key": BIB_KEYS.get(provider),
            "shape": tuple(df.shape),
        }
    )
    df.attrs["sha256"] = frame_sha256(df)
    return df
