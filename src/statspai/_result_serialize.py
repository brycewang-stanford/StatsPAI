"""Shared agent-native result protocol for domain result dataclasses.

Design principle 3 ("统一结果对象") asks every result object to be usable
through one entry point by a human *and* an agent. The flagship
`CausalResult` / `EconometricResults` already expose `.to_dict()` /
`.to_latex()` / `.cite()`; the lighter domain result dataclasses (negative
controls, proximal, four-way mediation, network spillover, ITS, Rosenbaum
bounds, longitudinal TMLE, QTE, robustness, transport, … and the BCF / MR
extensions) historically only had `.summary()`.

`ResultProtocolMixin` gives any such dataclass the full export protocol in one
line of inheritance, reusing the existing `core.results._to_jsonable` converter
so the serialisation logic lives in exactly one place (CLAUDE.md §4):

* ``to_dict()``     — JSON-safe ``{field: value}`` (numpy / pandas / NaN aware).
* ``to_latex()``    — a compact ``booktabs`` table of the scalar fields.
* ``to_markdown()`` — the same table as GitHub-flavoured markdown.
* ``to_excel()``    — a two-column Field/Value ``.xlsx`` sheet (openpyxl).
* ``to_word()``     — the class's own ``to_docx`` when defined, else a
  Field/Value ``.docx`` table (python-docx).
* ``cite()``     — the **verified** paper.bib key(s) the estimator is based on
  (set via the ``_citation_keys`` class attribute), or an honest placeholder.
  Zero-hallucination (CLAUDE.md §10): keys are pointers into ``paper.bib`` — the
  single source of truth — never a generated citation string. Resolve a key to
  full BibTeX with ``sp.bibtex(keys=[...])``.

Subclass methods always win: the mixin's defaults only run when the host class
does not define the method itself (ordinary Python MRO).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Tuple,
    TypeVar,
    cast,
)

import numpy as np

from ._export_path import checks_export_path
from ._frame_output import boundary_method
from .core.results import _to_jsonable


def result_to_dict(obj: Any) -> Dict[str, Any]:
    """Return a JSON-safe ``{field: value}`` mapping for a result object.

    Every field is passed through ``core.results._to_jsonable`` so numpy
    scalars/arrays, pandas Series/DataFrames and NaN/Inf are converted to
    JSON-friendly values (``json.dumps`` never raises on the result).

    Dataclasses use their declared fields; plain result classes fall back
    to their public, non-callable instance attributes **plus** the public
    ``property`` descriptors declared on the class, so the export protocol
    also covers the handful of non-dataclass result types.

    The property sweep matters: a result class may keep all of its state in
    private attributes (``self._tables``) and expose it exclusively through
    read-only properties (``KMResult.survival_table``). Harvesting only
    ``__dict__`` returned ``{}`` for such classes, which silently produced
    empty .xlsx / .docx exports instead of failing loudly (CLAUDE.md §7).
    """
    if is_dataclass(obj):
        # ``_``-prefixed fields are internal working state (``MixedResult``
        # keeps its data blocks in ``_blocks``, ``MEGLMResult`` its full
        # covariance in ``_cov_full``): never part of the export.
        return drop_private(
            {
                f.name: _to_jsonable(getattr(obj, f.name))
                for f in fields(obj)
                if not f.name.startswith("_")
            }
        )
    if isinstance(obj, tuple) and hasattr(obj, "_asdict"):
        # NamedTuple results: the declared fields, then any properties.
        out_nt: Dict[str, Any] = {k: _to_jsonable(v) for k, v in obj._asdict().items()}
        _sweep_properties(obj, out_nt)
        return drop_private(out_nt)
    if isinstance(obj, Mapping) and type(obj) is not dict:
        # Dict-subclass results (``PolicyTreeResult``) keep their fields as
        # items, not attributes: ``__dict__`` is empty and the export used
        # to come back as ``{}``.
        out_map: Dict[str, Any] = {
            str(k): _to_jsonable(v)
            for k, v in obj.items()
            if not str(k).startswith("_") and not callable(v)
        }
        for k, v in (getattr(obj, "__dict__", None) or {}).items():
            if not k.startswith("_") and not callable(v) and k not in out_map:
                out_map[k] = _to_jsonable(v)
        _sweep_properties(obj, out_map)
        return drop_private(out_map)
    attrs = getattr(obj, "__dict__", None)
    if attrs is None:
        raise TypeError(
            "result_to_dict expects a result dataclass or an object with "
            f"instance attributes, got {type(obj).__name__}."
        )
    out: Dict[str, Any] = {
        k: _to_jsonable(v)
        for k, v in attrs.items()
        if not k.startswith("_") and not callable(v)
    }
    _sweep_properties(obj, out)
    return drop_private(out)


#: Containers whose ``_``-prefixed keys are internal bookkeeping
#: (``_cluster_ids``, ``_y_resid``); deeper, a leading underscore can be
#: data (a coefficient named ``_cons``).
_PRIVATE_KEY_CONTAINERS = ("diagnostics", "model_info")

_P = TypeVar("_P")


def drop_private(payload: _P) -> _P:
    """``payload`` without ``_``-prefixed keys at the top level and inside
    its ``diagnostics`` / ``model_info`` mappings.

    The rule ``to_dict()`` follows at every detail level, for every result
    class: a leading underscore marks working state of the estimator, not
    a reported quantity. The MCP serializer applied it; a direct Python
    ``to_dict()`` did not.
    """
    if not isinstance(payload, dict):
        return payload
    if not any(str(k).startswith("_") for k in payload) and not any(
        isinstance(payload.get(c), dict)
        and any(str(k).startswith("_") for k in payload[c])
        for c in _PRIVATE_KEY_CONTAINERS
    ):
        return payload
    out: Dict[Any, Any] = {
        k: v for k, v in payload.items() if not str(k).startswith("_")
    }
    for container in _PRIVATE_KEY_CONTAINERS:
        inner = out.get(container)
        if isinstance(inner, dict):
            out[container] = {
                k: v for k, v in inner.items() if not str(k).startswith("_")
            }
    return cast(_P, out)


def _sweep_properties(obj: Any, out: Dict[str, Any]) -> None:
    """Add the public ``property`` values declared on ``obj``'s classes."""
    for klass in type(obj).__mro__:
        for name, member in vars(klass).items():
            if name.startswith("_") or name in out:
                continue
            if not isinstance(member, property):
                continue
            # Deliberately not guarded: a property that raises is a real
            # defect in the result class, and swallowing it here would
            # reproduce exactly the silent-empty-export bug this sweep
            # exists to fix (CLAUDE.md §7).
            out[name] = _to_jsonable(getattr(obj, name))


def _resolved_fmt(fmt: Any, digits: int | None) -> Any:
    """Collapse the ``fmt=`` / ``digits=`` pair, package-wide semantics.

    Same rule as every other exporter: either spelling is accepted and
    passing both raises rather than silently preferring one.
    """
    from .output._format import AUTO, resolve_digits

    return resolve_digits(fmt, digits, default=AUTO)


def display_value(value: Any, fmt: Any = None) -> str:
    """Render one field value for a **display** surface.

    Shared by the three renderers that show a result as a Field/Value
    table — LaTeX, Markdown and Word — so they stop disagreeing about the
    same number. They previously carried two conventions between them
    (``%.4g`` in LaTeX, ``%.6g`` in Markdown and Word), which showed one
    ``att`` as ``-0.09446`` and ``-0.094458`` from the same object.

    Floats follow the package-wide adaptive default, so a value reads the
    same here as in ``sp.regtable`` or ``CausalResult.to_latex``. ``%.4g``
    was also actively bad at scale: it rendered 538582.4 as ``5.386e+05``.

    ``to_dict`` and ``to_excel`` deliberately do **not** route through
    here — those are data-interchange surfaces and keep the full value.
    """
    from .output._format import AUTO, fmt_val

    # bool is an int subclass; check it first or True renders as 1.
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, float):
        return fmt_val(value, AUTO if fmt is None else fmt)
    return _one_line(value)


def _fmt_scalar(v: Any, fmt: Any = None) -> str:
    """Render one scalar field as a LaTeX-safe cell.

    This is the *only* place a value gets escaped on the way into
    ``result_to_latex`` — escaping again at the call site would turn the
    ``\\&`` produced here into ``\\textbackslash{}\\&``.

    Flattening happens before escaping, so a truncated long value can
    never be cut through the middle of a ``\\textbackslash{}``.

    Booleans render as plain ``True`` / ``False``. They used to be wrapped
    in ``\\text{...}``, which is an amsmath macro: any result carrying a
    bool field emitted a table that failed to compile with "Undefined
    control sequence" unless the document happened to load amsmath.
    """
    from .output._format import latex_escape

    return latex_escape(display_value(v, fmt))


def _accepts_second_positional(fn: Any) -> bool:
    """True when ``fn`` can be called as ``fn(a, b)``.

    Bespoke ``to_docx`` renderers come in both ``(filename)`` and
    ``(filename, title)`` shapes; calling the former with a title raises
    ``TypeError``. Unintrospectable callables are assumed to accept it, so
    the historical two-argument call is preserved.
    """
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    positional = 0
    for param in sig.parameters.values():
        if param.kind is param.VAR_POSITIONAL:
            return True
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD):
            positional += 1
    return positional >= 2


def _warn_if_no_rows(obj: Any, n_rows: int) -> None:
    """Warn when a result yields nothing exportable (CLAUDE.md §7).

    Writing a header-only .xlsx / .docx and reporting success is a silent
    degradation: the caller gets a file that looks valid and contains no
    data. Surface it instead.
    """
    if n_rows:
        return
    warnings.warn(
        f"{type(obj).__name__} produced no exportable fields; the export "
        "will contain only a header row. This usually means the result "
        "class keeps its state in private attributes without public "
        "properties, so nothing could be harvested.",
        RuntimeWarning,
        stacklevel=3,
    )


def result_export_rows(obj: Any) -> "list[Tuple[str, Any]]":
    """``(field, value)`` rows for tabular export of a result dataclass.

    Scalars pass through natively (so Excel keeps numeric cells); list /
    dict / array fields are summarised as ``[N items]`` rather than dumped,
    mirroring :func:`result_to_latex`. ``None`` fields are dropped.

    Warns (rather than silently writing an empty file) when the result
    exposes nothing exportable.
    """
    rows: list[Tuple[str, Any]] = []
    for key, val in result_to_dict(obj).items():
        if val is None:
            continue
        if isinstance(val, (list, dict)):
            n = len(val)
            rows.append((key, f"[{n} item{'s' if n != 1 else ''}]"))
        else:
            rows.append((key, val))
    _warn_if_no_rows(obj, len(rows))
    return rows


#: Longest value rendered in a generic Field/Value cell before truncation.
#: Long enough for a formula or a vcov description, short enough that one
#: runaway field cannot push the table off the page.
_MAX_CELL_CHARS = 120


def _one_line(text: str) -> str:
    """Collapse a value to a single line a ``tabular`` cell can hold.

    Some result fields carry a whole rendered ``summary()`` — forty lines
    of ASCII rules and headings. LaTeX treats the newlines as ordinary
    whitespace, so this still *compiles*; it just produces one cell holding
    the entire summary run together as a paragraph, which is not a table
    anyone can read. ``to_markdown`` already flattens for the same reason.
    """
    flat = " ".join(str(text).split())
    if len(flat) > _MAX_CELL_CHARS:
        # ASCII ellipsis: a literal "…" needs utf8 inputenc to typeset.
        return flat[: _MAX_CELL_CHARS - 3].rstrip() + "..."
    return flat


def result_to_latex(
    obj: Any,
    *,
    caption: str | None = None,
    label: str | None = None,
    fmt: Any = None,
) -> str:
    """Render the *scalar* fields of a result dataclass as a booktabs table.

    Array / DataFrame / nested fields are summarised as their shape rather than
    dumped, so the table stays publication-sized. Mirrors the ``to_latex``
    other result objects expose, so ``sp.<est>(...).to_latex()`` works
    uniformly.

    Rows come from :func:`result_export_rows`, the same source Markdown,
    Word and Excel use, so the four surfaces cannot disagree about which
    fields exist or how a nested field is summarised.
    """
    from .output._format import latex_escape

    rows = [
        # Values are escaped and flattened inside _fmt_scalar — escaping
        # again here would turn its "\&" into "\textbackslash{}\&".
        (latex_escape(key), _fmt_scalar(val, fmt))
        for key, val in result_export_rows(obj)
    ]
    # A caller-supplied caption passes through verbatim — it may hold
    # deliberate LaTeX. The generated fallback is the class name, which is
    # data: a class called ``_BoolResult`` or ``PSM_DiDResult`` carries an
    # underscore and halts the build with "Missing $ inserted".
    cap = caption if caption is not None else latex_escape(type(obj).__name__)
    body = " \\\\\n".join(f"  {k} & {v}" for k, v in rows)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{cap}}}",
    ]
    if label:
        lines.append(f"\\label{{{label}}}")
    lines += [
        "\\begin{tabular}{lr}",
        "\\toprule",
        "Field & Value \\\\",
        "\\midrule",
        body + " \\\\" if body else "",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    return "\n".join(lines)


class ResultProtocolMixin:
    """Mixin giving a result dataclass ``to_dict`` / ``to_latex`` / ``cite``.

    Set ``_citation_keys`` to the paper.bib key(s) of the method's canonical
    reference(s) — verified to exist in ``paper.bib`` (CLAUDE.md §10) — to make
    ``cite()`` return them; leave it empty for textbook methods with no single
    canonical paper.
    """

    #: Verified paper.bib key(s) for the estimator (see CLAUDE.md §10).
    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # A subclass that defines its own ``to_dict`` without a ``detail``
        # argument would otherwise break the documented
        # ``r.to_dict(detail="agent")`` contract (TypeError). Wrap it so the
        # legacy call is untouched and the other levels get the envelope.
        _wrap_legacy_to_dict(cls)
        # tidy() / glance() hand polars to user code after
        # sp.set_frame_output("polars"); see statspai._frame_output.
        from ._frame_output import wrap_table_methods  # noqa: PLC0415

        wrap_table_methods(cls)

    if TYPE_CHECKING:
        # Gradual signatures for the type checker only. Domain subclasses
        # override these with their own historical parameters (``to_dict``
        # overrides are wrapped at class creation to accept ``detail=``;
        # CrossValidationResult.next_steps returns strings), so the static
        # contract is "callable, returns a dict / list"; the runtime
        # signatures below are the documented ones.

        def to_dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
            """Type-checker stub; see the runtime definition."""

        def violations(self, *args: Any, **kwargs: Any) -> Any:
            """Type-checker stub; see the runtime definition."""

        def next_steps(self, *args: Any, **kwargs: Any) -> Any:
            """Type-checker stub; see the runtime definition."""

        def result_card(self, *args: Any, **kwargs: Any) -> Any:
            """Type-checker stub; see the runtime definition."""

    else:

        def to_dict(
            self, *, detail: str = "standard", detail_head: int = 5
        ) -> Dict[str, Any]:
            """JSON-safe dict of the result (agent-native serialization).

            Parameters
            ----------
            detail : {"minimal", "standard", "agent"}, default ``"standard"``
                Same levels as :meth:`CausalResult.to_dict`.

                - ``"minimal"`` — the bare envelope: ``method``, ``estimand``,
                  ``estimate``, ``se``, ``pvalue``, ``ci``, ``alpha``,
                  ``n_obs``, ``citation_key``, read off the fields this class
                  records (``None`` where it records none).
                - ``"standard"`` — every field, JSON-safe (the historical
                  ``to_dict()`` output, unchanged).
                - ``"agent"`` — standard fields + the envelope + ``diagnostics``,
                  ``violations``, ``warnings``, ``next_steps``,
                  ``suggested_functions`` and ``degradations``.
            detail_head : int, default 5
                Accepted for signature parity with ``CausalResult.to_dict``;
                domain results carry no ``detail`` table, so it is unused.

            Returns
            -------
            dict
                Round-trips through ``json.dumps``.
            """
            from ._result_contract import build_payload, check_detail

            check_detail(detail)
            if detail == "standard":
                return result_to_dict(self)
            base = result_to_dict(self) if detail == "agent" else None
            return drop_private(build_payload(self, detail, base))

        def violations(self) -> List[Dict[str, Any]]:
            """Structured assumption / diagnostic issues this result recorded.

            Same item shape as :meth:`CausalResult.violations` (``kind`` /
            ``severity`` / ``test`` / ``value`` / ``threshold`` / ``message``
            / ``recovery_hint`` / ``alternatives``). Derived from the stored
            ``model_info`` / ``diagnostics`` mappings and ``degradations``;
            nothing is re-run. ``[]`` when nothing was flagged.
            """
            from ._result_contract import generic_violations

            return generic_violations(self)

        def next_steps(self, print_result: bool = False) -> List[Dict[str, str]]:
            """Recommended follow-ups, as dicts (``action`` / ``reason`` /
            ``priority`` / ``category``), from the producing function's
            registry card (failure-mode remedies, registered alternatives).

            ``[]`` when the producing function cannot be resolved without
            guessing. Prints nothing unless ``print_result=True``.
            """
            from ._result_contract import generic_next_steps

            steps = generic_next_steps(self)
            if print_result:
                for s in steps:
                    print(f"-> {s['action']}\n   {s['reason']}")
            return steps

        def result_card(self) -> Any:
            """Auditable card (estimand, sample, provenance incl. seed,
            evidence tier, ...). See :func:`statspai.result_card`."""
            from .result_card import result_card as _result_card

            return _result_card(self)

    @boundary_method
    def tidy(self, conf_level: float | None = None) -> Any:
        """Broom-style estimate table (``term, estimate, std_error, ...``).

        Built from the result's coefficient vector, its headline estimate,
        or its test statistic, whichever it has (see
        :mod:`statspai._result_tidy`); a result with none of them raises
        ``MethodIncompatibility`` and points at :meth:`glance`.
        """
        from ._result_tidy import tidy as _tidy

        return _tidy(self, conf_level=conf_level)

    @boundary_method
    def glance(self) -> Any:
        """One-row DataFrame of the result's scalar fields (broom ``glance``)."""
        from ._result_tidy import glance as _glance

        return _glance(self)

    def to_json(self, indent: int | None = None) -> str:
        """``json.dumps`` of :meth:`to_dict` — the same entry point the
        core result classes offer, so agents serialise every result the
        same way."""
        import json

        return json.dumps(self.to_dict(), indent=indent, default=str)

    def to_latex(
        self,
        *,
        caption: str | None = None,
        label: str | None = None,
        digits: int | None = None,
        fmt: Any = None,
    ) -> str:
        """A compact booktabs table of the result's scalar fields."""
        return result_to_latex(
            self, caption=caption, label=label, fmt=_resolved_fmt(fmt, digits)
        )

    def to_markdown(self, digits: int | None = None, fmt: Any = None) -> str:
        """GitHub-flavoured markdown table of the result's scalar fields."""
        resolved = _resolved_fmt(fmt, digits)
        lines = [
            f"### {type(self).__name__}",
            "",
            "| Field | Value |",
            "| --- | --- |",
        ]
        for key, val in result_export_rows(self):
            # display_value already flattens newlines — a literal newline
            # ends the row and orphans the rest as body text. The pipe is
            # Markdown's own separator and is escaped only here.
            disp = display_value(val, resolved).replace("|", r"\|")
            lines.append(f"| {key} | {disp} |")
        return "\n".join(lines)

    @checks_export_path("word")
    def to_word(
        self,
        filename: str,
        title: str | None = None,
        digits: int | None = None,
        fmt: Any = None,
    ) -> str:
        """§3 Word (.docx) export.

        Uses the class's own ``to_docx`` when it defines one (bespoke
        renderers win); otherwise writes a two-column Field/Value table of
        the scalar fields via ``python-docx`` (a core dependency).

        ``to_docx`` implementations differ in whether they accept a title
        (``to_docx(filename)`` vs ``to_docx(filename, title)``), so the
        title is only forwarded when the callee actually accepts it.
        """
        fn = getattr(self, "to_docx", None)
        if fn is not None and not getattr(fn, "__isabstractmethod__", False):
            if title is None or not _accepts_second_positional(fn):
                fn(filename)
            else:
                fn(filename, title)
            return filename

        from docx import Document

        doc = Document()
        doc.add_heading(title or type(self).__name__, level=1)
        rows = result_export_rows(self)
        table = doc.add_table(rows=len(rows) + 1, cols=2)
        table.style = "Light Grid Accent 1"
        table.rows[0].cells[0].text = "Field"
        table.rows[0].cells[1].text = "Value"
        resolved = _resolved_fmt(fmt, digits)
        for i, (key, val) in enumerate(rows, start=1):
            table.rows[i].cells[0].text = str(key)
            table.rows[i].cells[1].text = display_value(val, resolved)
        doc.save(filename)
        return filename

    @checks_export_path("excel")
    def to_excel(self, path: str, **kwargs: Any) -> str:
        """§3 Excel (.xlsx) export.

        Writes the scalar fields as a two-column Field/Value sheet via
        pandas/openpyxl (core dependencies). Subclasses with a bespoke
        ``to_excel`` shadow this default automatically (Python MRO).

        .. note::
           Until 2026-07 this method delegated to ``getattr(self,
           "to_excel")`` — i.e. *itself* — so any subclass that did not
           override it recursed forever. It now writes a real workbook.
        """
        import pandas as pd

        rows = result_export_rows(self)
        frame = pd.DataFrame(rows, columns=["Field", "Value"])
        sheet = kwargs.pop("sheet_name", type(self).__name__[:31])
        frame.to_excel(path, index=False, sheet_name=sheet, **kwargs)
        return path

    def cite(self, format: str = "keys") -> Any:
        """Return the estimator's verified paper.bib citation key(s).

        Parameters
        ----------
        format : {"keys", "json"}, default ``"keys"``
            ``"keys"`` returns a newline-joined string of bib keys (or an
            honest placeholder); ``"json"`` returns a structured dict.

        Notes
        -----
        Zero-hallucination (CLAUDE.md §10): the keys point into ``paper.bib``;
        resolve them to full BibTeX via ``sp.bibtex(keys=[...])``. A method
        with no single canonical paper honestly returns a placeholder rather
        than a fabricated reference.
        """
        keys = tuple(getattr(self, "_citation_keys", ()) or ())
        if format == "json":
            return {
                "citation_keys": list(keys),
                "source": "paper.bib",
                "resolve_with": "sp.bibtex(keys=[...])",
            }
        if format != "keys":
            raise ValueError(f"format must be 'keys' or 'json'; got {format!r}")
        if not keys:
            return (
                f"No single canonical reference registered for "
                f"{type(self).__name__}; see the estimator docstring."
            )
        return "\n".join(keys)


#: Mixin members :func:`attach_result_protocol` copies onto a class that
#: cannot inherit (``typing.NamedTuple`` forbids extra bases).
_PROTOCOL_MEMBERS: Tuple[str, ...] = (
    "tidy",
    "glance",
    "to_dict",
    "to_json",
    "to_latex",
    "to_markdown",
    "to_word",
    "to_excel",
    "cite",
    "violations",
    "next_steps",
    "result_card",
)

_C = TypeVar("_C", bound=type)


def attach_result_protocol(cls: _C) -> _C:
    """Class decorator: give ``cls`` the :class:`ResultProtocolMixin` surface.

    For result types that cannot take the mixin as a base — chiefly
    ``typing.NamedTuple`` results, whose tuple unpacking and field access
    must keep working. Members the class defines itself are left alone; a
    legacy ``to_dict`` without ``detail`` is wrapped as for mixin
    subclasses.
    """
    for name in _PROTOCOL_MEMBERS:
        if name not in vars(cls):
            setattr(cls, name, vars(ResultProtocolMixin)[name])
    _wrap_legacy_to_dict(cls)
    from ._frame_output import wrap_table_methods  # noqa: PLC0415

    wrap_table_methods(cls)
    return cls


def _wrap_legacy_to_dict(cls: type) -> None:
    """Make ``cls.to_dict`` accept ``detail=`` when it was defined without."""
    import functools
    import inspect

    fn = vars(cls).get("to_dict")
    if fn is None or not inspect.isfunction(fn):
        return
    if getattr(fn, "_statspai_detail_aware", False):
        return
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return
    if "detail" in sig.parameters:
        return

    legacy: Callable[..., Any] = fn

    @functools.wraps(legacy)
    def to_dict(self: Any, *args: Any, detail: str = "standard", **kwargs: Any) -> Any:
        from ._result_contract import build_payload, check_detail

        check_detail(detail)
        if detail == "standard":
            # A hand-written to_dict may hold DataFrames or NaN; the
            # documented contract is JSON-safe at every level.
            return drop_private(_to_jsonable(legacy(self, *args, **kwargs)))
        base = legacy(self, *args, **kwargs) if detail == "agent" else None
        return drop_private(build_payload(self, detail, base))

    params = list(sig.parameters.values())
    detail_param = inspect.Parameter(
        "detail", inspect.Parameter.KEYWORD_ONLY, default="standard", annotation=str
    )
    pos = next(
        (i for i, p in enumerate(params) if p.kind is inspect.Parameter.VAR_KEYWORD),
        len(params),
    )
    params.insert(pos, detail_param)
    to_dict.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]
    to_dict._statspai_detail_aware = True  # type: ignore[attr-defined]
    to_dict.__doc__ = (legacy.__doc__ or "").rstrip() + (
        "\n\n        ``detail`` ({'minimal', 'standard', 'agent'}, default "
        "'standard'): 'standard' returns the dict above unchanged; "
        "'minimal' / 'agent' return the shared agent envelope (see "
        "``ResultProtocolMixin.to_dict``).\n"
    )
    cls.to_dict = to_dict  # type: ignore[attr-defined]
