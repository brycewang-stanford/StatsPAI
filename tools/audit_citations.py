#!/usr/bin/env python3
"""
Citation auditor for StatsPAI.

Scans ``src/`` and ``docs/`` for arXiv / NBER / DOI references, verifies
each against primary sources (arXiv API, NBER HTML, Crossref API), and
emits a Markdown audit report flagging attribution / year / title
mismatches.

Usage
-----
    python tools/audit_citations.py                     # full audit
    python tools/audit_citations.py --roots src docs    # override scan roots
    python tools/audit_citations.py --kinds arxiv       # arxiv only (fast)
    python tools/audit_citations.py --refresh           # ignore cache
    python tools/audit_citations.py --out report.md     # custom output path

Design notes
------------
1. EXTRACT — regex over source files. For each match, capture the id,
   file:line, and a *claim block* (±2 lines of surrounding context).
2. VERIFY — hit primary sources in batch where possible (arXiv supports
   ``id_list=X,Y,Z``). Cache raw responses on disk so re-runs are cheap.
3. DIFF — normalise unicode, compare last-name sets + years. Flag:
     - missing truth author in the claim
     - claim contains a capitalised token that looks like a surname but
       isn't among the truth authors (catches phantom coauthors)
     - year mismatch > 1 year (preprint vs published allowed)
4. REPORT — single ``audit_report.md`` with sections OK / MISMATCH /
   UNRESOLVED, each row linking file:line.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import http.client
import json
import os
import re
import socket
import ssl
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

try:
    import certifi

    _SSL_CONTEXT: Optional[ssl.SSLContext] = ssl.create_default_context(
        cafile=certifi.where()
    )
except ImportError:  # pragma: no cover — certifi ships via requests/pip
    _SSL_CONTEXT = None


# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path(__file__).resolve().parent / ".citation_cache"
DEFAULT_ROOTS = ("src", "docs")
DEFAULT_OUT = REPO_ROOT / "audit_report.md"
# Crossref's "polite pool" asks for a contact address; it is optional. Set
# STATSPAI_AUDIT_MAILTO (a GitHub secret in CI) to send one; nothing else
# in the repository carries it.
_MAILTO = os.environ.get("STATSPAI_AUDIT_MAILTO", "").strip()
USER_AGENT = (
    "statspai-citation-audit/1.0 (+https://github.com/brycewang-stanford/StatsPAI"
    + (f"; mailto:{_MAILTO})" if _MAILTO else ")")
)
_TRANSIENT_NETWORK_ERRORS = (
    urllib.error.URLError,
    TimeoutError,
    socket.timeout,
    ConnectionError,
    http.client.HTTPException,
    ssl.SSLError,
)
_TRANSIENT_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}

# DOIs the upstream source (Crossref / DataCite) is *known* to not return for,
# but the citation itself is correct on our side. The most common cause is a
# legacy Wiley SICI DOI that Crossref never re-indexed after the SICI → DOI
# transition (mid-2000s). The full DOI is still emitted in our source so
# future readers have a clickable link — we just have to tell the auditor
# "this is not a fabrication, leave it alone".
#
# Each entry is ``(kind, id)`` as captured by ``extract_citations`` + the
# corresponding source string. To add a new known-unresolvable DOI, run
# the audit once, copy the failing id from the unresolved table, and add
# it below with a one-line justification.
_KNOWN_UNRESOLVABLE_DOIS: set[tuple[str, str]] = {
    # Angrist-Imbens-Krueger (1999), Journal of Applied Econometrics 14(1).
    # Wiley legacy SICI DOI — Crossref has no record, DataCite returns 404.
    # The full id is preserved in src/statspai/core/results.py:2242 so the
    # citation remains clickable; we just can't verify the author/year via
    # an upstream metadata service.
    (
        "doi",
        "10.1002/(sici)1099-1255(199901/02)14:1<57::aid-jae501>3.3.co;2-7",
    ),
}

ARXIV_RE = re.compile(
    r"""
    arXiv[:\s]*                # "arXiv:" or "arXiv " (case-insensitive via flag)
    (?P<id>\d{4}\.\d{4,5})     # NNNN.NNNNN core id
    (?:v\d+)?                  # optional version suffix
    """,
    re.IGNORECASE | re.VERBOSE,
)

NBER_RE = re.compile(
    r"""
    (?:NBER[\s\-/]*)?                    # optional NBER prefix
    (?:Working[\s]+Paper|WP)             # REQUIRED 'WP' / 'Working Paper'
    [\s]*w?(?P<id>\d{3,5})               # optional leading 'w' + id
    """,
    re.IGNORECASE | re.VERBOSE,
)

# ``NBER_RE`` accepts a bare "Working Paper 123" because NBER cites in the
# tree are not always prefixed. Other series use the same words, so a
# match right after one of these series names is not an NBER id (e.g.
# Roodman's xtabond2 paper is Center for Global Development Working Paper
# 103; auditing it as NBER w103 404s).
_NON_NBER_SERIES_RE = re.compile(
    r"(?:\bCGD|Center\s+for\s+Global\s+Development|\bIMF|World\s+Bank|\bIZA"
    r"|\bECB|\bBIS|Federal\s+Reserve(?:\s+Bank\s+of\s+[A-Z][a-z]+)?"
    r"|\bCEPR|CESifo|\bcemmap|Cowles(?:\s+Foundation)?)"
    r"[\s,()]*$",
    re.IGNORECASE,
)


def _is_other_series(line: str, start: int) -> bool:
    """Whether the working-paper match at ``start`` follows a non-NBER
    series name (``... CGD Working Paper 103``)."""
    return _NON_NBER_SERIES_RE.search(line[:start]) is not None


# DOI registration agencies other than Crossref. Their DOIs are not in
# Crossref at all, so they are resolved through DataCite directly; asking
# Crossref first only produced a 404 per id. Prefixes: Zenodo (10.5281),
# Harvard Dataverse (10.7910), arXiv (10.48550), figshare (10.6084), Dryad
# (10.5061), ICPSR (10.3886), OSF (10.17605).
_DATACITE_PREFIXES = (
    "10.5281/",
    "10.7910/",
    "10.48550/",
    "10.6084/",
    "10.5061/",
    "10.3886/",
    "10.17605/",
)


def _is_datacite_doi(doi: str) -> bool:
    return doi.lower().startswith(_DATACITE_PREFIXES)


_INITIALS_RE = re.compile(r"^(?:[A-Z]\.?\s*-?){1,4}$")


def _crossref_author_name(a: dict) -> str:
    """``given family`` from a Crossref author record.

    Some legacy deposits swap the fields (10.1080/03610927608827353 has
    given="Lawless", family="J. F."); when the family name is only
    initials and the given name is not, the two are swapped back so the
    surname is compared, not an initial.
    """
    given = (a.get("given") or "").strip()
    family = (a.get("family") or "").strip()
    if (
        family
        and given
        and _INITIALS_RE.match(family)
        and not _INITIALS_RE.match(given)
    ):
        given, family = family, given
    return " ".join(filter(None, [given, family]))


# DOI body allows ASCII printable except whitespace and string-literal /
# punctuation closers. We allow balanced ``( ... )`` because some serial
# DOIs encode volume / year inside parens (Elsevier handbook chapters
# like ``10.1016/S0169-7218(11)00407-2``, Emerald volume 20 like
# ``10.1108/S1049-2585(2012)0000020009``). Up to 2 levels of nesting
# is plenty in practice.
#
# ``<`` / ``>`` are excluded from the *ordinary* DOI body so that markdown
# autolinks of the form ``<https://doi.org/10.xxxx/yyyy>`` don't pull the
# trailing ``>`` into the DOI. Modern DOIs percent-encode angle brackets, but
# legacy Wiley SICI DOIs (e.g. the Journal of Applied Econometrics 1999 JIVE
# paper ``10.1002/(sici)1099-1255(199901/02)14:1<57::aid-jae501>3.3.co;2-7``)
# DO carry literal ``<...>`` plus a ``;2-C`` check suffix. A dedicated
# SICI-first alternative below captures those whole; the autolink guard is
# preserved because a lone trailing ``>`` (no opening ``<`` in the body) still
# terminates the ordinary branch.
_DOI_NO_PAREN = r"[^\s()<>\"'`,;}\]\[]+"
_DOI_PAREN = rf"\(?:{_DOI_NO_PAREN}\)?"  # placeholder, see verbose form
DOI_RE = re.compile(
    r"""
    # Full-width CJK punctuation (\uff0c comma, \uff1b semicolon, \uff08 \uff09
    # parentheses, \u3002 \u3001 \uff1a) ends a DOI as its ASCII form does:
    # "10.5281/zenodo.19866751\uff0c9.6 MB" in a Chinese note was read as one DOI.
    \b(?P<id>
        10\.\d{4,9}/                       # DOI prefix
        (?:
            # --- Wiley legacy SICI DOI (tried first) ---
            # e.g. 10.1002/(sici)1099-1255(199901/02)14:1<57::aid-jae501>3.3.co;2-7
            # Real SICI DOIs DO contain literal ``<`` ``>`` and a ``;2-C``
            # check suffix, so capture the ``<...>`` marker and the ``;2-C``
            # tail whole instead of truncating the body at the first ``<``.
              (?: [^\s()<>"'`,;}\uff0c\uff1b\uff08\uff09\u3002\u3001\uff1a\]\[] | \( [^\s()<>"'`,;}\uff0c\uff1b\uff08\uff09\u3002\u3001\uff1a\]\[]* \) )+?
              < [^\s<>"'`,}\uff0c\uff1b\uff08\uff09\u3002\u3001\uff1a\]\[]+ >         # <location::AID-artid>
              [^\s<>"'`,;}\uff0c\uff1b\uff08\uff09\u3002\u3001\uff1a\]\[]*            # version segment (e.g. 3.3.co)
              ;2-[0-9A-Za-z]                # SICI check suffix ;2-C
            |
            # --- ordinary DOI body ---
              (?:
                    [^\s()<>"'`,;}\uff0c\uff1b\uff08\uff09\u3002\u3001\uff1a\]\[]         # non-paren body char
                  | \( [^\s()<>"'`,;}\uff0c\uff1b\uff08\uff09\u3002\u3001\uff1a\]\[]* \)  # balanced (...) one level
              )+?
        )
    )
    \.?                                    # optional trailing period
    (?= [\s)<>\"'`,;}\uff0c\uff1b\uff08\uff09\u3002\u3001\uff1a\]\[] | $ )
    """,
    re.VERBOSE,
)
del _DOI_NO_PAREN, _DOI_PAREN

YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

# Pandoc-style citation key marker (e.g. ``[@benkeser2016highly]``,
# ``[@key1; @key2]``). StatsPAI docstrings use these to point a
# bibliography entry at its paper.bib record. They function as
# entry boundaries for the phantom-author scoping below — surnames
# that appear before a ``[@...]`` marker belong to a *different*
# bibliography entry and must NOT be attributed to the next id.
_PANDOC_CITE_RE = re.compile(r"\[@[\w:.\-]+(?:\s*;\s*@[\w:.\-]+)*\]")

# Rough surname token: capitalised word, may include unicode letters,
# hyphens, apostrophes. Excludes common lowercase ALL-CAPS artifacts.
SURNAME_RE = re.compile(r"\b[A-ZÄÖÜÀ-ÞŠŽČŚŃŁ][a-zA-ZäöüßÀ-ÿšžčśńłı'\-]{1,24}\b")

# Tokens that LOOK like a surname but are decidedly not.
SURNAME_STOPWORDS = {
    # The project's own name, which appears beside years all over the docs.
    "statspai",
    # months
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    # journals / venues / common lingo
    "arxiv",
    "nber",
    "wp",
    "working",
    "paper",
    "theorem",
    "proposition",
    "lemma",
    "section",
    "figure",
    "table",
    "appendix",
    "algorithm",
    "journal",
    "review",
    "econometrica",
    "neurips",
    "nips",
    "aistats",
    "icml",
    "iclr",
    "aer",
    "qje",
    "jmlr",
    "jasa",
    "jrss",
    "econometrics",
    "statistical",
    "statistics",
    "annals",
    "biometrika",
    "biometrics",
    "the",
    "and",
    "with",
    "for",
    "via",
    "under",
    "over",
    "of",
    "on",
    "is",
    "in",
    "a",
    "an",
    "et",
    "al",
    "vs",
    # method / tool names
    "dml",
    "did",
    "rdd",
    "rd",
    "iv",
    "ate",
    "att",
    "cate",
    "hte",
    "glmm",
    "gmm",
    "mcmc",
    "bma",
    "bart",
    "bcf",
    "lcm",
    "scm",
    "tmle",
    "aipw",
    "hal",
    "ols",
    "wls",
    "gls",
    "pci",
    "llm",
    "python",
    "stata",
    "julia",
    "matlab",
    # modal words
    "hence",
    "thus",
    "however",
    "moreover",
    "therefore",
    "note",
    # self-refs
    "statspai",
    "sp",
    "func",
    "class",
    "param",
    "returns",
    "notes",
    "references",
    "example",
    "examples",
    "reference",
    # capitalised but not names
    "true",
    "false",
    "none",
    "null",
    "nan",
    # codes
    "mcmc",
    "nuts",
    "advi",
    "hdi",
    # title-word fragments that keep leaking through as "surnames"
    "difference",
    "differences",
    "prediction",
    "predictions",
    "rapidly",
    "imperfect",
    "surrogate",
    "surrogates",
    "reasoning",
    "opening",
    "adapting",
    "causality",
    "frontier",
    "effects",
    "effect",
    "synthetic",
    "control",
    "controls",
    "experimental",
    "observational",
    "estimation",
    "treatment",
    "treatments",
    "outcome",
    "outcomes",
    "longitudinal",
    "hierarchical",
    "combining",
    "unobserved",
    "confounding",
    "calibration",
    "targeted",
    "maximum",
    "likelihood",
    "implementation",
    "methods",
    "method",
    "identification",
    "kink",
    "setting",
    "design",
    "designs",
    "practitioner",
    "weighted",
    "rank",
    "prioritization",
    "rules",
    "randomi",
    "bandits",
    "bandit",
    "heterogeneous",
    "inference",
    "combination",
    "persistent",
    "decision",
    "survival",
    "discovery",
    "experts",
    "language",
    "models",
    "contextual",
    "short",
    "long",
    "term",
    "extending",
    "when",
    "using",
    "downstream",
    "supervised",
    "learning",
    "rct",
    "rcts",
    "balancing",
    "regression",
    "experiments",
    "experiment",
    "science",
    "political",
    "shift",
    "share",
    "synthesis",
    "proxy",
    "panel",
    "correction",
    "policy",
    "policies",
    "robust",
    "deep",
    "reinforcement",
    "online",
    "offline",
    "optimization",
    "safe",
    "confounding-robust",
    "high-order",
    "high",
    "order",
    "bias",
    "modified",
    "approach",
    "new",
    # more title/method words that leak through
    "mapping",
    "suite",
    "ite",
    "late",
    "study",
    "event-study",
    "anticipation",
    "misclassification",
    "averaging",
    "interference",
    "compliance",
    "qte",
    "forest",
    "ips",
    "snips",
    "switch-dr",
    "switch",
    "cluster",
    "focal",
    "mas",
    "valueerror",
    "dahabreh",  # only appears as 'Dahabreh 2020 framework' — a related-but-different paper
    "cattaneo",
    "jansson",  # appear only in method-name context ("rbc bootstrap of Cattaneo-Jansson")
    "ma",
    "event",
    "series",
    "acronym",
    "framework",
    "library",
    "survey",
    "generation",
    "evidence",
    "designs",
    "design",
    "algorithm",
    "algorithms",
    "tree",
    "forests",
    # title-word fragments (paper titles quoted in docs / specs)
    "simple",
    "globally",
    "convergent",
    "accelerating",
    "convergence",
    # ML method/architecture tokens that hyphenate into faux-surnames
    "q-network",
    "q-networks",
    "q-learning",
    "q-function",
    "q-functions",
    "deep-q",
    "dqn",
    "ddqn",
    "ppo",
    "a3c",
    "trpo",
    "actor-critic",
    "soft-actor-critic",
    "double-dqn",
    # Python typing class names that appear in registry.py code blocks
    # ("FunctionSpec(...)" / "ParamSpec(...)") and read as PascalCase
    # surnames after _normalise().
    "functionspec",
    "paramspec",
    # title-word fragments leaking through from quoted paper titles
    # (Blinder/Oaxaca/Neumark/Cotton/Reimers/Kline decomposition canon
    # + Fairlie logit/probit + DiNardo-Fortin-Lemieux institutions +
    # VanderWeele mediation + Gelbach "which ones" + Kline "Papers &
    # Proceedings"). Verified against author lists on Crossref so none
    # of these are real surnames in our citation corpus.
    "form",
    "ones",
    "papers",
    "behavior",
    "mediation",
    "economics",
    "economic",
    "hispanic",
    "institutions",
    "logit",
    # "ses" = "OLS SEs" leaks via the IGNORECASE bug fixed below; keep
    # it stopworded as belt+braces.
    "ses",
    # CHANGELOG / docstring meta-text words ("Verified via Crossref")
    "crossref",
    "verified",
    "datacite",
    "openalex",
    "scite",
    # Andrews (1993) structural-break title canon: "Tests for Parameter
    # Instability and Structural Change with Unknown Change Point"
    # (doi:10.2307/2951764). The cite_boundary chop at "(1993)." drops the
    # "Andrews" author token, leaving the quoted title in scope; "Instability"
    # then reads as a phantom because it is directly followed by "and". These
    # are common-noun title words, never surnames in our citation corpus.
    "instability",
    "structural",
    "constancy",
    "unknown",
    # Publisher / imprint / platform names. A full book citation carries
    # its publisher ("New York: John Wiley & Sons", "Chapman and
    # Hall/CRC") and a §10 verification note carries the platform it was
    # checked on ("verified via Oxford Academic and PubMed"). Both sit
    # inside the citation's text window and read as capitalised surnames.
    # None of these is an author surname anywhere in our corpus — checked
    # against every author list in paper.bib.
    "wiley",
    "sons",
    "chapman",
    "crc",
    "springer",
    "elsevier",
    "routledge",
    "blackwell",
    "pergamon",
    "academic",
    "pubmed",
    "worldcat",
    # Language names. A changelog entry about the README editions ("the
    # English text moved to README_EN.md ... the published JOSS article
    # (doi)") puts "English" inside the DOI's text window. Neither is an
    # author surname in paper.bib.
    "english",
    "chinese",
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Citation:
    """One extracted citation reference in the codebase."""

    kind: str  # 'arxiv' | 'nber' | 'doi'
    id: str
    file: str
    line: int
    claim_block: str  # ~±3 lines of context (for author presence)
    same_line: str = ""  # the single source line (for phantom check)
    claimed_year: Optional[int] = None


@dataclass
class PaperMeta:
    """Ground-truth metadata from primary source."""

    authors: list[str]  # full names
    title: str
    year: int
    source: str  # 'arxiv' | 'nber' | 'crossref'

    def last_names(self) -> list[str]:
        return [_normalise(_last_name(a)) for a in self.authors]


@dataclass
class Verdict:
    """Result of diff step."""

    citation: Citation
    truth: Optional[PaperMeta]
    status: str  # 'ok' | 'mismatch' | 'unresolved'
    issues: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_PUNCT_TO_SPACE = re.compile(r"[^\w\s'-]", re.UNICODE)

# Apostrophe / hyphen variants that name fields use interchangeably across
# sources. Crossref emits curly U+2019 in author names ("D’Haultfœuille"),
# Python source typically uses straight U+0027 ("D'Haultfœuille"); without
# this fold the same surname tokenises differently on each side.
_APOSTROPHE_FOLD = str.maketrans(
    {
        "’": "'",  # right single quotation mark
        "‘": "'",  # left single quotation mark
        "ʼ": "'",  # modifier letter apostrophe
        "′": "'",  # prime
        "´": "'",  # acute accent (occasionally misused as apostrophe)
        "‐": "-",  # hyphen
        "‑": "-",  # non-breaking hyphen
        "–": "-",  # en dash
    }
)

# Letters that are NOT diacritics and therefore survive NFD decomposition, but
# which bibliographic sources transliterate freely. arXiv renders Konstantin
# Heß's surname as "Hess" while OpenAlex and this repo's own paper.bib entry
# (``schroder2024conformal``) write "Heß"; without a fold the auditor reports
# the correctly-cited name as both a missing author and a phantom coauthor.
# The same applies to Nordic and Turkish letters we already have in
# SURNAME_RE's character class.
_TRANSLITERATE = {
    "ß": "ss",
    "ø": "o",
    "Ø": "o",
    "æ": "ae",
    "Æ": "ae",
    "œ": "oe",
    "Œ": "oe",
    "ı": "i",  # Turkish dotless i — Kıcıman
    "İ": "i",
    "đ": "d",
    "Đ": "d",
    "ð": "d",
    "þ": "th",
}


def _strip_diacritics(s: str) -> str:
    """NFD + drop combining marks, preserve case and punctuation."""
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def _normalise(s: str) -> str:
    """Strip diacritics + lowercase + replace punctuation with spaces.

    Replacing punctuation with *spaces* (not deletion) is important: it
    keeps "(Imbens," from collapsing into one un-splittable token.
    Apostrophe and hyphen are kept for names like O'Neill, Tabord-Meehan;
    curly / typographic apostrophe variants are folded to the straight
    ASCII form so D’Haultfœuille (Crossref) matches D'Haultfœuille (source).
    """
    s = s.translate(_APOSTROPHE_FOLD)
    s = _strip_diacritics(s).lower()
    for src, dst in _TRANSLITERATE.items():
        if src in s or src.lower() in s:
            s = s.replace(src, dst).replace(src.lower(), dst)
    s = _PUNCT_TO_SPACE.sub(" ", s)
    return " ".join(s.split())  # collapse whitespace


def _last_name(full: str) -> str:
    """Extract last name from a 'First Last' or 'Last, First' string."""
    full = full.strip()
    if "," in full:
        return full.split(",", 1)[0].strip()
    parts = full.split()
    return parts[-1] if parts else ""


def _cache_get(key: str) -> Optional[bytes]:
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    path = CACHE_DIR / f"{h}.bin"
    if path.exists():
        return path.read_bytes()
    return None


def _cache_drop(key: str) -> None:
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    (CACHE_DIR / f"{h}.bin").unlink(missing_ok=True)


def _cache_put(key: str, data: bytes) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    (CACHE_DIR / f"{h}.bin").write_bytes(data)


# HTTP status codes worth retrying: upstream throttling (429) and
# transient server-side unavailability (5xx). arXiv's export API in
# particular rate-limits GitHub's shared runner IP pool with 429s that
# clear after a short back-off — without a retry a single 429 drops an
# entire batch of ids and (under --strict) fails the §10 gate even
# though no citation is actually wrong (0 mismatch / N unresolved).
_HTTP_MAX_RETRIES = 3


def _parse_retry_after(value: Optional[str]) -> Optional[float]:
    """Parse a ``Retry-After`` header's delta-seconds form (e.g. ``"5"``).

    The HTTP-date form is intentionally ignored (returns ``None``) so the
    caller falls back to exponential back-off rather than parsing dates.
    """
    if value is None:
        return None
    try:
        delay = float(value.strip())
    except (TypeError, ValueError):
        return None
    return max(delay, 0.0)


def _http_get(
    url: str,
    *,
    refresh: bool = False,
    sleep: float = 0.0,
    max_retries: int = _HTTP_MAX_RETRIES,
) -> bytes:
    """GET with disk cache + user-agent. Returns bytes.

    Retries retryable HTTP status codes (429 / selected 4xx / 5xx) and
    transient network failures with ``Retry-After``-aware exponential
    back-off, so a transient arXiv / Crossref rate-limit is not
    mis-reported as an unverifiable citation. Non-retryable codes (e.g.
    404, "DOI not found") propagate immediately so callers can distinguish
    a genuine miss from a throttle.
    """
    if not refresh:
        cached = _cache_get(url)
        if cached is not None:
            return cached
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(max_retries):
        if sleep and attempt == 0:
            time.sleep(sleep)
        try:
            with urllib.request.urlopen(req, timeout=30, context=_SSL_CONTEXT) as resp:
                data = resp.read()
            break
        except urllib.error.HTTPError as e:
            retryable = e.code in _TRANSIENT_HTTP_STATUS
            if not retryable or attempt >= max_retries - 1:
                raise
            retry_after = _parse_retry_after(
                e.headers.get("Retry-After") if e.headers else None
            )
            delay = retry_after
            if delay is None:
                delay = min(30.0, max(sleep, 1.0) * (2**attempt))
            time.sleep(delay)
        except _TRANSIENT_NETWORK_ERRORS:
            if attempt >= max_retries - 1:
                raise
            delay = min(30.0, max(sleep, 1.0) * (2**attempt))
            time.sleep(delay)
    else:  # pragma: no cover - loop either breaks or raises
        raise RuntimeError(f"unreachable retry state for {url}")
    _cache_put(url, data)
    return data


# ---------------------------------------------------------------------------
# EXTRACT
# ---------------------------------------------------------------------------


def extract_citations(roots: Iterable[Path]) -> list[Citation]:
    """Walk source trees and harvest arXiv / NBER / DOI references."""
    out: list[Citation] = []
    for root in roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix not in {".py", ".md", ".rst", ".txt"}:
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            for i, line in enumerate(lines):
                for kind, regex in (
                    ("arxiv", ARXIV_RE),
                    ("nber", NBER_RE),
                    ("doi", DOI_RE),
                ):
                    for m in regex.finditer(line):
                        if kind == "nber" and _is_other_series(line, m.start()):
                            continue
                        # Find the CLOSEST markdown-bullet / blank-line
                        # boundary above the citation line. If found
                        # within ±8, anchor the block start there so
                        # that long bullets (e.g. Yadlowsky 2025 where
                        # the DOI is 4 lines below the author list)
                        # capture their attribution. If no boundary is
                        # found within ±8, fall back to a flat ±3 to
                        # keep neighbouring-bullet surnames out of
                        # scope for compact id-only references.
                        boundary_line = None
                        for k in range(i - 1, max(-1, i - 9), -1):
                            if k < 0:
                                break
                            ln = lines[k]
                            if not ln.strip():  # blank line
                                boundary_line = k + 1
                                break
                            if re.match(r"^\s*[-*•]\s|^\s*\d+\.\s", ln):
                                boundary_line = k  # bullet opener
                                break
                        start = (
                            boundary_line
                            if boundary_line is not None
                            else max(0, i - 3)
                        )
                        block = "\n".join(lines[start : min(len(lines), i + 4)])
                        # Mask ALL arXiv id patterns before year search —
                        # the leading 4 digits of an arXiv id (e.g.
                        # "2009.10982") would otherwise be mis-read as a
                        # year. We also mask the id range literally in
                        # the current line so the year regex cannot hit
                        # something inside the matched id.
                        line_for_year = ARXIV_RE.sub(" ", line)
                        block_for_year = ARXIV_RE.sub(" ", block)
                        year_m = YEAR_RE.search(line_for_year)
                        if year_m is None:
                            year_m = YEAR_RE.search(block_for_year)
                        year = int(year_m.group(1)) if year_m else None
                        out.append(
                            Citation(
                                kind=kind,
                                id=m.group("id"),
                                file=str(path.relative_to(REPO_ROOT)),
                                line=i + 1,
                                claim_block=block,
                                claimed_year=year,
                                same_line=line,
                            )
                        )
    return out


# ---------------------------------------------------------------------------
# VERIFY — arXiv
# ---------------------------------------------------------------------------


def verify_arxiv(
    ids: list[str],
    refresh: bool = False,
    transient: Optional[set[str]] = None,
) -> dict[str, PaperMeta]:
    """Batch query arXiv API (max 100 per request).

    ``transient``: if provided, ids belonging to a chunk whose HTTP call
    failed with a transient/network error (e.g. arXiv 429 throttling)
    are added here. The caller uses this to distinguish "couldn't reach
    arXiv" (soft failure) from "arXiv returned a successful response that
    simply doesn't contain this id" (a genuine, §10-gated miss).
    """
    result: dict[str, PaperMeta] = {}
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for start in range(0, len(ids), 100):
        chunk = ids[start : start + 100]
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {
                "id_list": ",".join(chunk),
                "max_results": len(chunk),
            }
        )
        try:
            xml_bytes = _http_get(url, refresh=refresh, sleep=3.0)
        except _TRANSIENT_NETWORK_ERRORS as e:
            print(
                f"[arxiv] HTTP/network error {e!r} for chunk starting {chunk[0]}",
                file=sys.stderr,
            )
            if transient is not None:
                transient.update(chunk)
            continue
        root = ET.fromstring(xml_bytes)
        for entry in root.findall("atom:entry", ns):
            id_text = entry.find("atom:id", ns).text or ""
            # e.g. http://arxiv.org/abs/2202.07234v4
            core = id_text.rsplit("/", 1)[-1]
            core = re.sub(r"v\d+$", "", core)
            title_el = entry.find("atom:title", ns)
            title = (title_el.text or "").strip() if title_el is not None else ""
            pub_el = entry.find("atom:published", ns)
            year = int(pub_el.text[:4]) if pub_el is not None and pub_el.text else 0
            authors: list[str] = []
            for a in entry.findall("atom:author", ns):
                name_el = a.find("atom:name", ns)
                if name_el is not None and name_el.text:
                    authors.append(name_el.text.strip())
            # arXiv returns <entry><summary>…</summary></entry> with an
            # error message when the id is unknown; detect by empty title
            # AND empty author list.
            if not authors and not title:
                continue
            result[core] = PaperMeta(
                authors=authors,
                title=title,
                year=year,
                source="arxiv",
            )
    return result


# ---------------------------------------------------------------------------
# VERIFY — NBER
# ---------------------------------------------------------------------------


NBER_META_RE = re.compile(
    r'<meta\s+name="(citation_author|citation_title|citation_publication_date)"'
    r'\s+content="([^"]+)"',
    re.IGNORECASE,
)


def verify_nber(
    ids: list[str],
    refresh: bool = False,
    transient: Optional[set[str]] = None,
) -> dict[str, PaperMeta]:
    """Scrape NBER paper pages (they expose Google-Scholar citation meta).

    ``transient``: see :func:`verify_arxiv` — ids whose page fetch failed
    with a transient/network error are recorded here so the caller can
    treat them as a soft failure rather than a genuine missing citation.
    """
    result: dict[str, PaperMeta] = {}
    for wp in ids:
        url = f"https://www.nber.org/papers/w{wp}"
        try:
            html_text = _http_get(url, refresh=refresh, sleep=1.0).decode(
                "utf-8", errors="replace"
            )
        except _TRANSIENT_NETWORK_ERRORS as e:
            print(f"[nber] HTTP/network error {e!r} for w{wp}", file=sys.stderr)
            if transient is not None:
                transient.add(wp)
            continue
        authors: list[str] = []
        title = ""
        year = 0
        for meta_name, content in NBER_META_RE.findall(html_text):
            decoded = html.unescape(content).strip()
            if meta_name.lower() == "citation_author":
                authors.append(decoded)
            elif meta_name.lower() == "citation_title":
                title = decoded
            elif meta_name.lower() == "citation_publication_date":
                m = re.match(r"(\d{4})", content)
                if m:
                    year = int(m.group(1))
        if authors or title:
            result[wp] = PaperMeta(
                authors=authors,
                title=title,
                year=year,
                source="nber",
            )
        else:
            # A page without any citation meta is not NBER saying "no such
            # paper" (that is a 404, handled above): it is a bot-check or
            # error page served to the runner (seen from GitHub Actions,
            # 2026-12-10, 0/10 resolved while the pages load elsewhere).
            # The id stays unverified, not missing, and the page is not
            # kept in the cache, where it would answer the next run too.
            print(f"[nber] no citation meta on the page for w{wp}", file=sys.stderr)
            _cache_drop(url)
            if transient is not None:
                transient.add(wp)
    return result


# ---------------------------------------------------------------------------
# VERIFY — Crossref
# ---------------------------------------------------------------------------


def _verify_datacite_one(
    doi: str, refresh: bool = False, transient: Optional[set[str]] = None
) -> Optional[PaperMeta]:
    """Resolve a DOI via DataCite (Zenodo, Figshare, etc. live here, NOT
    Crossref). Used first for known DataCite prefixes and as a fallback
    when Crossref returns 404. A DataCite 404 is a genuine miss; any other
    failure is recorded in ``transient`` (a soft failure)."""
    url = f"https://api.datacite.org/dois/{urllib.parse.quote(doi, safe='')}"
    try:
        raw = _http_get(url, refresh=refresh, sleep=0.5)
    except _TRANSIENT_NETWORK_ERRORS as e:
        print(f"[datacite] HTTP/network error {e!r} for {doi}", file=sys.stderr)
        is_404 = isinstance(e, urllib.error.HTTPError) and e.code == 404
        if transient is not None and not is_404:
            transient.add(doi)
        return None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    attrs = obj.get("data", {}).get("attributes", {})
    creators = attrs.get("creators", []) or []
    authors = []
    for c in creators:
        name = c.get("name") or " ".join(
            filter(None, [c.get("givenName"), c.get("familyName")])
        )
        if name:
            authors.append(name)
    titles = attrs.get("titles", []) or []
    title = titles[0].get("title", "").strip() if titles else ""
    year = int(attrs.get("publicationYear") or 0)
    return PaperMeta(
        authors=authors,
        title=title,
        year=year,
        source="datacite",
    )


def verify_crossref(
    dois: list[str],
    refresh: bool = False,
    transient: Optional[set[str]] = None,
) -> dict[str, PaperMeta]:
    """Verify DOIs against Crossref (with a DataCite fallback on 404).

    ``transient``: see :func:`verify_arxiv`. A Crossref **404** is a
    definitive "not in Crossref" and is NOT transient — it falls through
    to DataCite and, if still unresolved, is a genuine §10-gated miss.
    Any other HTTP error (e.g. a 429/5xx that survived ``_http_get``'s
    retries) or network error is recorded as transient.
    """
    result: dict[str, PaperMeta] = {}
    for doi in dois:
        if _is_datacite_doi(doi):
            meta = _verify_datacite_one(doi, refresh=refresh, transient=transient)
            if meta is not None:
                result[doi] = meta
            continue
        url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='')}"
        crossref_404 = False
        try:
            raw = _http_get(url, refresh=refresh, sleep=0.5)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print(
                    f"[crossref] {doi} is not registered with Crossref; "
                    "trying DataCite",
                    file=sys.stderr,
                )
                crossref_404 = True
            else:
                print(f"[crossref] HTTP error {e!r} for {doi}", file=sys.stderr)
                if transient is not None:
                    transient.add(doi)
                continue
        except _TRANSIENT_NETWORK_ERRORS as e:
            print(f"[crossref] HTTP/network error {e!r} for {doi}", file=sys.stderr)
            if transient is not None:
                transient.add(doi)
            continue
        if crossref_404:
            # Fall through to DataCite — Zenodo / Figshare / Dryad
            # software & dataset DOIs are registered there.
            meta = _verify_datacite_one(doi, refresh=refresh)
            if meta is not None:
                result[doi] = meta
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        msg = obj.get("message", {})
        authors = [_crossref_author_name(a) for a in msg.get("author", [])]
        title_list = msg.get("title", [])
        title = title_list[0].strip() if title_list else ""
        year = 0
        for key in ("published-print", "published-online", "issued", "created"):
            parts = msg.get(key, {}).get("date-parts", [[0]])
            if parts and parts[0] and parts[0][0]:
                year = parts[0][0]
                break
        result[doi] = PaperMeta(
            authors=authors,
            title=title,
            year=year,
            source="crossref",
        )
    return result


# ---------------------------------------------------------------------------
# DIFF
# ---------------------------------------------------------------------------


def diff_citation(c: Citation, truth: PaperMeta) -> list[str]:
    """Return a list of human-readable issue strings (empty == OK)."""
    issues: list[str] = []
    truth_lasts = set(truth.last_names())

    claim_norm = _normalise(c.claim_block)
    # Strip leading/trailing apostrophes that stick to Python-string
    # literal tokens (e.g. ``'souto'`` → ``souto``) while keeping
    # interior apostrophes for names like O'Neill.
    claim_tokens = {t.strip("'") for t in claim_norm.split()}

    # Also split on hyphens so "Athey-Chetty-Imbens-Kang" matches each
    # component. We keep the unsplit version too so compound surnames
    # like "Tabord-Meehan" still match against themselves.
    hyphen_tokens = {t.strip("'") for t in re.split(r"[-\s]+", claim_norm)}

    # An author surname can carry the English possessive: "Arkhangelsky-
    # Samkov's Algorithm 1", "Han & Shah's estimator". ``strip("'")`` only
    # removes a trailing apostrophe, so "shah's" stayed unmatched and the
    # correctly-cited coauthor was reported missing. Strip a trailing "'s"
    # as well. This cannot hide a wrong attribution: the bare surname still
    # has to be one of the paper's real authors to count as present.
    possessive_tokens = {
        t[:-2]
        for t in (claim_tokens | hyphen_tokens)
        if t.endswith("'s") and len(t) > 2
    }
    all_claim_tokens = claim_tokens | hyphen_tokens | possessive_tokens

    # Count how many truth authors appear in the claim. If zero, this is
    # almost certainly a bare arXiv URL / reference field with no
    # attribution text — skip the "missing" check (we'd spuriously flag
    # every author). Phantom-name check still runs below; if something
    # pretending to be an author is on the claim line, that WILL flag.
    truth_present_in_claim = [
        a for a in truth.authors if _normalise(_last_name(a)) in all_claim_tokens
    ]
    is_bare_reference = len(truth_present_in_claim) == 0

    # Detect a bibtex / @article{...} block in the surrounding context.
    # The ±3-line window may NOT capture the leading ``author={...``
    # field of a multi-line bibtex literal (Python triple-quoted
    # strings spread the entry over 6+ lines). Use a broader marker
    # set so an entry whose author= line is one line outside the
    # window still registers as bibtex. We re-use this flag for both
    # the missing-author and phantom-author checks.
    _bibtex_markers = (
        "author={",
        "title={",
        "journal={",
        "booktitle={",
        "year={",
        "doi={",
        "volume={",
        "number={",
        "pages={",
        "publisher={",
        "@article{",
        "@inproceedings{",
        "@book{",
        "@misc{",
        "@techreport{",
        "@phdthesis{",
        "@software{",
        "@unpublished{",
        "@incollection{",
    )
    is_bibtex = any(m in c.claim_block for m in _bibtex_markers)

    # Detect meta-text that documents a citation FIX (CHANGELOG /
    # release-note prose like "previously listed `Seetharam, Liang` as
    # co-authors — those are invented names. Correct authors: ..."
    # or "corrected from \"Yan, X.\" to \"Tang, A.\""). The literal
    # incorrect names appear inside the claim block but are explicitly
    # marked as wrong. Phantom-author detection on this prose would
    # flag the just-fixed names — skip it.
    _fix_meta_markers = (
        "invented name",
        "invented co-authors",
        "fictional author",
        "previously listed",
        "corrected from",
        "was a misattribution",
        "wrong author",
        "incorrect author",
        "mis-attributed",
        "misattributed",
        "typo",
        # Retraction and audit narratives. A CHANGELOG entry that says
        # 'X was cited as "Wrong-Name YEAR"; the verified authors are ...'
        # necessarily *contains* the wrong attribution — that is the point
        # of writing it down. Flagging it forever would mean the only way
        # to keep the audit clean is to never document a citation fix.
        "fabricated",
        "hallucinated",
        "retraction",
        "the verified authors are",
        "verified authors",
        "refs verified",
    )
    _claim_block_lower = c.claim_block.lower()
    is_fix_meta = any(m in _claim_block_lower for m in _fix_meta_markers)

    # 1) missing truth authors (claim lacks someone actually on the paper)
    has_et_al = "et al" in claim_norm
    missing = [
        a for a in truth.authors if _normalise(_last_name(a)) not in all_claim_tokens
    ]
    # tolerate "et al." shorthand *only* when claim keeps the leading author(s)
    if missing and has_et_al:
        # require at least the first truth author to appear
        first = _normalise(_last_name(truth.authors[0])) if truth.authors else ""
        if first and first in claim_tokens:
            # acceptable shorthand
            missing = []
    if missing and not is_bare_reference and not is_bibtex and not is_fix_meta:
        # Bibtex blocks frequently span more than ±3 lines (Python
        # triple-quoted literals embed full entries), so a partial
        # author hit inside the window is not evidence of a real
        # omission — trust the structured ``author={...}`` field.
        # Fix-meta prose ("previously listed X — those are invented
        # names. Correct authors: Y, Z") deliberately mentions wrong
        # author tokens; skip the missing check there too.
        issues.append(f"missing author(s) in claim: {', '.join(missing)}")

    # 2) phantom authors — surnames in the leading part of the claim that
    #    aren't among truth authors. Restrict to a narrow span: between
    #    the nearest citation delimiter (;, —, →, em-dash, quotation mark,
    #    parenthesis) BEFORE the arXiv id and the id itself. This keeps
    #    multi-citation lines from cross-polluting each other.
    # Pick scope carefully:
    #   * In BibTeX blocks (``author={Last, First and ...}``) the comma
    #     separates last name from first name — disables phantom check.
    #   * In markdown tables (line starts with ``|``) each row is an
    #     independent citation, so only look at the id's own line.
    #   * Otherwise use the ±3-line claim block so author lists that
    #     spill onto the line above the id are still visible.
    # ``is_bibtex`` was computed above (shared with the missing-author
    # check). Reuse it so the two heuristics stay in sync.
    is_table_row = c.same_line.lstrip().startswith("|") and "|" in c.same_line[1:]
    if is_bibtex or is_fix_meta:
        # BibTeX 'Last, First' swaps cannot be disentangled without a
        # real parser; skip phantom detection entirely for this scope.
        # Fix-meta prose deliberately quotes wrong-author tokens
        # alongside the corrected authors — phantom detection there
        # would re-flag the literal names that the prose is correcting.
        full_scope = ""
    elif is_table_row:
        full_scope = c.same_line
    else:
        full_scope = c.claim_block or c.same_line
        # Isolate the citation's own paragraph/bullet to stop phantom
        # names from neighbouring bibliography entries leaking in.
        # Split first by blank lines, then by bullet/number list markers.
        paragraphs = re.split(r"\n\s*\n", full_scope)
        full_scope = next((p for p in paragraphs if c.id in p), full_scope)
        sub_chunks = re.split(r"\n(?=\s*(?:[-*•]|\d+\.)\s)", full_scope)
        full_scope = next((ch for ch in sub_chunks if c.id in ch), full_scope)
    before_id = full_scope.split(c.id, 1)[0]
    # Strip quoted *title* spans before phantom detection. In every
    # citation format the authors precede the title and the title is
    # wrapped in double quotes ("..." / “...”); an *invented* author
    # would still appear in author position OUTSIDE the quotes, so this
    # never weakens fabricated-author detection. What it does kill is the
    # dominant false-positive class: title words like
    # ``"... Efficient Instruments and Machine Learning"`` otherwise read
    # as "Instruments and Machine" → a faux "Surname and Surname" author
    # list, flagging "instruments" as a phantom. Removing the quoted span
    # makes the §10 gate robust to paper titles instead of requiring every
    # leaked title word to be hand-added to SURNAME_STOPWORDS.
    before_id = re.sub(r'"[^"]*"', " ", before_id)
    before_id = re.sub(r"“[^”]*”", " ", before_id)
    # Markdown emphasis is the same problem in a different costume. The
    # reference lists in ``docs/guides/*.md`` italicise titles rather than
    # quoting them:
    #
    #     - Wan, G., Lu, Y., Wu, Y., Hu, M. & Li, S. (2024).
    #       *Large Language Models for Causal Discovery: Current Landscape
    #       and Future Directions.*  arXiv:2402.11068.
    #
    # which leaks "Landscape" into the author position and flags it as a
    # phantom coauthor. Strip emphasised spans for exactly the reason the
    # quoted-span strip above gives: an invented author still appears
    # OUTSIDE the title markup, so fabricated-author detection is untouched.
    # Non-greedy and newline-aware, since these titles wrap across lines.
    before_id = re.sub(r"\*\*(.+?)\*\*", " ", before_id, flags=re.S)
    before_id = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", " ", before_id, flags=re.S)
    before_id = re.sub(r"(?<!\w)_(.+?)_(?!\w)", " ", before_id, flags=re.S)
    # Narrow the phantom-detection scope to discriminate multi-citation
    # text. We start from ``before_id`` (everything before this
    # citation's id) and chop off any earlier arXiv / NBER id matches —
    # their preceding author blocks belong to those other citations,
    # not this one. Then we further narrow on semicolon (the common
    # stacked-ref separator).
    # A parenthesised author-year citation that carries no id of its own
    # still belongs to a *different* paper. In
    #
    #     Extends conformal_cate (Lei-Candes 2021) along two axes
    #     highlighted by the 2025 systematic review ... (arXiv:2509.21660)
    #
    # "Lei-Candes 2021" is a correct citation — for conformal_cate, not for
    # 2509.21660, whose authors are Memmesheimer, Heuveline & Hesser. The
    # id-based chopping below cannot help because that citation has no id to
    # chop at. Same principle, different marker: drop complete "(Name YEAR)"
    # spans, which by construction cannot contain the id we are verifying.

    def _drop_other_paren_citations(text: str) -> str:
        # Keep the parenthetical that sits *immediately* before the id — that
        # one is this citation's own author block ("(Morgan & Winship 2020)
        # arXiv:2510.21110"). Everything earlier belongs to some other work.
        out, last_end = [], 0
        for m in re.finditer(r"\([^()]*\b(?:19|20|21)\d{2}[a-z]?\)", text):
            # ``before_id`` stops at the id *digits*, so the kind prefix
            # ("arXiv:", "NBER WP", "doi:") still sits between the
            # parenthetical and the id. Ignore it when testing adjacency —
            # otherwise "(Morgan & Winship 2020) arXiv:2510.21110" reads as
            # non-adjacent and this strips the citation's own author block.
            tail = re.sub(
                r"(?:ar\s*xiv|nber|working\s+paper|wp|doi)\s*[:.]?\s*$",
                "",
                text[m.end() :].strip(),
                flags=re.IGNORECASE,
            )
            adjacent = tail.strip(" \t\r\n.,;:—-") == ""
            out.append(
                text[last_end : m.end()]
                if adjacent
                else text[last_end : m.start()] + " "
            )
            last_end = m.end()
        out.append(text[last_end:])
        return "".join(out)

    # A quoted or emphasised span that *contains* the id leaves only an
    # unclosed opening marker in ``before_id``, so the paired strips above
    # cannot see it. This is the shape a retraction note takes:
    #
    #     cited *"Kiciman-Sharma 2025, arXiv 2402.11068"*. arXiv 2402.11068
    #     is **Wan, Lu, Wu, Hu & Li (2024)**
    #
    # Documenting a fixed misattribution necessarily reproduces it; without
    # this the only way to keep the audit clean would be to never write the
    # correction down. An odd marker count means the span runs past the id,
    # so everything from it onward is quoted material, not a claim.
    for marker in ('"', "*", "_"):
        if before_id.count(marker) % 2 == 1:
            before_id = before_id[: before_id.rfind(marker)]

    before_id = _drop_other_paren_citations(before_id)
    for other_re in (ARXIV_RE, NBER_RE, DOI_RE, _PANDOC_CITE_RE):
        other_matches = list(other_re.finditer(before_id))
        if other_matches:
            before_id = before_id[other_matches[-1].end() :]
    # Multi-citation reference fields stack 5+ citations in one string
    # (registry.py FunctionSpec.reference fields, software-paper bullet lists,
    # etc.). When prior citations don't carry a parseable id (no DOI /
    # arXiv / NBER number, e.g. "Lee, McCrary, Moreira and Porter (2022)
    # AER 112(10), 3260-3290."), the chop loop above can't separate
    # them. Detect the "(YYYY) ... Pages. " citation-boundary pattern
    # and cut at the LAST such boundary preceding the current id —
    # only the actual citation's leading authors then remain in scope.
    # NB the boundary uses ``re.DOTALL``-style spanning via ``[\s\S]``
    # because Python ``reference=("..." "...")`` string-concat blocks
    # split adjacent citations across lines with intervening
    # ``"\n    "`` quote / whitespace runs.
    cite_boundary = re.compile(
        r"\(\d{4}(?:[/-]\d{2,4})?\)"  # (2024)  or  (2022/2025)
        r"[^.]*?"  # journal name + volume/issue
        # (allow internal parens like
        #  "AER 112(10), 3260-3290")
        r"\.\s*"  # closing period
        r"(?:[\"'\s]|\\n)*"  # optional quotes/newlines
        # between concatenated string
        # literals
        r"(?=[A-Z][a-z])"  # next token is a capitalised
        # word (a real surname, not
        # an initial)
    )
    boundary_matches = list(cite_boundary.finditer(before_id))
    if boundary_matches:
        before_id = before_id[boundary_matches[-1].end() :]
    # Strip book-chapter editor/title segments: " In Editor1 & Editor2
    # (eds), Book Title (Series, Vol. N). " — none of those tokens are
    # the chapter's authors and they otherwise read as phantom names.
    # We allow editor initials with internal periods (`J. A.`) by
    # constraining the run on parens (`[^()]*?`) rather than periods,
    # then close on the optional series ``(...)``  + trailing ``.``.
    before_id = re.sub(
        r"\bIn\s+[^()]*?\(eds?\.?\)\s*,?\s*[^()]*?"
        r"(?:\s*\([^)]*\))?"  # optional "(Series, Vol. N)"
        r"\s*\.\s*",
        " ",
        before_id,
        flags=re.IGNORECASE,
    )
    # Narrow to the last clause. Semicolon is the usual stacked-reference
    # separator in English prose; this repo's planning docs are written in
    # Chinese, where the enumeration comma 、 and full stop 。 play the same
    # role. Without them, a "authors still to verify" list like
    #
    #     Abadie (2002 JASA)、Callaway & Li (2019 QE)、Frölich & Melly …
    #     `kan_dlate` 的 arXiv 2506.12765 作者归属必须核验后才能保留
    #
    # puts eight unrelated surnames in the claim block for an id whose sole
    # author is Charles Shaw, and every one of them reports as a phantom.
    clause_m = re.search(r"[;；。、]\s*[^;；。、]*$", before_id)
    head = clause_m.group(0) if clause_m else before_id
    head_tokens = set(_normalise(head).split())
    candidates: set[str] = set()
    # Detect Python-style PascalCase class names (e.g. ``FunctionSpec``,
    # ``DNCGNNDIDResult``, ``CausalForestResult``) so they can be
    # excluded as phantoms BEFORE _normalise() flattens their case
    # information. Heuristic: 3+ uppercase clusters separated by lowercase,
    # OR a token ending in a known type-suffix.
    _class_suffix_re = re.compile(
        r"(?:Result|Spec|Config|Output|Builder|Factory|Manager|"
        r"Handler|Wrapper|Adapter|Mixin|Base|Info|Fit|Estimator|"
        r"Test|Model|Bundle|Report)$"
    )
    _camel_internal_re = re.compile(r"^(?:[A-Z]+[a-z]+){2,}|^[A-Z]{3,}[A-Z][a-z]")
    for tok in SURNAME_RE.findall(head):
        # Skip obvious Python class identifiers before normalising
        if _class_suffix_re.search(tok) or _camel_internal_re.match(tok):
            continue
        # An all-caps token is an acronym, not a surname: venue names
        # ("IEEE DSAA 2016"), author initialisms ("CGS 2024" for
        # Callaway-Goodman-Bacon-Sant'Anna), method shorthands. Surnames in
        # this repo's prose are always Titlecase. This matters specifically
        # because acronyms are usually written next to a year, which is
        # author position under the bare-year rule below.
        if len(tok) >= 2 and tok.isupper():
            continue
        norm = _normalise(tok)
        # Possessive form: "StatsPAI's", "Imbens's". _normalise keeps the
        # apostrophe on purpose (O'Neill, Sant'Anna), so strip a trailing
        # "'s" here instead — a possessive surname is the same surname, and
        # without this the stopword list would need a second entry for every
        # word that ever appears possessively.
        if norm.endswith("'s") and len(norm) > 3:
            norm = norm[:-2]
        if norm in SURNAME_STOPWORDS:
            continue
        # Hyphen-compound titles (e.g. "Difference-in-Differences",
        # "Rank-Weighted") should not read as surnames when ANY part is
        # a known title-word stopword.
        if "-" in norm and any(part in SURNAME_STOPWORDS for part in norm.split("-")):
            continue
        # Hyphen-joined author lists (e.g. "Athey-Chetty-Imbens-Kang")
        # are a valid short form when 2+ components are truth authors.
        if "-" in norm:
            parts = [p for p in norm.split("-") if p]
            matches = sum(1 for p in parts if p in truth_lasts)
            if matches >= 2:
                continue
        if len(norm) < 3:
            continue
        candidates.add(norm)
    # drop ones that are actually real authors
    phantoms = candidates - truth_lasts
    # Also drop common non-author words that slip through:
    phantoms = {p for p in phantoms if p not in SURNAME_STOPWORDS}
    if phantoms and truth_lasts and not is_fix_meta:
        # A phantom counts as "used as an author" only when the surname
        # is directly followed by an author-list punctuation (comma-
        # initial, ampersand, "and", "et al.", opening paren). Covers
        # two scenarios:
        #   (a) some truth authors present + phantom alongside them
        #       (partial mismatch)
        #   (b) no truth author present at all but phantom in author
        #       position (pure wrong attribution — most damaging)
        # Use the diacritic-stripped head so commas/periods are preserved.
        head_dia = _strip_diacritics(head)
        actually_used: list[str] = []
        for p in sorted(phantoms):
            # The `(?-i:...)` inline flag locally disables IGNORECASE so
            # the "next-token must be capitalised" anchors actually
            # require an uppercase letter. Without it, IGNORECASE on the
            # outer flag would let ", which" match `,\s*[A-Z]\.?` (the
            # "w" in "which" matches the lowercased [A-Z]) — that was
            # the FP source for tokens like "ses" in "OLS SEs, which
            # was anti-conservative". Real author lists always have an
            # uppercase next token (initial, ampersand-then-name,
            # "and Surname", etc.).
            #
            # The bare-year alternative closes the hole that let all three
            # of the June 2026 fabrications through this gate. StatsPAI's
            # house citation style is ``(Lastname-Lastname YEAR, arXiv ID)``
            # — "(Kiciman-Sharma 2025, arXiv 2402.11068)",
            # "(Sharma-Xue 2025)", "(Wüthrich-Zhu 2025, arXiv 2505.09706)".
            # A surname followed by a bare year matched none of the markers
            # above: "(" only fires for "Smith (2020)", and the comma form
            # needs an initial after it, not a digit. So the auditor
            # correctly identified the phantom, then discarded it for not
            # being "in author position" — in the one position this repo
            # actually writes authors in. Surname + 4-digit year is
            # unambiguous in citation prose, and the token has already
            # survived stopword, length, class-name and title-word filters
            # before it reaches here.
            patt = re.compile(
                rf"\b{re.escape(p)}\b"  # surname
                rf"\s*"
                rf"(?:"
                rf"  ,\s*(?-i:[A-Z])\.?"  # ", J." / ", J"
                rf"  | \s*&\s*(?-i:[A-Z])"  # " & Smith"
                rf"  | \s+and\s+(?-i:[A-Z][a-z])"  # " and Smith"
                rf"  | \s+et\s+al"  # " et al"
                rf"  | \s*\("  # " ("
                rf"  | \s+(?:19|20|21)\d{{2}}\b"  # " 2025" — see below
                rf")",
                re.IGNORECASE | re.VERBOSE,
            )
            if patt.search(head_dia):
                actually_used.append(p)
        if actually_used:
            issues.append(
                f"claim cites non-author surname(s): "
                f"{', '.join(actually_used)} "
                f"(truth authors: {', '.join(sorted(truth_lasts))})"
            )

    # 3) year mismatch check disabled — too noisy in free-form text.
    #    arXiv submission year vs journal publication year routinely
    #    differ by 1-5 years, and when multiple citations sit on one
    #    line we cannot reliably attribute a year token to the right
    #    paper. Author mismatches alone catch the real errors; if the
    #    authors are right, the year is almost always right too.

    return issues


# ---------------------------------------------------------------------------
# REPORT
# ---------------------------------------------------------------------------


def build_report(
    verdicts: list[Verdict],
    transient_keys: Optional[set[tuple[str, str]]] = None,
) -> str:
    """Markdown report. ``transient_keys`` are the ``(kind, id)`` whose
    source could not be read (network, throttling, a bot-check page):
    they are listed apart as *not verified*, not as missing."""
    transient_keys = transient_keys or set()
    ok = [v for v in verdicts if v.status == "ok"]
    mismatch = [v for v in verdicts if v.status == "mismatch"]
    unverified = [
        v
        for v in verdicts
        if v.status == "unresolved"
        and (v.citation.kind, v.citation.id) in transient_keys
    ]
    unresolved = [
        v
        for v in verdicts
        if v.status == "unresolved"
        and (v.citation.kind, v.citation.id) not in transient_keys
    ]
    known_unresolvable = [
        v
        for v in unresolved
        if (v.citation.kind, v.citation.id) in _KNOWN_UNRESOLVABLE_DOIS
    ]

    lines = [
        "# StatsPAI Citation Audit Report",
        "",
        f"Scanned citations: **{len(verdicts)}** total | "
        f"✅ OK: **{len(ok)}** | "
        f"⚠️ MISMATCH: **{len(mismatch)}** | "
        f"❓ UNRESOLVED: **{len(unresolved)}** "
        f"(of which **{len(known_unresolvable)}** are known-unresolvable — "
        "documented legacy ids; see `tools/audit_citations.py:_KNOWN_UNRESOLVABLE_DOIS`)"
        + (
            f" | 🚫 NOT VERIFIED: **{len(unverified)}** (source unreachable "
            f"this run: {', '.join(sorted({v.citation.kind for v in unverified}))})"
            if unverified
            else ""
        ),
        "",
        "Source: arXiv API (batch), NBER HTML meta, Crossref API.",
        "All responses cached under `tools/.citation_cache/`.",
        "",
    ]

    if mismatch:
        lines.append("## ⚠️ MISMATCH — needs correction\n")
        lines.append("| kind | id | file:line | issue | truth authors | truth year |")
        lines.append("|------|------|-----------|-------|---------------|------------|")
        for v in sorted(mismatch, key=lambda x: (x.citation.kind, x.citation.id)):
            c, t = v.citation, v.truth
            assert t is not None
            issues_md = "<br>".join(v.issues)
            truth_auth = ", ".join(t.authors[:5]) + (" …" if len(t.authors) > 5 else "")
            lines.append(
                f"| {c.kind} | `{c.id}` | `{c.file}:{c.line}` | "
                f"{issues_md} | {truth_auth} | {t.year} |"
            )
        lines.append("")

    if unverified:
        lines.append("## 🚫 NOT VERIFIED — the source could not be read this run\n")
        lines.append(
            "Network error, throttling, or a page without citation metadata "
            "(e.g. a bot check served to the CI runner). These citations were "
            "**not checked**; run the audit locally to verify them.\n"
        )
        lines.append("| kind | id | file:line |")
        lines.append("|------|------|-----------|")
        for v in sorted(unverified, key=lambda x: (x.citation.kind, x.citation.id)):
            c = v.citation
            lines.append(f"| {c.kind} | `{c.id}` | `{c.file}:{c.line}` |")
        lines.append("")

    if unresolved:
        lines.append("## ❓ UNRESOLVED — primary source returned nothing\n")
        lines.append("| kind | id | file:line |")
        lines.append("|------|------|-----------|")
        for v in sorted(unresolved, key=lambda x: (x.citation.kind, x.citation.id)):
            c = v.citation
            lines.append(f"| {c.kind} | `{c.id}` | `{c.file}:{c.line}` |")
        lines.append("")

    lines.append(f"## ✅ OK ({len(ok)})\n")
    lines.append("<details><summary>Expand to see all passing citations</summary>\n")
    lines.append("| kind | id | file:line | truth authors | year |")
    lines.append("|------|------|-----------|---------------|------|")
    for v in sorted(ok, key=lambda x: (x.citation.kind, x.citation.id)):
        c, t = v.citation, v.truth
        assert t is not None
        truth_auth = ", ".join(t.authors[:3]) + (" …" if len(t.authors) > 3 else "")
        lines.append(
            f"| {c.kind} | `{c.id}` | `{c.file}:{c.line}` | "
            f"{truth_auth} | {t.year} |"
        )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roots",
        nargs="+",
        default=list(DEFAULT_ROOTS),
        help="Directories to scan (default: src docs)",
    )
    parser.add_argument(
        "--kinds",
        nargs="+",
        default=["arxiv", "nber", "doi"],
        choices=["arxiv", "nber", "doi"],
        help="Which citation kinds to verify",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="Output markdown report path",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Bypass the HTTP cache",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Also dump structured verdicts to this JSON path",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Also exit non-zero if any citation is unresolved "
        "(default: only mismatches fail)",
    )
    args = parser.parse_args(argv)

    roots = [REPO_ROOT / r for r in args.roots]
    missing = [r for r in roots if not r.exists()]
    if missing:
        print(f"error: roots do not exist: {missing}", file=sys.stderr)
        return 2

    print(f"scanning {len(roots)} roots for citations …", file=sys.stderr)
    citations = extract_citations(roots)
    print(f"  found {len(citations)} citation occurrences", file=sys.stderr)

    by_kind: dict[str, list[Citation]] = {"arxiv": [], "nber": [], "doi": []}
    for c in citations:
        by_kind[c.kind].append(c)

    for kind, items in by_kind.items():
        unique = sorted({c.id for c in items})
        print(
            f"  {kind}: {len(items)} occurrences / {len(unique)} unique",
            file=sys.stderr,
        )

    truth: dict[tuple[str, str], PaperMeta] = {}
    # Ids whose primary source couldn't be reached (rate limit / network)
    # rather than genuinely missing. Keyed (kind, id) for the exit logic.
    transient_keys: set[tuple[str, str]] = set()
    if "arxiv" in args.kinds and by_kind["arxiv"]:
        ids = sorted({c.id for c in by_kind["arxiv"]})
        print(f"verifying {len(ids)} arXiv ids …", file=sys.stderr)
        transient_arxiv: set[str] = set()
        t = verify_arxiv(ids, refresh=args.refresh, transient=transient_arxiv)
        for k, v in t.items():
            truth[("arxiv", k)] = v
        transient_keys |= {("arxiv", i) for i in transient_arxiv}
        print(f"  resolved {len(t)}/{len(ids)}", file=sys.stderr)
    if "nber" in args.kinds and by_kind["nber"]:
        ids = sorted({c.id for c in by_kind["nber"]})
        print(f"verifying {len(ids)} NBER working papers …", file=sys.stderr)
        transient_nber: set[str] = set()
        t = verify_nber(ids, refresh=args.refresh, transient=transient_nber)
        for k, v in t.items():
            truth[("nber", k)] = v
        transient_keys |= {("nber", i) for i in transient_nber}
        print(f"  resolved {len(t)}/{len(ids)}", file=sys.stderr)
    if "doi" in args.kinds and by_kind["doi"]:
        ids = sorted({c.id for c in by_kind["doi"]})
        print(f"verifying {len(ids)} DOIs …", file=sys.stderr)
        transient_doi: set[str] = set()
        t = verify_crossref(ids, refresh=args.refresh, transient=transient_doi)
        for k, v in t.items():
            truth[("doi", k)] = v
        transient_keys |= {("doi", i) for i in transient_doi}
        print(f"  resolved {len(t)}/{len(ids)}", file=sys.stderr)

    verdicts: list[Verdict] = []
    for c in citations:
        if (c.kind, c.id) in _KNOWN_UNRESOLVABLE_DOIS:
            verdicts.append(
                Verdict(
                    citation=c,
                    truth=None,
                    status="unresolved",
                    issues=[
                        "known unresolvable: upstream (Crossref / DataCite) "
                        "does not return metadata for this legacy DOI; "
                        "see _KNOWN_UNRESOLVABLE_DOIS in tools/audit_citations.py"
                    ],
                )
            )
            continue
        t = truth.get((c.kind, c.id))
        if t is None:
            verdicts.append(Verdict(citation=c, truth=None, status="unresolved"))
            continue
        issues = diff_citation(c, t)
        status = "mismatch" if issues else "ok"
        verdicts.append(Verdict(citation=c, truth=t, status=status, issues=issues))

    report = build_report(verdicts, transient_keys)
    out_path = Path(args.out)
    out_path.write_text(report, encoding="utf-8")
    print(f"wrote {out_path}", file=sys.stderr)

    if args.json_out:
        payload = []
        for v in verdicts:
            payload.append(
                {
                    "status": v.status,
                    "issues": v.issues,
                    "citation": asdict(v.citation),
                    "truth": asdict(v.truth) if v.truth else None,
                }
            )
        Path(args.json_out).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"wrote {args.json_out}", file=sys.stderr)

    n_mismatch = sum(1 for v in verdicts if v.status == "mismatch")
    n_unresolved = sum(1 for v in verdicts if v.status == "unresolved")
    n_ok = sum(1 for v in verdicts if v.status == "ok")
    # Split unresolved into genuine misses (source reachable, id absent —
    # a real §10 problem) vs transient (source unreachable / throttled —
    # an infrastructure hiccup, not a fabricated citation) vs known-
    # unresolvable (the upstream source does not return metadata for this
    # legacy id, but the citation itself is correct — see
    # ``_KNOWN_UNRESOLVABLE_DOIS`` at the top of this module).
    n_unresolved_known = sum(
        1
        for v in verdicts
        if v.status == "unresolved"
        and (v.citation.kind, v.citation.id) in _KNOWN_UNRESOLVABLE_DOIS
    )
    n_unresolved_transient = sum(
        1
        for v in verdicts
        if v.status == "unresolved"
        and (v.citation.kind, v.citation.id) in transient_keys
    )
    n_unresolved_genuine = n_unresolved - n_unresolved_transient - n_unresolved_known
    print(
        f"summary: {n_ok} ok / {n_mismatch} mismatch / {n_unresolved} unresolved "
        f"({n_unresolved_genuine} genuine / {n_unresolved_transient} transient / "
        f"{n_unresolved_known} known-unresolvable)",
        file=sys.stderr,
    )

    if n_mismatch:
        return 1
    if args.strict and n_unresolved_genuine:
        return 1
    if args.strict and n_unresolved_transient:
        # Every unresolved id was a transient upstream failure (rate
        # limit / network), not a citation defect. Signal a soft failure
        # (exit 2) so CI can warn-and-pass instead of blocking a merge on
        # an arXiv / Crossref outage — see the exit-code contract in
        # tests/test_audit_citations.py.
        print(
            f"strict: {n_unresolved_transient} citation(s) unresolved due to "
            "transient upstream errors (rate limit / network / a page without "
            "citation metadata) — soft failure "
            "(exit 2)",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
