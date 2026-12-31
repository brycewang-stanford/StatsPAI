#!/usr/bin/env python
"""New R and Stata packages that may cover a function without a reference.

The parity ledgers say "no R or Stata implementation was found" for some
functions. Packages keep appearing, so the sentence is true on the day of the
search only. This script reads the catalogues (SSC, CRAN and the Stata
repositories on GitHub with a star) and prints what
``scripts/parity_catalogue/seen.json`` does not hold yet, with a star on the
titles that touch a topic or a name of ours. CRAN is reduced to those titles;
SSC and GitHub are not, because titles there are short and a filter missed
``grf_stata`` for a year. It looks for increments and does not reopen what was
compared.

    python scripts/parity_catalogue_scan.py            # what is new
    python scripts/parity_catalogue_scan.py --update   # after looking at it

Read each new title: run the package if it computes one of our quantities, and
change the ledger entry. Then ``--update`` stores the titles and the date, and
``scripts/build_parity_index.py`` carries that date into the claim of
``sp.parity_summary()``.

Exit code: 0 nothing new, 1 new titles, 2 a catalogue could not be read.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SEEN = ROOT / "scripts" / "parity_catalogue" / "seen.json"
AGENT = {"User-Agent": "parity-catalogue-scan"}

SSC = "https://ideas.repec.org/s/boc/bocode{}.html"
CRAN = "https://cran.r-project.org/web/packages/available_packages_by_name.html"
GITHUB = "https://api.github.com/search/repositories?"

#: Topics of the functions that have no reference in R, in Stata or in both.
TOPICS = (
    r"threshold (auto|vec)|setar|tvar\b|conditional duration|seasonal unit root",
    r"beveridge|global var|gvar\b|factor.augmented|spectral|coheren|eacf|extended auto",
    r"mixed.data|midas|mixed.frequency|reconcil|stochastic volat|particle filter",
    r"horseshoe|bayes factor|changepoint|bayesian (synthetic|causal|model)",
    r"causal forest|generalized random forest|meta.?learner|heterogeneous treatment",
    r"uplift|policy learning|policy tree|off.policy|bandit|dynamic treatment",
    r"rosenbaum|full match|optimal match|cardinality match|fine balance|overlap weight",
    r"causal discovery|directed acyclic|do.calculus|\bdag\b|causal graph",
    r"weak (instrument|identification)|invalid instrument|instrument validity",
    r"recentered|formula instrument|shift.share|marginal treatment effect",
    r"dyad|network|centrality|pagerank|community detection|interference|spillover",
    r"conformal|prediction.powered|calibration of prediction",
    r"tmle|targeted (maximum|minimum|learning)|longitudinal g|marginal structural",
    r"mendelian|pleiotropy",
    r"synthetic control|distributional synthetic|matrix completion|geo.?lift",
    r"difference.in.difference|diff.in.diff|staggered|event.stud|triple diff",
    r"continuous treatment|quantile treatment|changes.in.changes|parallel trend",
    r"bunching|\bnotch|regression discontinuity|kink design",
    r"mediation|negative control|proximal|surrogate (index|outcome)|principal strat",
    r"disparit|fairness|gap.clos|transportab|generaliz.* trial|measurement error",
    r"multimodal|critical bandwidth|silverman|shape.constrain|conditional density",
    r"experimental design|switchback|cluster.random|adaptive trial|optimal design",
    r"production function|demand estimation|\bblp\b|dynamic discrete choice|auction",
    r"adverse selection|moral hazard|insurance market",
    r"text as treatment|llm|language model",
)


def _get(url: str, headers: Dict[str, str] | None = None) -> str:
    request = urllib.request.Request(url, headers={**AGENT, **(headers or {})})
    for wait in (3, 20, 0):
        try:
            with urllib.request.urlopen(request, timeout=90) as reply:
                return str(reply.read().decode("utf-8", errors="replace"))
        except OSError:
            if not wait:
                raise
            time.sleep(wait)
    raise AssertionError("unreachable")


def _ssc_page(page: int) -> str:
    """One page of the listing; "" after the last."""
    try:
        return _get(SSC.format("" if page == 1 else page))
    except urllib.error.HTTPError as error:
        if error.code == 404 and page > 1:
            return ""
        raise


def read_ssc(since: str) -> Dict[str, str]:
    """Name -> title of every SSC package, from the IDEAS listing."""
    out: Dict[str, str] = {}
    with ThreadPoolExecutor(6) as pool:
        for text in pool.map(_ssc_page, range(1, 61)):
            for row in re.findall(r'/c/boc/bocode/[a-z0-9]+\.html">([^<]+)', text):
                name, _, title = html.unescape(row).partition(":")
                out[name.strip()] = re.sub(r"\s+", " ", title).strip()
    return out


def read_cran(since: str) -> Dict[str, str]:
    """Name -> title of every CRAN package."""
    rows = re.findall(
        r'packages/[^"]+/index\.html"><span class="CRAN">([^<]+)</span></a></td>'
        r"\s*<td>(.*?)</td>",
        _get(CRAN),
        flags=re.S,
    )
    return {n: re.sub(r"\s+", " ", html.unescape(t)).strip() for n, t in rows}


def _github_window(first: dt.date, last: dt.date) -> Dict[str, str]:
    """The Stata repositories with a star last pushed between two dates. The
    search returns 1,000 results at most, so a larger window is halved."""
    token = os.environ.get("GITHUB_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    out: Dict[str, str] = {}
    for page in range(1, 11):
        query = {
            "q": f"language:Stata stars:>=1 pushed:{first}..{last}",
            "per_page": 100,
            "page": page,
        }
        reply = json.loads(_get(GITHUB + urllib.parse.urlencode(query), headers))
        time.sleep(2.2 if token else 6.5)  # 30 or 10 searches a minute
        if reply["total_count"] > 1000 and last > first:
            middle = first + (last - first) // 2
            return {
                **_github_window(first, middle),
                **_github_window(middle + dt.timedelta(days=1), last),
            }
        for item in reply["items"]:
            out[item["full_name"]] = (item["description"] or "").strip()
        if len(reply["items"]) < 100:
            break
    return out


def read_github(since: str) -> Dict[str, str]:
    """Name -> description of the Stata repositories pushed since a date."""
    return _github_window(dt.date.fromisoformat(since), dt.date.today())


SOURCES: Dict[str, Callable[[str], Dict[str, str]]] = {
    "SSC": read_ssc,
    "CRAN": read_cran,
    "GitHub": read_github,
}


def names_without_reference(root: Path = ROOT) -> List[str]:
    """Functions whose ledger entry says that no implementation was found."""
    out = set()
    for folder, key in (("parity_ceiling", "kind"), ("parity_second_side", "status")):
        for path in (root / "scripts" / folder).glob("*.json"):
            for fn, meta in json.loads(path.read_text(encoding="utf-8")).items():
                if meta.get(key) in ("no_reference", "python_reference_only"):
                    out.add(fn)
    return sorted(out)


def pattern(names: List[str]) -> "re.Pattern[str]":
    """The topics, and each name of five letters or more as it is spelled in a
    title (``dyadic_regression``: dyadicregression, dyadic regression)."""
    own = [r"\b" + n.replace("_", "[ _.-]?") + r"\b" for n in names if len(n) > 4]
    return re.compile("|".join([*TOPICS, *own]), re.I)


def matching(titles: Dict[str, str], rx: "re.Pattern[str]") -> Dict[str, str]:
    return {n: t for n, t in sorted(titles.items()) if rx.search(f"{n} {t}")}


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="store what was seen")
    args = parser.parse_args(argv)
    seen: Dict[str, Any] = (
        json.loads(SEEN.read_text(encoding="utf-8"))
        if SEEN.exists()
        else {"searched_on": "2010-01-01", "catalogues": {}}
    )
    rx = pattern(names_without_reference())
    status, store = 0, {}
    for source, read in SOURCES.items():
        old = seen["catalogues"].get(source, {"size": 0, "names": []})
        try:
            titles = read(seen["searched_on"])
        except OSError as error:
            print(f"{source}: could not be read ({error})", file=sys.stderr)
            return 2
        # GitHub is read since a date, the other two whole
        if source != "GitHub" and len(titles) < max(1000, 0.9 * old["size"]):
            print(
                f"{source}: only {len(titles)} titles, page changed?", file=sys.stderr
            )
            return 2
        hits = matching(titles, rx)
        kept = hits if source == "CRAN" else titles
        new = {n: t for n, t in sorted(kept.items()) if n not in set(old["names"])}
        print(f"{source}: {len(titles)} titles, {len(new)} new")
        for name, title in new.items():
            print(f"  {'*' if name in hits else ' '} {name}: {title[:150]}")
        status = 1 if new else status
        store[source] = {
            "size": len(titles),
            "names": sorted(set(old["names"]) | set(kept)),
        }
    if args.update:
        SEEN.parent.mkdir(exist_ok=True)
        payload = {"searched_on": dt.date.today().isoformat(), "catalogues": store}
        SEEN.write_text(json.dumps(payload, indent=0) + "\n", encoding="utf-8")
        print(f"stored in {SEEN.relative_to(ROOT)}")
        return 0
    return status


if __name__ == "__main__":
    raise SystemExit(main())
