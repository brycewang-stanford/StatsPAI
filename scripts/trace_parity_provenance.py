#!/usr/bin/env python3
"""Call-trace audit: which implementation does each Track A row exercise?

A Track A parity row compares a StatsPAI number against an R (or Stata)
reference on identical bytes.  That comparison is evidence about a
*StatsPAI-native algorithm* only if the StatsPAI side actually ran one.  A
row whose Python side hands the computation to the R reference itself
(``backend="honestdid"``), to a port maintained by the method's authors
(``rdrobust``'s Python package), or to a third-party Python estimation
library (``linearmodels``) is still useful -- it checks the wrapper,
argument mapping and conventions -- but it is a different kind of
evidence and must be counted separately.

Reading the module source is not enough to decide this: a public
function can delegate internally (``sp.panel(method="fe")`` fits through
``linearmodels``).  So this script *runs* every Track A Python module,
with its outputs redirected to a scratch directory so no committed
fixture is touched, under a profiler that records

* every call that crosses from ``statspai`` code into a non-StatsPAI
  package other than the numerical substrate (NumPy, SciPy, pandas and
  the standard library), and
* every subprocess launched (an ``Rscript`` launch is a reference
  backend by definition).

The trace is bound to what it describes. For each module it records the
SHA-256 of the module script, of every StatsPAI source file whose code ran
while the module estimated (imports of ``statspai`` itself happen before
the profiler starts, so the set is the estimation path, not the package),
and of the committed ``<module>_py.json`` result, plus the versions of the
packages the module crossed into. Changing *any* of those files -- including
an internal delegation change behind an unchanged entry script -- makes the
trace stale, and the contract test refuses it until the module is re-traced.

The result is ``tests/r_parity/results/_implementation_trace.json``.
``--ledger orig`` runs the same audit over the original-data ledger
(``tests/orig_parity/``), writing
``tests/orig_parity/results/_implementation_trace.json``; its contract test
is ``tests/test_orig_parity_native_contract.py``.
``tests/test_parity_implementation_provenance.py`` then asserts that the
hand-registered classification in
``tests/r_parity/compare.py::IMPLEMENTATION_PROVENANCE`` agrees with the
trace, so a module cannot silently change evidence type. A package that is
neither substrate nor in ``KNOWN`` classifies the module as
``unclassified`` -- it must be reviewed and added, never assumed native.

Usage::

    python scripts/trace_parity_provenance.py            # all modules
    python scripts/trace_parity_provenance.py 10 21 35   # selected
    python scripts/trace_parity_provenance.py --ledger orig   # orig-data ledger
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PARITY = REPO / "tests" / "r_parity"

#: The two same-byte ledgers the audit covers: directory, the env var that
#: redirects its result writes, and where its trace is written.
LEDGERS = {
    "r": {
        "dir": "tests/r_parity",
        "env": "STATSPAI_R_PARITY_RESULTS_DIR",
    },
    "orig": {
        "dir": "tests/orig_parity",
        "env": "STATSPAI_ORIG_PARITY_RESULTS_DIR",
    },
}
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from ascii_source import normalized_source_bytes  # noqa: E402

OUT = PARITY / "results" / "_implementation_trace.json"

#: Packages that are numerical substrate, not estimator implementations.
#: Calls into these never change a row's evidence type.
SUBSTRATE = (
    "numpy",
    "scipy",
    "pandas",
    "numba",
    "llvmlite",
    "patsy",
    "formulaic",
    "dateutil",
    "pytz",
    "tzdata",
    "joblib",
    "threadpoolctl",
    "matplotlib",
    "packaging",
    "typing_extensions",
    "importlib_metadata",
    "_distutils_hack",
    "cloudpickle",
)

#: Packages whose *estimators* would make a row a third-party or official-port
#: row.  Anything else outside the substrate is also recorded (unknown
#: packages are surfaced, never silently ignored).
KNOWN = {
    "rdrobust": "official_python_port",
    "rddensity": "official_python_port",
    "rdd": "official_python_port",
    "linearmodels": "third_party_python",
    "statsmodels": "third_party_python",
    "pyfixest": "third_party_python",
    "econml": "third_party_python",
    "doubleml": "third_party_python",
    "lifelines": "third_party_python",
    "sklearn": "nuisance_learner",
    "lightgbm": "nuisance_learner",
    "xgboost": "nuisance_learner",
}


def _top_package(filename: str) -> str | None:
    """Top-level package of a code object's file, or None for stdlib/builtin."""
    parts = Path(filename).parts
    if "site-packages" in parts:
        i = parts.index("site-packages")
        if i + 1 < len(parts):
            name = parts[i + 1]
            return name[:-3] if name.endswith(".py") else name
    return None


#: The release number in ``statspai/__init__.py`` is metadata, not part of
#: any estimation path; without this, every version bump staled the traces
#: of the modules that import through the package root (ten Track A modules
#: and one original-data module at 1.32.0). Any other edit to the file
#: still stales them.
_VERSION_LINE = re.compile(rb'(?m)^__version__ = "[^"]*"$')


def _sha256(path: Path) -> str:
    # Hashed ASCII-normalized, as the JSS archive ships source files
    # (scripts/ascii_source.py), so the freshness check also holds there.
    data = normalized_source_bytes(path)
    if path.name == "__init__.py" and path.parent.name == "statspai":
        data = _VERSION_LINE.sub(b'__version__ = "<release>"', data)
    return hashlib.sha256(data).hexdigest()


def _ledger_dir(ledger: str, root: Path = REPO) -> Path:
    return root / LEDGERS[ledger]["dir"]


def trace_path(ledger: str = "r", root: Path = REPO) -> Path:
    return _ledger_dir(ledger, root) / "results" / "_implementation_trace.json"


def _run_one(module_path: Path) -> dict:
    """Execute one Track A module in-process under the boundary profiler."""
    src_root = str(REPO / "src" / "statspai")
    # The sp.* input shim converts polars / Arrow frames and passes pandas
    # arguments through by identity (tests/test_frame_input.py), so it is
    # not part of the estimation path these modules exercise. Its return
    # step and the result tables' tidy() / glance() go through
    # _frame_output.py, which in the default pandas mode returns the value
    # itself (tests/test_frame_output.py).
    frame_shim = str(REPO / "src" / "statspai" / "_frame_input.py")
    frame_out = str(REPO / "src" / "statspai" / "_frame_output.py")
    calls: Counter = Counter()
    exercised: set = set()
    launched: list[list[str]] = []

    real_popen_init = subprocess.Popen.__init__

    def popen_spy(self, args, *a, **kw):  # noqa: ANN001
        argv = [str(x) for x in (args if isinstance(args, (list, tuple)) else [args])]
        launched.append(argv)
        return real_popen_init(self, args, *a, **kw)

    def profiler(frame, event, arg):  # noqa: ANN001
        if event != "call":
            return
        callee = frame.f_code.co_filename
        if callee.startswith(src_root):
            if callee not in (frame_shim, frame_out):
                exercised.add(callee)
            return
        caller = frame.f_back
        if caller is None or not caller.f_code.co_filename.startswith(src_root):
            return
        pkg = _top_package(callee)
        if pkg is None or pkg.split(".")[0] in SUBSTRATE:
            return
        qual = getattr(frame.f_code, "co_qualname", frame.f_code.co_name)
        mod = frame.f_globals.get("__name__", pkg)
        where = caller.f_code.co_filename[len(src_root) + 1 :]
        calls[(pkg, f"{mod}.{qual}", where)] += 1

    t0 = time.perf_counter()
    subprocess.Popen.__init__ = popen_spy  # type: ignore[method-assign]
    old_argv, old_path = sys.argv, list(sys.path)
    sys.argv = [str(module_path)]
    sys.path.insert(0, str(module_path.parent))
    error = None
    # Import the package before profiling starts: the files recorded as
    # exercised are then the ones on this module's estimation path, not
    # every module ``import statspai`` loads.
    import statspai  # noqa: F401

    sys.setprofile(profiler)
    try:
        runpy.run_path(str(module_path), run_name="__main__")
    except SystemExit:
        pass
    except Exception as exc:  # recorded, never swallowed silently
        error = f"{type(exc).__name__}: {exc}"
    finally:
        sys.setprofile(None)
        subprocess.Popen.__init__ = real_popen_init  # type: ignore[method-assign]
        sys.argv, sys.path[:] = old_argv, old_path

    boundary = [
        {"package": p, "callee": c, "caller": w, "n": n}
        for (p, c, w), n in sorted(calls.items())
    ]
    r_launch = [a for a in launched if any("Rscript" in x or x == "R" for x in a[:1])]
    packages = sorted({b["package"] for b in boundary})
    versions = {}
    from importlib import metadata

    for pkg in packages + ["numpy", "scipy", "pandas", "scikit-learn"]:
        dist = {"sklearn": "scikit-learn"}.get(pkg, pkg)
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[dist] = None
    repo = str(REPO) + os.sep
    return {
        "seconds": round(time.perf_counter() - t0, 2),
        "error": error,
        "boundary_calls": boundary,
        "packages": packages,
        "rscript_launches": len(r_launch),
        "subprocesses": [a[:2] for a in launched],
        "exercised_sources": {
            f[len(repo) :].replace(os.sep, "/"): _sha256(Path(f))
            for f in sorted(exercised)
            if f.endswith(".py") and Path(f).exists()
        },
        "dependency_versions": versions,
    }


def stale_reasons(stem: str, rec: dict, root: Path = REPO, ledger: str = "r") -> list:
    """Why a module's trace no longer describes the current tree ([] if current).

    The trace is stale if the entry script, any StatsPAI file on the traced
    estimation path, or the committed result changed since it was recorded,
    or if the trace predates exercised-source recording.
    """
    parity = _ledger_dir(ledger, root)
    reasons = []
    script = parity / f"{stem}.py"
    if rec.get("source_sha256") != (_sha256(script) if script.exists() else None):
        reasons.append(f"entry script {script.relative_to(root)} changed")
    sources = rec.get("exercised_sources")
    if not sources:
        reasons.append("trace predates exercised-source recording")
    else:
        for rel, digest in sources.items():
            path = root / rel
            if not path.exists() or _sha256(path) != digest:
                reasons.append(f"{rel} changed")
    result = parity / "results" / f"{stem}_py.json"
    if "result_sha256" not in rec or rec["result_sha256"] != (
        _sha256(result) if result.exists() else None
    ):
        reasons.append(f"result {result.relative_to(root)} changed")
    return reasons


def _worker(stem: str, scratch: str, ledger: str = "r") -> dict:
    """Run one module in a fresh interpreter so imports and state don't leak."""
    parity = _ledger_dir(ledger)
    env = dict(os.environ)
    env[LEDGERS[ledger]["env"]] = str(Path(scratch) / "results")
    Path(scratch, "results").mkdir(parents=True, exist_ok=True)
    env["STATSPAI_R_PARITY_DATA_DIR"] = str(Path(scratch) / "data")
    # Parity results are produced without the optional Rust kernels.
    env.setdefault("STATSPAI_SKIP_RUST", "1")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "src"), str(parity), env.get("PYTHONPATH", "")]
    )
    env.setdefault("MPLBACKEND", "Agg")
    proc = subprocess.run(
        [sys.executable, __file__, "--child", stem, "--ledger", ledger],
        cwd=parity,
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    marker = "@@TRACE@@"
    for line in proc.stdout.splitlines():
        if line.startswith(marker):
            return json.loads(line[len(marker) :])
    return {
        "error": f"child exited {proc.returncode}: {proc.stderr[-2000:]}",
        "boundary_calls": [],
        "packages": [],
        "rscript_launches": 0,
        "subprocesses": [],
    }


#: Reproducibility tolerance of a rerun against the committed result.
REPRO_TOL = 1e-9


def _numeric_gaps(old, new, path: str = "") -> list:
    """Paths where two result JSONs differ: numbers beyond ``REPRO_TOL``
    (relative, floored at 1), or keys / lengths that do not match."""
    if isinstance(old, dict) and isinstance(new, dict):
        gaps = [f"{path}/{k}: missing" for k in old.keys() ^ new.keys()]
        for k in old.keys() & new.keys():
            gaps += _numeric_gaps(old[k], new[k], f"{path}/{k}")
        return gaps
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{path}: length {len(old)} -> {len(new)}"]
        return [
            g
            for i, (a, b) in enumerate(zip(old, new))
            for g in _numeric_gaps(a, b, f"{path}[{i}]")
        ]
    num = (int, float)
    if isinstance(old, num) and isinstance(new, num) and not isinstance(old, bool):
        if old != new and not abs(old - new) <= REPRO_TOL * max(1.0, abs(old)):
            return [f"{path}: {old!r} -> {new!r}"]
    return []


def _record(ledger: str, stems: list, check: bool = False) -> list:
    """Trace ``stems`` and write the ledger. With ``check``, a module whose
    rerun does not reproduce its committed result to ``REPRO_TOL`` is not
    recorded; the return value lists those modules with their gaps."""
    parity = _ledger_dir(ledger)
    out = trace_path(ledger)
    existing = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    modules = dict(existing.get("modules", {}))
    failed = []
    with tempfile.TemporaryDirectory() as scratch:
        # Modules that read an already-frozen CSV read the committed copy
        # (``COMMITTED_DATA_DIR``); modules that dump one write to scratch.
        for stem in stems:
            rec = _worker(stem, scratch, ledger)
            result = parity / "results" / f"{stem}_py.json"
            if check and not rec.get("error"):
                rerun = Path(scratch) / "results" / f"{stem}_py.json"
                if not rerun.exists() or not result.exists():
                    gaps = ["no result to compare"]
                else:
                    gaps = _numeric_gaps(
                        json.loads(result.read_text(encoding="utf-8")),
                        json.loads(rerun.read_text(encoding="utf-8")),
                    )
                if gaps:
                    failed.append((stem, gaps))
                    print(f"{stem:32s} NOT REPRODUCED: {gaps[:3]}", flush=True)
                    continue
            # The trace is evidence about *this* source; a later edit to the
            # module invalidates it, and the contract test checks the hash.
            rec["source_sha256"] = _sha256(parity / f"{stem}.py")
            rec["result_sha256"] = _sha256(result) if result.exists() else None
            modules[stem] = rec
            status = "ERROR" if rec.get("error") else "ok"
            print(
                f"{stem:32s} {status:5s} R={rec['rscript_launches']} "
                f"pkgs={','.join(rec['packages']) or '-'}",
                flush=True,
            )
    payload = {
        "generator": "scripts/trace_parity_provenance.py",
        "python": sys.version.split()[0],
        "substrate_ignored": list(SUBSTRATE),
        "known_package_classes": KNOWN,
        "modules": dict(sorted(modules.items())),
    }
    out.write_text(
        json.dumps(payload, indent=1, sort_keys=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {out.relative_to(REPO)} ({len(modules)} modules)")
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("modules", nargs="*", help="module number prefixes")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument(
        "--ledger",
        choices=sorted(LEDGERS),
        default="r",
        help="r = Track A (tests/r_parity); orig = original-data ledger",
    )
    ap.add_argument(
        "--stale",
        action="store_true",
        help="both ledgers: re-trace only stale modules, after checking that "
        "each rerun reproduces its committed result to 1e-9",
    )
    args = ap.parse_args()
    parity = _ledger_dir(args.ledger)

    if args.child:
        path = parity / f"{args.child}.py"
        import warnings

        warnings.simplefilter("ignore")
        rec = _run_one(path)
        sys.stdout.write("\n@@TRACE@@" + json.dumps(rec) + "\n")
        return

    if args.stale:
        # Both ledgers: only the modules whose trace no longer describes the
        # tree, each recorded only if its rerun reproduces the committed result.
        failed = []
        for ledger in sorted(LEDGERS):
            path = trace_path(ledger)
            recs = json.loads(path.read_text(encoding="utf-8")).get("modules", {})
            stale = sorted(
                s for s, r in recs.items() if stale_reasons(s, r, ledger=ledger)
            )
            print(f"[{ledger}] stale: {' '.join(stale) or 'none'}", flush=True)
            if stale:
                failed += _record(ledger, stale, check=True)
        if failed:
            print(
                f"{len(failed)} module(s) not reproduced to {REPRO_TOL:g}; their "
                "traces were left stale. Find out why before changing anything "
                "(docs/dev/handbook/parity.md).",
                flush=True,
            )
            sys.exit(1)
        return

    stems = sorted(p.stem for p in parity.glob("[0-9][0-9]*_*.py"))
    if args.modules:
        stems = [s for s in stems if s.split("_")[0] in set(args.modules)]
    _record(args.ledger, stems)


if __name__ == "__main__":
    main()
