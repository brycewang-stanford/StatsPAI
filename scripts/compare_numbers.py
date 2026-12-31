#!/usr/bin/env python3
"""Do two versions of StatsPAI report the same numbers? Run before a speed-up.

A change that is meant to save time must not move a result. This script draws
random fits, runs each one with two versions of the package and compares
everything the results carry: coefficients, standard errors, p-values, the
diagnostic dictionaries, warnings and error messages.

::

    python scripts/compare_numbers.py                        # origin/main vs this tree
    python scripts/compare_numbers.py --base v1.69.0 --only binary ppml
    python scripts/compare_numbers.py --against threads   # 1 vs 4, bit for bit
    python scripts/compare_numbers.py --against rust      # with / without kernels
    python scripts/compare_numbers.py --draws 200 --seed 7   # more, other fits

The draws depend on ``--seed`` only, so a difference is found again by its
case number (``--case 17 --only binary`` prints both sides). Each family runs
in its own process, one thread each, four at a time.

A quantity is *equal* (same bits), *rounding* (relative difference up to
``--tol``, measured against the largest entry of the same array) or
*different*. The exit code is 1 when anything is different, when a text,
warning or shape changed, and with ``--against threads`` when anything is not
equal. Read a "different" entry before raising ``--tol``: a quantity that is
zero in theory has no digits to compare, a coefficient has.

``--against rust`` compares two solvers that stop at a tolerance, so the
default there is ``--tol 1e-6`` and what names the solver or counts its steps
is left out. A gap above that has come from a row with a fitted mean near zero
and a large residual; ``tol=1e-12`` in the call shows whether the two meet.

This is a screen, not a parity test: it says that two versions agree, not
that either is right.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import pickle
import subprocess
import sys
import tarfile
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
JOBS = 4
Call = Callable[[], Any]
Reports = Dict[str, Dict[str, Any]]

# What a result may carry; whatever is missing is skipped.
ATTRIBUTES = (
    "params",
    "std_errors",
    "pvalues",
    "estimate",
    "se",
    "pvalue",
    "ci",
    "n_obs",
    "detail",
    "model_info",
    "data_info",
    "diagnostics",
)

# Facts about the solver, not about the data (``--against rust``).
SOLVER = (".fe_kernel", ".n_iter", ".iterations", ".backend", ".fe_iterations")


# ---------------------------------------------------------------------------
# Random fits. Every family yields (label, call) and draws from ``g`` only.
# ---------------------------------------------------------------------------


def _sometimes(g: np.random.Generator, share: float) -> bool:
    return bool(g.random() < share)


def _frame(g: np.random.Generator) -> pd.DataFrame:
    """Rows with the columns that have caused trouble before: units far from
    zero, a collinear column, a rare dummy, missing cells, text labels."""
    n = int(g.choice([60, 400, 3000, 20000], p=[0.35, 0.35, 0.2, 0.1]))
    d = pd.DataFrame({f"x{i}": g.normal(size=n) for i in range(1, 5)})
    d["year"] = g.integers(1990, 2020, n)
    d["stamp"] = 1.7e9 + g.normal(size=n) * 5
    d["b"] = (g.random(n) < 0.3).astype(int)
    d["dup"] = d.x1 + d.x2
    d["gap"] = d.x3.where(g.random(n) > 0.05)
    d["far"] = np.where(np.arange(n) < 2, -60.0, d.x1)
    d["f"] = g.choice(list("abcde"), n)
    d["g"] = g.integers(0, max(n // 12, 6), n)
    d["t"] = g.integers(0, 12, n)
    d["r"] = g.integers(0, 7, n)
    d["gs"] = "g" + d.g.astype(str)
    d["w"] = g.exponential(size=n) + 0.1
    d["w0"] = d.w * (g.random(n) < 0.8)
    level = g.normal(size=n)[d.g] * 0.5
    d["index"] = 0.4 * d.x1 - 0.6 * d.x2 + 0.3 * d.b + level
    return d


def _terms(g: np.random.Generator) -> str:
    pool = [
        "x1",
        "x2",
        "x3",
        "b",
        "year",
        "stamp",
        "dup",
        "gap",
        "far",
        "C(f)",
        "x2:b",
        "np.exp(x3 / 5)",
    ]
    p = np.array([4, 4, 2, 2, 1, 0.5, 0.7, 1, 0.7, 1.5, 1, 1])
    k = int(g.integers(1, 5))
    chosen = g.choice(len(pool), size=k, replace=False, p=p / p.sum())
    return " + ".join(pool[i] for i in chosen)


def _vce(g: np.random.Generator, names: Tuple[str, ...]) -> Dict[str, Any]:
    u = g.random()
    if u < 0.3:
        return {}
    if u < 0.6:
        return {"cluster": str(g.choice(["g", "gs", "r"]))}
    return {"vce": str(g.choice(names))}


def _weights(g: np.random.Generator) -> Dict[str, Any]:
    return {"weights": str(g.choice(["w", "w0"]))} if _sometimes(g, 0.25) else {}


def _label(name: str, formula: str, d: pd.DataFrame, options: Dict[str, Any]) -> str:
    extra = "".join(f", {k}={v!r}" for k, v in options.items())
    return f"{name}({formula!r}{extra}) n={len(d)}"


def _fit(name: str, formula: str, d: pd.DataFrame, **options: Any) -> Tuple[str, Call]:
    import statspai as sp

    fn = getattr(sp, name)
    return _label(name, formula, d, options), lambda: fn(formula, d, **options)


def ols(g: np.random.Generator) -> Tuple[str, Call]:
    d = _frame(g)
    d["y"] = d["index"] + g.normal(size=len(d)) * (1 + d.b)
    kinds = ("robust", "hc0", "hc1", "hc2", "hc3")
    return _fit("regress", f"y ~ {_terms(g)}", d, **_vce(g, kinds), **_weights(g))


def binary(g: np.random.Generator) -> Tuple[str, Call]:
    d = _frame(g)
    link = str(g.choice(["logit", "probit", "cloglog"]))
    e = d["index"]
    p = 1 - np.exp(-np.exp(e - 0.4)) if link == "cloglog" else 1 / (1 + np.exp(-e))
    d["y"] = (g.random(len(d)) < p).astype(int)
    options = {**_vce(g, ("robust", "hc0", "hc1", "opg")), **_weights(g)}
    if _sometimes(g, 0.15):
        options["marginal_effects"] = str(g.choice(["average", "mean"]))
    return _fit(link, f"y ~ {_terms(g)}", d, **options)


def ppml(g: np.random.Generator) -> Tuple[str, Call]:
    d = _frame(g)
    d["y"] = g.poisson(np.exp(d["index"]))
    if _sometimes(g, 0.3):
        d["y"] = d.y * np.exp(g.normal(size=len(d)) * 0.3) * 1e6
    fe = str(g.choice(["", " | g", " | g + t", " | g + t + r", " | gs + r^t"]))
    options = {**_vce(g, ("robust", "nonrobust")), **_weights(g)}
    return _fit("ppmlhdfe", f"y ~ {_terms(g)}{fe}", d, **options)


def fixed_effects(g: np.random.Generator) -> Tuple[str, Call]:
    d = _frame(g)
    d["y"] = d["index"] + g.normal(size=len(d))
    fe = str(g.choice([" | g", " | g + t", " | g + t + r"]))
    options: Dict[str, Any] = _weights(g)
    if _sometimes(g, 0.5):
        options["cluster"] = str(g.choice(["g", "r"]))
    name = str(g.choice(["feols", "hdfe_ols"]))
    return _fit(name, f"y ~ {_terms(g)}{fe}", d, **options)


def count(g: np.random.Generator) -> Tuple[str, Call]:
    d = _frame(g)
    mu = np.exp(d["index"].clip(-5, 3))
    name = str(g.choice(["poisson", "nbreg"], p=[0.7, 0.3]))
    d["y"] = g.poisson(mu * (g.gamma(2.0, 0.5, len(d)) if name == "nbreg" else 1.0))
    kinds = ("robust", "nonrobust")
    return _fit(name, f"y ~ {_terms(g)}", d.head(3000), **_vce(g, kinds))


def ordered(g: np.random.Generator) -> Tuple[str, Call]:
    d = _frame(g).head(3000)
    e = d["index"] + g.logistic(size=len(d))
    d["y"] = np.digitize(e, [-1.0, 0.5, 1.5])
    name = str(g.choice(["ologit", "oprobit"]))
    return _fit(name, f"y ~ {_terms(g)}", d, **_vce(g, ("robust", "nonrobust")))


def iv(g: np.random.Generator) -> Tuple[str, Call]:
    d = _frame(g)
    u = g.normal(size=len(d))
    d["z"] = g.normal(size=len(d))
    d["z2"] = g.normal(size=len(d))
    d["d"] = 0.5 * d.z + 0.2 * d.z2 + 0.5 * u + g.normal(size=len(d))
    d["y"] = d["index"] + 0.7 * d.d + u
    inside = str(g.choice(["d ~ z", "d ~ z + z2"]))
    kinds = ("robust", "hc1")
    return _fit("ivreg", f"y ~ ({inside}) + {_terms(g)}", d, **_vce(g, kinds))


def _panel(g: np.random.Generator) -> pd.DataFrame:
    units, periods = int(g.integers(30, 120)), int(g.integers(5, 10))
    first = g.choice([0, 3, 4, 5], units)
    level, x = g.normal(size=units), g.normal(size=units)
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(units), periods),
            "time": np.tile(np.arange(1, periods + 1), units),
        }
    )
    d["first"] = first[d.id]
    d["x"] = x[d.id]
    d["on"] = ((d["first"] > 0) & (d.time >= d["first"])).astype(int)
    d["y"] = level[d.id] + 0.2 * d.time + d.on * 1.5 + 0.3 * d.x * d.time
    d["y"] += g.normal(size=len(d))
    return d


def staggered(g: np.random.Generator) -> Tuple[str, Call]:
    import statspai as sp

    d = _panel(g)
    columns = dict(y="y", g="first", t="time", i="id")
    if _sometimes(g, 0.5):
        options: Dict[str, Any] = {
            "estimator": str(g.choice(["dr", "ipw", "reg"])),
            "control_group": str(g.choice(["nevertreated", "notyettreated"])),
        }
        if _sometimes(g, 0.5):
            options["x"] = ["x"]
        label = _label("callaway_santanna", "y", d, options)
        return label, lambda: sp.callaway_santanna(d, **columns, **options)
    return _label("sun_abraham", "y", d, {}), lambda: sp.sun_abraham(d, **columns)


def discontinuity(g: np.random.Generator) -> Tuple[str, Call]:
    import statspai as sp

    n = int(g.choice([300, 1500]))
    x = g.uniform(-1, 1, n)
    if _sometimes(g, 0.3):
        x = np.round(x, 1)
    y = 0.5 * x + 0.8 * (x >= 0) + g.normal(size=n) * 0.4
    d = pd.DataFrame({"y": y, "x": x})
    options = {
        "kernel": str(g.choice(["triangular", "uniform", "epanechnikov"])),
        "p": int(g.choice([1, 2])),
    }
    label = _label("rdrobust", "y ~ x", d, options)
    return label, lambda: sp.rdrobust(d, y="y", x="x", c=0.0, **options)


FAMILIES: Dict[str, Callable[[np.random.Generator], Tuple[str, Call]]] = {
    f.__name__: f
    for f in (
        ols,
        binary,
        ppml,
        fixed_effects,
        count,
        ordered,
        iv,
        staggered,
        discontinuity,
    )
}


def cases(
    family: str, seed: int, draws: int, only: Optional[int] = None
) -> Iterator[Tuple[str, Call]]:
    # crc of the name: independent streams, the same in every process
    key = int(hashlib.sha256(family.encode()).hexdigest()[:8], 16)
    for i in range(draws) if only is None else [only]:
        label, call = FAMILIES[family](np.random.default_rng([seed, key, i]))
        yield f"{family}[{i}] {label}", call


# ---------------------------------------------------------------------------
# One side: run the fits and write down what they report
# ---------------------------------------------------------------------------


def flatten(value: Any, name: str, out: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(value, dict):
        for k, v in value.items():
            flatten(v, f"{name}.{k}", out)
    elif isinstance(value, pd.DataFrame):
        out[f"{name}#columns"] = [str(c) for c in value.columns]
        for i, c in enumerate(value.columns):
            flatten(value.iloc[:, i], f"{name}[{c}]", out)
    elif isinstance(value, pd.Series):
        out[f"{name}#index"] = [str(i) for i in value.index[:50]]
        out[name] = value.to_numpy()
    elif isinstance(value, (np.ndarray, pd.Index)):
        out[name] = np.asarray(value)
    elif isinstance(value, (list, tuple)):
        out[f"{name}#len"] = len(value)
        for i, v in enumerate(value):
            flatten(v, f"{name}[{i}]", out)
    elif isinstance(value, (int, float, complex, str, type(None), np.generic)):
        out[name] = value
    else:
        out[name] = type(value).__name__
    return out


def report(call: Call) -> Dict[str, Any]:
    """Everything a fit reports, its warnings and its error included."""
    out: Dict[str, Any] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = call()
            for attribute in ATTRIBUTES:
                value = getattr(result, attribute, None)
                if value is not None and not callable(value):
                    flatten(value, attribute, out)
        except Exception as e:  # an error is a result here: both sides must agree
            out["error"] = f"{type(e).__name__}: {e}"
    out["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
    return out


def worker(path: str, family: str, seed: int, draws: int, only: Optional[int]) -> None:
    import statspai

    src, used = Path(os.environ["COMPARE_NUMBERS_SRC"]), Path(statspai.__file__)
    if src.resolve() not in used.resolve().parents:
        raise SystemExit(f"expected statspai from {src}, imported {used}")
    reports = {name: report(call) for name, call in cases(family, seed, draws, only)}
    Path(path).write_bytes(pickle.dumps(reports))


# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------


def _numbers(value: Any) -> Optional[np.ndarray]:
    if value is None or isinstance(value, (str, list)):
        return None
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None


def compare(
    old: Reports, new: Reports, tol: float, skip: Tuple[str, ...] = ()
) -> Dict[str, Any]:
    """Counts, and the entries that are not equal, the largest first."""
    counts = dict(equal=0, rounding=0, different=0)
    numeric: List[Tuple[float, str]] = []
    other: List[str] = []
    assert old.keys() == new.keys(), "the two sides did not run the same fits"
    for case in old:
        a, b = old[case], new[case]
        for key in sorted(a.keys() | b.keys()):
            if skip and key.endswith(skip):
                continue
            where = f"{case}: {key}"
            if key not in a or key not in b:
                counts["different"] += 1
                other.append(f"{where} only in {'the new' if key in b else 'the old'}")
                continue
            u, v = _numbers(a[key]), _numbers(b[key])
            if u is None or v is None:
                same = repr(a[key]) == repr(b[key])
                counts["equal" if same else "different"] += 1
                if not same:
                    other.append(f"{where}: {a[key]!r:.160} -> {b[key]!r:.160}")
                continue
            if u.shape != v.shape:
                counts["different"] += 1
                other.append(f"{where}: shape {u.shape} -> {v.shape}")
                continue
            if np.array_equal(u, v, equal_nan=True):
                counts["equal"] += 1
                continue
            finite = np.isfinite(u) & np.isfinite(v)
            if not np.array_equal(u[~finite], v[~finite], equal_nan=True):
                counts["different"] += 1
                other.append(f"{where}: missing or infinite values moved")
                continue
            scale = max(float(np.max(np.abs(u[finite]))), 1e-300)
            gap = float(np.max(np.abs(u[finite] - v[finite]))) / scale
            counts["rounding" if gap <= tol else "different"] += 1
            numeric.append((gap, where))
    numeric.sort(reverse=True)
    failed = [case for case in old if "error" in old[case]]
    return dict(
        counts=counts, numeric=numeric, other=other, fits=len(old), failed=len(failed)
    )


# ---------------------------------------------------------------------------
# Two sides
# ---------------------------------------------------------------------------


def unpack(ref: str, target: Path) -> Path:
    """``src`` of a commit, without touching this checkout."""
    tar = subprocess.run(
        ["git", "archive", "--format=tar", ref, "src"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        if hasattr(tarfile, "data_filter"):
            archive.extractall(target, filter="data")
        else:
            archive.extractall(target)
    return target / "src"


def run_side(
    src: Path, extra: Dict[str, str], family: str, args: argparse.Namespace, out: Path
) -> Reports:
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "STATSPAI_NUM_THREADS": "1",
        **extra,
    }
    env["COMPARE_NUMBERS_SRC"] = str(src)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(src)]
        + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(out)]
    command += ["--only", family, "--seed", str(args.seed), "--draws", str(args.draws)]
    if args.case is not None:
        command += ["--case", str(args.case)]
    done = subprocess.run(
        command, env=env, capture_output=True, text=True, encoding="utf-8"
    )
    if done.returncode:
        raise SystemExit(f"{family} with {src}:\n{done.stderr[-4000:]}")
    reports: Reports = pickle.loads(out.read_bytes())  # written by the line above
    return reports


def sides(
    args: argparse.Namespace, scratch: Path
) -> Tuple[Tuple[str, Path, Dict[str, str]], Tuple[str, Path, Dict[str, str]]]:
    here = ROOT / "src"
    if args.against == "threads":
        return (
            ("one thread", here, {"STATSPAI_NUM_THREADS": "1"}),
            ("four threads", here, {"STATSPAI_NUM_THREADS": "4"}),
        )
    if args.against == "rust":
        return (
            ("Rust kernels", here, {}),
            ("without", here, {"STATSPAI_SKIP_RUST": "1"}),
        )
    return (args.base, unpack(args.base, scratch / "base"), {}), ("this tree", here, {})


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", default="origin/main", help="commit to compare with")
    parser.add_argument(
        "--against", choices=("base", "threads", "rust"), default="base"
    )
    parser.add_argument("--only", nargs="+", choices=sorted(FAMILIES), metavar="FAMILY")
    parser.add_argument("--draws", type=int, default=60, help="fits per family")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--case", type=int, help="run one draw and print both sides")
    parser.add_argument("--tol", type=float, help="default 1e-9; rust: 1e-6")
    parser.add_argument("--show", type=int, default=8, help="entries listed per family")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    families = args.only or list(FAMILIES)
    if args.worker:
        worker(args.worker, families[0], args.seed, args.draws, args.case)
        return 0

    solvers = args.against == "rust"
    tol = args.tol if args.tol is not None else (1e-6 if solvers else 1e-9)
    bad = 0
    with tempfile.TemporaryDirectory(prefix="compare_numbers_") as tmp:
        scratch = Path(tmp)
        both = sides(args, scratch)
        print(f"{both[0][0]} against {both[1][0]}, seed {args.seed}")
        with ThreadPoolExecutor(JOBS) as pool:
            jobs = {
                (family, k): pool.submit(
                    run_side, src, extra, family, args, scratch / f"{family}.{k}"
                )
                for family in families
                for k, (_, src, extra) in enumerate(both)
            }
        for family in families:
            old, new = jobs[family, 0].result(), jobs[family, 1].result()
            r = compare(old, new, tol, SOLVER if solvers else ())
            c = r["counts"]
            print(
                f"{family:14s} {r['fits']:4d} fits ({r['failed']} refused)"
                f"  equal {c['equal']}  rounding {c['rounding']}"
                f"  different {c['different']}"
            )
            strict = args.against == "threads"
            shown = [f"{gap:.1e}  {where}" for gap, where in r["numeric"]]
            if not strict and not c["different"]:
                shown = shown[:1]
            for line in (r["other"] + shown)[: args.show]:
                print("    " + line)
            bad += c["different"] + (c["rounding"] if strict else 0)
            if args.case is not None:
                for key in sorted(next(iter(old.values())).keys()):
                    for reports in (old, new):
                        print(f"  {key}: {next(iter(reports.values())).get(key)!r}")
    print("the same" if not bad else f"{bad} quantities differ")
    return int(bool(bad))


if __name__ == "__main__":
    raise SystemExit(main())
