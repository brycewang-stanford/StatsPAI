"""Coverage of the SDID placebo interval with one treated unit.

The Track B row ``sp.sdid placebo (1 treated)`` covers 0.928 at B = 1,000,
just under the acceptance bound 0.929
(``tests/coverage_monte_carlo/results_b1000/coverage_b1000.json``, which
this study does not touch). Questions:

1. Is that Monte Carlo error? The same design, seeds 0, 1, 2, ... of which
   the first 1,000 are the row's own panels, with many more draws.
2. If not, does ``ci_method='placebo'`` (the placebo estimates as reference
   distribution) do better, on this design and on three others?

Every panel is fitted once by ``sp.sdid`` with ``ci_method='placebo'``. The
normal interval is formed from the same fit: the estimate plus or minus
1.96 standard deviations (divisor ``N0``) of the placebo estimates, which
is the limit of the default interval as ``n_reps`` grows; with three
treated units it is the default interval at ``n_reps=200``. ``normal_100``
is the interval of the Track B row, 100 random draws: with one treated unit
a draw repeats one of the ``N0`` refits, so it is replayed from them (the
test compares it with ``sp.sdid(n_reps=100)``).

Designs (truth 3, factor model of ``run_b1000.coverage_sdid``, 12 periods
before and 6 after):

* ``track_b``: 20 controls, normal errors, one treated unit;
* ``track_b_treat``: the same panels through ``treat=``, whose placebo
  refits start from scratch as Stata ``sdid``'s do;
* ``controls_40``: 40 controls;
* ``heavy_tails``: 20 controls, errors t(3) scaled to the same variance;
* ``treated_3``: 20 controls and three treated units, 200 random draws.

Run: ``python tests/reliability/sdid_placebo_interval.py [workers] [design]``
(about half an hour on two cores; naming a design reruns that one).
Writes ``sdid_placebo_interval_results.json`` next to this file.
``tests/test_reliability_sdid_placebo_interval.py`` recomputes a prefix.
"""

from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "sdid_placebo_interval_results.json"
TRUTH = 3.0
T0, T1 = 12, 6
PREFIX = 40
Z = 1.959963984540054

#: design -> (controls, treated, errors, through treat=, replications)
DESIGNS: Dict[str, Tuple[int, int, str, bool, int]] = {
    "track_b": (20, 1, "normal", False, 10_000),
    "track_b_treat": (20, 1, "normal", True, 4_000),
    "controls_40": (40, 1, "normal", False, 4_000),
    "heavy_tails": (20, 1, "t3", False, 4_000),
    "treated_3": (20, 3, "normal", False, 2_000),
}


def draw(design: str, seed: int) -> pd.DataFrame:
    """The panel of ``run_b1000.coverage_sdid``; units 0 .. n_tr - 1 treated."""
    n_co, n_tr, errors, _, _ = DESIGNS[design]
    rng = np.random.default_rng(seed)
    f = rng.normal(size=T0 + T1)
    rows = []
    for u in range(n_co + n_tr):
        loading = rng.uniform(0.5, 1.5)
        a = rng.normal()
        for t in range(T0 + T1):
            if errors == "normal":
                e = rng.normal(scale=0.5)
            else:
                e = 0.5 * rng.standard_t(3) / np.sqrt(3.0)
            d = int(u < n_tr and t >= T0)
            rows.append((u, t, a + loading * f[t] + e + TRUTH * d, d))
    return pd.DataFrame(rows, columns=["u", "t", "y", "d"])


def fit(design: str, seed: int) -> Dict[str, float]:
    """Error of the estimate and the half-widths of the intervals."""
    import statspai as sp

    n_tr, via_treat = DESIGNS[design][1], DESIGNS[design][3]
    reps = 200 if n_tr > 1 else 2
    target: Dict[str, Any] = (
        dict(treat="d")
        if via_treat
        else dict(treated_unit=list(range(n_tr)), treatment_time=T0)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.sdid(
            draw(design, seed),
            outcome="y",
            unit="u",
            time="t",
            **target,
            se_method="placebo",
            n_reps=reps,
            seed=seed,
            ci_method="placebo",
        )
    placebos = r.model_info["placebo_distribution"].to_numpy()
    normal_100 = float("nan")
    if n_tr == 1 and not via_treat:
        rng = np.random.default_rng(seed)
        n_co = DESIGNS[design][0]
        last = [int(rng.permutation(n_co)[-1]) for _ in range(100)]
        normal_100 = Z * float(np.std(placebos[last]))
    return {
        "error": float(r.estimate - TRUTH),
        "se": float(np.std(placebos)),
        "normal_100": normal_100,
        "placebo": float(r.model_info["placebo_test"]["half_width"]),
    }


def _job(args: Tuple[str, int]) -> Dict[str, float]:
    return fit(*args)


def _coverage(error: np.ndarray, half: np.ndarray) -> Dict[str, Any]:
    hit = np.abs(error) <= half
    rate = float(hit.mean())
    return {
        "coverage": rate,
        "mc_se": float(np.sqrt(rate * (1 - rate) / hit.size)),
        "coverage_first_1000": float(hit[:1000].mean()),
        "mean_length": float(2 * half.mean()),
        "prefix_hits": int(hit[:PREFIX].sum()),
    }


def summarise(design: str, fits: List[Dict[str, float]]) -> Dict[str, Any]:
    error = np.array([f["error"] for f in fits])
    se = np.array([f["se"] for f in fits])
    out: Dict[str, Any] = {
        "design": design,
        "controls": DESIGNS[design][0],
        "treated": DESIGNS[design][1],
        "errors": DESIGNS[design][2],
        "path": "treat=" if DESIGNS[design][3] else "treated_unit=",
        "B": len(fits),
        "bias": float(error.mean()),
        "mc_sd": float(error.std(ddof=1)),
        "se_sd_ratio": float(se.mean() / error.std(ddof=1)),
        "cv_of_se": float(se.std(ddof=1) / se.mean()),
        "normal": _coverage(error, Z * se),
        "placebo": _coverage(error, np.array([f["placebo"] for f in fits])),
    }
    normal_100 = np.array([f["normal_100"] for f in fits])
    if np.isfinite(normal_100).all():
        out["normal_100"] = _coverage(error, normal_100)
    return out


def main() -> None:
    import statspai as sp

    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    only = sys.argv[2] if len(sys.argv) > 2 else None
    cells = (
        {c["design"]: c for c in json.loads(OUT.read_text("utf-8"))["cells"]}
        if OUT.exists()
        else {}
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for design in DESIGNS:
            if only not in (None, design):
                continue
            jobs = [(design, s) for s in range(DESIGNS[design][4])]
            cells[design] = summarise(design, list(pool.map(_job, jobs, chunksize=50)))
            print(json.dumps(cells[design]), flush=True)
            payload = {
                "study": "sdid_placebo_interval",
                "statspai_version": sp.__version__,
                "truth": TRUTH,
                "level": 0.95,
                "cells": [cells[d] for d in DESIGNS if d in cells],
            }
            OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
