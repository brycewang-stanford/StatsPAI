"""Is the SDID row's under-coverage StatsPAI's or the method's?

Track B's one-treated-unit SDID row covers 0.928 at B = 1,000 (bound 0.929).
This script gives the same 1,000 panels, byte for byte, to R ``synthdid``
0.0.9 and to ``sp.sdid``, and records the largest difference in the
estimate, in each of the 20 placebo estimates behind the standard error, and
the coverage of both programs' intervals, each with its own 100 random draws
and with every placebo used once.

``shape`` answers the question without either program: the coverage of
``error +/- 1.96 sd`` when error and placebos are independent standard
normals and the sd is taken from 20 of them with divisor 20. The longer run
with seeds beyond 1,000 is ``tests/reliability/sdid_placebo_interval.py``.

Run from this directory: ``python sdid_placebo_reference.py [DIR] [workers]``
(R takes about 45 minutes; with DIR, R output already there is reused);
writes ``results_sdid_placebo_reference.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

HERE = Path(__file__).resolve().parent
N, N0, T0, T1, REPS = 1000, 20, 12, 6, 100
TRUTH, Z = 3.0, 1.959963984540054


def panel(seed: int) -> np.ndarray:
    """The panel of ``run_b1000.coverage_sdid``, the treated unit last."""
    rng = np.random.default_rng(seed)
    f = rng.normal(size=T0 + T1)
    Y = np.empty((N0 + 1, T0 + T1))
    for u in range(N0 + 1):
        loading, a = rng.uniform(0.5, 1.5), rng.normal()
        for t in range(T0 + T1):
            Y[u, t] = a + loading * f[t] + rng.normal(scale=0.5)
            Y[u, t] += TRUTH if u == 0 and t >= T0 else 0.0
    return np.vstack([Y[1:], Y[:1]])


def fit(Y: np.ndarray, seed: int):
    """``sp.sdid``: estimate, SE from its own draws, every placebo estimate."""
    u, t = np.divmod(np.arange(Y.size), Y.shape[1])
    df = pd.DataFrame({"u": u, "t": t, "y": Y.ravel()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.sdid(
            df, outcome="y", unit="u", time="t", treated_unit=N0, treatment_time=T0,
            se_method="placebo", n_reps=REPS, seed=seed, ci_method="placebo",
        )  # fmt: skip
    half = r.model_info["placebo_test"]["half_width"]
    return r.estimate, r.se, half, r.model_info["placebo_distribution"].to_numpy()


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        where = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tmp)
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
        panels = np.stack([panel(s) for s in range(N)])
        if not list(where.glob("r_*.bin")):
            panels.transpose(1, 2, 0).ravel(order="F").tofile(where / "panels.bin")
            cut = np.linspace(0, N, workers + 1).astype(int)
            jobs = [
                subprocess.Popen(
                    ["Rscript", str(HERE / "sdid_placebo_reference.R"), str(where)]
                    + [str(cut[j] + 1), str(cut[j + 1]), str(N)]
                )
                for j in range(workers)
            ]
            if any(j.wait() for j in jobs):
                raise RuntimeError("Rscript failed")
        R = np.vstack(
            [
                np.fromfile(p).reshape((-1, 4 + N0), order="F")
                for p in where.glob("r_*.bin")
            ]
        )
    R = R[np.argsort(R[:, 0])]
    assert np.array_equal(R[:, 0], np.arange(1, N + 1))
    ours = [fit(panels[s], s) for s in range(N)]
    est = np.array([o[0] for o in ours])
    se = np.array([o[1] for o in ours])
    half = np.array([o[2] for o in ours])
    theta = np.vstack([o[3] for o in ours])
    err, err_r = est - TRUTH, R[:, 1] - TRUTH
    hit, hit_r = np.abs(err) <= Z * se, np.abs(err_r) <= Z * R[:, 2]
    # The two programs draw different random numbers; the SE both converge
    # to, from each of the 20 refits once, is where they can be compared.
    lim, lim_r = theta.std(axis=1), R[:, 4:].std(axis=1)
    same = np.abs(err) <= Z * lim
    same_r = np.abs(err_r) <= Z * lim_r
    rng = np.random.default_rng(0)
    e, w = rng.normal(size=1_000_000), rng.normal(size=(1_000_000, N0))
    out = {
        "n_draws": N,
        "synthdid_version": subprocess.run(
            ["Rscript", "-e", 'cat(as.character(packageVersion("synthdid")))'],
            capture_output=True, text=True, check=True,
        ).stdout.strip(),  # fmt: skip
        "max_rel_diff_estimate": float(np.max(np.abs(est / R[:, 1] - 1))),
        "max_abs_diff_placebo_estimates": float(np.max(np.abs(theta - R[:, 4:]))),
        "max_rel_diff_sd_of_all_placebos": float(np.max(np.abs(lim / lim_r - 1))),
        "max_rel_diff_synthdid_se_vs_lookup_25": float(
            np.max(np.abs(R[:25, 3] / R[:25, 2] - 1))
        ),
        "coverage_statspai_own_draws": float(hit.mean()),
        "coverage_synthdid_own_draws": float(hit_r.mean()),
        "coverage_statspai_all_placebos": float(same.mean()),
        "coverage_synthdid_all_placebos": float(same_r.mean()),
        "same_draws_covered_all_placebos": bool(np.array_equal(same, same_r)),
        "coverage_ci_method_placebo": float((np.abs(err) <= half).mean()),
        "mean_se_statspai": float(se.mean()),
        "mean_se_synthdid": float(R[:, 2].mean()),
        "mc_sd": float(err.std(ddof=1)),
        "shape": {
            "coverage_sd_from_20_normals": float(
                (np.abs(e) <= Z * w.std(axis=1)).mean()
            ),
            "coverage_sd_known": 0.95,
        },
    }  # fmt: skip
    (HERE / "results_sdid_placebo_reference.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
