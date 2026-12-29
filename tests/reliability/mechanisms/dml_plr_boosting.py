"""Is boosting's PLR under-coverage StatsPAI's, DML's or the learner's?

``dml_plr_learners.py`` traced Track B's 0.883 to the learner by swapping
learners. This script goes on from there, on the same draws:

``reference``
    R ``DoubleML`` 1.0.2 with boosted trees set to scikit-learn's defaults
    (``dml_plr_boosting.R``), on the same 1,000 datasets, with our folds and
    with its own.
``bias``
    Where the bias is. With ``dm = m - mhat`` and ``dg = g - ghat``
    (``ghat = lhat - theta mhat``), the error of the partialling-out
    estimate is exactly ``sum((v + dm)(e + dg)) / sum((v + dm)^2)``.
    Cross-fitting makes ``v dg``, ``dm e`` and ``v e`` average to zero;
    ``dm dg`` does not. ``theta = 0`` repeats the fit with the treatment
    effect removed from the outcome.
``variants``
    The same learner with other folds, repeated cross-fitting, and the
    IV-type score, whose outcome nuisance is fitted to ``Y - theta~ D``.
``trees``
    The number of trees, every other setting fixed, with the out-of-fold
    R2 of each nuisance.
``tuned``
    For each nuisance the number of trees with the smallest out-of-fold
    squared error on the folds of the fit, a choice made without the truth.
``linear_regression``
    How often a linear regression predicts a nuisance better out of fold
    than the 100 trees, the check ``sp.dml_diagnostics`` prints.

``reference.statspai`` is the scikit-learn refit of ``staged``, which equals
``sp.dml`` to rounding (compared on the first draws, with both scores).
``draw`` sums the outcome in another order than ``run_b1000``; the last bit
of ``y`` differs, tied splits can fall the other way, and one of the 1,000
draws changes sides (0.882 here, 0.883 in the recorded row).

Run from this directory: ``python dml_plr_boosting.py [DIR] [workers]``
(R about 1.5 hours, Python about an hour on two busy cores; with DIR, R
output already there is reused). Writes ``results_dml_plr_boosting.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold

import statspai as sp

HERE = Path(__file__).resolve().parent
N, SIZE, TRUTH, Z = 1000, 500, 1.0, 1.959963984540054
N_VARIANT = 300  # replications of the variants that refit the nuisances
N_CHECK = 20  # draws on which the two fits below are compared with sp.dml
TREES = (5, 10, 15, 20, 30, 40, 50, 75, 100)


def draw(seed: int) -> Dict[str, np.ndarray]:
    """The dataset of ``run_b1000._coverage_dml_plr`` with its truth."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=SIZE), rng.normal(size=SIZE)
    m = 0.5 * x1 + 0.3 * np.sin(2 * x2)
    g = x1 + 0.5 * x2**2
    v = rng.normal(size=SIZE)
    d = m + v
    e = rng.normal(size=SIZE)
    return dict(X=np.c_[x1, x2], m=m, g=g, v=v, e=e, d=d, y=TRUTH * d + g + e)


def folds(seed: int, X: np.ndarray) -> List[Any]:
    return list(KFold(5, shuffle=True, random_state=seed).split(X))


def staged(X: np.ndarray, target: np.ndarray, splits: List[Any]) -> np.ndarray:
    """Out-of-fold predictions after each number of trees (TREES x n); the
    last row is what ``ml_g='gbm'`` / ``ml_m='gbm'`` predict."""
    out = np.empty((len(TREES), len(target)))
    for train, test in splits:
        model = GradientBoostingRegressor(n_estimators=max(TREES), random_state=42)
        model.fit(X[train], target[train])
        for k, p in enumerate(model.staged_predict(X[test]), start=1):
            if k in TREES:
                out[TREES.index(k), test] = p
    return out


def plr(y_resid: np.ndarray, d_resid: np.ndarray) -> List[float]:
    theta = float(y_resid @ d_resid / (d_resid @ d_resid))
    score = (y_resid - theta * d_resid) * d_resid
    return [theta, float(np.sqrt(score @ score) / (d_resid @ d_resid))]


def one(seed: int) -> Dict[str, Any]:
    z = draw(seed)
    X, y, d = z["X"], z["y"], z["d"]
    df = pd.DataFrame({"y": y, "d": d, "x1": X[:, 0], "x2": X[:, 1]})

    def fit(**kw: Any) -> List[float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sp.dml(
                df, y="y", d="d", X=["x1", "x2"], model="plr", ml_g="gbm",
                ml_m="gbm", random_state=seed, **kw,
            )  # fmt: skip
        return [float(r.estimate), float(r.se)]

    splits = folds(seed, X)
    L, M = staged(X, y, splits), staged(X, d, splits)
    out: Dict[str, Any] = {
        "trees": [plr(y - L[k], d - M[k]) for k in range(len(TREES))]
    }
    v_hat = d - M[-1]
    # IV-type score: g is fitted to y - theta~ d on the same folds.
    # (summed as sp.dml sums it: a last-bit change can flip a tied split)
    prelim = float(np.sum(v_hat * (y - L[-1])) / float(np.sum(v_hat * v_hat)))
    g_hat = staged(X, y - prelim * d, splits)[-1]
    theta = float(v_hat @ (y - g_hat) / (v_hat @ d))
    score = v_hat * (y - g_hat - theta * d)
    out["iv_type"] = [theta, float(np.sqrt(score @ score) / abs(v_hat @ d))]
    if seed < N_CHECK:
        out["check"] = float(
            np.abs(
                np.array([fit(n_folds=5), fit(n_folds=5, score="IV-type")])
                - np.array([out["trees"][-1], out["iv_type"]])
            ).max()
        )
    if seed < N_VARIANT:
        out["folds_2"] = fit(n_folds=2)
        out["folds_10"] = fit(n_folds=10)
        out["n_rep_5"] = fit(n_folds=5, n_rep=5)
    mse_l, mse_m = ((y - L) ** 2).mean(1), ((d - M) ** 2).mean(1)
    out["r2_l"] = (1 - mse_l / y.var()).tolist()
    out["r2_m"] = (1 - mse_m / d.var()).tolist()
    kl, km = int(mse_l.argmin()), int(mse_m.argmin())
    out["tuned"] = plr(y - L[kl], d - M[km])
    out["tuned_trees"] = [TREES[kl], TREES[km]]
    # The check of sp.dml_diagnostics: does a linear regression predict
    # better out of fold? One z statistic per nuisance (positive: yes).
    out["linear"] = []
    for target, mine in [(y, L[-1]), (d, M[-1])]:
        fitted = np.empty(SIZE)
        for train, test in splits:
            A = np.c_[np.ones(len(train)), X[train]]
            b = np.linalg.lstsq(A, target[train], rcond=None)[0]
            fitted[test] = np.c_[np.ones(len(test)), X[test]] @ b
        gain = (target - mine) ** 2 - (target - fitted) ** 2
        r2 = 1 - float(((target - fitted) ** 2).mean() / target.var())
        out["linear"].append(
            [r2, float(gain.mean() / (gain.std(ddof=1) / np.sqrt(SIZE)))]
        )
    # theta = 0: the outcome without the treatment effect, same draws.
    g0 = staged(X, y - TRUTH * d, splits)[-1]
    out["theta_0"] = plr(y - TRUTH * d - g0, v_hat)
    dm, dg = z["m"] - M[-1], z["g"] - (L[-1] - TRUTH * M[-1])
    denom = float(((z["v"] + dm) ** 2).sum())
    out["parts"] = [
        float((a * b).sum() / denom)
        for a, b in [(z["v"], z["e"]), (z["v"], dg), (dm, z["e"]), (dm, dg)]
    ]
    return out


def row(pairs: Any, truth: float = TRUTH) -> Dict[str, Any]:
    a = np.asarray(pairs, dtype=float)
    est, se = a[:, 0], a[:, 1]
    cover = float((np.abs(est - truth) <= Z * se).mean())
    sd = float(est.std(ddof=1))
    return {
        "B": len(a),
        "coverage": cover,
        "mc_se": float(np.sqrt(cover * (1 - cover) / len(a))),
        "bias": float(est.mean() - truth),
        "mc_sd": sd,
        "bias_over_sd": float((est.mean() - truth) / sd),
        "se_sd_ratio": float(se.mean() / sd),
    }


def reference(where: Path, workers: int) -> np.ndarray:
    if not list(where.glob("r_*.bin")):
        block = np.empty((SIZE, 5, N))
        for s in range(N):
            z = draw(s)
            label = np.empty(SIZE)
            for k, (_, test) in enumerate(folds(s, z["X"]), start=1):
                label[test] = k
            block[:, :, s] = np.c_[z["X"], z["d"], z["y"], label]
        block.ravel(order="F").tofile(where / "draws.bin")
        cut = np.linspace(0, N, workers + 1).astype(int)
        jobs = [
            subprocess.Popen(
                ["Rscript", str(HERE / "dml_plr_boosting.R"), str(where)]
                + [str(cut[j] + 1), str(cut[j + 1]), str(N)]
            )
            for j in range(workers)
        ]
        if any(j.wait() for j in jobs):
            raise RuntimeError("Rscript failed")
    R = np.vstack(
        [np.fromfile(p).reshape((-1, 9), order="F") for p in where.glob("r_*.bin")]
    )
    R = R[np.argsort(R[:, 0])]
    assert np.array_equal(R[:, 0], np.arange(1, N + 1))
    return R


def main() -> None:
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    with tempfile.TemporaryDirectory() as tmp:
        R = reference(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tmp), workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fits = list(pool.map(one, range(N), chunksize=10))
    base = np.array([f["trees"][-1] for f in fits])
    hit = np.abs(base[:, 0] - TRUTH) <= Z * base[:, 1]
    hit_r = (R[:, 3] <= TRUTH) & (TRUTH <= R[:, 4])
    diff = base[:, 0] - R[:, 1]
    parts = np.array([f["parts"] for f in fits])
    lin = np.array([f["linear"] for f in fits])
    out = {
        "reference": {
            "statspai": row(base),
            "doubleml_same_folds": row(R[:, 1:3]),
            "doubleml_own_folds": row(R[:, 5:7]),
            "correlation_same_folds": float(np.corrcoef(base[:, 0], R[:, 1])[0, 1]),
            "sd_of_difference_over_mean_se": float(diff.std() / base[:, 1].mean()),
            "mean_difference": float(diff.mean()),
            "draws_where_only_one_covers": int((hit != hit_r).sum()),
        },
        "bias": {
            "terms": ["v e", "v dg", "dm e", "dm dg"],
            "mean": parts.mean(0).tolist(),
            "mc_se": (parts.std(0, ddof=1) / np.sqrt(N)).tolist(),
            "theta_0": row([f["theta_0"] for f in fits], truth=0.0),
        },
        "variants": {
            "iv_type": row([f["iv_type"] for f in fits]),
            "default_same_draws": row(base[:N_VARIANT]),
            **{
                v: row([f[v] for f in fits[:N_VARIANT]])
                for v in ("folds_2", "folds_10", "n_rep_5")
            },
        },
        "trees": [
            {
                "trees": t,
                **row([f["trees"][j] for f in fits]),
                "oof_r2_y": float(np.mean([f["r2_l"][j] for f in fits])),
                "oof_r2_d": float(np.mean([f["r2_m"][j] for f in fits])),
            }
            for j, t in enumerate(TREES)
        ],
        "tuned": {
            **row([f["tuned"] for f in fits]),
            "median_trees_y": float(np.median([f["tuned_trees"][0] for f in fits])),
            "median_trees_d": float(np.median([f["tuned_trees"][1] for f in fits])),
        },
        "linear_regression": {
            "oof_r2_y": float(lin[:, 0, 0].mean()),
            "oof_r2_d": float(lin[:, 1, 0].mean()),
            "share_better_than_100_trees_y": float((lin[:, 0, 1] > 0).mean()),
            "share_better_than_100_trees_d": float((lin[:, 1, 1] > 0).mean()),
            "share_z_above_1.645_d": float((lin[:, 1, 1] > 1.645).mean()),
        },
        "max_abs_diff_from_sp_dml_on_20_draws": max(f["check"] for f in fits[:N_CHECK]),
    }
    (HERE / "results_dml_plr_boosting.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
