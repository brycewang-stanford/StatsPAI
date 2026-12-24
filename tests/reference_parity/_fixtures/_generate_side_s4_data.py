"""Inputs the ``side_s4`` Stata do-files cannot read from json fixtures.

Run from the repository root: ``python tests/reference_parity/_fixtures/_generate_side_s4_data.py``
Writes csv copies (17 digits) of numbers that already sit in committed
fixtures: the p-values of ``mht_R.json`` and the 999 replicates that
``boot::boot`` drew (``inference_dec20_R.json``).
"""

import importlib.util
import json
from pathlib import Path

FIX = Path(__file__).parent


def _json(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def _write(name, header, rows):
    lines = [header] + [",".join(repr(v) for v in r) for r in rows]
    (FIX / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


_write("side_s4_pvalues.csv", "p", [[v] for v in _json("mht_R.json")["pvalues"]])
_boot = _json("inference_dec20_R.json")["bootstrap"]
_write("side_s4_boot_reps.csv", "rho", [[v] for v in _boot["replicates"]])
_a = _json("arimax_tsa.json")["data"]
_w = _a["w"] + [None] * (160 - len(_a["w"]))
_cols = ["y", "x", "w"]
_a = {**{k: _a[k] for k in ("y", "x")}, "w": _w}
(FIX / "side_s4_arimax.csv").write_text(
    "t,y,x,w\n"
    + "\n".join(
        ",".join(
            [str(i + 1)] + ["" if _a[c][i] is None else repr(_a[c][i]) for c in _cols]
        )
        for i in range(160)
    )
    + "\n",
    encoding="utf-8",
)


# the panels behind tests/test_xttobit_stata.py and tests/test_xtregar_stata.py
def _panel(folder):
    path = FIX.parents[1] / "fixtures" / folder / "_data.py"
    spec = importlib.util.spec_from_file_location(f"_{folder}_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_panel()


for _name in ("xttobit", "xtregar"):
    _panel(_name).to_csv(FIX / f"side_s4_{_name}.csv", index=False)


# ragged columns for the distribution, extreme-value, robust scatter and
# skew-t do-file: missing values are written as empty cells
def _wide(name, cols):
    n = max(len(v) for v in cols.values())
    pad = {k: list(v) + [None] * (n - len(v)) for k, v in cols.items()}
    lines = [",".join(pad)]
    for i in range(n):
        lines.append(
            ",".join("" if pad[k][i] is None else repr(pad[k][i]) for k in pad)
        )
    (FIX / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


_f = _json("fitdistr_mass.json")["data"]
_cols = {k.replace(" ", "_"): _f[k] for k in _f}
_x = _json("evt_parity.json")["x"]
for _k in range(4):  # the four largest values of each block of 20
    _cols[f"top{_k + 1}"] = [
        sorted(_x[i : i + 20], reverse=True)[_k] for i in range(0, len(_x), 20)
    ]
for _name, _rows in (
    ("rob", _json("robust_cov_parity.json")["x"]),
    ("sk", _json("skew_t_parity.json")["y"]),
):
    for _k in range(2):
        _cols[f"{_name}{_k + 1}"] = [r[_k] for r in _rows]
_wide("side_s4_multi.csv", _cols)
_x = _json("ghyp_gld_parity.json")["x"]
_wide("side_s4_laws.csv", {"x": _x, "pareto": [v for v in _x if v > 1]})

# two_step_boot_draws.json as frequency counts: column <case><b> says how often
# each row enters resample b (a cluster drawn twice, as two fixed effects or
# one, gives the same within estimator)
_d = _json("two_step_boot_draws.json")
_n = sum(1 for _ in open(FIX / "two_step_boot_data.csv", encoding="utf-8")) - 1
_cols = {"row": list(range(1, _n + 1))}
for _case in ("rows", "cluster", "idcluster"):
    for _b, _draw in enumerate(_d[_case]["rows"], start=1):
        _count = [0] * _n
        for _r in _draw:
            _count[_r - 1] += 1
        _cols[f"{_case}{_b}"] = _count
_wide("side_s4_boot_counts.csv", _cols)


# sp.romano_wolf: 90 rows, 15 clusters, three outcomes, and how often each row
# (cluster) enters each of the 199 resamples the function draws with seed 5
def _romano_wolf():
    import numpy as np

    from statspai.mht.romano_wolf import _resample_indices

    rng = np.random.default_rng(20261224)
    n = 90
    g = np.repeat(np.arange(1, 16), 6)
    d = rng.normal(size=n) + rng.normal(size=16)[g]
    x = rng.normal(size=n)
    u = rng.normal(size=(n, 3)) + rng.normal(size=(16, 3))[g] + rng.normal(size=(n, 1))
    y = np.column_stack([0.8 * d, 0.5 * d, 0.05 * d]) + 0.3 * x[:, None] + u
    cols = {"g": g.tolist()}
    for name, v in (("d", d), ("x", x), *((f"y{k + 1}", y[:, k]) for k in range(3))):
        cols[name] = [round(float(e), 6) for e in v]
    for tag, ids in (("r", None), ("c", g)):
        draw = np.random.default_rng(5)
        for b in range(1, 200):
            idx, _ = _resample_indices(n, ids, draw)
            cols[f"{tag}{b}"] = np.bincount(idx, minlength=n).tolist()
    _wide("side_s4_rwolf.csv", cols)


_romano_wolf()
