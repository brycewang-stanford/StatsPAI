"""Reference values for tests/reference_parity/test_did_few_treated_ferman_pinto_Stata.py.

Runs Ferman and Pinto's own Stata code for their method with one treated
group ("Do-file - ACS.do" in Stata_code.zip, linked from Bruno Ferman's
research page next to "Inference in Differences-in-Differences with Few
Treated Groups and Heteroskedasticity") as a black box, on the ACS file
that ships with it. The code's header says it simplifies to the case
without sampling weights by setting the person weight to 1, which is what
is run here (``perwt = 1``), so that the cell sizes are the only weights.
The harness only removes the line that changes directory and, for the
bootstrap, sets a seed before the do-file runs; nothing of the code is
copied into StatsPAI.

Three runs:

* the do-file up to its collapse (line 50): the state x year panel of
  employment rates and cell sizes, written to
  ``did_few_treated_fp_panel.csv`` (459 rows);
* the do-file up to the end of its variance-function step (line 103): per
  state ``W``, ``q``, the total size, the fitted variance and the normalised
  residual, written to ``did_few_treated_fp_Stata.json``;
* the whole do-file once per seed of a T3 seed-replication study (seeds
  ``1000 + 100000 k``, ``k = 0, ..., 19``, 1,000 bootstrap draws each, as
  the code is written): the p-value with the correction, the standard
  deviation and the 95th percentile of the absolute bootstrap draws.

T3 design, fixed before the study was run (2026-12-22): 20 runs per side
with the same seed values (each side its own random numbers); the mean
p-value within 0.02 absolute, and the mean log ratio of the bootstrap
standard deviation and of the 95th percentile of |alpha_b| within 0.05,
each by two one-sided Welch tests at 5 percent.

    python tests/reference_parity/_fixtures/_generate_did_few_treated_ferman_pinto_Stata.py

Environment: ``STATSPAI_FP_CACHE`` (default ``~/.cache/statspai/ferman_pinto``)
and ``STATA``.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = Path(
    os.environ.get("STATSPAI_FP_CACHE", "~/.cache/statspai/ferman_pinto")
).expanduser()
STATA = os.environ.get(
    "STATA", "/Applications/Stata/StataMP.app/Contents/MacOS/stata-mp"
)
URL = "https://www.dropbox.com/s/cggnbzhfq98hid0/Stata_code.zip?dl=1"
DOFILE = "Do-file - ACS.do"
SEEDS = [1000 + 100000 * k for k in range(20)]


def _stata(work: Path, name: str, text: str) -> str:
    (work / name).write_text(text, encoding="utf-8")
    subprocess.run([STATA, "-b", "do", name], cwd=work, check=True)
    log = (work / name.replace(".do", ".log")).read_text(encoding="latin-1")
    tail = log.rstrip().splitlines()[-3:]
    if any(line.startswith("r(") for line in tail):
        raise RuntimeError(f"Stata stopped with an error in {name}: {tail}")
    return log


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    zpath = CACHE / "Stata_code.zip"
    if not zpath.exists():
        urllib.request.urlretrieve(URL, zpath)
    src = CACHE / "x"
    if not (src / DOFILE).exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(src)
    work = CACHE / "work"
    work.mkdir(exist_ok=True)

    lines = (src / DOFILE).read_text(encoding="latin-1").splitlines()
    lines = ["* (cd removed)" if ln.startswith('cd "') else ln for ln in lines]
    (work / "fp.do").write_text("\n".join(lines) + "\n", encoding="latin-1")
    (work / "fp_agg.do").write_text("\n".join(lines[:50]) + "\n", encoding="latin-1")
    (work / "fp_head.do").write_text("\n".join(lines[:103]) + "\n", encoding="latin-1")

    # The code's documented simplification: no sampling weights.
    _stata(
        work,
        "mk.do",
        f'use "{src}/ACS.dta", clear\nreplace perwt = 1\nsave ACS.dta, replace\n',
    )
    _stata(
        work,
        "agg.do",
        "do fp_agg.do\n"
        "keep stateicp year DD employed P_jt\n"
        "decode stateicp, gen(state)\n"
        "drop stateicp\n"
        "format employed P_jt %21.0g\n"
        "export delimited state year DD employed P_jt using fp_panel.csv, "
        "replace datafmt\n",
    )
    _stata(
        work,
        "mid.do",
        "do fp_head.do\n"
        "decode stateicp, gen(state)\n"
        "format W q P_jt W2 var_M W_normalized %21.0g\n"
        "export delimited state D W q P_jt W2 var_M W_normalized using "
        "fp_mid.csv, replace datafmt\n",
    )
    seeds = " ".join(str(s) for s in SEEDS)
    (work / "fp_boot.csv").write_text("seed,p_fp,sd,q95\n", encoding="utf-8")
    # fp.do starts with `clear *`, which also closes open files, so the
    # results are appended to a text file after each run.
    log = _stata(
        work,
        "boot.do",
        f"foreach s in {seeds} {{\n"
        "    set seed `s'\n"
        "    do fp.do\n"
        "    quietly summarize B2\n"
        "    local sd = r(sd)\n"
        "    gen double absb = abs(B2)\n"
        "    _pctile absb, p(95)\n"
        "    local q95 = r(r1)\n"
        "    quietly summarize p_FP\n"
        "    local p = r(mean)\n"
        "    file open fh using fp_boot.csv, write append text\n"
        '    file write fh %21.0g (`s\') "," %21.0g (`p\') "," %21.0g (`sd\') '
        '"," %21.0g (`q95\') _n\n'
        "    file close fh\n"
        "}\n",
    )
    alphas = [
        float(line.split(":", 1)[1])
        for line in log.splitlines()
        if line.startswith("DID estimate:")
    ]
    if len(alphas) != len(SEEDS) or len(set(alphas)) != 1:
        raise RuntimeError(f"unexpected DID estimate lines: {alphas[:3]}")

    (HERE / "did_few_treated_fp_panel.csv").write_bytes(
        (work / "fp_panel.csv").read_bytes()
    )
    with open(work / "fp_mid.csv", newline="") as fh:
        mid = list(csv.DictReader(fh))
    with open(work / "fp_boot.csv", newline="") as fh:
        boot = list(csv.DictReader(fh))
    out = {
        "source": "Ferman and Pinto, Stata_code.zip ('Do-file - ACS.do'), "
        "Dropbox link on Ferman's research page, fetched 2026-12-22; perwt = 1",
        "versions": {"Stata": "18 MP"},
        "alpha_hat": alphas[0],
        "groups": [
            {
                k: (v if k == "state" else float(v))
                for k, v in row.items()
                if k in ("state", "D", "W", "q", "P_jt", "var_M", "W_normalized")
            }
            for row in mid
        ],
        "t3": {
            "seeds": SEEDS,
            "n_boot": 1000,
            "margins": {"p_fp_abs": 0.02, "log_sd": 0.05, "log_q95": 0.05},
            "stata": [
                {k: float(row[k]) for k in ("seed", "p_fp", "sd", "q95")}
                for row in boot
            ],
        },
    }
    (HERE / "did_few_treated_fp_Stata.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
