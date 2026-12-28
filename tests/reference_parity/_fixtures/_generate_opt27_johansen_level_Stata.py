"""The 1% critical values and the rank of Stata's ``vecrank, level99``.

``vecrank`` prints its critical values and stores none, so they are read from
the log of a real run (Stata 18, 2026-12-28), X being the Stata binary::

    python tests/reference_parity/_fixtures/_generate_opt27_johansen_level_Stata.py X
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FX = Path(__file__).resolve().parent
TRENDS = ("none", "rconstant", "constant", "rtrend", "trend")
DO = f"""version 18
set linesize 120
import delimited using "{FX}/option_gaps_st_ts.csv", clear asdouble
quietly tsset t
foreach tr in {' '.join(TRENDS)} {{
    display "@@ `tr'"
    vecrank y1 y2 y3, lags(2) trend(`tr') max level99
    display "@rank " e(k_ce99)
}}
"""
ROW = re.compile(r"^ +([0-2]) +\d+ .* (\d+\.\d+)\*? +(\d+\.\d+)$", re.M)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "level.do").write_text(DO, encoding="utf-8")
        subprocess.run([sys.argv[1], "-b", "do", "level.do"], cwd=tmp, check=True)
        log = (Path(tmp) / "level.log").read_text(encoding="utf-8")
    out = {}
    # the listing of the loop itself has "@@ `tr'"
    for block in re.split(r"^@@ (?=[a-z])", log, flags=re.M)[1:]:
        rows = [(float(a), float(b)) for _, a, b in ROW.findall(block)]
        assert len(rows) == 6, block
        out[block.split()[0]] = {
            "trace": rows[:3],
            "maxeig": rows[3:],
            "rank": int(re.search(r"^@rank (\d)", block, re.M).group(1)),
        }
    assert tuple(out) == TRENDS
    text = json.dumps(out, indent=1) + "\n"
    (FX / "opt27_johansen_level_Stata.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
