"""Reference values for tests/reference_parity/test_cdlz_bunching_Stata.py.

Runs the summary step of Cengiz, Dube, Lindner and Zipperer's own
replication package for "The Effect of Minimum Wages on Low-Wage Jobs"
(QJE 2019), Harvard Dataverse doi:10.7910/DVN/TJCTC7 (CC0 1.0), on the
package's own stored estimates:

* ``dofiles/Table1_for_QJE.do`` computes the constants of Table 1 (pre-period
  employment per capita E, the below share B, the wage bill per capita EWB,
  the mean percentage increase and the mean new minimum) from
  ``data/state_panels_with3quant1979.dta`` and then turns the event-study
  coefficients of each of the six specifications into missing / excess jobs,
  %De, the employment elasticity, %Dw and the labour-demand elasticity with
  ``lincom`` / ``nlcom``;
* the regressions themselves are not rerun: the package ships them as
  ``estimates/Table1aafterqcew_stateonly_<s>_overall_1979_aggcont_A_1612.ster``
  and the do-file reads them back with ``est use`` before its summaries.

The script downloads ``dofiles.zip``, ``estimates.zip`` and the two data
files it needs (pulled out of ``data1.zip`` / ``data3.zip`` by HTTP range
requests, about 350 MB instead of 5.5 GB) into a cache directory, writes a
copy of Table1_for_QJE.do with the regression, figure and table-writing
lines removed and full-precision ``post`` lines added after the summaries
(the package is CC0, so the edited copy is allowed), and runs it in Stata
18 MP with estout installed into a private ado directory.

Writes ``cdlz_bunching_Stata.json``: per specification the constants, the 45
post-period coefficients and their covariance from the stored estimates,
and the six summaries with their standard errors as Stata computed them.

    python tests/reference_parity/_fixtures/_generate_cdlz_bunching_Stata.py

Environment: ``STATSPAI_CDLZ_CACHE`` (default ``~/.cache/statspai/cdlz``),
``STATA`` (default the Stata 18 MP binary on macOS).
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = Path(
    os.environ.get("STATSPAI_CDLZ_CACHE", "~/.cache/statspai/cdlz")
).expanduser()
STATA = os.environ.get(
    "STATA", "/Applications/Stata/StataMP.app/Contents/MacOS/stata-mp"
)
DV = "https://dataverse.harvard.edu/api/access/datafile/"
FILES = {"dofiles.zip": 3588739, "estimates.zip": 3588740}
DATA = {  # file inside the zip -> dataverse id of the zip
    "data/qcew_state_overall_counts_2016.dta": 3588720,  # data1.zip
    "data/state_panels_with3quant1979.dta": 3588738,  # data3.zip
}
SPECS = (1, 4, 5, 6, 10, 11)
LABELS = {1: "TWFE", 4: "ST", 5: "DP", 6: "ST_DP", 10: "STQ", 11: "STQ_DP"}
STATS = ("below_E", "above_E", "bunching_E", "bunchelas_E", "WB_E", "labordem_E")


_UA = {"User-Agent": "statspai-fixture-generator"}


def _s3_url(file_id: int) -> str:
    """Dataverse answers with a 303 to a presigned S3 URL."""

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None

    opener = urllib.request.build_opener(_NoRedirect)
    try:
        # Dataverse refuses urllib's default User-Agent with a 403.
        opener.open(urllib.request.Request(DV + str(file_id), headers=_UA))
    except urllib.error.HTTPError as err:  # the 303 itself
        if err.code == 303:
            return err.headers["Location"]
        raise
    raise RuntimeError(f"no redirect for datafile {file_id}")


class _RangeFile(io.RawIOBase):
    def __init__(self, url: str):
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
        self.url, self.pos = url, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + off
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{end}"}
        )
        with urllib.request.urlopen(req) as r:
            data = r.read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _fetch() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, fid in FILES.items():
        target = CACHE / name
        if not target.exists():
            urllib.request.urlretrieve(_s3_url(fid), target)
        with zipfile.ZipFile(target) as z:
            z.extractall(CACHE)
    for member, fid in DATA.items():
        if (CACHE / member).exists():
            continue
        raw = io.BufferedReader(_RangeFile(_s3_url(fid)), buffer_size=8 << 20)
        with zipfile.ZipFile(raw) as z:
            z.extract(member, CACHE)


def _patched_table1() -> str:
    lines = (
        (CACHE / "dofiles/Table1_for_QJE.do").read_text(encoding="latin-1").splitlines()
    )
    out, skip_fig, depth = [], False, 0
    for line in lines:
        s = line.strip()
        if s.startswith("*Last column"):
            break  # the remaining lines rebuild the .tex table
        if s.startswith("${rtype`s'}") or (s.startswith("est save") and "Table1a" in s):
            continue  # regressions: the stored estimates are used instead
        if s.startswith('di "${rtype'):
            continue
        if s.startswith('est save "${estimates}Table1_'):
            continue  # keep the package's own saved tables untouched
        if s.replace(" ", "") == "if`s'==1{":
            skip_fig, depth = True, 1
            continue
        if skip_fig:
            depth += s.count("{") - s.count("}")
            if depth <= 0:
                skip_fig = False
            continue
        out.append(line)
        if "statname(labordem_E)" in s:
            out.extend(_POST.splitlines())
    return "\n".join(out) + "\n"


_POST = r"""
            * ---- added by StatsPAI's generator: full-precision results ----
            lincom (${below_full})*(4*`denominator')*(1/${E})
            post $CDLZ_H (`s') ("below_E") (r(estimate)) (r(se))
            lincom (${above_full})*(4*`denominator')*(1/${E})
            post $CDLZ_H (`s') ("above_E") (r(estimate)) (r(se))
            lincom ((${below_full} + ${above_full})*(4*`denominator')*(1/${E}))/${B}
            post $CDLZ_H (`s') ("bunching_E") (r(estimate)) (r(se))
            lincom (${below_full} + ${above_full})*(4*`denominator')*${C}
            post $CDLZ_H (`s') ("bunchelas_E") (r(estimate)) (r(se))
            nlcom ((((${belowWB_full}+${aboveWB_full})*(4*`denominator')/$EWB ) - (((${below_full} + ${above_full})*(4*`denominator')*(1/${E}))/${B}))) / (1+(((${below_full} + ${above_full})*(4*`denominator')*(1/${E}))/${B}))
            matrix __b = r(b)
            matrix __V = r(V)
            post $CDLZ_H (`s') ("WB_E") (__b[1,1]) (sqrt(__V[1,1]))
            nlcom (((${below_full} + ${above_full})*(4*`denominator')*(1/${E}))/${B}) / (((((${belowWB_full}+${aboveWB_full})*(4*`denominator')/$EWB ) - (((${below_full} + ${above_full})*(4*`denominator')*(1/${E}))/${B}))) / (1+(((${below_full} + ${above_full})*(4*`denominator')*(1/${E}))/${B})))
            matrix __b = r(b)
            matrix __V = r(V)
            post $CDLZ_H (`s') ("labordem_E") (__b[1,1]) (sqrt(__V[1,1]))
            post $CDLZ_H (`s') ("const_E") (${E}) (.)
            post $CDLZ_H (`s') ("const_B") (${B}) (.)
            post $CDLZ_H (`s') ("const_C") (${C}) (.)
            post $CDLZ_H (`s') ("const_EWB") (${EWB}) (.)
            post $CDLZ_H (`s') ("const_wagemult") (${wagemult}) (.)
            post $CDLZ_H (`s') ("const_mwpc") (${mwpc}) (.)
            post $CDLZ_H (`s') ("const_denominator") (`denominator') (.)
            matrix __eb = e(b)
            matrix __eV = e(V)
            local __names : colnames __eb
            foreach __r of local __names {
                post $CDLZ_HB (`s') ("`__r'") ("_b") (_b[`__r'])
                foreach __c of local __names {
                    post $CDLZ_HB (`s') ("`__r'") ("`__c'") (__eV[rownumb(__eV, "`__r'"), colnumb(__eV, "`__c'")])
                }
            }
            * ---- end of addition ----
"""

_DRIVER = r"""
clear all
set more off
macro drop _all
sysdir set PLUS "{plus}"
sysdir set PERSONAL "{plus}"
capture which estadd
if _rc ssc install estout, replace
global data "{cache}/data/"
global dofiles "{cache}/dofiles/"
global estimates "{cache}/estimates/"
global tables "{work}/"
global figures "{work}/"
* master_QJE.do settings
local treatdef3 "D.MW_real>0.25  & D.MW_real<. & D.MW>0"
global ifclause "`treatdef3'"
global graphtablename "exceed25cents"
global distifclause "L.D.MW_real>0.25  & L.D.MW_real<.& L.D.MW>0"
global missedevents "D.MW_real> 0  & D.MW_real<.& D.MW>0 & D.MW_real<=0.25"
global Wmax 4
global Wmin 4
global Tmax 16
global Tmin 12
global Tmaxcont = $Tmax
global Tmincont = $Tmin
global numberquant=3
global limittreat "stateonly"
global disagg ""
global controlmethod  "Absorb"
global contlead ""
do "${{dofiles}}create_programs.do"
tempname H HB
global CDLZ_H `H'
global CDLZ_HB `HB'
postfile `H' spec str24 stat double value double se using "{work}/cdlz_stats.dta", replace
postfile `HB' spec str24 row str24 col double value using "{work}/cdlz_bv.dta", replace
do "{work}/Table1_patched.do"
postclose `H'
postclose `HB'
use "{work}/cdlz_stats.dta", clear
format value se %21.0g
export delimited using "{work}/cdlz_stats.csv", replace datafmt
use "{work}/cdlz_bv.dta", clear
format value %21.0g
export delimited using "{work}/cdlz_bv.csv", replace datafmt
* the formatted cells the package stored for its Table 1
clear
tempname T
postfile `T' str8 label str24 stat str24 cell using "{work}/cdlz_table.dta", replace
foreach L in TWFE ST DP ST_DP STQ STQ_DP {{
    est use "${{estimates}}Table1_`L'_estimates_full"
    foreach v in below_E above_E bunching_E bunchelas_E WB_E labordem_E {{
        post `T' ("`L'") ("`v'b") ("`e(`v'b)'")
        post `T' ("`L'") ("`v'se") ("`e(`v'se)'")
    }}
}}
postclose `T'
use "{work}/cdlz_table.dta", clear
export delimited using "{work}/cdlz_table.csv", replace
"""


def _term_year_bin(name: str):
    lag, rest = name.split("treat_")
    year = 0 if lag == "" else int(lag[1:]) // 4
    k = int(rest[1:])
    return year, (-k if rest[0] == "m" else k)


def main() -> None:
    _fetch()
    work = CACHE / "work"
    work.mkdir(exist_ok=True)
    (work / "Table1_patched.do").write_text(_patched_table1(), encoding="latin-1")
    (CACHE / "ado").mkdir(exist_ok=True)
    driver = _DRIVER.format(cache=CACHE, work=work, plus=CACHE / "ado")
    (work / "driver.do").write_text(driver, encoding="utf-8")
    subprocess.run([STATA, "-b", "do", "driver.do"], cwd=work, check=True)
    log = (work / "driver.log").read_text(encoding="latin-1")
    if "\nr(" in log.split("end of do-file")[-2][-400:]:
        raise RuntimeError(
            "Stata stopped with an error; see " + str(work / "driver.log")
        )

    with open(work / "cdlz_stats.csv", newline="") as fh:
        stats = list(csv.DictReader(fh))
    with open(work / "cdlz_bv.csv", newline="") as fh:
        bv = list(csv.DictReader(fh))
    with open(work / "cdlz_table.csv", newline="") as fh:
        table = list(csv.DictReader(fh))

    out = {
        "source": "Cengiz, Dube, Lindner and Zipperer (2019) replication package, "
        "doi:10.7910/DVN/TJCTC7 (CC0 1.0): Table1_for_QJE.do summaries on the "
        "stored Table 1 estimates",
        "versions": {"Stata": "18 MP"},
        "specs": {},
    }
    for s in SPECS:
        rows = [r for r in stats if int(float(r["spec"])) == s]
        const = {
            r["stat"][6:]: float(r["value"])
            for r in rows
            if r["stat"].startswith("const_")
        }
        res = {
            r["stat"]: {"estimate": float(r["value"]), "se": float(r["se"])}
            for r in rows
            if r["stat"] in STATS
        }
        b = {
            r["row"]: float(r["value"])
            for r in bv
            if int(float(r["spec"])) == s and r["col"] == "_b"
        }
        names = [n for n in b if "treat_" in n and not n.startswith("F")]
        terms = []
        for n in names:
            y, k = _term_year_bin(n)
            terms.append({"term": n, "year": y, "bin": k})
        V = {
            (r["row"], r["col"]): float(r["value"])
            for r in bv
            if int(float(r["spec"])) == s and r["col"] != "_b"
        }
        out["specs"][LABELS[s]] = {
            "spec": s,
            "constants": const,
            "terms": terms,
            "b": [b[n] for n in names],
            "V": [[V[(r, c)] for c in names] for r in names],
            "stata": res,
            "table_cells": {
                r["stat"]: r["cell"] for r in table if r["label"] == LABELS[s]
            },
        }
    (HERE / "cdlz_bunching_Stata.json").write_text(
        json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
