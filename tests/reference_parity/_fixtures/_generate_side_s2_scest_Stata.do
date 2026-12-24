* Stata scdata / scest (4.0.0, nppackages) for sp.scest and sp.robust_synth.
* Run from the repository root:
*   stata-mp -b do .../_generate_side_s2_scest_Stata.do <python> <site-packages>
* with a Python 3.11 that has scpi_pkg 4.0.0, pandas 2.2 and numpy 2.2 (the
* embedded blocks do not load under 3.13, scdata stops under pandas 3).
* scdata and scest leave d.obj and __scest__output.obj behind; they are erased.
* Writes side_s2_scest_Stata.csv.
version 18
args pyexe site
clear all
set processors 1
set linesize 255
python set exec `pyexe'
python set userpath `site'
local fx "tests/reference_parity/_fixtures"
do `fx'/_side_s2_put.do
global S2H "s2h"
file open s2h using "`fx'/side_s2_scest_Stata.csv", write replace text
file write s2h "key,value" _n

import delimited using "`fx'/did_synth_scpi_germany.csv", clear asdouble
generate status = country == "West Germany" & year >= 1991
quietly scdata gdp, dfname("d") id(country) outcome(gdp) time(year) ///
    treatment(status) pypinocheck
foreach c in simplex lasso ridge ols L1-L2 {
    quietly scest, dfname("d") name(`c') pypinocheck
    foreach m in w Y_post_fit Y_pre_fit Qstar {
        matrix M = e(`m')
        putm ger.`=subinstr("`c'", "-", "", .)'.`m' M
    }
}

import delimited using "`fx'/did_synth_synthvar_single.csv", clear asdouble
generate status = unit == 1 & time >= 21
quietly scdata y, dfname("d") id(unit) outcome(y) time(time) ///
    treatment(status) constant pypinocheck
quietly scest, dfname("d") name(ols) pypinocheck
foreach m in w r Y_post_fit Y_pre_fit {
    matrix M = e(`m')
    putm rob.`m' M
}
file close s2h
erase d.obj
erase __scest__output.obj
