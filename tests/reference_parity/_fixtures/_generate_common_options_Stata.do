* Stata xtevent (SSC v3.1.0) with extra absorbed effects, for the option
* absorb= of sp.xtevent. The data are xtevent_continuous.csv; the effects are
* four groups of units interacted with time.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_common_options_Stata.do
version 18
clear all
local fx "tests/reference_parity/_fixtures"
local ado "`fx'/_ado_xtevent"
capture mkdir "`ado'"
adopath + "`ado'"
capture which xtevent
if _rc {
    net set ado "`ado'"
    ssc install xtevent, replace
    net set ado PLUS
}
which xtevent
import delimited using "`fx'/xtevent_continuous.csv", clear asdouble
gen long gt = 100 * mod(id, 4) + t
xtset id t
tempname fh
file open `fh' using "`fx'/common_options_Stata.csv", write replace
file write `fh' "key,name,b,se,N" _n
capture program drop _dump
program define _dump
    args fh key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colnames `b'
    local j = 0
    foreach nm of local names {
        local ++j
        file write `fh' "`key',`nm'," %24.16e (`b'[1, `j']) "," %24.16e (sqrt(`V'[`j', `j'])) "," (e(N)) _n
    }
end
xtevent y x, policyvar(z) window(2) reghdfe addabsorb(gt) vce(cluster cl)
_dump `fh' absorb_cluster
xtevent y x, policyvar(z) window(-1 3) reghdfe addabsorb(gt) vce(robust)
_dump `fh' absorb_robust
file close `fh'
