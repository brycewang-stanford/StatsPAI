* lpdid 1.1.0 (ssc install lpdid, replace) on an unbalanced panel in which units skip periods, with
* missing values in the outcome, the control, the weights, the cluster and
* the treatment (2026-12-27).
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_opt27_lp_did_gaps_Stata.do
version 18
clear all
which lpdid
set type double
local fx tests/reference_parity/_fixtures
import delimited using "`fx'/opt27_did_panel.csv", clear asdouble
gen long key = id * 10000 + year
replace state = . if inlist(key, 81352003, 78842004)
replace wt = . if inlist(key, 74892003, 11222002)
replace d = . if inlist(key, 60252003, 46332006, 24782009, 24662003)
drop key
gen one = 1
xtset id year
file open h using "`fx'/opt27_lp_did_gaps_Stata.csv", write replace
file write h "spec,kind,h,b,se,n" _n
local plain
local x1 controls(x1)
local weights weights(wt)
local never nevertreated
local ylag ylags(1)
local dylag dylags(1)
local absorb absorb(region)
* rw without covariates, and the same estimand by lpdid's regression adjustment
local rw rw
local rw_ra rw controls(one)
local rww rw weights(wt)
local rww_ra rw weights(wt) controls(one)
* pmd(max) with missing outcomes in the rows, then with those rows left out
local pmdmax_blank pmd(max)
local pmdmax pmd(max)
local pmd2 pmd(2)
local pmd3 pmd(3)
* rw without the rows whose treatment is blank: with them its weights are off
local rw_kept rw
local rww_kept rw weights(wt)
foreach spec in plain x1 weights never ylag dylag absorb rw rw_ra rww rww_ra ///
    pmdmax_blank pmdmax pmd2 pmd3 rw_kept rww_kept {
    if "`spec'" == "pmdmax" drop if missing(y)
    if "`spec'" == "rw_kept" drop if missing(d)
    lpdid y, unit(id) time(year) treat(d) cluster(state) pre(3) post(2) pooled ``spec''
    matrix R = e(results)
    local nm : rownames R
    forvalues i = 1/`=rowsof(R)' {
        local r : word `i' of `nm'
        local k = real(substr("`r'", 4, .))
        if substr("`r'", 1, 3) == "pre" local k = -`k'
        if `k' != -1 file write h "`spec',event,`k'," %24.16g (R[`i',1]) "," %24.16g (R[`i',2]) "," (R[`i',7]) _n
    }
    matrix P = e(pooled_results)
    file write h "`spec',pre,0," %24.16g (P[1,1]) "," %24.16g (P[1,2]) "," (P[1,7]) _n
    file write h "`spec',post,0," %24.16g (P[2,1]) "," %24.16g (P[2,2]) "," (P[2,7]) _n
}
file close h
