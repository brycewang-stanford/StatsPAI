* did_imputation (Stata 18) with unit and state x year effects, and its return
* code where the untreated rows do not identify Y(0) (2026-12-28). The panels
* come from _generate_opt27_did_first_stage_R.R.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_opt27_did_first_stage_Stata.do
version 18
clear all
set processors 2
set type double
local fx tests/reference_parity/_fixtures
file open h using "`fx'/opt27_did_first_stage_Stata.csv", write replace
file write h "key,rc,b,se,n" _n
capture program drop put
program define put
    args key rc
    if `rc' file write h "`key',`rc',,," _n
    else file write h "`key',0," %24.16g (_b[tau]) "," %24.16g (_se[tau]) "," (e(N)) _n
end
import delimited using "`fx'/opt27_did_first_stage_panel.csv", clear asdouble
gen Ei = g if g > 0
local T cluster(state) tol(1e-12) maxit(20000)
forvalues k = 1/6 {
    did_imputation y id year Ei [aw=w`k'], fe(id state#year) controls(x1) autosample `T'
    put w`k' 0
}
capture noisily did_imputation y id year Ei [aw=w1], fe(id year) controls(late x1) `T'
put late `=_rc'
import delimited using "`fx'/opt27_did_unlinked_panel.csv", clear asdouble
gen Ei = g if g > 0
capture noisily did_imputation y id year Ei, fe(id m#year)
put unlinked `=_rc'
capture noisily did_imputation y id year Ei, fe(id m#year) autosample
put unlinked_auto `=_rc'
keep if m == 1
capture noisily did_imputation y id year Ei
put unlinked_alone `=_rc'
file close h
