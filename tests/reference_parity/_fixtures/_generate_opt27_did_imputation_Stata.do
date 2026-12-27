* did_imputation, options and combinations of options that no comparison had
* used (2026-12-27): hbalance, minn with weights, shift with weights, project
* and hetby with weights, a cell fixed effect with autosample, saveweights and
* saveresid. R didimputation has none of them.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_opt27_did_imputation_Stata.do
version 18
clear all
set processors 2
set type double
local fx tests/reference_parity/_fixtures
import delimited using "`fx'/opt27_did_panel.csv", clear asdouble
gen Ei = g if g > 0
file open h using "`fx'/opt27_did_imputation_Stata.csv", write replace
file write h "key,coef,b,se" _n
capture program drop put
program define put
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        file write h "`key',`nm'," %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
    if !missing(e(pre_F)) file write h "`key',pre_F," %24.16g (e(pre_F)) "," %24.16g (e(pre_p)) _n
    file write h "`key',N," (e(N)) "," (e(Nc)) _n
end
local T cluster(state) tol(1e-12) maxit(20000)
local W [aw=wt]
did_imputation y id year Ei, controls(x1) `T'
put x
did_imputation y id year Ei `W', controls(x1) horizons(0/3) pretrends(3) minn(0) `T'
put xw_h
did_imputation y id year Ei, horizons(0/2) hbalance pretrends(2) minn(0) `T'
put balanced
did_imputation y id year Ei [aw=w], controls(x1) horizons(0/2) hbalance pretrends(2) minn(0) `T'
put balanced_xw
did_imputation y id year Ei, shift(1) horizons(0/3) pretrends(2) minn(0) `T'
put shift
did_imputation y id year Ei [aw=w], shift(1) controls(x1) `T'
put shift_xw
did_imputation y id year Ei `W', horizons(0/5) pretrends(2) minn(30) `T'
put minn
did_imputation y id year Ei `W', fe(id region#year) controls(x1) `T'
put cells
did_imputation y id year Ei `W', fe(id state#year) autosample `T'
put cells_auto
did_imputation y id year Ei `W', timecontrols(xc) controls(x1) horizons(0/2) minn(0) `T'
put timecontrols
did_imputation y id year Ei `W', project(xc region) `T'
put project
did_imputation y id year Ei `W', hetby(region) controls(x1) `T'
put hetby
did_imputation y id year Ei `W', controls(x1) saveweights saveresid(rr) `T'
put save
file close h
keep if __w_tau < .
gen __e_tau = rr_tau if d == 0
keep id year __w_tau __e_tau
rename (__w_tau __e_tau) (w e)
format w e %24.16g
sort id year
export delimited using "`fx'/opt27_did_imputation_weights_Stata.csv", replace datafmt
