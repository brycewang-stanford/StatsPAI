* References of tests/reference_parity/test_parts_m1_multi_parity.py:
*   factor / rotate / predict, regression and bartlett -> FactorResult.scores
*   pc_dd_analytic, avgcor() (SSC pcpanel, black box)   -> sp.power_did
* From the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_parts_m1_multi.do
* Writes parts_m1_scores_Stata.csv and parts_m1_pcpanel_Stata.txt. pcpanel is
* read from a private ado directory (ssc install pcpanel there).
version 18
clear all
set type double
set linesize 200
adopath ++ "~/.statspai-ado-pc-design2"
local F "tests/reference_parity/_fixtures"

import delimited "`F'/pc_regression_factor.csv", clear asdouble
local tight tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
local names
foreach m in pf ml {
    foreach r in none varimax promax {
        quietly factor a b c d e f, `m' factors(2) `=cond("`m'"=="ml","`tight'","")'
        if "`r'" == "varimax" quietly rotate, varimax
        if "`r'" == "promax" quietly rotate, promax(3)
        predict `m'_`r'_r1 `m'_`r'_r2, regression
        predict `m'_`r'_b1 `m'_`r'_b2, bartlett
        local names `names' `m'_`r'_*
    }
}
keep `names'
keep in 1/40
format * %24.16e
export delimited using "`F'/parts_m1_scores_Stata.csv", replace datafmt

* the averages of an AR(1) correlation matrix over its pre block, its post
* block (off the diagonal) and the rectangle between them
capture erase "`F'/parts_m1_pcpanel_Stata.txt"
foreach spec in "200 0.2 5 5 0.5 1 0.5" "200 0.2 3 7 0.3 2 0.8" "24 0.9 2 6 0.5 1 0.6" ///
    "500 0.15 8 4 0.6 1 0.9" "12 1.5 3 3 0.25 2 -0.4" {
    tokenize `spec'
    mata: T = `3' + `4'; R = (`7') :^ abs(J(1, T, (1::T)) - J(T, 1, 1..T))
    mata: a = R[|1, 1 \ `3', `3'|]; b = R[|`3' + 1, `3' + 1 \ T, T|]
    mata: st_local("pre", strofreal((sum(a) - `3') / (`3' * (`3' - 1)), "%14.11f"))
    mata: st_local("post", strofreal((sum(b) - `4') / (`4' * (`4' - 1)), "%14.11f"))
    mata: st_local("cross", strofreal(mean(vec(R[|1, `3' + 1 \ `3', T|])), "%14.11f"))
    pc_dd_analytic, n(`1') mde(`2') pre(`3') post(`4') p(`5') sd(`6') ///
        avgcor(`pre' `post' `cross') trueparameters outfile("`F'/parts_m1_pcpanel_Stata") append
}
