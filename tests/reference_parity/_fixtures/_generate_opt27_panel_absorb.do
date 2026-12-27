* Reference numbers for test_opt27_panel_absorb_Stata_parity.py: which regressor
* reghdfe omits as its tolerance changes. Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_opt27_panel_absorb.do
version 18
clear all
set type double
local fx "tests/reference_parity/_fixtures"
import delimited "`fx'/opt27_panel_absorb.csv", clear asdouble
tempname h
file open `h' using "`fx'/opt27_panel_absorb_Stata.csv", write replace
file write `h' "scale,tol,b_x1,b_q" _n
* g0 has mean zero over the rows used, so the raw and the centred sum of
* squares, on which the screen can be based, coincide
keep if !missing(y, x1) & !inlist(firm, 998, 999)
qui su g0
replace g0 = g0 - r(mean)
qui su e
replace e = e - r(mean)
foreach r in 3e-2 1e-2 3e-3 1e-3 3e-4 1e-4 {
    gen double q = g0 + `r' * e
    foreach tol in 1e-4 1e-5 1e-6 1e-8 1e-10 {
        qui reghdfe y x1 q, absorb(firm year) tol(`tol')
        file write `h' "`r',`tol'," %21.16g (_b[x1]) "," %21.16g (_b[q]) _n
    }
    drop q
}
file close `h'
