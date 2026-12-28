* Reference numbers for test_opt27_panel_absorb_Stata_parity.py: p-values of the
* wild cluster bootstrap with Mammen weights, SSC boottest after reghdfe.
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_opt27_panel_mammen.do
version 18
clear all
set type double
local fx "tests/reference_parity/_fixtures"
import delimited "`fx'/opt27_panel_absorb.csv", clear asdouble
keep if !missing(y, x1, x2) & !inlist(firm, 998, 999)
tempname h
file open `h' using "`fx'/opt27_panel_mammen_Stata.csv", write replace
file write `h' "term,seed,t,p,reps" _n
foreach x in x1 x2 {
    forvalues s = 1/3 {
        qui reghdfe y x1 x2, absorb(firm) cluster(region)
        boottest `x', weight(mammen) reps(99999) seed(`s') nograph
        file write `h' "`x',`s'," %21.16g (r(t)) "," %21.16g (r(p)) "," %9.0f (r(reps)) _n
    }
}
file close `h'
