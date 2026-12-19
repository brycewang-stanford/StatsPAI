*! Reference numbers for tests/reference_parity/test_yatchew_parity.py
*! Stata 18 MP, yatchew_test (de Chaisemartin, D'Haultfoeuille, Ciccia,
*! Knau and Sow), used as a black box. Run from this directory:
*!   stata-mp -b do _generate_yatchew_Stata.do
*! `no_updates` stops the command from updating itself while it runs.
version 18
clear all
set more off
set type double
import delimited "yatchew_data.csv", clear asdouble

tempname fh
file open `fh' using "yatchew_Stata.json", write replace
file write `fh' "{" _n
file write `fh' `"  "_meta": {"stata": "`c(stata_version)' `c(edition_real)'", "command": "yatchew_test", "'
file write `fh' `""data": "yatchew_data.csv", "n": `=_N'},"' _n
local first 1
foreach yv in y_lin y_quad y_flat {
    foreach ord in 0 1 2 {
        foreach hr in 0 1 {
            local opt = cond(`hr', "het_robust", "")
            quietly yatchew_test `yv' x, order(`ord') `opt' no_updates
            matrix R = r(results)
            if !`first' file write `fh' "," _n
            local first 0
            file write `fh' `"  "`yv'|order`ord'|hr`hr'": {"s2_lin": "' %23.16e (R[1,1]) ///
                `", "s2_diff": "' %23.16e (R[1,2]) `", "statistic": "' %23.16e (R[1,3]) ///
                `", "pvalue": "' %23.16e (R[1,4]) `", "n": "' %9.0f (R[1,5]) "}"
        }
    }
}
file write `fh' _n "}" _n
file close `fh'
