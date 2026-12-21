* Stata 18 references for the DMP regression sensitivity of
* sp.breakdown_frontier(data=...) (2026-12-22):
*   regsensitivity bounds / breakdown (SSC; Diegert, Masten and Poirier,
*   distribution date 20241229), default analysis dmp with rybar = +inf.
* Run from the repository root:
*   python tests/reference_parity/_fixtures/_generate_dmp_data.py
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_dmp_Stata.do
* regsensitivity is installed into a private, git-ignored ado directory
* (_fixtures/_ado_regsens) and run as a black box.
version 18
clear all
set type double
local F "tests/reference_parity/_fixtures"
capture mkdir "`F'/_ado_regsens"
sysdir set PLUS "`c(pwd)'/`F'/_ado_regsens"
sysdir set PERSONAL "`c(pwd)'/`F'/_ado_regsens"
capture which regsensitivity
if _rc ssc install regsensitivity, replace
tempname fh
file open `fh' using "`F'/dmp_regsens_Stata.csv", write replace
file write `fh' "key,value" _n
capture program drop put
program put
    args fh key value
    file write `fh' "`key'," %24.17g (`value') _n
end
capture program drop putmat
program putmat
    * every cell of matrix `m' as key_<row>_<col>; .a is -inf, .b is +inf
    args fh key m
    forvalues i = 1/`=rowsof(`m')' {
        forvalues j = 1/`=colsof(`m')' {
            file write `fh' "`key'_`i'_`j'," %24.17g (`m'[`i', `j']) _n
        }
    }
end
capture program drop putsum
program putsum
    args fh key
    tempname s
    matrix `s' = e(sumstats)
    local names beta_short beta_medium r2_short r2_medium var_y var_x var_x_resid
    forvalues i = 1/7 {
        local nm : word `i' of `names'
        file write `fh' "`key'_`nm'," %24.17g (`s'[`i', 1]) _n
    }
    file write `fh' "`key'_n," %24.17g (e(N)) _n
end

import delimited using "`F'/dmp_regsens.csv", clear asdouble

* A: calibration w1-w3, controls w0 and i.g; frontier over cbar, sign
regsensitivity breakdown y x w1 w2 w3 w0 i.g, compare(w1 w2 w3) cbar(0(.1)1)
tempname m
matrix `m' = e(breakfront_table)
putmat `fh' A_bf `m'
putsum `fh' A

* A: bounds over rxbar at cbar = 1 (Theorem 1), at 0.5 and at 0 (Theorem 3)
foreach c in 1 0.5 0 {
    local tag = subinstr("`c'", ".", "p", .)
    regsensitivity bounds y x w1 w2 w3 w0 i.g, compare(w1 w2 w3) rxbar(0(.1)1.5) cbar(`c')
    matrix `m' = e(idset_table)
    putmat `fh' A_bounds_c`tag' `m'
    put `fh' A_bounds_c`tag'_breakdown e(breakdown)
}

* C: negative medium coefficient, sign hypothesis (beta < 0)
regsensitivity breakdown y2 x w1 w2 w3 w0 i.g, compare(w1 w2 w3) cbar(0 .3 .6 1)
matrix `m' = e(breakfront_table)
putmat `fh' C_bf `m'
putsum `fh' C

* D: explicit hypotheses beta > b (lb) and beta < b (ub), cbar = 1 and 0.4
foreach c in 1 0.4 {
    local tag = subinstr("`c'", ".", "p", .)
    regsensitivity breakdown y x w1 w2 w3 w0 i.g, compare(w1 w2 w3) cbar(`c') beta(0.1 0.2 0.3, lb)
    matrix `m' = e(breakfront_table)
    putmat `fh' D_lb_c`tag' `m'
    regsensitivity breakdown y x w1 w2 w3 w0 i.g, compare(w1 w2 w3) cbar(`c') beta(0.6 1 1.5, ub)
    matrix `m' = e(breakfront_table)
    putmat `fh' D_ub_c`tag' `m'
}

* E: every control used for calibration (no W0)
regsensitivity breakdown y x w1 w2 w3, cbar(0(.25)1)
matrix `m' = e(breakfront_table)
putmat `fh' E_bf `m'
putsum `fh' E
regsensitivity bounds y x w1 w2 w3, rxbar(0(.1)1)
matrix `m' = e(idset_table)
putmat `fh' E_bounds `m'
put `fh' E_bounds_breakdown e(breakdown)

file write `fh' "stata_version," (c(stata_version)) _n
file close `fh'
