* Stata 18 spregress, ml with weights that are not row standardised:
* reference for sp.gns / sp.sdem(row_normalize=False).
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_option_values_spatial_Stata.do
version 18
clear all
set more off
tempname fh
file open `fh' using "option_values_spatial_Stata.csv", write replace
file write `fh' "case,term,b,se" _n
forvalues s = 1/2 {
    import delimited using "spatial_durbin_error_`s'.csv", clear asdouble
    local N = _N
    forvalues j = 1/`N' {
        qui replace w`j' = w`j' / 10
    }
    spset id
    spmatrix fromdata W = w1-w`N', normalize(none) replace
    foreach m in sdem gns {
        local lag = cond("`m'" == "gns", "dvarlag(W)", "")
        qui spregress y x1 x2, ml `lag' errorlag(W) ivarlag(W: x1 x2) nrtolerance(1e-13) tolerance(1e-13) ltolerance(1e-15)
        matrix b = e(b)
        matrix V = e(V)
        file write `fh' "`s'_`m',ll," %23.16e (e(ll)) ",." _n
        local names : colfullnames b
        local j = 0
        foreach nm of local names {
            local ++j
            file write `fh' "`s'_`m',`nm'," %23.16e (b[1,`j']) "," %23.16e (sqrt(V[`j',`j'])) _n
        }
    }
}
file close `fh'
