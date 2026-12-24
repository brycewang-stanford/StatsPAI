* factor, ml protect(50): the best of 50 random starts, no lower bound on the
* uniquenesses. Stata 18 MP. Run from tests/reference_parity/_fixtures:
*   stata-mp -b do _generate_factor_heywood_Stata.do
version 18
set more off
file open fh using factor_heywood_Stata.csv, write replace
file write fh "design,name,value" _n
foreach s in 61 107 {
    import delimited using factor_heywood_data.csv, clear asdouble
    keep if design == `s'
    factor x1-x7, ml factors(3) protect(50) seed(1) tolerance(1e-12) ltolerance(1e-14)
    matrix P = e(Psi)
    matrix L = e(L)
    forvalues i = 1/7 {
        file write fh "`s',psi_x`i'," %21.0g (P[1, `i']) _n
        forvalues j = 1/3 {
            file write fh "`s',L_`i'_`j'," %21.0g (L[`i', `j']) _n
        }
    }
    foreach k in ll chi2_1 df_1 chi2_i {
        cap file write fh "`s',`k'," %21.0g (e(`k')) _n
    }
    ereturn list
}
file close fh
