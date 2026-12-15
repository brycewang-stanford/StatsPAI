* Stata 18 MP, fect from SSC, run as a black box:
* stata-mp -b do _generate_fect_stata_Stata.do
set processors 2
import delimited using fect_stata.csv, clear asdouble
tempname fh
file open `fh' using fect_stata_Stata.csv, write replace text
file write `fh' "model,value,covariates,tol,att" _n
foreach tol in 1e-2 1e-3 1e-4 1e-6 {
    foreach m in "fe 0" "ife 1" "ife 2" "mc .003" {
        local meth : word 1 of `m'
        local v : word 2 of `m'
        local o "r(`v')"
        if "`meth'" == "fe" local o ""
        if "`meth'" == "mc" local o "lambda(`v')"
        forvalues c = 0/1 {
            local cv = cond(`c' == 1, "cov(x1 x2)", "")
            quietly fect y, treat(d) unit(id) time(t) method("`meth'") `o' ///
                `cv' tol(`tol') maxiterations(50000)
            matrix A = e(ATT)
            file write `fh' "`meth',`v',`c',`tol'," %20.15g (A[1,1]) _n
        }
    }
}
quietly fect y, treat(d) unit(id) time(t) method("ife") r(4) cv tol(1e-4)
matrix C = e(CV)
forvalues i = 1/5 {
    file write `fh' "cv," (C[`i',1]) ",0,1e-4," %20.15g (C[`i',2]) _n
}
file close `fh'
capture erase .png
