* Stata lprobust (nprobust 1.0.0) under every vce() that sp.lprobust offers.
* Run from tests/reference_parity/_fixtures.
version 18
clear all
import delimited using "lprobust_vce_data.csv", clear asdouble varnames(1)
gen double at = .
replace at = -0.8 in 1
replace at = 0.3 in 2
replace at = 1.4 in 3
tempname out
file open `out' using "lprobust_vce_Stata.csv", write replace text
file write `out' "spec,vce,point,h,b,N,tau_us,tau_bc,se_us,se_rb" _n
foreach spec in supplied default imse {
    local opt
    if "`spec'" == "supplied" local opt "h(0.7) b(1.1)"
    if "`spec'" == "default" local opt "bwselect(imse-dpi)"
    if "`spec'" == "imse" local opt "bwselect(mse-dpi) p(2) deriv(1) kernel(triangular)"
    foreach v in nn hc0 hc1 hc2 hc3 cr1 {
        local w = cond("`v'" == "nn", "nn 3", cond("`v'" == "cr1", "cluster g", "`v'"))
        capture noisily lprobust y x, eval(at) `opt' vce(`w')
        if _rc continue
        matrix R = e(Result)
        if "`spec'`v'" == "suppliednn" matrix list R
        forvalues i = 1/3 {
            file write `out' "`spec',`v',`i'"
            forvalues j = 2/8 {
                file write `out' "," %21.0g (R[`i', `j'])
            }
            file write `out' _n
        }
    }
}
file close `out'
