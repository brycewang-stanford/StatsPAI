* prodest, translog ACF, on prodest_panel.csv (2026-12-24, line m2).
* prodest 1.2.2 (SSC, Rovigatti and Mollisi) is run as a black box. It starts
* its search from randomly perturbed values and has no tolerance option, so two
* seeds of two optimisers are recorded. Coefficients: l, k, l^2, l*k, k^2 (no
* 1/2 on the squares). reps(3) is the fewest its bootstrap runs with.
version 18
clear all
set processors 1
set type double
import delimited using "prodest_panel.csv", clear asdouble
xtset id year
tempname fh
file open `fh' using "parts_m2_misc_Stata.csv", write replace text
file write `fh' "optimizer,seed,l,k,ll,lk,kk" _n
foreach opt in nm bfgs {
    forvalues s = 1/2 {
        set seed `s'
        quietly prodest y, free(l) state(k) proxy(m) method(lp) acf translog ///
            valueadded poly(2) reps(3) id(id) t(year) optimizer(`opt') maxiter(100000)
        matrix b = e(b)
        file write `fh' "`opt',`s'"
        forvalues j = 1/5 {
            file write `fh' "," %23.16e (b[1, `j'])
        }
        file write `fh' _n
    }
}
file close `fh'
