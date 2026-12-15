* Stata 18 npregress kernel for sp.npregress.
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_np_kernel_Stata.do
* Reads np_kernel_data.csv (from _generate_np_kernel.R); writes
* np_kernel_stata.csv with one line per number: case, name, value.
version 18.0
clear all
set more off
set processors 2
tempname h
file open `h' using np_kernel_stata.csv, write replace
file write `h' "case,name,value" _n
capture program drop wr
program wr
    args h case name value
    file write `h' "`case',`name'," %23.17g (`value') _n
end
capture program drop keepfit
program keepfit
    args h case
    tempname b V
    matrix `b' = e(b)
    local names mean a b q r
    local j 0
    foreach n of local names {
        local ++j
        wr `h' `case' `n' `b'[1,`j']
    }
    wr `h' `case' r2 e(r2)
end
import delimited using np_kernel_data.csv, clear case(preserve) asdouble
encode u, generate(uu)
foreach k in epanechnikov gaussian {
    npregress kernel y a b i.uu, kernel(`k') ///
        bwidth(.9 1.5 .2 1.1 1.9 .2, copy) predict(f*, replace)
    keepfit `h' `k'
    forvalues i = 1/8 {
        wr `h' `k'_fit `i' f1[`i']
        wr `h' `k'_da `i' f2[`i']
        wr `h' `k'_db `i' f3[`i']
    }
}
* margins at given values, and bootstrap standard errors at fixed bandwidths
npregress kernel y a b i.uu, kernel(gaussian) ///
    bwidth(.9 1.5 .2 1.1 1.9 .2, copy) vce(bootstrap, reps(1000) seed(101))
matrix V = e(V)
local j 0
foreach n in mean a b q r {
    local ++j
    wr `h' gaussian_bse `n' sqrt(V[`j',`j'])
}
margins, at(a=(-1 0 1)) reps(1000) seed(102)
matrix M = r(b)
matrix V = r(V)
forvalues j = 1/3 {
    wr `h' margins `j' M[1,`j']
    wr `h' margins_bse `j' sqrt(V[`j',`j'])
}
* selected bandwidths, continuous regressors only
npregress kernel y a b, kernel(gaussian) tolerance(1e-12) ltolerance(1e-14) ///
    iterate(500)
matrix B = e(bwidth)
matrix L = e(ilog_mean)
matrix E = e(ilog_effect)
wr `h' cv h_a B[1,1]
wr `h' cv h_b B[1,2]
matrix list B
matrix list L
matrix list E
npregress kernel y a, kernel(gaussian) tolerance(1e-12) ltolerance(1e-14) ///
    iterate(500)
matrix B = e(bwidth)
matrix list B, format(%21.17g)
matrix L = e(ilog_mean)
matrix list L, format(%21.17g)
file close `h'
