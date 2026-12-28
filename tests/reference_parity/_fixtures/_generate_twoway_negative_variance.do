* Two-way clustering when the variance of the only coefficient is negative.
* Stata 18, reghdfe 6.12.x, ivreghdfe, ppmlhdfe, boottest. Run in this directory:
*   stata-mp -b do _generate_twoway_negative_variance.do
version 18
set type double
tempname h
postfile `h' str12 cmd str1 case double(b se v p) ///
    using twoway_negative_variance_tmp, replace

capture program drop take
program take
    args h cmd case
    matrix B_ = e(b)
    matrix V_ = e(V)
    local col = colnumb(B_, "x")
    scalar vv = V_[`col', `col']
    test x
    post `h' ("`cmd'") ("`case'") (B_[1, `col']) (_se[x]) (vv) (r(p))
end

foreach case in a b c {
    import delimited using twoway_negative_variance.csv, clear asdouble
    keep if case == "`case'"
    regress y x, nocons vce(cluster g t)
    take `h' regress `case'
    reghdfe y x, absorb(g) vce(cluster g t)
    take `h' reghdfe `case'
    ivreghdfe y (x = z), absorb(g) cluster(g t)
    take `h' ivreghdfe `case'
    ppmlhdfe c x, absorb(g) cluster(g t)
    take `h' ppmlhdfe `case'
    regress y x, nocons cluster(g)
    boottest x, cluster(g t) bootcluster(g) reps(999) nograph
    scalar bp = r(p)
    post `h' ("boottest") ("`case'") (_b[x]) (.) (.) (bp)
}
postclose `h'
use twoway_negative_variance_tmp, clear
format b se v p %24.17g
export delimited using twoway_negative_variance_Stata.csv, replace datafmt
erase twoway_negative_variance_tmp.dta
