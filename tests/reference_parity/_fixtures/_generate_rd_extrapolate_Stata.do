* sp.rd_extrapolate(method = "ols") against Stata 18: regress in each arm and
* for the covariate on the score, suest for the joint robust variance, lincom
* at given covariate values (which is what margins, dydx() at() reports) and
* nlcom for the effect at a score value with the covariate profile estimated.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_rd_extrapolate_Stata.do
version 18
clear all
set type double
import delimited using "tests/reference_parity/_fixtures/rd_extrapolate.csv", clear asdouble
qui regress w z1 z2 if x >= 0
estimates store treated
qui regress w z1 z2 if x < 0
estimates store control
qui regress z1 x
estimates store p1
qui regress z2 x
estimates store p2
qui suest treated control p1 p2
tempname fh
file open `fh' using "tests/reference_parity/_fixtures/rd_extrapolate_Stata.json", write replace
file write `fh' "{" _n
local i 0
foreach x0 in -0.75 -0.25 0 0.4 0.9 {
    qui nlcom ([treated_mean]_cons - [control_mean]_cons) ///
        + ([treated_mean]z1 - [control_mean]z1) * ([p1_mean]_cons + [p1_mean]x * `x0') ///
        + ([treated_mean]z2 - [control_mean]z2) * ([p2_mean]_cons + [p2_mean]x * `x0')
    matrix b = r(b)
    matrix V = r(V)
    file write `fh' `"  "nlcom_`i'": {"x": "' %9.4f (`x0') `", "cate": "' %24.16e (b[1,1]) `", "se": "' %24.16e (sqrt(V[1,1])) "}," _n
    local ++i
}
file write `fh' `"  "_meta": {"generated_by": "_generate_rd_extrapolate_Stata.do", "stata": "`c(stata_version)'"}"' _n "}" _n
file close `fh'
