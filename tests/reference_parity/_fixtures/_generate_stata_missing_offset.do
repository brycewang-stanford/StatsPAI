* Rows with a missing offset / exposure leave the sample (Stata 18).
* Run from this directory. Writes missing_offset_data.csv (the data) and
* missing_offset_Stata.csv (N, coefficients, standard errors).
version 18
clear all
set seed 20261229
set obs 400
gen double x = round(rnormal(), .0001)
gen g = ceil(_n / 10)
gen double e = round(.5 + 1.5 * runiform(), .0001)
gen y = rpoisson(exp(.3 + .3 * x) * e * rgamma(2, .5))
replace e = . if inlist(_n, 7, 60, 61, 188, 399)
gen double o = ln(e)
replace x = . in 100
format x e o %21.0g
export delimited y x g e o using missing_offset_data.csv, replace datafmt
tempname p
postfile `p' str20 command str12 term double(b se n) using _tmp, replace
program define keep_, rclass
    args p name eq
    post `p' ("`name'") ("x") (_b[`eq'x]) (_se[`eq'x]) (e(N))
    post `p' ("`name'") ("_cons") (_b[`eq'_cons]) (_se[`eq'_cons]) (e(N))
end
foreach a in "offset(o)" "exposure(e)" {
    local w = substr("`a'", 1, strpos("`a'", "(") - 1)
    poisson y x, `a' tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
    keep_ `p' "poisson_`w'"
    nbreg y x, `a' tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
    keep_ `p' "nbreg_`w'"
    gnbreg y x, `a' tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
    keep_ `p' "gnbreg_`w'"
    glm y x, family(poisson) `a' tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
    keep_ `p' "glm_`w'" "y:"
    xtset g
    xtgee y x, family(poisson) corr(independent) `a' tolerance(1e-12)
    keep_ `p' "gee_`w'"
    xtpoisson y x, re `a' tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
    keep_ `p' "xtpoisson_`w'"
}
postclose `p'
use _tmp, clear
format b se %21.0g
export delimited using missing_offset_Stata.csv, replace datafmt
erase _tmp.dta
