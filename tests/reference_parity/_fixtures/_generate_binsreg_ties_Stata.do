* Stata 18 reference for sp.binscatter(ties="stata"): SSC binsreg, bins
* fixed at 28-50 and chosen by the default selection.
* Run from this folder after _generate_binsreg_ties_data.py.
set processors 2
set more off
tempfile dots
tempname h
postfile `h' str8 x str8 spec int bin double(n xbar dot lo hi) using ties_tmp, replace
import delimited binsreg_ties.csv, clear case(preserve) asdouble
foreach v in unit normal large small coarse {
    foreach s in 28 33 40 50 33w auto {
        preserve
        local J = real(subinstr("`s'", "w", "", .))
        local w = cond(strpos("`s'", "w"), "w", "")
        local o = cond("`s'" == "auto", "", "nbins(`J')")
        capture noisily binsreg y `v' `w', `o' dots(0 0) ci(1 1) vce(robust) nodraw savedata(`dots') replace
        if _rc == 0 {
            use `dots', clear
            keep if !missing(dots_x) & dots_isknot == 0
            describe, short
            forvalues i = 1/`=_N' {
                post `h' ("`v'") ("`s'") (dots_binid[`i']) (dots_n[`i']) (dots_x[`i']) (dots_fit[`i']) (CI_l[`i']) (CI_r[`i'])
            }
        }
        restore
    }
}
postclose `h'
use ties_tmp, clear
format n xbar dot lo hi %20.16g
export delimited binsreg_ties_Stata.csv, replace datafmt
erase ties_tmp.dta
which binsreg

* sp.binscatter(method="classic", ties="stata"): SSC binscatter, 20-40 bins.
tempfile all
local first 1
import delimited binsreg_ties.csv, clear case(preserve) asdouble
foreach v in unit normal large small coarse {
    foreach J in 20 33 40 {
        preserve
        quietly binscatter y `v', n(`J') savedata(ties_tmp) replace nodraw
        import delimited ties_tmp.csv, clear case(preserve) asdouble
        rename (`v' y) (xbar ybar)
        gen x = "`v'"
        gen n_bins = `J'
        if !`first' append using `all'
        save `all', replace
        local first 0
        restore
    }
}
use `all', clear
sort x n_bins xbar
export delimited x n_bins xbar ybar using binscatter_ties_Stata.csv, replace
erase ties_tmp.csv
erase ties_tmp.do
which binscatter
