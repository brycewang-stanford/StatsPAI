* The four models of SPost13 countfit refitted to convergence, with the averages
* countfit builds from them, in double precision. For sp.countfit.
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_countfit_tight_Stata.do
clear all
set more off
local fix "tests/reference_parity/_fixtures"
import delimited using "`fix'/ldv_margins_counts.csv", asdouble clear
local opt tolerance(1e-14) ltolerance(1e-16) nrtolerance(1e-14) iterate(200)
tempname out
file open `out' using "`fix'/countfit_tight_Stata.csv", write replace text
file write `out' "model|name|value" _n
capture program drop put
program define put
    args h model
    foreach s in ll k N {
        file write `h' "`model'|`s'|" %21.0g (e(`s')) _n
    }
    forvalues j = 0/9 {
        tempvar p
        quietly predict double `p', pr(`j')
        quietly summarize `p', meanonly
        local pr = r(mean)
        quietly count if y == `j'
        local ob = r(N) / _N
        file write `h' "`model'|pr`j'|" %21.0g (`pr') _n
        file write `h' "`model'|pearson`j'|" %21.0g (_N * (`ob' - `pr')^2 / `pr') _n
    }
end
quietly poisson y x f, `opt'
put `out' poisson
quietly nbreg y x f, `opt'
put `out' nbreg
quietly zip y x f, inflate(z x) forcevuong `opt'
file write `out' "zip|vuong|" %21.0g (e(vuong)) _n
put `out' zip
quietly zinb y x f, inflate(z x) forcevuong `opt'
file write `out' "zinb|vuong|" %21.0g (e(vuong)) _n
put `out' zinb
file close `out'
