* Reference values for test_xtfrontier_stata_parity.py: xtfrontier (Stata 18),
* frontier with unit dummies, and sfpanel, model(bc95) from SSC, all with the
* convergence tolerances at rounding level. Run from this folder:
*     do _generate_xtfrontier_Stata.do
* Data: tests/r_parity/data/29_panel_sfa.csv (the Track A panel).
clear all
set type double
tempname H
postfile `H' str12 fit str20 term double(b se) using "_xtf_tmp.dta", replace
import delimited "../../r_parity/data/29_panel_sfa.csv", clear case(preserve) asdouble
xtset unit year
gen z = lnk * lnl
* ten firms of thirty rows and inefficiency that changes from row to row, for
* the true-fixed-effects model (its likelihood is unbounded on six rows a unit)
gen firm = floor(unit / 5)
gen y2 = lny - 1.5 * abs(sin(1.7 * _n))^3
constraint 1 [mu]_cons = 0
local tight "tolerance(1e-13) ltolerance(1e-15) nrtolerance(1e-13) iterate(300)"
local ti_tn   "xtfrontier lny lnk lnl, ti `tight'"
local ti_hn   "xtfrontier lny lnk lnl, ti constraints(1) `tight'"
local tvd_tn  "xtfrontier lny lnk lnl, tvd `tight'"
local tvd_hn  "xtfrontier lny lnk lnl, tvd constraints(1) `tight'"
local tfe     "frontier y2 lnk lnl i.firm, `tight'"
local bc95    "sfpanel lny lnk lnl, model(bc95) emean(z) `tight'"
foreach fit in ti_tn ti_hn tvd_tn tvd_hn tfe bc95 {
    ``fit''
    post `H' ("`fit'") ("ll") (e(ll)) (.)
    matrix b = e(b)
    matrix V = e(V)
    local names : colfullnames b
    forvalues j = 1/`=colsof(b)' {
        local nm : word `j' of `names'
        if strpos("`nm'", "firm") == 0 {
            post `H' ("`fit'") ("`nm'") (b[1, `j']) (sqrt(V[`j', `j']))
        }
    }
}
postclose `H'
use "_xtf_tmp.dta", clear
format b se %24.17g
export delimited using "xtfrontier_Stata.csv", replace datafmt
erase "_xtf_tmp.dta"
