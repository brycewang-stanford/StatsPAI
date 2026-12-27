* Reference for the psmatch2 block of
* tests/reference_parity/test_opt27_matching_R_parity.py: Stata 18 +
* psmatch2 4.0.12 as a black box, with a logit score that has squares and the
* interaction (ps_poly = 2) or cubes too (ps_poly = 3).
* Run from this directory:  stata -b do _generate_opt27_psmatch2.do
clear all
set type double
tempname fh
file open `fh' using "opt27_psmatch2_stata.json", write replace
file write `fh' "{" _n
import delimited using "option_values_matching.csv", clear asdouble
local p1 "x1 x2 x3"
local p2 "`p1' c.x1#c.x1 c.x2#c.x2 c.x3#c.x3 c.x1#c.x2 c.x1#c.x3 c.x2#c.x3"
local p3 "`p2' c.x1#c.x1#c.x1 c.x2#c.x2#c.x2 c.x3#c.x3#c.x3"
local sep ""
forvalues k = 1/3 {
    quietly logit t `p`k'', tolerance(1e-14) ltolerance(1e-14) nrtolerance(1e-14)
    predict double ps`k', pr
    foreach kt in biweight uniform epan {
        quietly psmatch2 t, pscore(ps`k') outcome(y) kernel kerneltype(`kt') bwidth(0.1)
        file write `fh' `"`sep'"`kt'_`k'": ["' %21.16e (r(att)) ", " %21.16e (r(seatt)) "]"
        local sep ", "
    }
    quietly psmatch2 t, pscore(ps`k') outcome(y) neighbor(1)
    file write `fh' `"`sep'"neighbor_`k'": ["' %21.16e (r(att)) ", " %21.16e (r(seatt)) "]"
}
file write `fh' "}" _n
file close `fh'
