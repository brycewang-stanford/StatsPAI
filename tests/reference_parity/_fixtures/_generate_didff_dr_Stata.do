* Stata csdid on the indicator of each outcome bin: the estimates behind
* sp.distributional_did (function "dd": the indicator itself) and
* sp.functional_form_test (function "ff": minus the indicator, zero for the
* treated rows). Stata has no command for the whole test; csdid is run bin by
* bin with the edges -10, -1, 0.5, 2, 12. csdid is used as a black box.
*
* Samples of didff_dr_panel.csv
*   panel   all rows, ivar(id)
*   zero    all rows, ivar(id) [iw=w_zero], 25 units with weight zero
*   pair    one treated cohort (2003) and three years, rows with keep == 1,
*           ivar(id): each unit is compared with itself where it is observed
*   rows    the same cohort and years, no ivar() [iw=w_row]: repeated
*           cross-sections
* pair and rows have one post-treatment cell, because csdid weights the cells
* of such data by their row counts and R did by cohort shares.
*
* From tests/reference_parity/_fixtures (csdid 1.81):
*   stata-mp -q -b do _generate_didff_dr_Stata.do
version 18
clear all
set type double
set more off

capture program drop onecase
program define onecase
    args H sample method cov agg opt weight ivar
    local xv = cond("`cov'" == "x", "x1 x2", "")
    local wo = cond("`weight'" != "", "[iw=`weight']", "")
    local iv = cond("`ivar'" != "", "ivar(`ivar')", "")
    foreach fn in dd ff {
        forvalues b = 1/4 {
            quietly csdid `fn'`b' `xv' `wo', `iv' time(year) gvar(g) method(`method')
            local k = 0
            foreach a in `agg' {
                local ++k
                local o = cond("`a'" == "event", "window(`opt')", "")
                quietly estat `a', `o'
                tempname T
                matrix `T' = r(table)
                local name = cond("`a'" == "event", "late", "`a'")
                * estat event puts an empty pre-treatment average first
                local j = cond("`a'" == "event", colnumb(`T', "Post_avg"), 1)
                post `H' ("`sample'") ("`method'") ("`cov'") ("`name'") ///
                    ("`fn'") (`b') (`T'[1,`j']) (`T'[2,`j'])
            }
        }
    }
end

tempname H
postfile `H' str8 sample str8 method str4 cov str8 agg str2 fn byte bin ///
    double(b se) using didff_dr_tmp.dta, replace

import delimited using "didff_dr_panel.csv", clear asdouble
local lo -10 -1 0.5 2
local hi  -1 0.5 2 12
forvalues b = 1/4 {
    local l : word `b' of `lo'
    local h : word `b' of `hi'
    gen dd`b' = y > `l' & y <= `h'
    gen ff`b' = -dd`b' * !(g > 0 & year >= g)
}
foreach m in dripw drimp reg stdipw ipw {
    foreach c in none x {
        onecase `H' panel `m' `c' "simple calendar" "" "" id
    }
}
foreach m in dripw drimp {
    onecase `H' panel `m' x event "2 2" "" id
    onecase `H' zero `m' x simple "" w_zero id
}
keep if inlist(g, 0, 2003) & year <= 2003
foreach m in dripw drimp {
    onecase `H' rows `m' x simple "" w_row
}
keep if keep == 1
foreach m in dripw drimp {
    onecase `H' pair `m' x simple "" "" id
}
postclose `H'
use didff_dr_tmp.dta, clear
format b se %24.17e
export delimited using didff_dr_Stata.csv, replace datafmt
erase didff_dr_tmp.dta
