* Reference values for tests/reference_parity/test_stata_translation_p28_parity.py
* Stata 18 MP. Run from this directory:
*   stata-mp -b do _generate_translation_p28_Stata.do
* Reads b6_margins_data.csv and ldv_margins_choice.csv (both synthetic, already
* committed); writes translation_p28_Stata.txt ("key value" lines, %21.15e).
* (1) margins, eyex() / eydx() / dyex() / expression() after regress and logit;
* (2) cmclogit and asclogit without basealternative() when the most chosen
*     alternative is not the first one (Stata 18 takes the first);
* (3) xtreg, pa (exchangeable and corr(ar 1) vce(robust)) on panel_hac_data.csv.
version 18
set processors 2
clear all
tempname fh
file open `fh' using "translation_p28_Stata.txt", write replace text
capture program drop dump
program define dump
    args fh prefix mat
    tempname b V
    if "`mat'" == "e" {
        matrix `b' = e(b)
        matrix `V' = e(V)
    }
    else {
        matrix `b' = r(b)
        matrix `V' = r(V)
    }
    local names : colfullnames `b'
    local j = 0
    foreach nm of local names {
        local ++j
        if `V'[`j', `j'] == 0 continue
        local key = subinstr(subinstr("`nm'", ":", "_", .), "#", "X", .)
        file write `fh' "`prefix'_`key' " %21.15e (`b'[1, `j']) _n
        file write `fh' "`prefix'_`key'_se " %21.15e (sqrt(`V'[`j', `j'])) _n
    }
end
import delimited using "b6_margins_data.csv", clear asdouble
regress ypos c.x##i.h i.g, vce(robust)
margins, eyex(x)
dump `fh' ols_eyex r
margins, dyex(x)
dump `fh' ols_dyex r
margins, eydx(x) at(x=30)
dump `fh' ols_eydx_at r
logit yb c.x##i.h i.g, nrtolerance(1e-13) tolerance(1e-13) ltolerance(0)
margins, expression(exp(predict(xb)))
dump `fh' logit_expr r
margins, dydx(x) expression(exp(predict(xb)))
dump `fh' logit_expr_dydx r
margins, eyex(x) atmeans
dump `fh' logit_eyex_mem r
import delimited using "ldv_margins_choice.csv", clear asdouble
bysort id: egen anyc = total(ch*(altn>1))
keep if altn>1 & anyc==1
local opt "nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
cmset id altn
cmclogit ch cost time, casevars(inc) `opt'
dump `fh' cmclogit e
asclogit ch cost time, case(id) alternatives(altn) casevars(inc) `opt'
dump `fh' asclogit e
import delimited using "panel_hac_data.csv", clear asdouble
xtset id t
xtreg y x x2, pa nolog
dump `fh' xtpa e
xtreg y x x2, pa corr(ar 1) vce(robust) nolog
dump `fh' xtpa_ar1 e
file close `fh'
