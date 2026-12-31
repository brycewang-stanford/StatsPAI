* Multiway variances with a negative eigenvalue: how reghdfe, areg, xtreg, fe
* and ppmlhdfe repair them (Stata 18). Data of
* _generate_multiway_translation.do. Reference numbers of
* tests/reference_parity/test_multiway_repair_stata_parity.py
version 18
clear all
import delimited using multiway_translation_data.csv, clear asdouble
gen big = 1000 * x + 5
xtset id t
cap program drop putrow
program putrow
    gettoken lab 0 : 0
    mat b = e(b)
    mat V = e(V)
    local names : colfullnames b
    local j = 0
    foreach nm of local names {
        local ++j
        if !inlist("`nm'", "_cons") {
            file write f "`lab',`nm'," (strtrim(string(b[1,`j'], "%21.15g"))) ///
                "," (strtrim(string(sqrt(V[`j',`j']), "%21.15g"))) _n
        }
    }
end
file open f using multiway_repair_Stata.csv, write replace
file write f "case,term,b,se" _n
local i = 0
foreach c in "id t" "region t" "mover t" "region mover" "id mover t" {
    local k = subinstr("`c'", " ", "_", .)
    reghdfe y x z, absorb(region) cluster(`c') keepsingletons
    putrow reghdfe:`k'
    reghdfe y x z [aw=w], absorb(region) cluster(`c') keepsingletons
    putrow reghdfe_aw:`k'
    areg y x z, absorb(region) vce(cluster `c')
    putrow areg:`k'
    areg y x z [aw=w], absorb(region) vce(cluster `c')
    putrow areg_aw:`k'
    cap noi ppmlhdfe n x z, absorb(region) cluster(`c') keepsingletons
    if !_rc putrow ppmlhdfe:`k'
}
reghdfe y big z, absorb(region id) cluster(mover t) keepsingletons
putrow reghdfe_big:mover_t
areg y big z, absorb(region) vce(cluster mover t)
putrow areg_big:mover_t
xtreg y x z, fe vce(cluster firm wid)
putrow xtreg:firm_wid
xtreg y x z [aw=wid], fe vce(cluster firm wid)
putrow xtreg_aw:firm_wid
xtreg y x z [pw=wid], fe vce(cluster firm wid)
putrow xtreg_pw:firm_wid
* the slopes alone are positive definite here, with _cons they are not
import delimited using option_gaps_ldv.csv, clear asdouble
gen h = floor(g / 4)
bysort g: gen week = mod(_n, 7)
ppmlhdfe cnt x1 x2, absorb(g) cluster(h week) tolerance(1e-12) itolerance(1e-12)
putrow ppmlhdfe_ldv:h_week
file close f
