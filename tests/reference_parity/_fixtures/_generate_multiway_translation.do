* Multiway vce(cluster a b) of regress, areg, xtreg, fe (Stata 18) and
* cluster(a b) of ppmlhdfe, on an unbalanced panel with singleton groups.
* Reference numbers of tests/reference_parity/test_stata_multiway_cluster_parity.py
* Run in the folder of the fixtures:  stata-mp -b do <this file>
version 18
clear all
set seed 63
set obs 480
gen id = ceil(_n/6)
bysort id: gen t = _n
gen firm = mod(id*5, 14) + 1
gen region = mod(id, 9) + 1
gen mover = mod(id*5 + 4*(t > 3)*(mod(id, 3) == 0), 13) + 1
gen u = rnormal()
bysort id (t): replace u = u[1]
gen v = rnormal()
bysort mover (id t): replace v = v[1]
gen x = round(rnormal() + .5*u + .4*v, .0001)
gen z = round(rnormal() + .3*x, .0001)
gen y = round(1 + x - .5*z + u + .6*v + rnormal(), .0001)
gen n = rpoisson(exp(.3 + .2*x))
gen w = 1 + mod(_n, 3)
gen wid = 1 + mod(id, 3)
gen half = 1 + (mod(_n, 5) > 2)
drop if mod(_n, 11) == 0 | (id <= 4 & t > 1)
keep id t firm region mover x z y n w wid half
recast double x z y
foreach q in x z y {
    replace `q' = round(`q', .0001)
}
sort id t
export delimited using multiway_translation_data.csv, replace
import delimited using multiway_translation_data.csv, clear asdouble
xtset id t

cap program drop putrow
program putrow
    gettoken lab 0 : 0
    mat b = e(b)
    mat V = e(V)
    mat T = r(table)
    local names : colfullnames b
    local j = 0
    foreach nm of local names {
        local ++j
        if inlist("`nm'", "x", "z", "2.half", "2.half#c.x", "_cons") {
            file write f "`lab',`nm'," %21.15g (b[1,`j']) "," ///
                %21.15g (sqrt(V[`j',`j'])) "," %21.15g (T[4,`j']) "," ///
                %21.15g (T[5,`j']) "," %21.15g (T[6,`j']) _n
        }
    }
end

file open f using multiway_translation_Stata.csv, write replace
file write f "case,term,b,se,p,lo,hi" _n
regress y x z, vce(cluster id mover)
putrow regress
regress y x z [pw=w], vce(cluster id mover)
putrow regress_pw
regress y x z i.half, vce(cluster firm t)
putrow regress_factor
regress y x z, noconstant vce(cluster id mover)
putrow regress_nocons
areg y x z, absorb(region) vce(cluster id mover)
putrow areg
areg y x z, absorb(region) vce(cluster id mover t)
putrow areg_three
areg y x z [aw=w], absorb(region) vce(cluster id mover)
putrow areg_aw
areg y x z, absorb(id) vce(cluster id mover)
putrow areg_id
xtreg y x z, fe vce(cluster firm region)
putrow xtreg
xtreg y x z i.half##c.x, fe vce(cluster id firm)
putrow xtreg_factor
xtreg y x z [pw=wid], fe vce(cluster firm region)
putrow xtreg_pw
xtreg y x z, fe vce(cluster id firm region)
putrow xtreg_three
ppmlhdfe n x z, absorb(region) cluster(id mover)
putrow ppmlhdfe
file close f
