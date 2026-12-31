* xtreg, fe on a panel where some units have one observation (Stata 18).
* Such a unit does not move the slopes, but Stata counts it in N and in the
* clusters. Reference numbers of
* tests/reference_parity/test_xtreg_singletons_stata_parity.py
version 18
clear all
set seed 11
set obs 60
gen id = _n
gen T = cond(mod(id, 6) == 0, 1, 2 + mod(id, 4))
gen double u = rnormal()
expand T
bysort id: gen t = _n
gen firm = ceil(id / 4)
gen double x = rnormal() + u
gen double z = rnormal()
gen w = 1 + mod(id, 3)
gen double y = x - .5 * z + u + rnormal() * (1 + .5 * (firm > 8))
export delimited id t firm x z w y using xtreg_singletons_data.csv, replace
import delimited using xtreg_singletons_data.csv, clear asdouble
xtset id t
file open f using xtreg_singletons_Stata.csv, write replace
file write f "vce,weight,b_x,b_z,se_x,se_z,n,df_r" _n
foreach v in "" "vce(robust)" "vce(cluster id)" "vce(cluster firm)" {
    foreach wt in "" "[aw=w]" "[pw=w]" {
        qui xtreg y x z `wt', fe `v'
        file write f "`v',`wt'"
        foreach r in _b[x] _b[z] _se[x] _se[z] e(N) e(df_r) {
            file write f "," (strtrim(string(`r', "%21.17g")))
        }
        file write f _n
    }
}
file close f
