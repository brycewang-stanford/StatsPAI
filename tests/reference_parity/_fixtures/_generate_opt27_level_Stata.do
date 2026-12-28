* Reference numbers for tests/reference_parity/test_opt27_level_Stata_parity.py.
* Stata's level() moves two things in qreg: the quantile of the interval and,
* through the Hall-Sheather bandwidth, the standard error itself.
* Run from the folder of the fixtures:  stata-mp -b do _generate_opt27_level_Stata.do
clear all
set more off
import delimited "opt27_level.csv", asdouble case(preserve)
tempname out
file open `out' using "opt27_level_Stata.csv", write text replace
file write `out' "command,vce,level,term,se,lower,upper" _n
foreach level in 90 99 {
    foreach vce in iid robust {
        qreg y d x1 x2, level(`level') vce(`vce') nolog
        matrix T = r(table)
        forvalues j = 1/3 {
            local term : word `j' of d x1 x2
            file write `out' "qreg,`vce',`level',`term'"
            foreach i in 2 5 6 {
                file write `out' "," %21.17g (T[`i', `j'])
            }
            file write `out' _n
        }
    }
}
file close `out'
