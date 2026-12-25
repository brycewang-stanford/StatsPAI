* Inference options of older functions that no comparison had used (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_gaps_inference_Stata.do
* boottest (SSC): every weight type, 99,999 draws. xtscc (SSC): lags of the
* Driscoll-Kraay standard error.
version 18
clear all
set processors 2
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_gaps_inference_Stata.csv", write replace
file write `h' "key,value" _n
import delimited using "`fx'/regcmd_wild.csv", clear asdouble
qui count
file write `h' "N," (r(N)) _n
foreach g in 0 1 {
    regress y d1 w, vce(cluster cl)
    file write `h' "se_d1_`g'," %24.16g (_se[d1]) _n
    foreach v in d1 w {
        foreach w in rademacher mammen webb {
            foreach b in 0 .3 {
                boottest `v' = `b', reps(99999) weight(`w') nograph noci seed(1`g')
                file write `h' "p_`v'_`w'_`b'_`g'," %24.16g (r(p)) _n
            }
        }
    }
}
* 2x2 difference in differences: group, period and their product
import delimited using "`fx'/hdfe_wild_panel.csv", clear asdouble
gen byte post = year >= 2005
egen byte g = group(cl)
gen byte treat = g <= 6
gen byte did = treat * post
regress y treat post did, vce(cluster cl)
file write `h' "did_b," %24.16g (_b[did]) _n
foreach w in rademacher mammen webb {
    boottest did, reps(99999) weight(`w') nograph noci seed(5)
    file write `h' "did_p_`w'," %24.16g (r(p)) _n
}
xtset unit year
foreach m of numlist 0/4 {
    xtscc y d x2, fe lag(`m')
    file write `h' "dk_d_`m'," %24.16g (_se[d]) _n
    file write `h' "dk_x2_`m'," %24.16g (_se[x2]) _n
    xtscc y d x2, lag(`m')
    file write `h' "dkpool_d_`m'," %24.16g (_se[d]) _n
}
file close `h'
