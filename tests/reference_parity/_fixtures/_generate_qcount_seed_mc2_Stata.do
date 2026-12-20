* Stata side of the second sp.qcount study: qcount 1.0.0 (SSC), one run of
* rep(12000) per quantile in the original row order. Plan and margins:
* test_qcount_seed_mc_equivalence.py (written before this was run).
*   do _generate_qcount_seed_mc2_Stata.do <private ado directory>
* run from tests/reference_parity/_fixtures; writes qcount_seed_mc2_Stata.csv
version 18
clear all
set processors 1
args ados
if "`ados'" != "" adopath ++ "`ados'"
import delimited using b7_count_data.csv, clear asdouble
tempname h
file open `h' using qcount_seed_mc2_Stata.csv, write replace
file write `h' "q,reps,b_cons,b_x1,b_x2,se_cons,se_x1,se_x2" _n
foreach q in 25 50 75 90 {
    quietly qcount y x1 x2, q(`=`q'/100') rep(12000)
    mat b = e(b)
    mat V = e(V)
    file write `h' "`q',12000"
    foreach j in 3 1 2 {
        file write `h' "," %21.17g (b[1,`j'])
    }
    foreach j in 3 1 2 {
        file write `h' "," %21.17g (sqrt(V[`j',`j']))
    }
    file write `h' _n
}
file close `h'
