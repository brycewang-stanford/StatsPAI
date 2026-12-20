* Stata side of the sp.qcount seed study: qcount 1.0.0 (SSC), rep(200).
* Plan and margins: test_qcount_seed_mc_equivalence.py (written before this
* was run). qcount resets its own random numbers, so set seed does not change
* its output; each replication instead sorts the rows in a random order (which
* does not make them independent: see the outcome in the test).
*   do _generate_qcount_seed_mc_Stata.do <private ado directory>
* run from tests/reference_parity/_fixtures; writes qcount_seed_mc_Stata.csv
version 18
clear all
set processors 1
args ados
if "`ados'" != "" adopath ++ "`ados'"
tempname h
file open `h' using qcount_seed_mc_Stata.csv, write replace
file write `h' "q,seed,b_cons,b_x1,b_x2,se_cons,se_x1,se_x2" _n
foreach q in 25 50 75 90 {
    forvalues k = 1/30 {
        import delimited using b7_count_data.csv, clear asdouble
        local s = 1000 + 100000*`k'
        set seed `s'
        gen double u = runiform()
        sort u
        quietly qcount y x1 x2, q(`=`q'/100') rep(200)
        mat b = e(b)
        mat V = e(V)
        file write `h' "`q',`s'"
        foreach j in 3 1 2 {
            file write `h' "," %21.17g (b[1,`j'])
        }
        foreach j in 3 1 2 {
            file write `h' "," %21.17g (sqrt(V[`j',`j']))
        }
        file write `h' _n
    }
}
file close `h'
