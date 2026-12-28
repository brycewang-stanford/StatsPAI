* Stahel-Donoho estimator of Stata robmv (test_opt27_multi_R_parity.py)
* Input: the first 41 rows of robust_cov_parity.json as opt27_sde_data.csv, and
* opt27_sde_ties_*.csv of _generate_opt27_sde_ties_data.py (repeated rows).
* Run from tests/reference_parity/_fixtures:
*   stata-mp -b do _generate_opt27_sde_Stata.do
clear all
set type double
forvalues p = 1/2 {
    import delimited using opt27_sde_data.csv, clear asdouble
    local v = cond(`p' == 1, "x1", "x1 x2")
    local c = sqrt(invchi2(`p', .5))
    robmv sd `v', nsamp(5000) huber cutoff(`c') generate(d o w)
    matrix C = e(Cov)
    matrix m = e(mu)
    forvalues j = 1/`p' {
        gen double m`j' = m[1, `j']
        gen double v`j' = C[`j', `j']
    }
    keep d w m* v*
    format * %21.16g
    export delimited using opt27_sde_Stata_`p'.csv, replace datafmt
}
forvalues p = 2/3 {
    import delimited using opt27_sde_ties_`p'.csv, clear asdouble
    local c = sqrt(invchi2(`p', .5))
    robmv sd x*, nsamp(20000) huber cutoff(`c') generate(d o w)
    matrix C = e(Cov)
    matrix m = e(mu)
    forvalues j = 1/`p' {
        gen double m`j' = m[1, `j']
        forvalues k = 1/`p' {
            gen double v`j'`k' = C[`j', `k']
        }
    }
    keep d w m* v*
    format * %21.16g
    export delimited using opt27_sde_ties_Stata_`p'.csv, replace datafmt
}
