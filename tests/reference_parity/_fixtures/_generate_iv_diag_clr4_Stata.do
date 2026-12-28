* Reference numbers of tests/reference_parity/test_iv_diag_test_vcov_parity.py:
* the robust CLR and K sets with three and four instruments. Stata 18 MP and
* weakiv 2.4.07 (SSC), robust, with and without small.
* The ends come from bisection of a p-value at null(b):
*   k     the K p-value weakiv reports
*   clr   the CLR p-value weakiv reports, whose integral is approximate
*   clrx  the CLR p-value of the same two statistics, e(clr_stat) and e(rk),
*         by the adaptive quadrature of Mata: with K ~ chi2(1) and J ~ chi2(k-1)
*         independent, CLR > c exactly when K + J c / (c + rk) > c
* Run in this folder: stata-mp -b do _generate_iv_diag_clr4_Stata.do
version 18
set processors 2
import delimited using opt27_iv_data.csv, clear asdouble
egen byte miss = rowmiss(y d z1 z2 z3 x1 x2 firm)
keep if !miss
generate double z4 = z1 * z2
tempname out
file open `out' using iv_diag_clr4_Stata.csv, write replace text
file write `out' "key,value" _n

mata:
real scalar inside(real scalar u, real rowvector a)
{
    return(2 * normalden(u) * chi2(a[3] - 1, (a[1] - u^2) * (a[1] + a[2]) / a[1]))
}
void clrx(real scalar c, real scalar rk, real scalar k)
{
    class Quadrature scalar q
    q.setEvaluator(&inside())
    q.setLimits((0, sqrt(c)))
    q.setArgument(1, (c, rk, k))
    q.setAbstol(1e-14)
    q.setReltol(1e-13)
    st_numscalar("r(p)", 1 - q.integrate())
}
end
program define pv, rclass
    args b stat k cmd
    quietly weakiv `cmd' null(`=string(`b', "%21.17g")') noci
    if "`stat'" == "clrx" {
        mata: clrx(st_numscalar("e(clr_stat)"), st_numscalar("e(rk)"), `k')
        return scalar p = r(p)
    }
    else return scalar p = e(`stat'_p)
end
program define ends
    args out key stat k cmd
    local j = 0
    local last = .
    forvalues i = 0/24 {
        local b = -1 + .18 * `i'
        pv `b' `stat' `k' "`cmd'"
        local now = r(p) > .05
        if `last' < . & `now' != `last' {
            local in = cond(`now', `b', `b' - .18)
            local ex = cond(`now', `b' - .18, `b')
            forvalues r = 1/42 {
                local m = (`in' + `ex') / 2
                pv `m' `stat' `k' "`cmd'"
                if r(p) > .05 local in = `m'
                else local ex = `m'
            }
            local ++j
            file write `out' "`key'.`j'," %24.17g ((`in' + `ex') / 2) _n
        }
        local last = `now'
    }
    file write `out' "`key'.n," %9.0g (`j') _n
end
foreach k in 3 4 {
    local z = cond(`k' == 3, "z1 z2 z3", "z1 z2 z3 z4")
    foreach small in "" small {
        local cmd ivreg2 y x1 x2 (d = `z'), robust `small'
        foreach stat in k clr clrx {
            ends `out' `stat'.`k'.`small' `stat' `k' "`cmd'"
        }
    }
}
file close `out'
