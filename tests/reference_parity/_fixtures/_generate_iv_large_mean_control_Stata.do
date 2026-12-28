* Reference numbers of tests/reference_parity/test_iv_large_mean_control_parity.py.
* 2SLS with a control whose mean is large beside its spread: a Unix timestamp
* (sec), and a calendar year with its square. Stata 18 MP, ivregress 2sls and
* weakiv 2.4.07 (SSC); the ends of the robust CLR set by bisection on its
* p-value at null(b).
* The year enters centred (key "year"), which leaves the model unchanged: with
* yr and yr^2 as they are, ivregress gives 1.0815 instead of 1.0833 for the
* coefficient (key "raw"), where R ivreg and exact arithmetic give 1.0833.
* Run in this folder: stata-mp -b do _generate_iv_large_mean_control_Stata.do
version 18
set processors 2
import delimited using opt27_iv_data.csv, clear asdouble
egen byte miss = rowmiss(y d z1 z2 z3 x1 x2 firm)
keep if !miss
generate double sec = round(1.7e9 + 2592000 * x1)
generate double yr = 2000 + round(5 * x1)
generate double yr2 = yr^2
generate double yc = yr - 2000
generate double yc2 = yc^2
tempname out
file open `out' using iv_large_mean_control_Stata.csv, write replace text
file write `out' "key,value" _n
local sec sec x2
local raw yr yr2 x2
local year yc yc2 x2
foreach s in sec year raw {
    foreach v in "unadjusted" "robust" "cluster firm" {
        quietly ivregress 2sls y ``s'' (d = z1 z2), vce(`v') small
        local w : word 1 of `v'
        file write `out' "`s'.`w'.b," %24.17g (_b[d]) _n
        file write `out' "`s'.`w'.se," %24.17g (_se[d]) _n
        quietly regress y d ``s'', vce(`=cond("`w'" == "unadjusted", "ols", "`v'")')
        file write `out' "`s'.`w'.ols_b," %24.17g (_b[d]) _n
        file write `out' "`s'.`w'.ols_se," %24.17g (_se[d]) _n
    }
}
capture program drop pv
program define pv, rclass
    quietly weakiv ivreg2 y sec x2 (d = z1 z2), robust small ///
        null(`=string(`1', "%21.17g")') noci
    return scalar p = e(clr_p)
end
local j = 0
local last = .
forvalues i = 0/72 {
    local b = -1 + .06 * `i'
    pv `b'
    local now = r(p) > .05
    if `last' < . & `now' != `last' {
        local in = cond(`now', `b', `b' - .06)
        local ex = cond(`now', `b' - .06, `b')
        forvalues r = 1/42 {
            local m = (`in' + `ex') / 2
            pv `m'
            if r(p) > .05 local in = `m'
            else local ex = `m'
        }
        local ++j
        file write `out' "sec.clr.`j'," %24.17g ((`in' + `ex') / 2) _n
    }
    local last = `now'
}
file close `out'
