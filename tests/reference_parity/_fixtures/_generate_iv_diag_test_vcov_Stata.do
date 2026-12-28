* Reference numbers of tests/reference_parity/test_iv_diag_test_vcov_parity.py.
* Stata 18 MP. Anderson-Rubin test: regress, vce(ols | robust) and testparm.
* Robust CLR and K sets: weakiv 2.4.07 (SSC), robust, with and without small;
* their ends by bisection on the p-value weakiv reports at null(b), between
* the points of a grid where the decision changes.
* Run in this folder: stata-mp -b do _generate_iv_diag_test_vcov_Stata.do
version 18
set processors 2
import delimited using opt27_iv_data.csv, clear asdouble
egen byte miss = rowmiss(y d z1 z2 z3 x1 x2 firm)
keep if !miss
tempname out
file open `out' using iv_diag_test_vcov_Stata.csv, write replace text
file write `out' "key,value" _n

local z1 z1
local z2 z1 z2
local z3 z1 z2 z3
local none
local x x1 x2
local fe x1 x2 i.firm

generate double e = .
foreach k in 1 2 3 {
    foreach s in none x fe {
        foreach b in 0 0.7 {
            quietly replace e = y - `b' * d
            foreach v in ols robust {
                quietly regress e ``s'' `z`k'', vce(`v')
                quietly testparm `z`k''
                file write `out' "ar.`k'.`s'.`v'.`b'.F," %24.17g (r(F)) _n
                file write `out' "ar.`k'.`s'.`v'.`b'.p," %24.17g (r(p)) _n
            }
        }
    }
}

capture program drop pv
program define pv, rclass
    args b stat cmd
    quietly weakiv `cmd' null(`=string(`b', "%21.17g")') noci
    return scalar p = e(`stat'_p)
end
capture program drop ends
program define ends
    args out key stat cmd
    local j = 0
    local last = .
    forvalues i = 0/72 {
        local b = -1 + .06 * `i'
        pv `b' `stat' "`cmd'"
        local now = r(p) > .05
        if `last' < . & `now' != `last' {
            local in = cond(`now', `b', `b' - .06)
            local ex = cond(`now', `b' - .06, `b')
            forvalues r = 1/42 {
                local m = (`in' + `ex') / 2
                pv `m' `stat' "`cmd'"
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
foreach k in 2 3 {
    foreach s in x fe {
        foreach small in "" small {
            local cmd ivreg2 y ``s'' (d = `z`k''), robust `small'
            foreach stat in clr k {
                ends `out' `stat'.`k'.`s'.`small' `stat' "`cmd'"
            }
        }
    }
}
which weakiv
file close `out'
