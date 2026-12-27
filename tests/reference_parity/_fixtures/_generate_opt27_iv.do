* Reference numbers of tests/reference_parity/test_opt27_iv_Stata_parity.py.
* Stata 18 MP, weakiv (SSC). No R package inverts the cluster-robust CLR and K
* tests, or has the minimum-distance statistics for i.i.d. errors.
* Run in this folder: stata-mp -b do _generate_opt27_iv.do
version 18
set processors 2
set type double
import delimited using opt27_iv_data.csv, clear asdouble
egen byte miss = rowmiss(_all)
keep if !miss
foreach v in y d z1 z2 x1 x2 {
    egen double m = mean(`v'), by(firm)
    generate double f_`v' = `v' - m
    drop m
}
tempname out
file open `out' using opt27_iv_Stata.csv, write replace text
file write `out' "key,value" _n

* ends of the 95% sets: bisection on the p-value weakiv reports at null(b)
capture program drop endpoint
program define endpoint
    args out key cmd stat inside outside
    local a = `inside'
    local b = `outside'
    forvalues i = 1/42 {
        local m = (`a' + `b') / 2
        quietly weakiv `cmd' null(`=string(`m', "%21.17g")') noci
        if e(`stat'_p) > .05 local a = `m'
        else local b = `m'
    }
    file write `out' "`key'," %24.17g ((`a' + `b') / 2) _n
end
local raw ivreg2 y x1 x2 (d = z1 z2), cluster(firm)
local fe ivreg2 f_y f_x1 f_x2 (f_d = f_z1 f_z2), cluster(firm)
foreach m in raw fe {
    endpoint `out' `m'.clr.lo "``m''" clr 1 .3
    endpoint `out' `m'.clr.hi "``m''" clr 1 1.8
    endpoint `out' `m'.k.lo "``m''" k 1 .3
    endpoint `out' `m'.k.hi "``m''" k 1 1.8
}
* i.i.d. errors, minimum distance: AR and K at two nulls
foreach b in 0.4 1.3 {
    foreach s in "" small {
        quietly weakiv ivreg2 y x1 x2 (d = z1 z2 z3), md null(`b') noci `s'
        file write `out' "md`s'.`b'.ar," %24.17g (e(ar_chi2)) _n
        file write `out' "md`s'.`b'.k," %24.17g (e(k_chi2)) _n
    }
}
which weakiv
file close `out'
