* Two-sided p-values of Stata's rdrandinf / rdwinselect (rdlocrand 3.0) and
* of permute, with the random assignments permute drew, so that the p-values
* can be recomputed without simulation error. Stata 18 MP.
*
* rdrandinf, rdwinselect (one window) and permute, started from the same seed on
* the same window, draw the same assignments: their p-values coincide.
*
* rdlocrand_doubled_draws.csv: window, then the 0/1 assignment of the rows of
*   the window in data order; the first row of a window is the observed one.
* rdlocrand_doubled_Stata.csv: case, value.
* Run from tests/reference_parity/_fixtures:
*   stata-mp -b do _generate_rdlocrand_doubled_Stata.do
version 18
set more off
import delimited using rdlocrand_doubled_data.csv, clear asdouble
gen double rx = .3*d + .7*(mod(_n,3)==0)*d + (mod(_n,5)==0)*(1-d)
file open out using rdlocrand_doubled_Stata.csv, write replace
file write out "case,value" _n
file open fh using rdlocrand_doubled_draws.csv, write replace
file write fh "window,assignment" _n
program define record, rclass
    args tag
    quietly summarize y if d == 1, meanonly
    local a = r(mean)
    quietly summarize y if d == 0, meanonly
    return scalar dm = `a' - r(mean)
    mata: st_local("s", invtokens(strofreal(st_data(., "d"))', ""))
    file write fh "`tag',a`s'" _n
end
foreach w in 6 9 12 {
    preserve
    keep if abs(x) <= `w'/10 + 1e-9
    set seed 777
    permute d dm = r(dm), reps(500) nowarn nodots: record `w'
    matrix P = r(p_twosided)
    file write out "permute_y_`w'," %21.0g (P[1,1]) _n
    restore
}
local o wl(-1.2) wr(1.2) reps(500) seed(777)
foreach st in diffmeans ranksum ksmirnov {
    rdrandinf y x, `o' statistic(`st')
    file write out "rdrandinf_`st'," %21.0g (r(randpval)) _n
}
rdrandinf y x, `o' nulltau(.4)
file write out "rdrandinf_nulltau," %21.0g (r(randpval)) _n
rdrandinf y x, `o' fuzzy(rx itt)
file write out "rdrandinf_fuzzy," %21.0g (r(randpval)) _n
rdrandinf y x, `o' ci(.05 -2(.05)2)
matrix C = r(CI)
file write out "rdrandinf_ci_low," %21.0g (C[1,1]) _n
file write out "rdrandinf_ci_high," %21.0g (C[1,2]) _n
foreach w in 6 9 12 {
    foreach st in diffmeans ranksum ksmirnov hotelling {
        rdwinselect x w y, wmin(`=`w'/10') wstep(.3) nwindows(1) reps(500) seed(777) statistic(`st')
        matrix R = r(results)
        file write out "rdwinselect_`st'_`w'," %21.0g (R[1,1]) _n
    }
}
file close out
file close fh
