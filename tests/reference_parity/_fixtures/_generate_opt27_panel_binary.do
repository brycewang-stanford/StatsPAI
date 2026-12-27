* Reference numbers for test_opt27_panel_binary_Stata_parity.py: xtlogit and
* xtprobit with missing outcomes, unit means of the estimation sample and a
* collinear regressor; xtgls and xtreg, fe on the same rows. From the
* repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_opt27_panel_binary.do
version 18
clear all
set type double
local fx "tests/reference_parity/_fixtures"
import delimited "`fx'/opt27_me.csv", clear asdouble
replace ybi = . if mod(_n, 9) == 1
replace yli = . if mod(_n, 9) == 1
gen long row = _n
bysort id (row): gen t = _n
xtset id t
tempname h
file open `h' using "`fx'/opt27_panel_binary_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
program put
    args h key
    file write `h' "`key',ll," %21.16g (e(ll)) "," %9.0f (e(N)) _n
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local j = 0
    foreach n of local names {
        local ++j
        file write `h' "`key',`n'," %21.16g (`b'[1,`j']) "," %21.16g (sqrt(`V'[`j',`j'])) _n
    }
end
local tight "nrtolerance(1e-13) tolerance(1e-13) ltolerance(1e-14)"
xtlogit ybi x z x2, fe `tight'
put `h' logit_fe
* the regressors of the correlated random-effects model: means over the rows
* that are used (composed; Stata 18 has no option for them)
gen byte use = !missing(ybi, x, z)
foreach v in x z {
    bysort id: egen m_`v' = mean(cond(use, `v', .))
}
foreach c in logit probit {
    xt`c' ybi x z x2, re `tight'
    put `h' `c'_re
    xt`c' ybi x z, re vce(robust) `tight'
    put `h' `c'_re_robust
    xt`c' ybi x z, re vce(cluster state) `tight'
    put `h' `c'_re_cluster
    xt`c' ybi x z m_x m_z, re `tight'
    put `h' `c'_cre
}
xtgls yli x z x2, panels(heteroskedastic)
put `h' gls_het
xtgls yli x z x2, panels(iid) corr(ar1) force
put `h' gls_ar1
xtgls yli x z x2, panels(heteroskedastic) corr(psar1) force
put `h' gls_psar1
xtreg yli x z x2, fe
put `h' within
file close `h'
