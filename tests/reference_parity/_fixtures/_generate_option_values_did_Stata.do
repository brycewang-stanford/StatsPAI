* DiD option values that no comparison had used (2026-12-25): did_imputation's
* hetby(), and jwdid's method(regress | logit | poisson) with a categorical
* covariate
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_did_Stata.do
* needs did_imputation, jwdid, reghdfe; reads option_values_did.csv (R file)
version 18
clear all
set processors 2
local fx tests/reference_parity/_fixtures
file open h using "`fx'/option_values_did_Stata.csv", write replace
file write h "key,coef,b,se" _n
capture program drop put
program define put
    args key bn Vn
    tempname b V
    matrix `b' = `bn'
    matrix `V' = `Vn'
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        file write h `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
end
import delimited using "`fx'/option_values_did.csv", clear asdouble
gen Ei = g if g > 0
did_imputation y id t Ei, hetby(region) tol(1e-12) maxit(10000)
put hetby e(b) e(V)
did_imputation y id t Ei, hetby(region) cluster(state) tol(1e-10) maxit(10000)
put hetby_cl e(b) e(V)
did_imputation y id t Ei, hetby(region) controls(x1) tol(1e-10) maxit(10000)
put hetby_x e(b) e(V)
did_imputation y id t Ei, controls(x1) cluster(state) tol(1e-10) maxit(10000)
put x_cl e(b) e(V)
did_imputation y id t Ei, hetby(region) controls(x1) cluster(state) tol(1e-10) maxit(10000)
put hetby_x_cl e(b) e(V)
did_imputation y id t Ei, cluster(state) tol(1e-10) maxit(10000)
put cl e(b) e(V)
did_imputation y id t Ei, cluster(state) horizons(0/2) tol(1e-10) maxit(10000)
put cl_h e(b) e(V)
did_imputation y id t Ei, cluster(state) project(xc) tol(1e-10) maxit(10000)
put cl_project e(b) e(V)
did_imputation y id t Ei, hetby(region) horizons(0/2) minn(0) tol(1e-12) maxit(10000)
put hetby_h e(b) e(V)
foreach m in regress logit poisson {
    local v = cond("`m'" == "regress", "y", cond("`m'" == "logit", "yb", "yc"))
    * logit's default tolerance leaves 1e-6
    local opt = cond("`m'" == "logit", ", nrtolerance(1e-14) ltolerance(1e-14) tolerance(1e-12)", "")
    jwdid `v', ivar(id) tvar(t) gvar(g) method(`m'`opt') hettype(timecohort)
    estat simple
    put `m'_timecohort r(b) r(V)
    jwdid `v' i.region, ivar(id) tvar(t) gvar(g) method(`m'`opt')
    estat simple
    put `m'_region r(b) r(V)
    jwdid `v' xc, ivar(id) tvar(t) gvar(g) method(`m'`opt') never
    estat simple
    put `m'_never_xc r(b) r(V)
}
* jwdid 2.2, method(regress) with a hettype() other than timecohort: only the
* first cohort and the first period dummy are left in the model. The second
* regression has just these two and gives the same coefficients; the third
* has them all, as reghdfe (the default method) does.
jwdid y, ivar(id) tvar(t) gvar(g) method(regress) hettype(event)
estat simple
put event_regress r(b) r(V)
gen byte post = g > 0 & t >= g
gen e = cond(post, t - g, 0)
regress y c.post#i.e 4.g 2.t, vce(cluster id)
put event_two_dummies e(b) e(V)
regress y c.post#i.e i.g i.t, vce(cluster id)
put event_all_dummies e(b) e(V)
jwdid y, ivar(id) tvar(t) gvar(g) hettype(event)
estat simple
put event_reghdfe r(b) r(V)
file close h
