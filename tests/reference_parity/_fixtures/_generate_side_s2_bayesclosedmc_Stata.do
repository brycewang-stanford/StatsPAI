* Second side (Stata) of the closed-form Bayesian functions, 2026-12-24, line
* s2: bayesmh with the same prior and likelihood as sp.bayes_conjugate,
* sp.conjugate_mvreg and sp.bayes_changepoint, twenty seeds 1000 + 100000 k;
* posterior mean and sd of every parameter per run. In pieces, one job each:
*   stata-mp -b do .../_generate_side_s2_bayesclosedmc_Stata.do 1 5   (6 10 ...)
args from to
set processors 1
set type double
set varabbrev off
version 18
global FX tests/reference_parity/_fixtures
do $FX/_side_s2_put.do
global S2H "s2h"
local how = cond(`from' == 1, "replace", "append")
file open s2h using $FX/side_s2_bayesclosedmc_Stata.csv, write `how'
if `from' == 1 file write s2h "key,value" _n
import delimited using $FX/bayes1_data.csv, clear asdouble

* ---- bayesmh ---------------------------------------------------------------
capture program drop keep_
program define keep_
    args case seed
    quietly bayesstats summary $MORE
    matrix M = r(summary)
    putm mh_`case'_`seed' M
end
local opt mcmcsize(5000) burnin(1000)
local cpopt mcmcsize(10000) burnin(1000)
forvalues k = `from'/`to' {
    local seed = 1000 + 100000*`k'
    global MORE
    quietly bayesmh succ, likelihood(dbinomial({p}, trials)) ///
        prior({p}, beta(2, 3)) initial({p} .4) `opt' rseed(`seed')
    keep_ binomial `k'
    quietly bayesmh count, likelihood(dpoisson({r}*exposure)) ///
        prior({r}, gamma(2, `=1/.7')) initial({r} 1) `opt' rseed(`seed')
    keep_ poisson `k'
    quietly bayesmh duration, likelihood(dexponential(1/{r})) ///
        prior({r}, gamma(3, .5)) initial({r} 1) `opt' rseed(`seed')
    keep_ exponential `k'
    quietly bayesmh y = ({m}), likelihood(normal({v})) ///
        prior({m}, normal(.5, {v}/4)) prior({v}, igamma(3, 2)) ///
        initial({m} 1 {v} 1) block({m}) block({v}) `opt' rseed(`seed')
    keep_ normal `k'
}
* The conjugate normal prior of the system as two rows of pseudo-data with a
* flat prior: chol(inv(4 I)) = .5 I times (constant, x2), outcomes 0.
preserve
gen double cons = 1
set obs `=_N + 2'
foreach v in y x1 {
    replace `v' = 0 in -2/l
}
replace cons = cond(_n == _N, 0, .5) in -2/l
replace x2 = cond(_n == _N, .5, 0) in -2/l
matrix P0 = 2*I(2)
forvalues k = `from'/`to' {
    local seed = 1000 + 100000*`k'
    quietly bayesmh y x1 = cons x2, noconstant likelihood(mvnormal({S, matrix})) ///
        prior({y:} {x1:}, flat) prior({S, matrix}, iwishart(2, 5, P0)) ///
        block({y:} {x1:}) block({S, matrix}, gibbs) `opt' rseed(`seed')
    keep_ mvreg `k'
}
restore
* one change in a Poisson and in a Bernoulli series; every first period of
* the new regime, 2 to 60, has prior probability 1/59
import delimited using $FX/side_s2_changepoint.csv, clear asdouble
forvalues k = `from'/`to' {
    local seed = 1000 + 100000*`k'
    global MORE {r1} {r2} (ceil({cp}))
    quietly bayesmh events, likelihood(dpoisson(cond(t < {cp}, {r1}, {r2}))) ///
        prior({r1} {r2}, gamma(2, 1)) prior({cp}, uniform(1, 60)) ///
        initial({r1} 2 {r2} 1 {cp} 30) block({cp}) block({r1}) block({r2}) `cpopt' rseed(`seed')
    keep_ cp_poisson `k'
    quietly bayesmh hit, likelihood(dbernoulli(cond(t < {cp}, {r1}, {r2}))) ///
        prior({r1} {r2}, beta(1, 1)) prior({cp}, uniform(1, 60)) ///
        initial({r1} .5 {r2} .5 {cp} 30) block({cp}) block({r1}) block({r2}) `cpopt' rseed(`seed')
    keep_ cp_binomial `k'
}

file close s2h
