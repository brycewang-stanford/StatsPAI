* Second side (Stata) of the closed-form Bayesian functions, 2026-12-24, line
* s2: bayes_conjugate, dirichlet_multinomial, conjugate_mvreg,
* bayes_changepoint, bayes_factor.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s2_bayesclosed_Stata.do
* Exact numbers: log(prior * likelihood) at fixed parameter values from
* Stata's own densities, and posterior quantiles from its inverse
* distribution functions; and the Bayes factors of three bayesmh runs. The
* seed-replicated bayesmh runs are in _generate_side_s2_bayesclosedmc_Stata.do.
clear all
set processors 1
set type double
set varabbrev off
version 18
global FX tests/reference_parity/_fixtures
do $FX/_side_s2_put.do
global S2H "s2h"
file open s2h using $FX/side_s2_bayesclosed_Stata.csv, write replace
file write s2h "key,value" _n
import delimited using $FX/bayes1_data.csv, clear asdouble
gen byte one = 1

* ---- exact pieces ----------------------------------------------------------
* succ out of trials, p ~ Beta(2, 3)
quietly summarize succ
scalar s = r(sum)
quietly summarize trials
scalar f = r(sum) - s
foreach p in .2 .4 .6 {
    gen double l = ln(binomialp(trials, succ, `p'))
    quietly summarize l
    put binomial.lnjoint_`p' r(sum) + ln(betaden(2, 3, `p'))
    drop l
}
foreach q in .025 .5 .975 {
    put binomial.q`q' invibeta(2 + s, 3 + f, `q')
}
* count with exposure, rate ~ Gamma(2, rate 0.7)
quietly summarize count
scalar s = r(sum)
quietly summarize exposure
scalar e = r(sum)
foreach p in 1 1.5 2 {
    gen double l = ln(poissonp(`p' * exposure, count))
    quietly summarize l
    put poisson.lnjoint_`p' r(sum) + ln(gammaden(2, 1/.7, 0, `p'))
    drop l
}
foreach q in .025 .5 .975 {
    put poisson.q`q' invgammap(2 + s, `q') / (.7 + e)
}
* durations, hazard ~ Gamma(3, rate 2)
quietly summarize duration
scalar e = r(sum)
foreach p in .4 .6 .9 {
    gen double l = ln(exponentialden(1/`p', duration))
    quietly summarize l
    put exponential.lnjoint_`p' r(sum) + ln(gammaden(3, 1/2, 0, `p'))
    drop l
}
foreach q in .025 .5 .975 {
    put exponential.q`q' invgammap(3 + _N, `q') / (2 + e)
}
* normal, variance ~ IG(3, 2), mean | variance ~ N(0.5, variance / 4)
foreach m in .8 1.2 {
    foreach v in .9 1.4 {
        gen double l = lnnormalden(y, `m', sqrt(`v'))
        quietly summarize l
        put normal.lnjoint_`m'_`v' r(sum) + lnigammaden(3, 2, `v') + lnnormalden(`m', .5, sqrt(`v'/4))
        drop l
    }
}
quietly summarize y
scalar n1 = 4 + _N
scalar m1 = (4*.5 + r(sum)) / n1
scalar a1 = 3 + _N/2
scalar b1 = 2 + ((_N - 1)*r(Var) + 4*_N/n1*(r(mean) - .5)^2)/2
foreach q in .025 .5 .975 {
    put normal.mean_q`q' m1 + invt(2*a1, `q')*sqrt(b1/a1/n1)
    put normal.var_q`q' b1/invgammap(a1, 1 - `q')
}
* counts 12, 5, 20, 3 with a Dirichlet(1, 2, .5, 1.5) prior
matrix cnt = (12, 5, 20, 3)
matrix alp = (1, 2, .5, 1.5)
scalar A = 5
scalar N = 40
* marginal likelihood of the 40 categories in order (no multinomial coefficient)
scalar lm = lngamma(A) - lngamma(A + N)
forvalues k = 1/4 {
    scalar lm = lm + lngamma(alp[1,`k'] + cnt[1,`k']) - lngamma(alp[1,`k'])
    scalar a = alp[1,`k'] + cnt[1,`k']
    scalar b = A + N - a
    foreach q in .025 .5 .975 {
        put dirichlet.q`q'_`k' invibeta(a, b, `q')
    }
}
put dirichlet.lnml lm
* y and x1 on a constant and x2; Sigma ~ IW(5, 2 I), B | Sigma ~ N(0, Sigma (x) 4 I)
matrix V0 = 4*I(2)
matrix P0 = 2*I(2)
matrix z4 = (0, 0, 0, 0)
matrix z2 = (0, 0)
tempname B S K l
local g = 0
foreach t in "1 -.1 .1 .5 1.2 .1 .6" "1.3 .2 0 .4 .9 -.2 .8" {
    local ++g
    tokenize `t'
    matrix `B' = (`1', `2', `3', `4')
    matrix `S' = (`5', `6' \ `6', `7')
    matrix `K' = `S' # V0
    scalar tot = lniwishartden(5, P0, `S') + lnmvnormalden(z4, `K', `B')
    forvalues i = 1/`=_N' {
        matrix `l' = (y[`i'] - `1' - `2'*x2[`i'], x1[`i'] - `3' - `4'*x2[`i'])
        scalar tot = tot + lnmvnormalden(z2, `S', `l')
    }
    put mvreg.lnjoint_`g' tot
}

* ---- Bayes factors ---------------------------------------------------------
import delimited using $FX/bayes1_data.csv, clear asdouble
set seed 1
local m1 x1
local m2 x1 x2
local m3 x2
tempfile f1 f2 f3
forvalues j = 1/3 {
    quietly bayesmh y `m`j'', likelihood(normal({v})) prior({y:}, normal(0, 25)) ///
        prior({v}, igamma(4, 3)) block({y:}, gibbs) block({v}, gibbs) ///
        mcmcsize(20000) burnin(2500) rseed(77) saving(`f`j'')
    estimates store M`j'
    put bf.lml_`j' e(lml_lm)
}
quietly bayesstats ic M1 M2 M3, bayesfactor
matrix M = r(ic)
putm bf.bayesfactor M
quietly bayesstats ic M1 M2 M3
matrix M = r(ic)
putm bf.logbf M
quietly bayestest model M1 M2 M3
matrix M = r(test)
putm bf.equal M
quietly bayestest model M1 M2 M3, prior(.2 .5 .3)
matrix M = r(test)
putm bf.unequal M
file close s2h
