* Second side (Stata) of sp.ppc, 2026-12-24, line s2: bayesmh, bayespredict
* and bayesstats ppvalues with the statistics and priors of the committed
* StatsPAI and rstanarm runs (_generate_bayescomp_py.py, case ppc). rstanarm's
* default priors: coefficients N(0, (2.5 sy / sx)^2), the intercept at the
* means of the regressors N(ybar, (2.5 sy)^2), sigma exponential(1 / sy); sy = 1
* and ybar = 0 for the Poisson model. Twenty seeds 1000 + 100000 k.
*   stata-mp -b do .../_generate_side_s2_ppc_Stata.do 1 5    (6 10 ...)
args from to
clear all
set processors 1
set type double
set varabbrev off
version 18
global FX tests/reference_parity/_fixtures
local how = cond(`from' == 1, "replace", "append")
file open s2h using $FX/side_s2_bayesmc_ppc_Stata.csv, write `how'
if `from' == 1 file write s2h "seed,name,mean,sd" _n
mata:
real scalar s2_zero(real colvector y) return(mean(y :== 0))
real scalar s2_max(real colvector y) return(max(y))
real scalar s2_sd(real colvector y) return(sqrt(variance(y)))
real scalar s2_skew(real colvector y)
{
    real colvector e
    e = y :- mean(y)
    return(mean(e:^3)/mean(e:^2)^1.5)
}
end
import delimited using $FX/bayescomp_outcomes.csv, clear asdouble
foreach v in x g {
    quietly summarize `v'
    gen double `v'c = `v' - r(mean)
    local s`v' = r(sd)
}
quietly summarize cont
local sy = r(sd)
local my = r(mean)
tempfile sim pred
capture program drop keep_
program define keep_
    args seed y names
    matrix M = r(summary)
    local i = 0
    foreach nm of local names {
        local ++i
        file write s2h "`seed',`y':`nm'," %21.17g (M[`i',1]) "," %21.17g (M[`i',2]) _n
        file write s2h "`seed',p(`y':`nm')," %21.17g (M[`i',4]) "," _n
    }
end
forvalues k = `from'/`to' {
    local seed = 1000 + 100000*`k'
    quietly bayesmh count xc gc, likelihood(poisson) ///
        prior({count:xc}, normal(0, (2.5/`sx')^2)) prior({count:gc}, normal(0, (2.5/`sg')^2)) ///
        prior({count:_cons}, normal(0, 6.25)) ///
        mcmcsize(8000) burnin(2500) thinning(2) rseed(`seed') saving("`sim'.dta", replace)
    quietly bayespredict (pz: @s2_zero({_ysim})) (mx: @s2_max({_ysim})) ///
        (sd: @s2_sd({_ysim})) (sk: @s2_skew({_ysim})), saving("`pred'.dta", replace) rseed(`seed')
    quietly bayesstats ppvalues {pz} {mx} {sd} {sk} using "`pred'.dta"
    keep_ `seed' count "prop_zero max sd skew"
    quietly bayesmh cont xc gc, likelihood(normal({v})) ///
        prior({cont:xc}, normal(0, (2.5*`sy'/`sx')^2)) prior({cont:gc}, normal(0, (2.5*`sy'/`sg')^2)) ///
        prior({cont:_cons}, normal(`my', (2.5*`sy')^2)) ///
        prior({v}, logdensity(-sqrt({v})/`sy' - .5*ln({v}))) initial({v} 1) ///
        block({cont:}) block({v}) ///
        mcmcsize(8000) burnin(2500) thinning(2) rseed(`seed') saving("`sim'.dta", replace)
    quietly bayespredict (mx: @s2_max({_ysim})) (sd: @s2_sd({_ysim})) ///
        (sk: @s2_skew({_ysim})), saving("`pred'.dta", replace) rseed(`seed')
    quietly bayesstats ppvalues {mx} {sd} {sk} using "`pred'.dta"
    keep_ `seed' cont "max sd skew"
}
file close s2h
