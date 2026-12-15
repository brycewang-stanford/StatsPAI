* Reference values for sp.stintreg: Stata 18 stintreg.
* Run inside this folder:  stata-mp -b do _generate_stintreg.do
* Input  stintreg_data.csv (synthetic, 300 rows: interval-, left-, right-
* censored and exact times). Output stintreg_stata.csv, one line per number.
version 18
set processors 2
tempname fh
file open `fh' using stintreg_stata.csv, write replace text
file write `fh' "spec,stat,term,value" _n

capture program drop dump
program dump
    args fh spec
    matrix b = e(b)
    matrix V = e(V)
    local names : colfullnames b
    local j = 0
    foreach nm of local names {
        local ++j
        file write `fh' `"`spec',b,`nm',"' %24.17g (b[1,`j']) _n
        file write `fh' `"`spec',se,`nm',"' %24.17g (sqrt(V[`j',`j'])) _n
    }
    file write `fh' `"`spec',ll,,"' %24.17g (e(ll)) _n
    file write `fh' `"`spec',chi2,,"' %24.17g (e(chi2)) _n
end

import delimited stintreg_data.csv, clear asdouble
local tight "nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
foreach d in exponential weibull gompertz lognormal loglogistic ggamma {
    foreach m in ph aft {
        local opt ""
        if "`m'" == "ph" local opt "nohr"
        if "`m'" == "aft" & inlist("`d'", "exponential", "weibull") local opt "time"
        if "`m'" == "ph" & !inlist("`d'", "exponential", "weibull", "gompertz") continue
        if "`m'" == "aft" & "`d'" == "gompertz" continue
        stintreg x1 x2, interval(lo hi) distribution(`d') `opt' `tight'
        dump `fh' "`d'_`m'_oim"
        stintreg x1 x2, interval(lo hi) distribution(`d') `opt' vce(robust) `tight'
        dump `fh' "`d'_`m'_robust"
        stintreg x1 x2, interval(lo hi) distribution(`d') `opt' vce(cluster g) `tight'
        dump `fh' "`d'_`m'_cluster"
    }
}
stintreg x1 x2, interval(lo hi) distribution(weibull) ancillary(x2) nohr `tight'
dump `fh' "weibull_ph_anc"
stintreg x1 x2, interval(lo hi) distribution(gompertz) ancillary(x2) nohr `tight'
dump `fh' "gompertz_ph_anc"
stintreg x1 x2, interval(lo hi) distribution(lognormal) ancillary(x1) `tight'
dump `fh' "lognormal_aft_anc"
stintreg x1, interval(lo hi) distribution(ggamma) ancillary(x2) anc2(x2) `tight'
dump `fh' "ggamma_aft_anc"
stintreg x1 x2, interval(lo hi) distribution(weibull) vce(opg) nohr `tight'
dump `fh' "weibull_ph_opg"

* predictions at the first three rows
stintreg x1 x2, interval(lo hi) distribution(loglogistic) `tight'
predict double med, median time
predict double mn, mean time
forvalues i = 1/3 {
    file write `fh' "loglogistic_pred,median,`i'," %24.17g (med[`i']) _n
    file write `fh' "loglogistic_pred,mean,`i'," %24.17g (mn[`i']) _n
}
file close `fh'
