* Reference values for sp.mestreg: Stata 18 mestreg.
* Run inside this folder:  stata-mp -b do _generate_mestreg.do
version 18
set processors 2
tempname fh
file open `fh' using mestreg_stata.csv, write replace text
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
        local nm : subinstr local nm "," ";", all
        file write `fh' `"`spec',b,`nm',"' %24.17g (b[1,`j']) _n
        file write `fh' `"`spec',se,`nm',"' %24.17g (sqrt(V[`j',`j'])) _n
    }
    file write `fh' `"`spec',ll,,"' %24.17g (e(ll)) _n
end

import delimited survival_models_data.csv, clear asdouble
stset t, failure(e)
local tight "nolog tolerance(1e-11) ltolerance(1e-13) nrtolerance(1e-11)"

* default quadrature (mean-variance adaptive, 7 points) and 25 points
foreach k in 7 25 {
    foreach d in exponential weibull {
        mestreg x1 x2 || g:, distribution(`d') nohr intpoints(`k') `tight'
        dump `fh' "`d'_ph_ri_mv`k'"
        mestreg x1 x2 || g:, distribution(`d') time intpoints(`k') `tight'
        dump `fh' "`d'_aft_ri_mv`k'"
    }
    foreach d in lognormal loglogistic {
        mestreg x1 x2 || g:, distribution(`d') intpoints(`k') `tight'
        dump `fh' "`d'_aft_ri_mv`k'"
    }
    mestreg x1 x2 || g:, distribution(weibull) nohr intpoints(`k') intmethod(mcaghermite) `tight'
    dump `fh' "weibull_ph_ri_mc`k'"
}
* gamma durations: Stata stops with "initial values not feasible" at 25 points
foreach k in 7 13 {
    capture noisily mestreg x1 x2 || g:, distribution(gamma) intpoints(`k') `tight'
    if _rc == 0 dump `fh' "gamma_aft_ri_mv`k'"
}
mestreg x1 x2 || g:, distribution(weibull) nohr intmethod(laplace) nolog
dump `fh' "weibull_ph_ri_laplace"
mestreg x1 x2 || g:, distribution(weibull) nohr intpoints(25) vce(robust) `tight'
dump `fh' "weibull_ph_ri_robust"
mestreg x1 x2 || g:, distribution(weibull) nohr intpoints(25) vce(cluster sup) `tight'
dump `fh' "weibull_ph_ri_cluster"

* random slope
mestreg x1 x2 || g: x1, distribution(weibull) nohr intpoints(7) `tight'
dump `fh' "weibull_ph_rsind_mv7"
mestreg x1 x2 || g: x1, distribution(weibull) nohr covariance(unstructured) intpoints(7) `tight'
dump `fh' "weibull_ph_rsun_mv7"
mestreg x1 x2 || g: x1, distribution(lognormal) covariance(unstructured) intpoints(7) `tight'
dump `fh' "lognormal_aft_rsun_mv7"
* three levels (Stata does not allow delayed entry in mestreg)
stset t2, failure(e2)
foreach k in 7 15 {
    mestreg x1 || sup: || g:, distribution(weibull) nohr intpoints(`k') `tight'
    dump `fh' "weibull_ph_nested_mv`k'"
}
file close `fh'
