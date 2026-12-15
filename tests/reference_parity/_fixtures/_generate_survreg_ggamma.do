* Reference values for sp.survreg(dist="ggamma", ancillary=, ancillary2=):
* Stata 18 streg. Run inside this folder:
*   stata-mp -b do _generate_survreg_ggamma.do
version 18
set processors 2
tempname fh
file open `fh' using survreg_ggamma_stata.csv, write replace text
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
end

import delimited survival_models_data.csv, clear asdouble
local tight "nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
stset t, failure(e)
streg x1 x2, distribution(ggamma) `tight'
dump `fh' "ggamma_oim"
streg x1 x2, distribution(ggamma) vce(robust) `tight'
dump `fh' "ggamma_robust"
streg x1 x2, distribution(ggamma) vce(cluster g) `tight'
dump `fh' "ggamma_cluster"
streg x1, distribution(ggamma) ancillary(x2) anc2(x2) `tight'
dump `fh' "ggamma_anc"
streg x1 x2, distribution(weibull) ancillary(x2) nohr `tight'
dump `fh' "weibullph_anc"
streg x1 x2, distribution(weibull) ancillary(x2) time `tight'
dump `fh' "weibull_anc"
streg x1 x2, distribution(gompertz) ancillary(x2) nohr `tight'
dump `fh' "gompertz_anc"
streg x1 x2, distribution(lognormal) ancillary(x1) `tight'
dump `fh' "lognormal_anc"
stset t, failure(e) enter(time t0)
streg x1 x2, distribution(ggamma) `tight'
dump `fh' "ggamma_entry"
file close `fh'
