* Reference values for sp.survreg(shared=, vce="streg"): Stata 18 streg.
* Run inside this folder:  stata-mp -b do _generate_survreg_shared.do
version 18
set processors 2
tempname fh
file open `fh' using survreg_shared_stata.csv, write replace text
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
stset t, failure(e)
local tight "nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
foreach f in gamma invgaussian {
    foreach d in weibull gompertz exponential {
        streg x1 x2, distribution(`d') shared(g) frailty(`f') nohr `tight'
        dump `fh' "`d'_ph_`f'"
    }
}
foreach d in lognormal loglogistic {
    streg x1 x2, distribution(`d') shared(g) frailty(gamma) `tight'
    dump `fh' "`d'_aft_gamma"
}
file close `fh'
