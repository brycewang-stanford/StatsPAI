* Fits without a constant in Stata 18, for sp.tobit, sp.truncreg, sp.intreg and
* sp.survreg with "- 1" in the formula. Run from this directory:
*   stata -b do _generate_noconst_Stata.do
version 18
clear all
set maxiter 500
import delimited using noconst_data.csv, clear asdouble
file open refs using noconst_Stata.csv, write replace text
file write refs "case,term,b,se" _n
program saverows
    args name
    matrix B = e(b)
    matrix V = e(V)
    local terms : colfullnames B
    local j = 0
    foreach c of local terms {
        local ++j
        local b = trim(string(B[1, `j'], "%21.17g"))
        local s = trim(string(sqrt(V[`j', `j']), "%21.17g"))
        file write refs "`name',`c',`b',`s'" _n
    }
    local l = trim(string(e(ll), "%21.17g"))
    file write refs "`name',loglik,`l'," _n
end
local tight "tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-14)"
tobit yc x1 x2, ll(0) ul(3) noconstant `tight'
saverows tobit
tobit yc x1 x2, ll(0) ul(3) noconstant vce(robust) `tight'
saverows tobit_robust
tobit yc x1 x2, ll(0) ul(3) noconstant vce(cluster id) `tight'
saverows tobit_cluster
tobit yc ibn.g x1, ll(0) ul(3) noconstant `tight'
saverows tobit_factor
truncreg y x1 x2, ll(0) noconstant `tight'
saverows truncreg
truncreg y x1 x2, ll(0) noconstant vce(robust) `tight'
saverows truncreg_robust
intreg lo hi x1 x2, noconstant `tight'
saverows intreg
intreg lo hi x1 x2, noconstant vce(cluster id) `tight'
saverows intreg_cluster
intreg lo hi x1 x2, noconstant het(x2) `tight'
saverows intreg_het
stset t, failure(event)
foreach d in weibull exponential lognormal loglogistic {
    streg x1 x2, distribution(`d') time noconstant `tight'
    saverows survreg_`d'
}
streg x1 x2, distribution(weibull) nohr noconstant `tight'
saverows survreg_weibull_ph
streg x1 x2, distribution(gompertz) nohr noconstant `tight'
saverows survreg_gompertz
streg x1 x2, distribution(ggamma) noconstant `tight'
saverows survreg_ggamma
streg x1 x2, distribution(weibull) time noconstant vce(cluster id) `tight'
saverows survreg_weibull_cluster
file close refs
