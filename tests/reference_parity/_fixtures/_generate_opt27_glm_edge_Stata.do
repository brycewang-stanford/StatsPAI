* Stata side of test_opt27_glm_edge_Stata_parity.py (data: opt27_glm_edge.csv)
*   stata-mp -b do _generate_opt27_glm_edge_Stata.do <this folder>
args fx
version 18
set more off
set type double
import delimited using "`fx'/opt27_glm_edge.csv", clear asdouble case(preserve)
tempname h
file open `h' using "`fx'/opt27_glm_edge_Stata.csv", write text replace
file write `h' "case,term,b,se,converged" _n
foreach c in poisson_identity binomial_log gamma_power2 binomial_identity igaussian_identity {
    gettoken f l : c, parse("_")
    local l = subinstr("`l'", "_", "", 1)
    if "`l'" == "power2" local l "power 2"
    * start at the constant mean: the default start is outside the domain
    quietly summarize y if case == "`c'"
    local a = cond("`l'" == "log", log(r(mean)), cond("`l'" == "identity", r(mean), r(mean)^2))
    quietly glm y x1 x2 if case == "`c'", family(`f') link(`l') ltolerance(1e-15) tolerance(1e-13) nrtolerance(1e-13) from(0 0 `a', copy)
    foreach t in _cons x1 x2 {
        file write `h' "`c',`t'," %24.17g (_b[`t']) "," %24.17g (_se[`t']) "," (e(converged)) _n
    }
}
file close `h'
