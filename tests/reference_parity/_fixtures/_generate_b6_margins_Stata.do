* Reference values for tests/test_b6_margins_stata.py
* Stata 18: margins after svy: logit / poisson (G1), margins, eydx() with
* factor variables (H13) and margins, vce(unconditional) after tobit (C1).
* Run from this directory. Writes b6_margins_stata.txt ("key value" lines).
* The ML fits use tight tolerances so the references are converged (with
* Stata's defaults the tobit stops ~3e-7 short of the maximum).
clear all
import delimited using "b6_margins_data.csv", clear asdouble
tempname fh
file open `fh' using "b6_margins_stata.txt", write replace text
capture program drop dump
program define dump
    args fh prefix
    tempname b V
    matrix `b' = r(b)
    matrix `V' = r(V)
    local names : colfullnames `b'
    local j = 0
    foreach nm of local names {
        local ++j
        if `V'[`j', `j'] == 0 continue
        local key = subinstr(subinstr("`nm'", ":", "_", .), "#", "X", .)
        file write `fh' "`prefix'_`key' " %21.15e (`b'[1, `j']) _n
        file write `fh' "`prefix'_`key'_se " %21.15e (sqrt(`V'[`j', `j'])) _n
    }
end
* --- H13: eydx() with factor variables
logit yb c.x##i.h i.g, vce(robust) nrtolerance(1e-13) tolerance(1e-13) ltolerance(0)
margins, eydx(*)
dump `fh' logit_eydx
margins, eydx(h g) atmeans
dump `fh' logit_eydx_mem
regress ypos c.x##i.h i.g, vce(robust)
margins, eydx(x h g) at(x=30 h=1 g=3)
dump `fh' ols_eydx_at
margins, eydx(h g)
dump `fh' ols_eydx
* --- G1: margins after svy: logit / poisson
svyset psu [pweight=pw], strata(st)
svy: logit yb c.x##i.h i.g, nrtolerance(1e-13) tolerance(1e-13) ltolerance(0)
margins h, dydx(x)
dump `fh' svylogit_byh
margins, dydx(*)
dump `fh' svylogit
svy: poisson yc c.x##i.h i.g, nrtolerance(1e-13) tolerance(1e-13) ltolerance(0)
margins h, dydx(x)
dump `fh' svypois_byh
margins, dydx(*)
dump `fh' svypois
* --- C1: tobit, vce(unconditional)
tobit ycens x i.h i.g, ll(0) vce(robust) nrtolerance(1e-13) tolerance(1e-13) ltolerance(0)
margins, dydx(*) predict(pr(0,.)) vce(unconditional)
dump `fh' tobit_pr
margins, dydx(*) predict(e(0,.)) vce(unconditional)
dump `fh' tobit_e
tobit ycens x i.h i.g, ll(0) vce(cluster psu) nrtolerance(1e-13) tolerance(1e-13) ltolerance(0)
margins, dydx(*) predict(ystar(0,.)) vce(unconditional)
dump `fh' tobitcl_ystar
file close `fh'
