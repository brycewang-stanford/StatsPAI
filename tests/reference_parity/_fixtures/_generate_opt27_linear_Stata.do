* Stata side of test_opt27_linear_R_parity.py (data: opt27_linear.csv): the
* likelihood models of the family with missing values in every role, clusters
* with ids that are not consecutive, and probability weights.
*   stata-mp -b do _generate_opt27_linear_Stata.do <this folder>
args fx
version 18
set more off
set type double
import delimited using "`fx'/opt27_linear.csv", clear asdouble case(preserve)
capture confirm numeric variable w
gen tob = max(y, 0) if !missing(y)
gen frac = invlogit((y - 1) / 2)
gen lo = floor(y)
gen hi = lo + 1
replace lo = . if y < -1
replace hi = . if y > 3 & !missing(y)
gen bin = y > 1 if !missing(y)
tempname h
file open `h' using "`fx'/opt27_linear_Stata.csv", write text replace
file write `h' "model,case,term,b,se,n" _n
capture program drop put
program put
    args h model case
    tempname B V
    matrix `B' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `B'
    local j 0
    foreach nm of local names {
        local ++j
        file write `h' "`model',`case',`nm'," %24.17g (`B'[1,`j']) "," %24.17g (sqrt(`V'[`j',`j'])) "," (e(N)) _n
    }
end
local ok "ltolerance(1e-14) tolerance(1e-12) nrtolerance(1e-12)"
foreach c in cl clw {
    local pw = cond("`c'" == "clw", "[pw=w]", "")
    quietly tobit y t x1 x2 `pw' if !missing(y), ll(0) vce(cluster g) `ok'
    put `h' tobit `c'
    quietly intreg lo hi t x1 x2 `pw' if !missing(y), vce(cluster g) `ok'
    put `h' intreg `c'
    quietly truncreg y t x1 x2 `pw' if y > 0 & !missing(y), ll(0) vce(cluster g) `ok'
    put `h' truncreg `c'
    quietly fracreg logit frac t x1 x2 `pw', vce(cluster g) `ok'
    put `h' fracreg `c'
    quietly betareg frac t x1 x2 `pw', vce(cluster g) `ok'
    put `h' betareg `c'
    quietly glm cnt t x1 x2 `pw', family(poisson) link(log) vce(cluster g) `ok'
    put `h' glm `c'
}
quietly glm pos t x1 x2, family(gamma) link(power 0.5) vce(cluster g) `ok'
put `h' glmpow cl
quietly nlsur (y = {a} + {b=.5}*x1) (pos = exp({c} + {b}*.3*x1)), fgnls vce(cluster g) eps(1e-14)
put `h' nlsur cl
quietly nlsur (y = {a} + {b=.5}*x1) (pos = exp({c} + {b}*.3*x1)), ifgnls eps(1e-14) ifgnlseps(1e-14)
put `h' nlsur ifgnls
quietly reg y t x1
estimates store m1
quietly probit bin t x1 x2, `ok'
estimates store m2
quietly suest m1 m2, vce(cluster g)
put `h' suest cl
quietly sureg (y t x1) (cnt t x1 x2), isure tol(1e-14)
put `h' sureg isure
quietly sureg (y t x1) (cnt t x1 x2)
put `h' sureg fgls
* links whose mean can leave the range of the family. Complete rows only.
preserve
drop if missing(y, x2)
xtset g
foreach f in gamma igaussian {
    quietly glm pos x1 x2, family(`f') link(identity) `ok'
    put `h' glm_`f' identity
}
* xtgee itself does not converge for family(igaussian) link(identity)
foreach c in independent exchangeable {
    quietly xtgee pos x1 x2, family(gamma) link(identity) corr(`c') tol(1e-13) iterate(500)
    put `h' gee_gamma `c'
}
foreach l in log identity {
    quietly glm bin t block, family(binomial) link(`l') `ok'
    put `h' glm_binomial `l'
    quietly glm bin t block [pw=w], family(binomial) link(`l') vce(cluster g) `ok'
    put `h' glm_binomial_clw `l'
    quietly xtgee bin t block, family(binomial) link(`l') corr(exchangeable) tol(1e-13) iterate(500)
    put `h' gee_binomial `l'
}
restore
* p-values of bootstraps that draw their weights: screened, not matched
gen long sub = g * 10 + (block > 4)
quietly ivregress 2sls y x2 (t = x1), vce(cluster g) small
foreach w in mammen webb {
    foreach r0 in 4.5 6.5 {
        boottest t = `r0', weight(`w') reps(99999) seed(1) nograph noci
        file write `h' "wild_iv,`w',`r0'," %12.8f (r(p)) ",0,." _n
    }
}
quietly regress y t x1 x2, vce(cluster g)
foreach w in mammen webb {
    foreach r0 in 0 .3 {
        boottest t = `r0', weight(`w') reps(99999) seed(1) nograph noci cluster(g) bootcluster(sub)
        file write `h' "wild_sub,`w',`r0'," %12.8f (r(p)) ",0,." _n
        boottest t = `r0', weight(`w') reps(99999) seed(1) nograph noci
        file write `h' "wild_ols,`w',`r0'," %12.8f (r(p)) ",0,." _n
    }
}
file close `h'
