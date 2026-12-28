* clogit reads every nonzero outcome as a positive one; weights of zero, two
* whole clusters included, in finite mixtures, the generalized Poisson (by
* mlexp, composed) and the negative binomial with constant dispersion
* (2026-12-28).
* From the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_opt27_limdep_review_Stata.do
version 18
clear all
set type double
if "$fx" == "" global fx tests/reference_parity/_fixtures
file open h using "$fx/opt27_limdep_review_Stata.csv", write replace
file write h "key,coef,b,se" _n
import delimited using "$fx/b7_choice.csv", clear asdouble
* 2 for the choice in every other case, 1 in the rest
gen two = choice * (1 + mod(case, 2))
* several positive rows in some cases, coded 3
gen many = two
replace many = 3 if mod(_n, 11) == 0
foreach y in two many {
    foreach v in oim robust {
        clogit `y' price time, group(case) vce(`v') tolerance(1e-12) nrtolerance(1e-12)
        foreach x in price time {
            file write h "`y'_`v',`x'," %24.16g (_b[`x']) "," %24.16g (_se[`x']) _n
        }
    }
}

* every free coefficient of the last fit, then N
program put
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        if `V'[`k',`k'] > 0 {
            file write h `"`key',`nm',"' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
        }
    }
    file write h "`key',N," %24.16g (e(N)) "," _n
end
import delimited using "$fx/opt27_limdep_data.csv", clear asdouble
global T tolerance(1e-10) ltolerance(1e-13) nrtolerance(1e-12)
* one set of starting values ends at a lower maximum in some samples
global R startvalues(randomid, draws(15) seed(4))
fmm 2 [pw=pz], vce(cluster firm) $R $T: regress cost x1
put fmm_regress
fmm 2 [pw=pz], vce(cluster firm) $R $T: poisson yn x1
put fmm_poisson
fmm 2 [fw=fw], $R $T: regress cost x1
put fmm_frequency
nbreg yn x1 x2 [pw=pz], dispersion(constant) vce(cluster firm) $T
put count_reg_nb1
local mu exp({xb: x1 x2 _cons})
local nu exp({xb:})
local d tanh({a})
local th `nu'*(1 - `d')
mlexp (ln(`mu'*(1 - `d')) + (yp - 1)*ln(`th' + `d'*yp) - `th' - `d'*yp - lnfactorial(yp)) ///
    if pz > 0 & !missing(pz, yp, x1) [pw=pz], from(xb:_cons=.1 a=.2) vce(cluster firm) $T
put gpoisson
file close h
