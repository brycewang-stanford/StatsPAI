* Regression models: option values no earlier comparison used (2026-12-25)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_models_Stata.do
* Official commands, and gologit2 and robreg from SSC, on option_gaps_ldv.csv.
version 18
clear all
set processors 2
set type double
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_values_models_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
global H `h'
global tight "nolog tolerance(1e-12) ltolerance(1e-15) nrtolerance(1e-14)"

program fit
    gettoken key 0 : 0
    capture noisily `0'
    if _rc {
        file write $H "`key',ERROR,`=_rc'," _n
        exit
    }
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        file write $H `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
    file write $H "`key',ll," %24.16g (e(ll)) "," _n
end

import delimited using "`fx'/option_gaps_ldv.csv", clear asdouble
gen gy = exp(yc / 4)
gen nb = 1 - bin
bysort g: gen t = _n
xtset g t

* ---- counts
fit poisson_opg poisson cnt x1 x2, vce(opg) $tight
foreach d in mean constant {
    foreach v in oim robust "cluster g" {
        local w = word("`v'", 1)
        fit nb_`d'_`w' nbreg cnt x1 x2, dispersion(`d') vce(`v') $tight
    }
}
* ---- extended regressions: robust and clustered, selection, treatment
local yeregress yc
local yeprobit bin
local yeoprobit ord
local yeintreg lo hi
foreach m in eregress eprobit eoprobit eintreg {
    foreach v in robust "cluster g" {
        local w = word("`v'", 1)
        fit `m'_`w' `m' `y`m'' x1, endogenous(w = x1 z) vce(`v') $tight
    }
    fit `m'_extreat `m' `y`m'' x1, extreat(bin2) $tight
}
gen lo2 = lo if sel
gen hi2 = hi if sel
gen ord2 = ord if sel
fit eintreg_select eintreg lo2 hi2 x1, select(sel = x1 z) $tight
fit eoprobit_select eoprobit ord2 x1, select(sel = x1 z) $tight

* ---- population-averaged models: families and links, exchangeable
local o corr(exchangeable) nolog tolerance(1e-14) iterate(1000)
foreach v in conventional robust {
    fit gee_gamma_log_`v' xtgee gy x1 x2, family(gamma) link(log) vce(`v') `o'
    fit gee_gamma_inverse_`v' xtgee gy x1 x2, family(gamma) link(reciprocal) vce(`v') `o'
    fit gee_gamma_identity_`v' xtgee gy x1 x2, family(gamma) link(identity) vce(`v') `o'
    fit gee_igaussian_log_`v' xtgee gy x1 x2, family(igaussian) link(log) vce(`v') `o'
    fit gee_igaussian_power2_`v' xtgee gy x1 x2, family(igaussian) link(power -2) vce(`v') `o'
    fit gee_poisson_sqrt_`v' xtgee cnt x1 x2, family(poisson) link(power .5) vce(`v') `o'
    fit gee_gaussian_log_`v' xtgee gy x1 x2, family(gaussian) link(log) vce(`v') `o'
    fit gee_gaussian_inverse_`v' xtgee gy x1 x2, family(gaussian) link(reciprocal) vce(`v') `o'
    fit gee_gaussian_power3_`v' xtgee gy x1 x2, family(gaussian) link(power .3) vce(`v') `o'
    fit gee_binomial_logit_`v' xtgee bin x1 x2, family(binomial) link(logit) vce(`v') `o'
    fit gee_binomial_probit_`v' xtgee bin x1 x2, family(binomial) link(probit) vce(`v') `o'
    fit gee_binomial_cloglog_`v' xtgee bin x1 x2, family(binomial) link(cloglog) vce(`v') `o'
    * log-log link: the complementary one of the other outcome, sign changed
    fit gee_binomial_loglog_`v' xtgee nb x1 x2, family(binomial) link(cloglog) vce(`v') `o'
}
* ---- SSC gologit2 (clustered) and robreg (breakdown point)
fit gologit_cluster gologit2 ord x1 x2, cluster(g) $tight
fit gologit_pl_cluster gologit2 ord x1 x2, pl(x2) cluster(g) $tight
fit robreg_s25 robreg s yc x1 x2, bp(25) tolerance(1e-14)
fit robreg_mm25 robreg mm yc x1 x2, bp(25) tolerance(1e-14)
file close `h'
