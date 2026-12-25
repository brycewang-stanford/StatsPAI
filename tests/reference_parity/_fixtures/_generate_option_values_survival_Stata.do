* ---------------------------------------------------------------------------
* Survival models: option values (tests/.../test_option_values_survival_parity.py)
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_option_values_survival_Stata.do
*
* 1. Discrete-time hazard without heterogeneity: cloglog on person-periods.
* 2. A multilevel exponential model whose late entries are taken given the
*    random effect is a Poisson model with exposure t - t0: mepoisson.
* ---------------------------------------------------------------------------
version 18
clear all
set processors 2
set type double
local fx tests/reference_parity/_fixtures
tempname h
file open `h' using "`fx'/option_values_survival_Stata.csv", write replace
file write `h' "key,coef,b,se" _n
global H `h'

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
    file write $H `"`key',"ll","' %24.16g (e(ll)) ",." _n
end
local tight tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)

import delimited using "`fx'/discrete_hazard_sim.csv", clear asdouble
generate grp = mod(id, 40)
expand weeks
bysort id: generate t = _n
generate dead = exit & t == weeks
generate logt = ln(t)
foreach v in oim "cluster id" "cluster grp" {
    local tag = subinstr("`v'", " ", "_", .)
    fit dh_log_`tag' cloglog dead x1 x2 logt, vce(`v') `tight'
    fit dh_none_`tag' cloglog dead x1 x2, vce(`v') `tight'
    fit dh_dummies_`tag' cloglog dead x1 x2 i.t, vce(`v') `tight'
}

import delimited using "`fx'/survival_models_data.csv", clear asdouble
generate double lnexp = ln(t - t0)
local tight tolerance(1e-10) ltolerance(1e-13) nrtolerance(1e-10)
foreach v in oim robust "cluster sup" {
    local tag = subinstr("`v'", " ", "_", .)
    fit me_cond_`tag' mepoisson e x1 x2, offset(lnexp) || g:, intpoints(25) vce(`v') `tight'
}
file close `h'
