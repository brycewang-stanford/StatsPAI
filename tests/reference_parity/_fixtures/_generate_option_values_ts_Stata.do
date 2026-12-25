* Options of the nonlinear, state-space and cointegration models that no
* comparison had used (2026-12-25): no constant, exponential transitions,
* diagonal random coefficients, opg and robust variances, deterministic terms.
* Input nonlinear_ts_data.csv and option_gaps_st_ts.csv, output
* option_values_ts_Stata.csv (key, coef, b, se). Run in this folder:
*   stata-mp -b do _generate_option_values_ts_Stata.do
version 18
clear all
set processors 2
set type double
tempname h
file open `h' using option_values_ts_Stata.csv, write replace text
file write `h' "key,coef,b,se" _n
global H `h'
program define put
    args key
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local k = 0
    foreach nm of local names {
        local ++k
        if `V'[`k',`k'] == 0 & `b'[1,`k'] == 0 continue
        file write $H `"`key',"`nm'","' %24.16g (`b'[1,`k']) "," %24.16g (sqrt(`V'[`k',`k'])) _n
    }
end
program define fit
    gettoken key 0 : 0
    capture noisily `0'
    if _rc {
        file write $H "`key',ERROR,`=_rc'," _n
        exit
    }
    put `key'
    capture confirm number `=e(ll)'
    if !_rc file write $H "`key',ll," %24.16g (e(ll)) "," _n
end
program define puts
    args key v
    file write $H "`key',scalar," %24.16g (`v') "," _n
end

import delimited using nonlinear_ts_data.csv, clear asdouble
gen t = _n
tsset t

* ---- smooth transition autoregressions ------------------------------------
gen l1 = L.star
gen l2 = L2.star
local G "invlogit({g=2.5}*(l2-{c=.2}))"
local G0 "invlogit({g=3.4}*(l2-{c=-2.5}))"
local ok "if !missing(star, l2), eps(1e-14)"
* no constant; then two lags below and one above the threshold
fit star_nocons nl (star = ({a1=.6}*l1+{a2=-.09}*l2)*(1-`G0') + ({b1=.48}*l1+{b2=.47}*l2)*invlogit({g}*(l2-{c}))) `ok'
puts star_nocons_rss e(rss)
fit star_high nl (star = ({a0=-1.5}+{a1=.6}*l1+{a2=-.3}*l2)*(1-`G') + ({b0=1.6}+{b1=.2}*l1)*invlogit({g}*(l2-{c}))) `ok'
puts star_high_rss e(rss)
* auxiliary regressions of the linearity test
gen z2 = L2.star
foreach j of numlist 1/3 {
    gen za`j' = l1*z2^`j'
    gen zb`j' = l2*z2^`j'
}
regress star l1 l2 za1 zb1
test za1 zb1
puts star_test_1 r(F)
regress star l1 l2 za1 zb1 za2 zb2
test za1 zb1 za2 zb2
puts star_test_2 r(F)
regress star l1 l2 za1 zb1 za2 zb2 za3 zb3
test za1 zb1 za2 zb2 za3 zb3
puts star_test_3 r(F)

* ---- smooth transition VAR --------------------------------------------------
gen x1 = L.sv_a
gen x2 = L.sv_b
gen w1 = L2.sv_a
gen w2 = L2.sv_b
local how "ifgnls eps(1e-13) ifgnlseps(1e-15)"
foreach k in oim robust {
    local vc = cond("`k'" == "robust", "vce(robust)", "")
    fit stvar_log_n_`k' nlsur (sv_a = ({a1=1.25}*x1+{a2=-.13}*x2)*(1-invlogit({g=.8}*(x2-{c=-.45}))) + ({a4=-.41}*x1+{a5=.68}*x2)*invlogit({g}*(x2-{c}))) (sv_b = ({b1=.15}*x1+{b2=-.5}*x2)*(1-invlogit({g}*(x2-{c}))) + ({b4=.43}*x1+{b5=-.17}*x2)*invlogit({g}*(x2-{c}))) if !missing(sv_a, x1), `how' `vc'
    fit stvar_log_c_`k' nlsur (sv_a = ({a0=-.57}+{a1=.65}*x1+{a2=-.33}*x2)*(1-invlogit({g=2.3}*(x2-{c=.28}))) + ({a3=.85}+{a4=-.22}*x1+{a5=.2}*x2)*invlogit({g}*(x2-{c}))) (sv_b = ({b0=1.46}+{b1=.19}*x1+{b2=.32}*x2)*(1-invlogit({g}*(x2-{c}))) + ({b3=-1.6}+{b4=.33}*x1+{b5=.62}*x2)*invlogit({g}*(x2-{c}))) if !missing(sv_a, x1), `how' `vc'
}
* starting values of the exponential model: the StatsPAI estimates
import delimited using option_values_ts_start.csv, clear varnames(1) asdouble
forvalues i = 1/`=_N' {
    local s_`=name[`i']' = value[`i']
}
import delimited using nonlinear_ts_data.csv, clear asdouble
gen t = _n
tsset t
gen x1 = L.sv_a
gen x2 = L.sv_b
gen w1 = L2.sv_a
gen w2 = L2.sv_b
local E "exp(-{g}*(w2-{c})^2)"
local E0 "exp(-{g=`s_g'}*(w2-{c=`s_c'})^2)"
fit stvar_exp nlsur (sv_a = ({a0=`s_a0'}+{a1=`s_a1'}*x1+{a2=`s_a2'}*x2+{a3=`s_a3'}*w1+{a4=`s_a4'}*w2)*`E0' + ({d0=`s_d0'}+{d1=`s_d1'}*x1+{d2=`s_d2'}*x2+{d3=`s_d3'}*w1+{d4=`s_d4'}*w2)*(1-`E')) (sv_b = ({b0=`s_b0'}+{b1=`s_b1'}*x1+{b2=`s_b2'}*x2+{b3=`s_b3'}*w1+{b4=`s_b4'}*w2)*`E' + ({f0=`s_f0'}+{f1=`s_f1'}*x1+{f2=`s_f2'}*x2+{f3=`s_f3'}*w1+{f4=`s_f4'}*w2)*(1-`E')) if !missing(sv_a, w1), `how'

* ---- random coefficients (scores given: see _generate_nonlinear_ts.do) -------
local tight tol(1e-14) nrtol(1e-14) ltol(0) iterate(80)
gen r1 = L.rca
gen r2 = L2.rca
local e "(rca-{b0}-{b1}*r1-{b2}*r2)"
local v "({s2=1}+{w11=.2}*r1^2+{w22=.05}*r2^2)"
local V "({s2}+{w11}*r1^2+{w22}*r2^2)"
local d "(.5*(`e'^2/`V'-1)/`V')"
foreach k in oim opg robust {
    fit rcar_diag_`k' mlexp (-.5*ln(2*_pi)-.5*ln(`v')-.5*`e'^2/`V') if !missing(rca, r2), ///
        deriv(/b0=`e'/`V') deriv(/b1=`e'*r1/`V') deriv(/b2=`e'*r2/`V') ///
        deriv(/s2=`d') deriv(/w11=`d'*r1^2) deriv(/w22=`d'*r2^2) vce(`k') `tight'
}
* no constant, only the first coefficient random
local e "(rca-{b1}*r1-{b2}*r2)"
local v "({s2=1}+{w11=.2}*r1^2)"
local V "({s2}+{w11}*r1^2)"
local d "(.5*(`e'^2/`V'-1)/`V')"
fit rcar_one mlexp (-.5*ln(2*_pi)-.5*ln(`v')-.5*`e'^2/`V') if !missing(rca, r2), ///
    deriv(/b1=`e'*r1/`V') deriv(/b2=`e'*r2/`V') deriv(/s2=`d') deriv(/w11=`d'*r1^2) `tight'
* CHARMA(2) around zero: the errors are the series itself
gen c1 = L.charma
gen c2 = L2.charma
foreach k in oim opg robust {
    local v "({s2=1}+{w11=.3}*c1^2+{w22=.1}*c2^2)"
    local V "({s2}+{w11}*c1^2+{w22}*c2^2)"
    local d "(.5*(charma^2/`V'-1)/`V')"
    fit charma_diag_`k' mlexp (-.5*ln(2*_pi)-.5*ln(`v')-.5*charma^2/`V') if !missing(charma, c2), ///
        deriv(/s2=`d') deriv(/w11=`d'*c1^2) deriv(/w22=`d'*c2^2) vce(`k') `tight'
}

* ---- price changes in ticks of 0.25 with other regressors --------------------
gen A = tick != 0 if !missing(tick)
gen D = sign(tick)
gen S = abs(tick)
gen U = D == 1
local lt tol(1e-14) ltol(0) nrtol(1e-14)
foreach k in oim opg robust {
    fit pc_direction_`k' logit U L.D tick_x if A == 1 & !missing(L.D), `lt' vce(`k')
}
fit pc_size_up mlexp (ln(invlogit({b1}*tick_x+{b0}))+(S-1)*ln(1-invlogit({b1}*tick_x+{b0}))) if D == 1 & !missing(L.S), ///
    deriv(/b0=1-S*invlogit({b1}*tick_x+{b0})) deriv(/b1=tick_x*(1-S*invlogit({b1}*tick_x+{b0}))) `tight'
fit pc_size_down mlexp (ln(invlogit({b1}*L.S+{b0}))+(S-1)*ln(1-invlogit({b1}*L.S+{b0}))) if D == -1 & !missing(L.S), ///
    deriv(/b0=1-S*invlogit({b1}*L.S+{b0})) deriv(/b1=L.S*(1-S*invlogit({b1}*L.S+{b0}))) `tight'

* ---- unobserved components, Markov switching, cointegration -----------------
import delimited using option_gaps_st_ts.csv, clear asdouble
tsset t
local ucl tol(1e-12) ltol(1e-14) nrtol(1e-12)
foreach m in llevel rwdrift lltrend strend {
    fit ucm_`m'_oim ucm lev, model(`m') `ucl'
}
* ucm has no opg: the local level model is an ARIMA(0,1,1), whose opg variance
* the test carries over (the change of parameters leaves the outer product alone)
fit arima_opg arima D.lev, ma(1) noconstant vce(opg) tol(1e-12) ltol(1e-15) nrtol(1e-12) iterate(500)
gen gr = D.lev
local ms tol(1e-12) ltol(1e-14) nrtol(1e-12) emiterate(50) iterate(500)
* starting values where the default search ends at a lower local maximum
matrix b0 = (.716, 1.285, .155, .9, -2.2)
matrix colnames b0 = State1:L.sta State2:L.sta lnsigma:_cons p11:_cons p21:_cons
fit msw_dr_nocons mswitch dr sta, noconstant switch(L.sta, noconstant) states(2) from(b0) `ms'
fit msw_dr mswitch dr sta, states(2) `ms'
matrix b0 = (2.92, 3.82, .068, -.442, -4.59, 2.22)
matrix colnames b0 = State1:_cons State2:_cons lnsigma1:_cons lnsigma2:_cons p11:_cons p21:_cons
fit msw_dr_var mswitch dr sta, states(2) varswitch from(b0) `ms'
fit msw_ar mswitch ar sta, ar(1) states(2) `ms'
fit msw_ar_sw mswitch ar sta, ar(1) arswitch states(2) `ms'
matrix b0 = (-.0165, 2.918, 3.826, .071, -.448, -4.55, 2.195)
matrix colnames b0 = sta:L.ar State1:_cons State2:_cons lnsigma1:_cons lnsigma2:_cons p11:_cons p21:_cons
fit msw_ar_var mswitch ar sta, ar(1) varswitch states(2) from(b0) `ms'

* restrictions on the constant and trend of the cointegrating vector
constraint 1 [_ce1]y1 = 1
constraint 2 [_ce1]_cons = 0
constraint 3 [_ce1]_trend = 0
constraint 4 [_ce1]y3 = 0
local vt tol(1e-12) ltol(1e-15) iterate(5000)
fit vec_rc vec y1 y2 y3, lags(2) trend(rconstant) bconstraints(1/2) `vt'
puts vec_rc_lr e(chi2_res)
fit vec_rt vec y1 y2 y3, lags(2) trend(rtrend) bconstraints(1 3) `vt'
puts vec_rt_lr e(chi2_res)
foreach m in none trend {
    fit lrt_`m' vec y1 y2 y3, lags(2) trend(`m') bconstraints(1 4) `vt'
    puts lrt_`m'_lr e(chi2_res)
}
* deterministic terms of a distributed lag model and of a VAR
gen z1 = L.z
fit ardl_n regress y1 L.y1 L2.y1 L.y2 L2.y2, noconstant vce(robust)
fit ardl_window regress y1 L.y1 L2.y1 L.y2 L2.y2 t if inrange(t, 20, 150), vce(robust)
foreach m in small ml {
    local o = cond("`m'" == "small", "dfk", "")
    quietly var y1 y2, lags(1/2) `o'
    test [y1]L.y2 [y1]L2.y2
    puts granger_`m' r(chi2)
    capture erase irf_tmp_`m'.irf
    irf set irf_tmp_`m'.irf
    irf create i`m', step(6)
    preserve
    use irf_tmp_`m'.irf, clear
    forvalues s = 0/6 {
        quietly summarize oirf if impulse == "y1" & response == "y2" & step == `s'
        file write $H "irf_`m',`s'," %24.16g (r(mean)) "," _n
    }
    restore
    erase irf_tmp_`m'.irf
}
* seasonal unit roots without any deterministic term
gen q = tq(1980q1) + t - 1
format q %tq
tsset q, quarterly
foreach p in 1 2 {
    hegy lev, maxlag(`p') det(none) mode(fix)
    foreach c in t1 t2 F34 F234 F1234 {
        capture puts hegy_n_`p'_`c' r(`c')
    }
}
file close $H
