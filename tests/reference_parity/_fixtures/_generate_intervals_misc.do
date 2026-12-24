* p-values and 95% / 90% confidence limits of the dynamic-panel commands and
* of survey-design, RIF and conditional ARIMA fits, for
* test_intervals_misc_parity.py.
* Stata 18: xtabond, xtdpdsys, svy, arima (official); xtabond2, rifhdreg (SSC).
* Data: dynpanel_abdata.csv, survey_causal_data.csv + survey_causal_surv.csv,
* scope_dec_data.csv, scope_ts_data.csv.
* Run from this folder: stata-mp -q -b do _generate_intervals_misc.do
version 18
clear all
set processors 1
set linesize 255
mata: mata set matafavor speed, perm
do _intervals_dump.do
iv_open "intervals_misc_Stata.csv"

* --- dynamic panels ----------------------------------------------------------
import delimited using "dynpanel_abdata.csv", clear asdouble
xtset id year
iv_run ab_onestep   xtabond n, lags(1) noconstant
iv_run ab_robust    xtabond n, lags(1) noconstant vce(robust)
iv_run ab_x        xtabond n w, lags(1) noconstant vce(robust)
iv_run ab_twostep   xtabond n, lags(1) noconstant twostep
iv_run ab_two_rob   xtabond n, lags(1) noconstant twostep vce(robust)
iv_run sys_onestep  xtdpdsys n, lags(1)
iv_run sys_two_rob  xtdpdsys n, lags(1) twostep vce(robust)
iv_run ab2_robust   xtabond2 n L.n, gmm(L.n, lag(1 .)) noleveleq noconstant robust
iv_run ab2_small    xtabond2 n L.n, gmm(L.n, lag(1 .)) noleveleq noconstant robust small

* --- survey designs ------------------------------------------------------------
tempfile sv
import delimited using "survey_causal_surv.csv", clear asdouble
gen long row = _n
save `sv'
import delimited using "survey_causal_data.csv", clear asdouble
gen long row = _n
merge 1:1 row using `sv', nogenerate
egen long psu_id = group(stratum psu)
svyset psu_id [pw=w], strata(stratum)
iv_run svy_regress svy: regress y d x1
iv_run svy_logit   svy: logit yb d x1
svyset psu_id [pw=w], strata(stratum)
stset time [pw=w], failure(status)
quietly svy: stcox d x1, breslow nohr
iv_dump svy_stcox

* --- RIF regressions ---------------------------------------------------------
import delimited using "scope_dec_data.csv", clear asdouble case(preserve)
iv_run rif_var     rifhdreg y educ exper urban, rif(var)
iv_run rif_q50     rifhdreg y educ exper urban, rif(q(50))
iv_run rif_gini    rifhdreg wage educ exper urban, rif(gini)

* --- ARIMA on the conditional likelihood ----------------------------------------
* arima, condition leaves no r(table); replaying the table fills it
import delimited using "scope_ts_data.csv", clear asdouble
tsset t
local tight nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-11) iterate(300)
iv_run arima_opg   arima a, arima(1,0,1) condition vce(opg) `tight'
iv_run arima_oim   arima a, arima(1,0,1) condition vce(oim) `tight'
file close IV
