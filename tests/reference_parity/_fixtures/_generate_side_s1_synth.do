* Second-side references in Stata for sp.synth_loo and sp.synth_time_placebo
* (synth2, a wrapper of synth) and sp.scdata / sp.scpi (scdata, scpi).
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s1_synth.do
*
* scdata and scpi (nppackages/scpi, version 4.0.0) call the authors' Python
* package. Point the global SCPI_PYTHON (profile.do or the environment variable
* of that name) to an interpreter with scpi_pkg 4.0.0 and pandas 2.
do tests/reference_parity/_fixtures/_side_s1_common.do
local fix "$SIDE_FIX"
capture which synth2
if _rc ssc install synth2, all
capture which scpi
if _rc net install scpi, from(https://raw.githubusercontent.com/nppackages/scpi/master/stata)
jopen "`fix'/side_s1_synth_Stata.json"
jstr _stata "`c(stata_version)'"

* --- synth and synth2: all pre-period outcomes as predictors. V_k = Var(y_k)
*     over the units in the fit undoes synth's division by the standard
*     deviation, so the fit is on the raw rows. synth2 keeps one V for all its
*     refits, so the refits are run with synth, the command it calls -----------
import delimited using "`fix'/synth_rest_scm.csv", clear asdouble
quietly tsset unit time
local o sigf(12) margin(0.0000001) maxiter(5000)
program fit
    * fit <key> <first post period> <last period> <donors> <options>
    args key t last donors o
    local x
    local cv
    local set = subinstr("1 `donors'", " ", ",", .)
    forvalues s = 1/`=`t' - 1' {
        quietly summarize y if time == `s' & inlist(unit, `set')
        local x `x' y(`s')
        local cv `cv' `r(Var)'
    }
    quietly synth y `x', trunit(1) trperiod(`t') counit(`donors') customV(`cv') `o'
    matrix G = e(Y_treated) - e(Y_synthetic)
    matrix G = G[1..`last', 1]
    jmat `key'_w e(W_weights)
    jmat `key'_gap G
end
fit full 15 20 "2 3 4 5 6 7 8 9 10" "`o'"
forvalues u = 2/10 {
    local d
    forvalues j = 2/10 {
        if `j' != `u' local d `d' `j'
    }
    fit loo_`u' 15 20 "`d'" "`o'"
}
forvalues t = 10/14 {
    fit placebo_`t' `t' 14 "2 3 4 5 6 7 8 9 10" "`o'"
}
local x
local cv
forvalues s = 1/14 {
    quietly summarize y if time == `s'
    local x `x' y(`s')
    local cv `cv' `r(Var)'
}
quietly synth2 y `x', trunit(1) trperiod(15) customV(`cv') `o' nofigure
jnum synth2_att e(att)
jnum synth2_rmse e(rmse)

* --- scdata, scpi ----------------------------------------------------------------
if "$SCPI_PYTHON" == "" global SCPI_PYTHON : env SCPI_PYTHON
set python_exec "$SCPI_PYTHON"
import delimited using "`fix'/did_synth_scpi_germany.csv", clear asdouble
gen status = country == "West Germany" & year >= 1991
quietly cd "`fix'/_ado_side_s1"
scdata gdp, dfname("sc_tmp") id(country) outcome(gdp) time(year) treatment(status)
foreach m in A B P {
    jmat sc_`m' e(`m')
}
foreach c in simplex lasso ridge ols {
    scpi, dfname("sc_tmp") name(`c') u_missp sims(200) set_seed(1) e_method(all)
    foreach m in w Qstar rho u_mean e_mean e_var Y_post_fit CI_in_sample ///
        CI_all_gaussian CI_all_ls CI_all_qreg {
        jmat `c'_`m' e(`m')
    }
    matrix U = vecdiag(e(u_var))
    jmat `c'_u_var U
}
jclose
