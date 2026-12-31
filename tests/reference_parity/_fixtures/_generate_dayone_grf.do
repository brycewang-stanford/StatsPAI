* ---------------------------------------------------------------------------
* Stata side of the forests: grf_stata (github.com/dylantmoore/grf_stata,
* GPL-3), a plugin around the C++ sources of grf. The plugin was compiled from
* the repository's own sources (make macosx); no code of it is used here. The
* data, the nuisance columns and the settings are those of
* _generate_dayone_grf_R.R, which has to run first. grf's R defaults that the
* port changes are set back: mtry = 5 of 5 covariates, groups of two trees, no
* fast log-rank splitting. From the repository root:
*
*   DAYONE_GRF=<folder of grf_stata> stata-mp -b do ///
*       tests/reference_parity/_fixtures/_generate_dayone_grf.do
* ---------------------------------------------------------------------------
clear all
set more off
version 18
adopath ++ "`: env DAYONE_GRF'"
local here "tests/reference_parity/_fixtures"
local opt "ntrees(500) seed(101000) mtry(5) numthreads(1)"
tempname out
postfile `out' str24 stat int i double value using "dayone_grf_tmp.dta", replace

capture program drop keepvar
program define keepvar
    args out stat var n
    forvalues i = 1/`n' {
        post `out' ("`stat'") (`i') (`var'[`i'])
    }
end
capture program drop getdesign
program define getdesign
    args design
    quietly import delimited using ///
        "tests/reference_parity/_fixtures/dayone_grf_data.csv", ///
        clear asdouble case(preserve)
    quietly keep if design == "`design'"
end

* one instrument and one binary treatment ---------------------------------
getdesign iv
grf_causal_forest Y W x1-x5, gen(ct) `opt' cigroupsize(2) yhatinput(yh) whatinput(wh)
keepvar `out' causal ct 200
quietly summarize ct
post `out' ("describe") (1) (r(mean))
post `out' ("describe") (2) (r(sd))
post `out' ("describe") (3) (r(min))
post `out' ("describe") (4) (r(max))
grf_ate
post `out' ("ate") (1) (r(ate))
post `out' ("ate") (2) (r(se))
grf_get_scores, gen(sc)
keepvar `out' scores sc 200
* every rank as a grid point: the trapezoids add up to the sum over units
local grid
forvalues k = 1/200 {
    local q : display %5.3f `k'/200
    local grid "`grid' `q'"
}
foreach t in AUTOC QINI {
    grf_rate x1, target(`t') quantiles(`grid') bootstrap(2) seed(1)
    post `out' ("rate_`t'") (1) (r(estimate))
}
grf_best_linear_projection x1 x2
post `out' ("blp_b") (1) (_b[_cons])
post `out' ("blp_se") (1) (_se[_cons])
forvalues j = 1/2 {
    post `out' ("blp_b") (`j' + 1) (_b[x`j'])
    post `out' ("blp_se") (`j' + 1) (_se[x`j'])
}
* the projection replaced e(): the same forest again
grf_causal_forest Y W x1-x5, gen(ct2) `opt' cigroupsize(2) yhatinput(yh) whatinput(wh)
assert ct == ct2
grf_test_calibration
post `out' ("calib_b") (1) (r(b_mean))
post `out' ("calib_b") (2) (r(b_diff))
post `out' ("calib_se") (1) (r(se_mean))
post `out' ("calib_se") (2) (r(se_diff))
grf_instrumental_forest Y W Z x1-x5, gen(late) `opt' cigroupsize(2) ///
    yhatinput(yh) whatinput(wh) zhatinput(zh)
keepvar `out' instrumental late 60

* prediction forests -------------------------------------------------------
getdesign quantile
grf_regression_forest Y x1-x5, gen(rf) `opt' cigroupsize(2)
keepvar `out' regression rf 60
grf_variable_importance Y x1-x5, ntrees(500) seed(101000) mtry(5) numthreads(1)
matrix imp = r(importance)
forvalues j = 1/5 {
    post `out' ("importance") (`j') (cond(rowsof(imp) == 1, imp[1, `j'], imp[`j', 1]))
}
grf_multi_regression_forest Y W x1-x5, gen(mr) ndep(2) `opt'
forvalues j = 1/2 {
    keepvar `out' multi_regression`j' mr_y`j' 60
}
grf_quantile_forest Y x1-x5, gen(qf) quantiles(0.1 0.5 0.9) `opt'
local j 0
foreach q in 10 50 90 {
    local ++j
    keepvar `out' quantile`j' qf_q`q' 60
}

* three arms ---------------------------------------------------------------
getdesign multiarm
grf_multi_arm_causal_forest Y W W2 x1-x5, gen(ma) ntreat(2) `opt' cigroupsize(2) ///
    yhatinput(yh) whatinput(wh wh2)
forvalues j = 1/2 {
    keepvar `out' multi_arm`j' ma_t`j' 60
}
grf_probability_forest Z x1-x5, gen(pf) `opt'
forvalues j = 1/3 {
    local c = `j' - 1
    keepvar `out' probability`j' pf_c`c' 60
}

* conditionally linear model -----------------------------------------------
getdesign lm
grf_lm_forest Y W W2, gen(lf) xvars(x1-x5) `opt' cigroupsize(2) ///
    yhatinput(yh) whatinput(wh wh2)
forvalues j = 1/2 {
    keepvar `out' lm`j' lf_`j' 60
}

* survival -----------------------------------------------------------------
getdesign survival
grf_survival_forest Y D x1-x5, gen(sf) `opt' nofastlogrank noutput(5)
forvalues j = 1/5 {
    keepvar `out' survival`j' sf_s`j' 60
}
grf_causal_survival_forest Y D W x1-x5, gen(cs) `opt' cigroupsize(2) ///
    minnodesize(5) numer(num) denom(den) horizon(1)
keepvar `out' causal_survival cs 60

postclose `out'
use "dayone_grf_tmp.dta", clear
format value %24.17g
export delimited using "`here'/dayone_grf_Stata.csv", replace datafmt
erase "dayone_grf_tmp.dta"
