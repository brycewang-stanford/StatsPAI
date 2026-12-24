* Stata numbers for synthetic-control functions whose other reference is R.
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s2_synth_Stata.do
* Packages (SSC): synth, synth_runner 1.6.0, allsynth 1.32, sdid 2.0.
* Writes side_s2_synth_Stata.csv.
*
* synth divides each predictor by its standard deviation over the treated
* unit and its donors; customV(variances) undoes that, which leaves plain
* least squares on the pre-period outcomes. It rounds the unit weights to
* three decimals before it forms the synthetic path.
version 18
clear all
set processors 1
set linesize 255
local fx "tests/reference_parity/_fixtures"
do `fx'/_side_s2_put.do
global S2H "s2h"
file open s2h using "`fx'/side_s2_synth_Stata.csv", write replace text
file write s2h "key,value" _n
global TIGHT margin(0.0000001) sigf(12) maxiter(5000)

* fit treated, donors (numlist), pre-period length: predictors and V
capture program drop predictors
program define predictors
    args y T0 units
    global P ""
    global V ""
    forvalues t = 1/`T0' {
        global P "$P y(`t')"
        quietly summarize `y' if time == `t' & inlist(unit, `units')
        global V "$V `=r(Var)'"
    }
end

* ---- synth_donor_sensitivity: synth on each donor subset -----------------
import delimited using "`fx'/synth_rest_donor_subsets.csv", clear varnames(1) stringcols(2)
local ns = _N
forvalues i = 1/`ns' {
    local s`i' = donors[`i']
}
import delimited using "`fx'/synth_rest_scm.csv", clear asdouble
quietly tsset unit time
forvalues i = 1/`ns' {
    predictors y 14 "1,`s`i''"
    local co : subinstr local s`i' "," " ", all
    quietly synth y $P, trunit(1) trperiod(15) counit(`co') customV($V) $TIGHT
    matrix W = e(W_weights)
    putm sub.`=`i'-1'.w W
    matrix G = e(Y_treated) - e(Y_synthetic)
    putm sub.`=`i'-1'.gap G
}

* ---- synth_rmspe_filter: every donor in turn, then synth_runner ----------
* the placebo pool leaves the treated unit out, as synth_runner does
forvalues u = 1/10 {
    local all ""
    local co ""
    forvalues j = 1/10 {
        if `j' == 1 & `u' != 1 continue
        local all "`all'`=cond("`all'" == "", "", ",")'`j'"
        if `j' != `u' local co "`co' `j'"
    }
    predictors y 14 "`all'"
    quietly synth y $P, trunit(`u') trperiod(15) counit(`co') customV($V) $TIGHT
    matrix W = e(W_weights)
    putm pl.`u'.w W
    matrix G = e(Y_treated) - e(Y_synthetic)
    putm pl.`u'.gap G
}
* synth_runner passes one V to every fit (here the variances over all ten
* units), so its placebo fits are not weighted equally to the last digit; its
* placebo counts and ranks are what the test uses
foreach tr in 1 5 {
    foreach lim in 1.5 2 5 {
        preserve
        predictors y 14 "1,2,3,4,5,6,7,8,9,10"
        quietly synth_runner y $P, trunit(`tr') trperiod(15) customV($V) ///
            $TIGHT gen_vars pre_limit_mult(`lim')
        put run.`tr'.`lim'.n e(n_pl)
        put run.`tr'.`lim'.p e(pval_joint_post)
        put run.`tr'.`lim'.pstd e(pval_joint_post_std)
        if `lim' == 5 {
            forvalues u = 1/10 {
                quietly summarize pre_rmspe if unit == `u', meanonly
                put run.`tr'.pre[`u'] r(mean)
                quietly summarize post_rmspe if unit == `u', meanonly
                put run.`tr'.post[`u'] r(mean)
            }
        }
        restore
    }
}

* ---- demeaned_synth ------------------------------------------------------
import delimited using "`fx'/did_synth_synthvar_single.csv", clear asdouble
bysort unit: egen double m = mean(cond(time < 21, y, .))
generate double yd = y - m
quietly tsset unit time
predictors yd 20 "1,2,3,4,5,6,7,8,9"
quietly allsynth y $P, trunit(1) trperiod(21) customV($V) $TIGHT ///
    transform(y, demean)
matrix W = e(W_weights)
putm dm.w W
matrix G = e(Y_treated) - e(Y_synthetic)
putm dm.gap G

* ---- synthdid_placebo ----------------------------------------------------
import delimited using "`fx'/dec20_synth_panel.csv", clear asdouble
encode unit, generate(u)
levelsof u if unit != "T", local(ctrl)
* in time: the 24 pre-treatment periods, treatment moved to the period after
* floor(24 * 24 / T)
quietly summarize time, meanonly
local T0p = floor(24 * 24 / r(max))
put sd.T0p `T0p'
foreach m in sdid sc did {
    preserve
    quietly keep if time < 25
    generate byte tr = unit == "T" & time > `T0p'
    quietly sdid y u time tr, vce(noinference) method(`m')
    matrix T = e(tau)
    put sd.time.`m' T[1,1]
    restore
}
* synthdid_placebo() keeps the regularisation of the original fit: eight
* post-periods, and the noise level of 24 pre-periods instead of 18. sdid
* multiplies zeta_omega() and min_dec() by its own noise level.
preserve
quietly keep if time < 25
sort u time
by u: generate double dy = y - y[_n-1]
quietly summarize dy if unit != "T"
local s24 = r(sd)
quietly summarize dy if unit != "T" & time <= `T0p'
local f = `s24' / r(sd)
generate byte tr = unit == "T" & time > `T0p'
quietly sdid y u time tr, vce(noinference) zeta_omega(`=8^(1/4) * `f'') ///
    zeta_lambda(`=1e-6 * `f'') min_dec(`=1e-5 * `f'')
matrix T = e(tau)
put sd.time.sdid_kept T[1,1]
restore
* in space: the treated unit set aside, each control treated in turn
foreach j of local ctrl {
    foreach m in sdid sc did {
        preserve
        quietly drop if unit == "T"
        generate byte tr = u == `j' & time >= 25
        quietly sdid y u time tr, vce(noinference) method(`m')
        matrix T = e(tau)
        put sd.unit.`m'.`: label (u) `j'' T[1,1]
        restore
    }
}

* ---- sequential_sdid -----------------------------------------------------
import delimited using "`fx'/synth_rest_stag.csv", clear asdouble
quietly levelsof cohort if cohort > 0, local(gs)
local K : word count `gs'
forvalues i = 1/`K' {
    local g : word `i' of `gs'
    preserve
    if `i' < `K' {
        local nx : word `=`i'+1' of `gs'
        quietly keep if time < `nx'
    }
    quietly keep if cohort == 0 | cohort >= `g'
    generate byte tr = cohort == `g' & time >= `g'
    quietly sdid y unit time tr, vce(jackknife)
    matrix T = e(tau)
    putm sq.`g' T
    restore
}
file close s2h
