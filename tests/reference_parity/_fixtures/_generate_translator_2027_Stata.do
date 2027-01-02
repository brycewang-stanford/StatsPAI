* ppmlhdfe options, bacondecomp with controls, did_multiplegt (mode) and
* did_multiplegt_stat, as the translator of sp.stata reads them.
*   stata-mp -b do _generate_translator_2027_Stata.do     (from this directory)
* Needs ppmlhdfe, bacondecomp, did_multiplegt (and _dyn, _stat, _old).
* `no_updates` keeps did_multiplegt from updating itself from the web.
version 18
clear all
tempname fh
file open `fh' using "translator_2027_Stata.csv", write replace
file write `fh' "data;line;term;value" _n

capture program drop keep_line
program define keep_line
    args fh data term
    macro shift 3
    file write `fh' `""`data'";"$LINE";"`term'";"' %24.17e (`*') _n
end

* ---- ppmlhdfe ----
import delimited using "ppmlhdfe_singletons.csv", clear asdouble
generate double pop = exp(0.1 * id - 0.05 * (year - 2000)) + 1
generate double lpop = ln(pop) / 2
export delimited using "translator_2027_ppml.csv", replace datafmt
import delimited using "translator_2027_ppml.csv", clear asdouble
foreach opts in "" "exposure(pop)" "exp(pop)" "offset(lpop)" ///
    "keepsingletons" "keepsin" "separation(none)" "sep(none) keepsingletons" ///
    "separation(fe simplex ir)" "sep(ir fe simplex)" "tolerance(1e-10)" ///
    "tol(1e-10) itolerance(1e-11)" "noconstant" "guess(ols) verbose(-1)" "d(fesum)" {
    capture drop fesum
    global LINE "ppmlhdfe y x1 d, absorb(id year) vce(cluster id) `opts'"
    quietly $LINE
    keep_line `fh' ppml N e(N)
    foreach v in x1 d {
        keep_line `fh' ppml b_`v' _b[`v']
        keep_line `fh' ppml se_`v' _se[`v']
    }
}

* ---- bacondecomp with controls ----
import delimited using "bacon_controls.csv", clear asdouble
xtset id t
foreach vars in "x1" "x1 x2" {
    global LINE "bacondecomp y d `vars', nograph"
    quietly $LINE
    keep_line `fh' bacon b _b[d]
    tempname S
    matrix `S' = e(sumdd)
    local rows : rowfullnames `S'
    forvalues i = 1/`=rowsof(`S')' {
        local r : word `i' of `rows'
        keep_line `fh' bacon beta_`r' `S'[`i', 1]
        keep_line `fh' bacon weight_`r' `S'[`i', 2]
    }
}

* ---- did_multiplegt (mode) ----
import delimited using "multiplegt_dyn_panel.csv", clear asdouble
global LINE "did_multiplegt (dyn) y id t d, effects(3) placebo(2) graph_off no_updates"
quietly $LINE
keep_line `fh' dyn average e(Av_tot_effect)
keep_line `fh' dyn se_average e(se_avg_total_effect)
forvalues k = 1/3 {
    keep_line `fh' dyn effect_`k' e(Effect_`k')
    keep_line `fh' dyn se_effect_`k' e(se_effect_`k')
}
global LINE "did_multiplegt (old) y id t d, breps(2) cluster(id) no_updates"
quietly $LINE
keep_line `fh' dyn effect_0 e(effect_0)
global LINE "did_multiplegt (old) y id t d, robust_dynamic dynamic(2) placebo(1) breps(2) seed(1) no_updates"
quietly $LINE
keep_line `fh' dyn average e(effect_average)
forvalues k = 0/2 {
    keep_line `fh' dyn effect_`k' e(effect_`k')
}

* ---- estat after jwdid ----
* yc: a count, so that the scale of the effects matters
import delimited using "multiplegt_dyn_panel.csv", clear asdouble
bysort id (t): egen g = min(cond(d == 1, t, .))
replace g = 0 if missing(g)
generate yc = max(0, round(exp(y / 3)))
foreach fit in "jwdid y, ivar(id) tvar(t) gvar(g) never" ///
    "jwdid yc, ivar(id) tvar(t) gvar(g) never method(poisson)" {
    quietly `fit'
    estimates store FIT
    foreach what in "event, pretrend" "event, predict(xb) pretrend" ///
        "simple, predict(xb)" "group, predict(xb)" "calendar, predict(xb)" {
        quietly estimates restore FIT
        global LINE "`fit' | estat `what'"
        quietly estat `what'
        matrix B = r(b)
        matrix V = r(V)
        local cells : colnames B
        local pre = r(pre_p)
        local stat = r(pre_chi2)
        forvalues i = 1/`=colsof(B)' {
            if V[`i', `i'] == 0 continue
            keep_line `fh' jwdid b_`i' B[1, `i']
            keep_line `fh' jwdid se_`i' sqrt(V[`i', `i'])
        }
        * with predict(xb) the linear model's test is an F test, without r(pre_chi2)
        if strpos("`what'", "pretrend") & "`stat'" != "" & "`stat'" != "." {
            keep_line `fh' jwdid pre_p `pre'
            keep_line `fh' jwdid pre_chi2 `stat'
        }
    }
}

* ---- did_multiplegt_stat ----
set type double
foreach data in dcdh_stat_dr did_multiplegt_stat_panel {
    foreach opts in "" "estimator(as was) placebo(1)" "estimator(was) switchers(up)" ///
        "order(2)" "order(1 2 3 2) placebo(2)" "noextrapolation" "exact_match" ///
        "exact_match placebo(1) switchers(down)" {
        * matching exactly needs a discrete treatment, the logits a richer one
        if ("`data'" == "dcdh_stat_dr") == (strpos("`opts'", "exact") > 0) continue
        foreach head in "did_multiplegt_stat" "did_multiplegt (stat)" {
            if "`head'" != "did_multiplegt_stat" & "`opts'" != "" ///
                & "`opts'" != "exact_match" continue
            import delimited using "`data'.csv", clear asdouble
            global LINE "`head' y g t d, `opts' graph_off"
            if "`head'" != "did_multiplegt_stat" global LINE "$LINE no_updates"
            capture noisily $LINE
            if _rc continue
            foreach m in AS WAS Placebo_1_AS Placebo_1_WAS Placebo_2_AS Placebo_2_WAS {
                capture matrix M = e(`m')
                if _rc | M[1, 1] == . continue
                keep_line `fh' `data' b_`m' M[1, 1]
                keep_line `fh' `data' se_`m' M[1, 2]
                keep_line `fh' `data' switchers_`m' M[1, 5]
            }
        }
    }
}
file close `fh'
