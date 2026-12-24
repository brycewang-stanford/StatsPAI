* p-values and 95% / 90% confidence limits of the Stata difference-in-
* differences commands, for test_intervals_did_parity.py.
* csdid 1.81, drdid 1.91, jwdid 2.201, did2s 0.5, did_imputation,
* did_multiplegt_dyn (17jan2026), stackedev, reghdfe 6.12.3 (SSC), Stata 18.
* Data: did_commands_data.csv (_generate_did_commands_data.py).
* Run from this folder: stata-mp -q -b do _generate_intervals_did.do
version 18
clear all
set processors 1
set linesize 255
set graphics off
do _intervals_dump.do
import delimited using "did_commands_data.csv", clear asdouble
gen byte st = mod(id, 23)
gen double wt = 1 + mod(id, 4) / 2
gen d = g > 0 & year >= g
gen first = g if g > 0
gen cnt = floor(exp(y / 4) * 3)
iv_open "intervals_did_Stata.csv"

* --- csdid: every ATT(g, t) and the aggregations ----------------------------
iv_run csdid_cells csdid y x1 x2, ivar(id) time(year) gvar(g) method(dripw)
iv_run csdid_cluster csdid y, ivar(id) time(year) gvar(g) cluster(st) method(dripw)
iv_run csdid_rc csdid y x1, time(year) gvar(g) method(reg)
iv_run csdid_weights csdid y [iw=wt], ivar(id) time(year) gvar(g) method(dripw) notyet
foreach a in simple group calendar event {
    quietly csdid y x1 x2, ivar(id) time(year) gvar(g) method(dripw)
    quietly estat `a', post
    iv_dump csdid_`a'
}

* --- drdid -------------------------------------------------------------------
local two "if (g == 2004 | g == 0) & (year == 2003 | year == 2005)"
iv_run drdid_dripw drdid y x1 x2 `two', ivar(id) time(year) treatment(d04) dripw
iv_run drdid_drimp drdid y x1 x2 `two', ivar(id) time(year) treatment(d04) drimp
iv_run drdid_reg drdid y x1 x2 `two', ivar(id) time(year) treatment(d04) reg
iv_run drdid_rc drdid y x1 x2 `two', time(year) treatment(d04) dripw

* --- jwdid: margins after reghdfe / ppmlhdfe --------------------------------
foreach a in simple group calendar event {
    quietly jwdid y, ivar(id) tvar(year) gvar(g)
    quietly estat `a', post
    iv_dump jwdid_`a'
    quietly jwdid cnt, ivar(id) tvar(year) gvar(g) method(ppmlhdfe)
    quietly estat `a', post
    iv_dump jwdid_pois_`a'
}
quietly jwdid y, ivar(id) tvar(year) gvar(g) never
quietly estat simple, post
iv_dump jwdid_never_simple

* --- did_imputation ----------------------------------------------------------
iv_run bjs did_imputation y id year first, autosample
iv_run bjs_x did_imputation y id year first, controls(xt) autosample
iv_run bjs_w did_imputation y id year first [aw=wt], horizons(0/2) autosample
iv_run bjs_h did_imputation y id year first, horizons(0/2) pretrends(2) autosample cluster(st)

* --- stacked regression --------------------------------------------------------
gen never = g == 0
forvalues k = 3(-1)2 {
    gen pre`k' = g > 0 & year - g == -`k'
}
forvalues k = 0/2 {
    gen post`k' = g > 0 & year - g == `k'
}
iv_run stackedev stackedev y pre3 pre2 post0 post1 post2, cohort(first) time(year) never_treat(never) unit_fe(id) clust_unit(id)


* --- did_multiplegt_dyn: the limits it prints, collected with e() ------------
* The command leaves estimates and standard errors in e() and prints the
* limits, so the printed table is read back from the log.
capture program drop dyn_rows
program define dyn_rows
    gettoken spec 0 : 0
    foreach lev in 95 90 {
        tempfile lg`lev'
        quietly log using "`lg`lev''", text replace name(dyn)
        `0' graph_off ci_level(`lev')
        quietly log close dyn
    }
    local n = 0
    foreach lev in 95 90 {
        tempname f
        file open `f' using "`lg`lev''", read text
        file read `f' line
        while r(eof) == 0 {
            local line = subinstr(`"`line'"', "|", " ", 1)
            local w1 : word 1 of `line'
            if inlist("`w1'", "Effect_1", "Effect_2", "Placebo_1", "Av_tot_eff") {
                local lo`lev'_`w1' : word 4 of `line'
                local hi`lev'_`w1' : word 5 of `line'
            }
            file read `f' line
        }
        file close `f'
    }
    foreach t in Effect_1 Effect_2 Placebo_1 Av_tot_eff {
        if "`t'" == "Av_tot_eff" {
            local b = e(Av_tot_effect)
            local se = e(se_avg_total_effect)
        }
        else {
            local b = e(`t')
            local j = lower("`t'")
            local se = e(se_`j')
        }
        file write IV "`spec',`t'," (string(`b', "%24.17e")) "," (string(`se', "%24.17e")) ",,`lo95_`t'',`hi95_`t'',`lo90_`t'',`hi90_`t''," _n
    }
end
import delimited using "did_commands_data.csv", clear asdouble
gen byte st = mod(id, 23)
gen byte d = g > 0 & year >= g
dyn_rows dcdh did_multiplegt_dyn y id year d, effects(2) placebo(1)
dyn_rows dcdh_cluster did_multiplegt_dyn y id year d, effects(2) placebo(1) cluster(st)

* --- did2s last: it changes the data ------------------------------------------
* (and some commands above leave the data changed: start from the file)
import delimited using "did_commands_data.csv", clear asdouble
gen double wt = 1 + mod(id, 4) / 2
gen byte d = g > 0 & year >= g
gen byte dd = d
iv_run did2s did2s y, first_stage(i.id i.year) second_stage(i.dd) treatment(d) cluster(id)
iv_run did2s_w did2s y [aw=wt], first_stage(i.id i.year) second_stage(i.dd) treatment(d) cluster(id)
import delimited using "did_commands_data.csv", clear asdouble
gen byte d = g > 0 & year >= g
gen rel = cond(g > 0, max(year - g, -2) + 10, 0)
iv_run did2s_event did2s y, first_stage(i.id i.year) second_stage(ib0.rel) treatment(d) cluster(id)

* --- the saturated cohort x period regression (sp.wooldridge_did) ---------------
* cohort ATTs and their cohort-size-weighted average by lincom, whose t uses
* the degrees of freedom of reghdfe
import delimited using "did_commands_data.csv", clear asdouble
capture program drop lc_row
program define lc_row
    gettoken spec 0 : 0
    quietly lincom `0', level(90)
    local lo90 = r(lb)
    local hi90 = r(ub)
    quietly lincom `0', level(95)
    file write IV "`spec',lincom"
    foreach v in r(estimate) r(se) r(p) r(lb) r(ub) `lo90' `hi90' r(df) {
        file write IV "," (string(`v', "%24.17e"))
    }
    file write IV _n
end
local terms ""
levelsof g if g > 0, local(cohorts)
levelsof year, local(years)
foreach g of local cohorts {
    local post`g' ""
    local m`g' = 0
    foreach t of local years {
        if `t' != `g' - 1 {
            gen byte c`g'_`t' = g == `g' & year == `t'
            local terms "`terms' c`g'_`t'"
            if `t' >= `g' {
                local post`g' "`post`g'' c`g'_`t'"
                local ++m`g'
            }
        }
    }
    quietly count if g == `g'
    local n`g' = r(N)
}
quietly count if g > 0
local all = r(N)
quietly reghdfe y `terms', absorb(id year) vce(cluster id) tolerance(1e-12)
local overall ""
foreach g of local cohorts {
    local combo ""
    foreach c of local post`g' {
        local combo "`combo' + (1 / `m`g'') * `c'"
        local overall "`overall' + (`n`g'' / `all' / `m`g'') * `c'"
    }
    local combo : subinstr local combo "+ " ""
    lc_row wool_`g' `combo'
}
local overall : subinstr local overall "+ " ""
lc_row wool_overall `overall'

* --- the hand-run second stage (sp.gardner_did, vce='stage2') -------------------
gen byte d = g > 0 & year >= g
quietly regress y i.id i.year if !d
quietly predict double y0
gen double ya = y - y0
iv_run stage2 regress ya d, vce(cluster id)
file close IV
