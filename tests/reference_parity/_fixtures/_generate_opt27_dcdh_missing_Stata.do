* did_multiplegt_dyn (Stata) on opt27_dcdh_{missing,undated}_panel.csv (2026-12-28).
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_opt27_dcdh_missing_Stata.do
version 18
clear all
set type double
local fx tests/reference_parity/_fixtures
import delimited using "`fx'/opt27_dcdh_missing_panel.csv", clear asdouble
file open h using "`fx'/opt27_dcdh_missing_Stata.csv", write replace
file write h "key,name,b,se" _n
local plain
local controls_cluster controls(x) cluster(st)
local never only_never_switchers
local never_controls only_never_switchers controls(x x2)
local cells trends_nonparam(reg)
local cells_controls trends_nonparam(reg) controls(x) weight(w)
foreach key in plain controls_cluster never never_controls cells cells_controls {
    if "`key'" == "never" {
        import delimited using "`fx'/opt27_dcdh_undated_panel.csv", clear asdouble
    }
    did_multiplegt_dyn y id t d, effects(3) placebo(1) graph_off ``key''
    forvalues k = 1/3 {
        file write h "`key',effect_`k'," %20.0g (e(Effect_`k')) "," %20.0g (e(se_effect_`k')) _n
    }
    file write h "`key',placebo_1," %20.0g (e(Placebo_1)) "," %20.0g (e(se_placebo_1)) _n
    file write h "`key',ate," %20.0g (e(Av_tot_effect)) "," %20.0g (e(se_avg_total_effect)) _n
}
file close h
