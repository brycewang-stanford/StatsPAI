* ---------------------------------------------------------------------------
* Stata p-values and confidence limits for the linear family
* (tests/reference_parity/test_intervals_linear_parity.py): regress, newey,
* ivregress, ivreg2, ivreghdfe, areg, reghdfe, xtreg, sureg, reg3.
*
* Requires Stata 18 with ivreg2, ivreghdfe, reghdfe, acreg (SSC / net).
* Run from this directory:  stata-mp -b do _generate_intervals_linear.do
* Reads vce_menu_data.csv, iv_card.csv, panel_ssc_data.csv, iv_hdfe_panel.csv.
* Writes intervals_linear_Stata.csv.
* ---------------------------------------------------------------------------
version 18
clear all
set more off
set processors 1
set type double
run _intervals_dump.do
iv_open "intervals_linear_Stata.csv"

* --- one cross-section: 360 rows, 12 clusters (g), a second dimension (yr) ---
import delimited "vce_menu_data.csv", clear asdouble
tsset t
foreach w in "" "[aw=w]" {
    local s = cond("`w'" == "", "", "_w")
    iv_run reg_classical`s' regress y d x1 x2 x3 `w'
    iv_run reg_hc1`s'       regress y d x1 x2 x3 `w', vce(robust)
    iv_run reg_hc2`s'       regress y d x1 x2 x3 `w', vce(hc2)
    iv_run reg_hc3`s'       regress y d x1 x2 x3 `w', vce(hc3)
    iv_run reg_cr1`s'       regress y d x1 x2 x3 `w', vce(cluster g)
    iv_run reg_cr2`s'       regress y d x1 x2 x3 `w', vce(hc2 g)
    iv_run reg_twoway`s'    regress y d x1 x2 x3 `w', vce(cluster g yr)
    iv_run newey`s'         newey y d x1 x2 x3 `w', lag(4)
}
iv_run reg_jackknife regress y d x1 x2 x3, vce(jackknife, cluster(g) mse)
iv_run reg_cr2_dfadjust regress y d x1 x2 x3, vce(hc2 g, dfadjust)
iv_run acreg_ols     acreg y d x1 x2 x3, spatial latitude(lat) longitude(lon) dist(100)

iv_run sur_ols reg3 (y d x1) (x3 x1 x2), ols
iv_run sur_small sureg (y d x1) (x3 x1 x2), small
iv_run sur_z sureg (y d x1) (x3 x1 x2)

foreach id in over just {
    local z = cond("`id'" == "over", "z1 z2", "z1")
    foreach est in 2sls liml {
        foreach sm in small nosmall {
            local s = cond("`sm'" == "small", "small", "")
            iv_run iv_`est'_`id'_classical_`sm' ivregress `est' y x1 x2 x3 (d = `z'), `s'
            iv_run iv_`est'_`id'_robust_`sm'    ivregress `est' y x1 x2 x3 (d = `z'), vce(robust) `s'
            iv_run iv_`est'_`id'_cluster_`sm'   ivregress `est' y x1 x2 x3 (d = `z'), vce(cluster g) `s'
        }
    }
    foreach sm in small nosmall {
        local s = cond("`sm'" == "small", "small", "")
        iv_run iv_fuller_`id'_classical_`sm' ivreg2 y x1 x2 x3 (d = `z'), fuller(1) `s'
        iv_run iv_fuller_`id'_robust_`sm'    ivreg2 y x1 x2 x3 (d = `z'), fuller(1) robust `s'
        iv_run iv_fuller_`id'_cluster_`sm'   ivreg2 y x1 x2 x3 (d = `z'), fuller(1) cluster(g) `s'
        iv_run iv_2sls_`id'_twoway_`sm'      ivreg2 y x1 x2 x3 (d = `z'), cluster(g yr) `s'
    }
    iv_run iv_2sls_`id'_conley acreg y x1 x2 x3 (d = `z'), spatial latitude(lat) longitude(lon) dist(100)
}

* --- Card extract: two-step GMM ---
import delimited "iv_card.csv", clear asdouble
foreach wm in "unadjusted" "robust" "cluster cl" {
    foreach sm in nosmall small {
        local s = cond("`sm'" == "small", "small", "")
        local key = word("`wm'", 1)
        iv_run gmm_`key'_`sm' ivregress gmm lwage exper expersq black south smsa (educ = nearc4 nearc2), wmatrix(`wm') `s'
    }
}

* --- panel, 90 units in 15 states: xtreg / areg / regress / reghdfe ---
import delimited "panel_ssc_data.csv", clear asdouble
xtset id t
foreach w in "" "[aw=w]" {
    local s = cond("`w'" == "", "", "w_")
    iv_run `s'fe_unadjusted     xtreg y x1 x2 `w', fe
    iv_run `s'fe_robust         xtreg y x1 x2 `w', fe vce(robust)
    iv_run `s'fe_cluster_st     xtreg y x1 x2 `w', fe vce(cluster st)
    iv_run `s'twoway_unadjusted xtreg y x1 x2 i.t `w', fe
    iv_run `s'twoway_cluster_st xtreg y x1 x2 i.t `w', fe vce(cluster st)
    iv_run `s'pooled_unadjusted regress y x1 x2 `w'
    iv_run `s'pooled_robust     regress y x1 x2 `w', vce(robust)
    iv_run `s'pooled_cluster_st regress y x1 x2 `w', vce(cluster st)
    iv_run `s'hdfe_one_iid      reghdfe y x1 x2 `w', absorb(id)
    iv_run `s'hdfe_two_iid      reghdfe y x1 x2 `w', absorb(id t)
    iv_run `s'hdfe_two_cl       reghdfe y x1 x2 `w', absorb(id t) vce(cluster st)
    iv_run `s'hdfe_two_twoway   reghdfe y x1 x2 `w', absorb(id t) vce(cluster st t)
}
iv_run twoway_robust     xtreg y x1 x2 i.t, fe vce(robust)
iv_run fd_unadjusted     regress D.y D.x1 D.x2, nocons
iv_run fd_robust         regress D.y D.x1 D.x2, nocons vce(robust)
iv_run fd_cluster_st     regress D.y D.x1 D.x2, nocons vce(cluster st)
iv_run re_unadjusted     xtreg y x1 x2, re
iv_run re_robust         xtreg y x1 x2, re vce(robust)
iv_run re_cluster_st     xtreg y x1 x2, re vce(cluster st)
iv_run be_unadjusted     xtreg y x1 x2, be
bysort id: egen double mean_x1 = mean(x1)
bysort id: egen double mean_x2 = mean(x2)
iv_run mundlak_unadjusted xtreg y x1 x2 mean_x1 mean_x2, re
iv_run mundlak_cluster_st xtreg y x1 x2 mean_x1 mean_x2, re vce(cluster st)
foreach v in x1 x2 {
    forvalues p = 2/8 {
        gen double cham_`v'_t`p' = cond(t == `p', `v' - mean_`v', 0)
        local cham `cham' cham_`v'_t`p'
    }
}
iv_run chamberlain_cluster_st xtreg y x1 x2 mean_x1 mean_x2 `cham', re vce(cluster st)

* --- absorbed 2SLS: ivreghdfe on a county x year-month panel ---
import delimited "iv_hdfe_panel.csv", clear asdouble
foreach id in over just {
    local z = cond("`id'" == "over", "z z2", "z")
    iv_run ivhdfe_`id'_iid     ivreghdfe shannon temp wind (policy = `z'), absorb(county ym)
    iv_run ivhdfe_`id'_robust  ivreghdfe shannon temp wind (policy = `z'), absorb(county ym) robust
    iv_run ivhdfe_`id'_cluster ivreghdfe shannon temp wind (policy = `z'), absorb(county ym) cluster(county)
    iv_run ivhdfe_`id'_twoway  ivreghdfe shannon temp wind (policy = `z'), absorb(county ym) cluster(county ym)
}
* --- sp.ssc() presets: areg / regress / ivregress on ssc_presets.csv ---
import delimited "ssc_presets.csv", clear asdouble
iv_run ssc_regress_cl  regress y x w, vce(cluster ind)
iv_run ssc_regress_hc1 regress y x w, vce(robust)
iv_run ssc_areg_cl     areg y x w, absorb(firm) vce(cluster ind)
iv_run ssc_reghdfe_cl  reghdfe y x w, absorb(firm) vce(cluster ind)
iv_run ssc_ivreg_small ivregress 2sls y w (x = z), vce(cluster ind) small
file close IV
