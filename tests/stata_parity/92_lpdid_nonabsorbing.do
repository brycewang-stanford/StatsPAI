* tests/stata_parity/92_lpdid_nonabsorbing.do
*
* Module 92: LP-DiD with a treatment that switches off and on again.
*   StatsPAI:  sp.lp_did(nonabsorbing=3) and sp.lp_did(first_treatment=True)
*   R:         direct transcription (no LP-DiD package installed on the R side)
*   Stata:     lpdid (Busch & Girardi, SSC S459273), the authors' companion
*              package to Dube, Girardi, Jorda & Taylor (2025, JAE)
*
* The Stata side is the published implementation. Two specifications:
*   stab  : lpdid, nonabsorbing(3)
*   first : lpdid, nonabsorbing(, notyet firsttreat)
* Each reports the leads, the lags and the two pooled windows.

version 18
clear all

do _common.do
stata_parity_init, module(92_lpdid_nonabsorbing)
stata_parity_open, module(92_lpdid_nonabsorbing)

import delimited "${STATA_PARITY_DATA}/92_lpdid_nonabsorbing.csv", clear case(preserve)
xtset unit time

capture program drop lpd_rows
program define lpd_rows
    args spec
    matrix R = e(results)
    matrix P = e(pooled_results)
    * Rows are pre3, pre2, pre1, post0 ... post4. pre1 is the base period
    * and carries no estimate, so it is skipped.
    local horizons "-3 -2 . 0 1 2 3 4"
    local i = 1
    foreach h of local horizons {
        if "`h'" != "." {
            local est = R[`i', 1]
            local se  = R[`i', 2]
            local lo  = R[`i', 5]
            local hi  = R[`i', 6]
            local nob = R[`i', 7]
            stata_parity_row, stat(`spec'_h`h'_att) est(`est') std(`se') ///
                cilo(`lo') cihi(`hi') nob(`nob')
        }
        local ++i
    }
    local i = 1
    foreach w in pre post {
        local est = P[`i', 1]
        local se  = P[`i', 2]
        local lo  = P[`i', 5]
        local hi  = P[`i', 6]
        local nob = P[`i', 7]
        stata_parity_row, stat(`spec'_pooled_`w') est(`est') std(`se') ///
            cilo(`lo') cihi(`hi') nob(`nob')
        local ++i
    }
end

quietly lpdid y, unit(unit) time(time) treat(d) pre_window(3) post_window(4) ///
    nonabsorbing(3) nograph
lpd_rows stab

quietly lpdid y, unit(unit) time(time) treat(d) pre_window(3) post_window(4) ///
    nonabsorbing(, notyet firsttreat) nograph
lpd_rows first

stata_parity_close, module(92_lpdid_nonabsorbing)
