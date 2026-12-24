* What separates Stata lpdid 1.0.2 (Busch & Girardi, SSC S459273) `rw` from the
* closed form, read off its own output.
*  weight : the contemporaneous estimate for an outcome that moves by one for the
*           units entering in period s, so the estimate IS the weight lpdid gives s.
*  plain  : lpdid ... rw
*  ra     : lpdid ... rw controls(tt), tt a function of the period only. The period
*           effects absorb it, so the regression-adjustment route estimates the
*           same number as `plain' without going through the weights.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_lp_did_reweight_probe_Stata.do
version 18
clear all
set processors 1
set type double

import delimited using "tests/reference_parity/_fixtures/lp_did_nonabsorbing_panel.csv", clear asdouble
xtset unit time
gen byte dd = D.d
gen double tt = time^2 / 100
local base "unit(unit) time(time) treat(d) nonabsorbing(4) nograph rw"
tempname fh
file open `fh' using "tests/reference_parity/_fixtures/lp_did_reweight_probe_Stata.csv", write replace
file write `fh' "kind,key,estimate,se" _n
forvalues s = 6/29 {
    gen double inc = (dd == 1 & time == `s')
    bysort unit (time): gen double z = sum(inc)
    xtset unit time
    quietly lpdid z, `base' pre_window(2) post_window(1)
    matrix R = e(results)
    file write `fh' "weight,`s'," %24.16e (R[rownumb(R, "tau0"), 1]) "," %24.16e (R[rownumb(R, "tau0"), 2]) _n
    drop inc z
}
foreach kind in plain ra {
    if "`kind'" == "plain" quietly lpdid y, `base' pre_window(4) post_window(6)
    else quietly lpdid y, `base' pre_window(4) post_window(6) controls(tt)
    matrix R = e(results)
    forvalues h = 0/6 {
        file write `fh' "`kind',`h'," %24.16e (R[rownumb(R, "tau`h'"), 1]) "," %24.16e (R[rownumb(R, "tau`h'"), 2]) _n
    }
    forvalues h = 2/4 {
        file write `fh' "`kind',-`h'," %24.16e (R[rownumb(R, "pre`h'"), 1]) "," %24.16e (R[rownumb(R, "pre`h'"), 2]) _n
    }
}
file close `fh'
