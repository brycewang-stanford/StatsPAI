* Stata reference for sp.panel_lm_test and the ML / REML two-way components.
* Run in this folder: stata-mp -b do _generate_panel_ec_stata.do
* Needs SSC / SJ xttest1 (st0143). Writes panel_ec_stata.txt.
version 18
set processors 2
clear all
import delimited using panel_ec_data.csv, clear asdouble
tempname f
file open `f' using panel_ec_stata.txt, write replace
file write `f' "stata " %9.0g (c(stata_version)) _n
foreach s in balanced unbalanced {
    preserve
    if "`s'" == "unbalanced" keep if keep == 1
    xtset id t
    quietly xtreg y x1 x2 w, re
    xttest0
    file write `f' "`s' xttest0 " %21.0g (r(lm)) _n
    quietly xtreg y x1 x2 w, re
    xttest1, unadjusted
    foreach r in rets_lm rets_alm reos_lm reos_alm sc_lm sc_alm jt_lm {
        file write `f' "`s' `r' " %21.0g (r(`r')) _n
    }
    foreach m in ml reml {
        mixed y x1 x2 w || _all: R.t || id:, `m' tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12) var
        matrix b = e(b)
        local c = colnumb(b, "lns1_1_1:_cons")
        local cn : colfullnames b
        file write `f' "`s' `m' ll " %21.0g (e(ll)) _n
        foreach v in x1 x2 w _cons {
            file write `f' "`s' `m' b_`v' " %21.0g (_b[y:`v']) _n
            file write `f' "`s' `m' se_`v' " %21.0g (_se[y:`v']) _n
        }
        file write `f' "`s' `m' s2_t " %21.0g (exp(2*_b[lns1_1_1:_cons])) _n
        file write `f' "`s' `m' s2_u " %21.0g (exp(2*_b[lns2_1_1:_cons])) _n
        file write `f' "`s' `m' s2_e " %21.0g (exp(2*_b[lnsig_e:_cons])) _n
    }
    restore
}
file close `f'
