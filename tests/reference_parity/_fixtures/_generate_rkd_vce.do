* The kink design under every vce of Stata rdrobust, called as a black box.
* From the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_rkd_vce.do 11.1.3 [ado dir]
* Data and installation: _generate_rkd_release.do. Writes rkd_vce_Stata_<release>.csv.
version 18
set type double
args release plus
if "`plus'" != "" sysdir set PLUS "`plus'"
which rdrobust
local fx "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`fx'/rkd_vce_Stata_`release'.csv", write replace text
file write `fh' "data,cell,h,b,conv,robust,se_conv,se_robust,pv_conv,pv_robust,ll_conv,ul_conv,ll_robust,ul_robust" _n
foreach data in small messy clean {
    local file = cond("`data'" == "small", "rkd_release_small", cond("`data'" == "messy", "rkd_default_order", "rd_iv_kink"))
    local c = cond("`data'" == "messy", 0.25, 0)
    import delimited using "`fx'/`file'.csv", clear asdouble
    foreach f in sharp fuzzy {
        foreach v in default nn hc0 hc1 hc2 hc3 {
            foreach s in auto h {
                local opt = cond("`f'" == "fuzzy", "fuzzy(t)", "")
                local vv = cond("`v'" == "default", "", "vce(`v')")
                local more = cond("`s'" == "h", "h(0.6)", "")
                quietly rdrobust y x, c(`c') deriv(1) `opt' `vv' `more'
                file write `fh' "`data',`f'_iid_`v'_`s'"
                foreach r in h_l b_l tau_cl tau_bc se_tau_cl se_tau_rb pv_cl pv_rb ci_l_cl ci_r_cl ci_l_rb ci_r_rb {
                    file write `fh' "," %24.17g (e(`r'))
                }
                file write `fh' _n
            }
        }
    }
}
file close `fh'
