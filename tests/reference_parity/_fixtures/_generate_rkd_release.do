* The kink design under two releases of Stata rdrobust, called as a black box.
* From the repository root, after the R script of the same name wrote the data:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_rkd_release.do 11.1.1 [ado dir]
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_rkd_release.do 11.1.3 [ado dir]
* 11.1.3 (21 December 2026) comes from
*   net install rdrobust, from(https://raw.githubusercontent.com/rdpackages/rdrobust/main/stata)
* Writes rkd_release_Stata_<release>.csv.
version 18
set type double
args release plus
if "`plus'" != "" sysdir set PLUS "`plus'"
which rdrobust
local fx "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`fx'/rkd_release_Stata_`release'.csv", write replace text
file write `fh' "data,cell,h,b,conv,robust,se_conv,se_robust,pv_conv,pv_robust,ll_conv,ul_conv,ll_robust,ul_robust" _n
foreach data in small messy clean {
    local file = cond("`data'" == "small", "rkd_release_small", cond("`data'" == "messy", "rkd_default_order", "rd_iv_kink"))
    local c = cond("`data'" == "messy", 0.25, 0)
    import delimited using "`fx'/`file'.csv", clear asdouble
    if "`data'" == "messy" encode g, gen(gid)
    else gen gid = g
    foreach f in sharp fuzzy {
        foreach k in hc1 cluster {
            foreach s in auto p1 p3 h uni p4h {
                local opt = cond("`f'" == "fuzzy", "fuzzy(t)", "")
                local v = cond("`k'" == "cluster", "vce(cluster gid)", "vce(hc1)")
                local more ""
                if "`s'" == "p1" local more "p(1)"
                if "`s'" == "p3" local more "p(3)"
                if "`s'" == "h" local more "h(0.6)"
                if "`s'" == "uni" local more "kernel(uniform)"
                if "`s'" == "p4h" local more "p(4) h(0.9)"
                quietly rdrobust y x, c(`c') deriv(1) `opt' `v' `more'
                file write `fh' "`data',`f'_`k'_`s'"
                foreach r in h_l b_l tau_cl tau_bc se_tau_cl se_tau_rb pv_cl pv_rb ci_l_cl ci_r_cl ci_l_rb ci_r_rb {
                    file write `fh' "," %24.17g (e(`r'))
                }
                file write `fh' _n
            }
        }
    }
}
file close `fh'
