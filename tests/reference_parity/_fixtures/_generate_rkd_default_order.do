* The kink design with the order left to rdrobust (p = deriv + 1 = 2), and with p = 1.
* From the repository root, after the R script of the same name wrote the data:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_rkd_default_order.do
* Writes rkd_default_order_Stata.csv. rdrobust (Stata) as installed by its authors.
version 18
set type double
local fx "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`fx'/rkd_default_order_Stata.csv", write replace text
file write `fh' "data,cell,p,q,h,b,conv,robust,se_conv,se_robust,pv_conv,pv_robust,ll_conv,ul_conv,ll_robust,ul_robust" _n
foreach data in messy clean {
    if "`data'" == "messy" {
        import delimited using "`fx'/rkd_default_order.csv", clear asdouble
        encode g, gen(gid)
        local c 0.25
    }
    else {
        import delimited using "`fx'/rd_iv_kink.csv", clear asdouble
        gen gid = g
        local c 0
    }
    foreach f in sharp fuzzy {
        foreach k in hc1 cluster {
            foreach s in auto p1 h epa uni p3 {
                local opt = cond("`f'" == "fuzzy", "fuzzy(t)", "")
                local v = cond("`k'" == "cluster", "vce(cluster gid)", "vce(hc1)")
                local more ""
                if "`s'" == "p1" local more "p(1)"
                if "`s'" == "p3" local more "p(3)"
                if "`s'" == "h" local more "h(0.6)"
                if "`s'" == "epa" local more "kernel(epanechnikov)"
                if "`s'" == "uni" local more "kernel(uniform)"
                quietly rdrobust y x, c(`c') deriv(1) `opt' `v' `more'
                file write `fh' "`data',`f'_`k'_`s'," (e(p)) "," (e(q))
                foreach r in h_l b_l tau_cl tau_bc se_tau_cl se_tau_rb pv_cl pv_rb ci_l_cl ci_r_cl ci_l_rb ci_r_rb {
                    file write `fh' "," %23.16e (e(`r'))
                }
                file write `fh' _n
            }
        }
    }
}
file close `fh'
which rdrobust
