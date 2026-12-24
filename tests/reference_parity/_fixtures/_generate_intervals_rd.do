* The p-values and limits Stata rdrobust 11.1.1 stores and prints, for
* test_intervals_rd_parity.py. Data: rd_weights_data.csv.
* Run from this folder: stata-mp -q -b do _generate_intervals_rd.do
version 18
clear all
set processors 1
do _intervals_dump.do
import delimited using "rd_weights_data.csv", clear asdouble
iv_open "intervals_rd_Stata.csv"
capture program drop put
program define put
    args spec opts
    local n = 0
    quietly rdrobust y x, level(95) `opts'
    local b_cl = e(tau_cl)
    local se_cl = e(se_tau_cl)
    local p_cl = e(pv_cl)
    local b_rb = e(tau_bc)
    local se_rb = e(se_tau_rb)
    local p_rb = e(pv_rb)
    foreach m in cl rb {
        local lo95`m' = e(ci_l_`m')
        local hi95`m' = e(ci_r_`m')
    }
    quietly rdrobust y x, level(90) `opts'
    foreach m in cl rb {
        local nm = cond("`m'" == "cl", "conventional", "robust")
        file write IV "`spec',`nm'"
        foreach v in `b_`m'' `se_`m'' `p_`m'' `lo95`m'' `hi95`m'' e(ci_l_`m') e(ci_r_`m') {
            file write IV "," (string(`v', "%24.17e"))
        }
        file write IV "," _n
    }
end
put nn ""
put hc1 "vce(hc1)"
put hc3 "vce(hc3)"
put cluster "vce(cr1 cl)"
put weights "weights(w)"
put p2_covs "p(2) covs(z1)"
put fuzzy "fuzzy(d)"
put kink "deriv(1) p(2)"
put manual "h(0.4)"
file close IV
