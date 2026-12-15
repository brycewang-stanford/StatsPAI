* Reference values for the options of sp.xtabond added for Stata's xtabond
* default (_cons), xtabond2's small / artests() and its Sargan scale.
* Data: dynpanel_abdata.csv (webuse abdata) in this folder.
* Stata 18 xtabond, SSC xtabond2 (used as a black box).
* Run in this folder: stata -b do _generate_xtabond_options_stata.do
version 18
set processors 2
clear all
mata: mata set matafavor speed, perm
import delimited using dynpanel_abdata.csv, clear case(preserve) asdouble
xtset id year
forvalues j = 1978/1984 {
    gen byte d`j' = year == `j'
}
capture file close out
file open out using xtabond_options_stata.txt, write replace

program define show
    syntax, spec(string)
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colnames `b'
    local i = 0
    foreach nm of local names {
        local ++i
        file write out "`spec' b:`nm' " %21.16e (`b'[1,`i']) _n
        file write out "`spec' se:`nm' " %21.16e (sqrt(`V'[`i',`i'])) _n
    }
    foreach s in N N_g df_r chi2 F sig2 sargan sar_df hansen ar1 ar2 ar3 arm1 arm2 arm3 zrank {
        capture local v = e(`s')
        if "`v'" != "." & "`v'" != "" {
            file write out "`spec' e:`s' " %21.16e (e(`s')) _n
        }
    }
end
program define abond
    syntax, spec(string)
    quietly estat abond, artests(3)
    tempname A
    matrix `A' = r(arm)
    forvalues j = 1/3 {
        file write out "`spec' ar:`j' " %21.16e (`A'[`j',2]) _n
    }
end

quietly {
xtabond n w k, lags(1) artests(3)
show, spec(cons_onestep)
xtabond n w k, lags(1) vce(robust) artests(3)
show, spec(cons_robust)
abond, spec(cons_robust)
xtabond n w k, lags(2) twostep vce(robust) artests(3)
show, spec(cons_twostep)
abond, spec(cons_twostep)
xtabond n w k d1978-d1984, lags(1) vce(robust) artests(3)
show, spec(cons_dummies)
abond, spec(cons_dummies)
xtabond n w, lags(1) pre(k) vce(robust) artests(3)
show, spec(cons_pre)
local base "n L.n w k, gmm(n, lag(2 .)) iv(w k) artests(3)"
xtabond2 `base' noleveleq
show, spec(x2)
xtabond2 `base' noleveleq small
show, spec(x2_small)
xtabond2 `base' noleveleq robust small
show, spec(x2_robust_small)
xtabond2 `base' noleveleq twostep robust small
show, spec(x2_twostep_small)
xtabond2 `base' noleveleq cluster(ind) small
show, spec(x2_cluster_small)
xtabond2 `base' noleveleq orthogonal
show, spec(x2_fod)
xtabond2 `base'
show, spec(x2_sys)
xtabond2 `base' small
show, spec(x2_sys_small)
xtabond2 `base' robust small
show, spec(x2_sys_robust_small)
}
file close out
