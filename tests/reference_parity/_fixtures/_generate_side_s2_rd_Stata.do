* Stata numbers for the regression-discontinuity functions whose other
* reference is R. Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s2_rd_Stata.do
* Packages: rdrobust (11.1.3), rddensity, lpdensity, rdlocrand (SSC); rdhte and rd2d
* (rdpackages.github.io); rdhonest 0.2 (github.com/tbarmstr/RDHonest-vStata).
* Reads committed csv files only; writes side_s2_rd_Stata.csv.
version 18
set processors 1
set more off
set type double
set linesize 200
global fx "tests/reference_parity/_fixtures"
run "$fx/_side_s2_put.do"
global S2H s2h
file open s2h using "$fx/side_s2_rd_Stata.csv", write replace
file write s2h "key,value" _n

* ---- rdhte / rdbwhte ----------------------------------------------------
import delimited using "$fx/rd_iv_hte.csv", clear asdouble
program define hte
    gettoken key rest : 0, parse(" ,")
    quietly rdhte y x, `rest'

    pute `key' N_h_l N_h_r
    foreach m in tau_hat tau_bc tau_se tau_t tau_pv tau_ci_lb tau_ci_ub V h {
        capture confirm matrix e(`m')
        if !_rc {
            matrix _M = e(`m')
            putm `key'.`m' _M
        }
    }
end
hte cont_h04_hc1 covs_hte(c.z) h(0.4) vce(hc1)
hte cont_h04_hc3 covs_hte(c.z) h(0.4)
hte cont_h04_hc0 covs_hte(c.z) h(0.4) vce(hc0)
hte cont_h04_hc2 covs_hte(c.z) h(0.4) vce(hc2)
hte cont_default covs_hte(c.z)
hte cont_cluster covs_hte(c.z) vce(cluster cl)
hte cont_p2_h05 covs_hte(c.z) p(2) q(3) h(0.5)
hte cont_epa_h04 covs_hte(c.z) kernel(epa) h(0.4)
hte cont_uni_h04 covs_hte(c.z) kernel(uni) h(0.4)
hte sub_default covs_hte(i.zb)
hte sub_h04 covs_hte(i.zb) h(0.4)
quietly rdbwhte y x, covs_hte(c.z)
matrix _M = e(h)
putm bwhte.cont _M
quietly rdbwhte y x, covs_hte(i.zb)
matrix _M = e(h)
putm bwhte.sub _M

* ---- rdbw2d and rdbw2d_distance -----------------------------------------
import delimited using "$fx/rd_open_bd.csv", clear asdouble
global B "-0.6 -0.18 -0.3 -0.09 0 0 0.3 0.09 0.6 0.18"
program define bw2
    gettoken key rest : 0, parse(" ,")
    if strpos(`"`rest'"', ",") == 1 gettoken comma rest : rest, parse(",")
        quietly rdbw2d y x1 x2 t, b($B) `rest'
    matrix _M = e(bws)
    putm `key' _M
end
bw2 BW_loc_default
bw2 BW_loc_certwo_rad, bwselect(certwo) kerneltype(rad)
bw2 BW_loc_nostd_sep, stdvars(off) fitmethod(separate)
rename (y yf) (y0 y)
bw2 BW_loc_fuzzy_itt, fuzzy(takeup) bwparam(itt)
rename (y0 y) (y yf)
local j 0
tokenize $B
forvalues k = 1(2)9 {
    local ++j
    local kk = `k' + 1
    gen double d`j' = sqrt((x1 - (``k''))^2 + (x2 - (``kk''))^2) * (2*t - 1)
}
program define bw2d
    gettoken key rest : 0, parse(" ,")
    quietly rdbw2d_distance y d1 d2 d3 d4 d5, `rest'
    matrix _M = e(bws)
    putm `key' _M
end
bw2d BW_dist_default b($B)
bw2d BW_dist_certwo b($B) bwselect(certwo)
bw2d BW_dist_cqt b($B) cqt(0.3) kernel(uni)

* ---- rdhonest -----------------------------------------------------------
program define hon
    syntax anything, key(string) [*]
    quietly rdhonest `anything', `options'
    pute `key' M bandwidth est se bias HLCi TCiL TCiU effObs
    * the same fit with the other two variance estimates
    quietly rdhonest `anything', `options' se_method("EHW")
    pute `key'.ehw se TCiL TCiU
    quietly rdhonest `anything', `options' j(1)
    pute `key'.j1 se TCiL TCiU
end
import delimited using "$fx/rdhonest_curved.csv", clear asdouble
hon y x, key(curved.f1) m(2) h(0.25)
hon y x, key(curved.f2) m(6) h(0.5)
hon y x, key(curved.uni) m(3) h(0.25) kernel("uni")
hon y x, key(curved.epa) m(3) h(0.25) kernel("epa")
hon y x, key(curved.mse) m(3)
hon y x, key(curved.flci) m(3) opt_criterion("FLCI")
hon y x, key(curved.oci) m(3) opt_criterion("OCI")
hon y x, key(curved.free)
import delimited using "$fx/rdhonest_lee08.csv", clear asdouble
hon y x, key(lee08.f1) m(0.02) h(5)
hon y x, key(lee08.mse) m(0.02)
hon y x, key(lee08.flci) m(0.02) opt_criterion("FLCI")
hon y x, key(lee08.free)
import delimited using "$fx/rd_open_discrete.csv", clear asdouble
hon y age, key(disc.fixed) c(18) m(0.05) h(5)
hon y age, key(disc.uni) c(18) m(0.05) h(4) kernel("uni")
hon y age, key(disc.sel) c(18)

* ---- rdrobust loops: rd_compare, rd_robustness_table, rdplacebo ---------
import delimited using "$fx/rd_closure.csv", clear asdouble
program define rdr
    gettoken key rest : 0, parse(" ,")
    quietly rdrobust `rest'
    pute `key' tau_cl tau_bc se_tau_cl se_tau_rb pv_cl pv_rb ci_l_cl ci_r_cl ///
        ci_l_rb ci_r_rb h_l h_r b_l b_r N_l N_r N_h_l N_h_r
end
rdr main y x
hon y x, key(honest)
local i 0
foreach k in tri epa uni {
    foreach s in mserd msetwo cerrd {
        foreach p in 1 2 {
            foreach r in 0 0.05 {
                local ++i
                rdr rob.`k'.`s'.`p'.`r' y x if abs(x) > `r' | `r' == 0, ///
                    kernel(`k') bwselect(`s') p(`p')
            }
        }
    }
}
rdr rob.covs y x, covs(z1 z2) vce(hc1)
rdr plc.-0.5 y x if x < 0, c(-0.5)
rdr plc.-0.25 y x if x < 0, c(-0.25)
rdr plc.0.25 y x if x >= 0, c(0.25)
rdr plc.0.5 y x if x >= 0, c(0.5)
* rd_external_validity: partial F of the score, and the overlap statistics
quietly regress y z1 z2 x if x < 0
quietly test x
putr ext.control F p
quietly regress y z1 z2 x if x >= 0
quietly test x
putr ext.treated F p
quietly rdrobust y x
scalar hh = e(h_l)
gen byte near = abs(x) <= hh
expand 2 if near, gen(loc)
foreach z in z1 z2 {
    quietly summarize `z' if loc
    scalar m1 = r(mean)
    scalar v1 = r(Var)
    scalar n1 = r(N)
    quietly summarize `z' if !loc
    put ext.`z'.local m1
    put ext.`z'.target r(mean)
    put ext.`z'.smd (m1 - r(mean)) / sqrt((v1 + r(Var)) / 2)
    quietly ksmirnov `z', by(loc) exact
    putr ext.`z'.ks D p_exact
}
put ext.n1 n1

* ---- rddensity, plot ----------------------------------------------------
program define dens
    args key v
    rddensity `v', plot nohistogram plot_n(10 10) genvars(_t) ///
        graph_opt(nodraw)
    foreach w of varlist _t* {
        forvalues i = 1/20 {
            if !missing(`w'[`i']) put `key'.`w'[`i'] `w'[`i']
        }
    }
    drop _t*
end
import delimited using "$fx/rd_iv_density.csv", clear asdouble
dens dens.x x
import delimited using "$fx/rdsenate.csv", clear asdouble
dens dens.senate margin

* ---- rdlocrand ----------------------------------------------------------
import delimited using "$fx/rd_iv_locrand.csv", clear asdouble
foreach w in 0.1 0.15 0.25 0.4 {
    quietly rdrandinf y x, wl(-`w') wr(`w') reps(4000) seed(11)
    putr sens.`w' obs_stat randpval asy_pval
}
rdsensitivity y x, wlist(0.1 0.15 0.25 0.4) tlist(0) reps(4000) seed(11) nodraw nodots
return list
matrix _M = r(results)
putm sens.grid _M
rdrbounds y x, wlist(0.15) expgamma(1.2 1.5 2) reps(4000) seed(11)
return list
foreach m in lbound ubound pvals {
    capture matrix _M = r(`m')
    if !_rc putm rb.`m' _M
}
file close s2h
