* References for tests/reference_parity/test_count_models_b7_parity.py and
* test_glm_gee_b7_parity.py.  Stata 18 MP.
*     do _generate_b7_count_models_Stata.do <folder with the user-written ados>
* User-written commands (all run as they come):
*   nbregp, gpoisson, zigp            net install st0279_2 (SJ 18-1), zigp (jhardin)
*   nbregf, nbregw, zinbregf, zinbregw   net install st0351_1 (SJ 18-1)
*   heapr, heapcr                     net install st0388 (SJ 15-2)
*   bivcnto                           net install st0433 (SJ 16-2)
*   pigreg                            net from http://www.stata.com/users/jhardin
*   qcount, cnbreg                    SSC
*   mybipoisson   Gould, Pitblado and Poi, Maximum Likelihood Estimation with
*                 Stata, 5th ed. (with its Mata library)
* Reads b7_count_data.csv and b7_gee_data.csv; writes
* b7_count_models_stata.csv with the columns case, name, b, se.
version 18
clear all
set more off
set processors 2
set type double
args ados
if "`ados'" != "" adopath ++ "`ados'"
mata: mata mlib index
tempname h
file open `h' using b7_count_models_stata.csv, write replace
file write `h' "case,name,b,se" _n

program wr
    * every coefficient with its standard error, then ll and the scalars named
    args h case
    macro shift 2
    tempname b V
    mat `b' = e(b)
    mat `V' = e(V)
    local nm : colfullnames `b'
    forvalues j = 1/`=colsof(`b')' {
        local a : word `j' of `nm'
        file write `h' "`case',`a'," %20.15g (`b'[1,`j']) "," %20.15g (sqrt(`V'[`j',`j'])) _n
    }
    foreach s in ll `*' {
        file write `h' "`case',`s'," %20.15g (e(`s')) "," _n
    }
end

local o nolog tolerance(1e-10) ltolerance(1e-14) nrtolerance(1e-10) iter(200)
import delimited using b7_count_data.csv, clear asdouble
gen fw = 1 + mod(_n, 3)
gen byte d = y > 1
gen double c = (y + .5)*(1 + .3*z1)
gen m = y + 3
gen long t = _n
tempfile full
save `full'

* --- count regression ---------------------------------------------------
gpoisson y x1 x2, `o'
wr `h' gpoisson chi2 chi2_c
gpoisson y x1 x2, `o' exposure(expo) vce(robust)
wr `h' gpoisson_expo_robust
nbregp y x1 x2, `o'
wr `h' nbregp chi2
nbregf yf x1 x2, `o'
wr `h' nbregf
nbregw yw x1 x2, `o'
wr `h' nbregw
pigreg y x1 x2, `o'
wr `h' pigreg
gnbreg yg x1 x2, lnalpha(z1) `o'
wr `h' gnbreg chi2 ll_0
gnbreg yg x1 x2, lnalpha(z1) `o' vce(robust)
wr `h' gnbreg_robust
gnbreg yg x1 x2, lnalpha(z1) `o' vce(cluster id)
wr `h' gnbreg_cluster
gnbreg yg x1 x2 [fw=fw], lnalpha(z1) `o' exposure(expo)
wr `h' gnbreg_fw_expo N
gnbreg yg x1 x2 [pw=fw], lnalpha(z1) `o'
wr `h' gnbreg_pw
cpoisson y x1 x2, ul(5) `o'
wr `h' cpoisson_ul N_rc
cpoisson y x1 x2, ll(1) `o'
wr `h' cpoisson_ll N_lc
* y <= 0 and y >= 6 censored: written out, see the module notes on cpoisson
mlexp (cond(y <= 0, -exp({xb: x1 x2 _cons}), cond(y >= 6, ///
    ln(poissontail(exp({xb:}), 6)), ln(poissonp(exp({xb:}), y))))), nolog
wr `h' censored_both
zigp yz x1 x2, inflate(z1) `o'
wr `h' zigp
zignbreg yz x1 x2, inflate(z1) lnalpha(x1) `o'
wr `h' zignbreg
zinbregp yz x1 x2, inflate(z1) `o'
wr `h' zinbregp
zinbregf yzf x1 x2, inflate(z1) `o'
wr `h' zinbregf
zinbregw yzw x1 x2, inflate(z1) `o'
wr `h' zinbregw
heapr yh x1 x2, heap(5) hvars(z1) `o'
wr `h' heapr
heapr yh x1 x2, heap(5) nbreg `o'
wr `h' heapr_nb
heapr yh x1 x2, heap(5) gpoisson `o'
wr `h' heapr_gp
heapcr yh x1 x2, heap(5) width(2) uniform `o'
wr `h' heapcr_uniform
heapcr yh x1 x2, heap(5) uniform nbreg `o'
wr `h' heapcr_uniform_nb
* zero truncation and the dispersion(constant) model
keep if y > 0
tpoisson y x1 x2, `o'
wr `h' tpoisson
tnbreg y x1 x2, `o'
wr `h' tnbreg_mean
tnbreg y x1 x2, dispersion(constant) `o'
wr `h' tnbreg_constant chi2_c
margins, dydx(*) post
wr `h' tnbreg_constant_dydx
tnbreg y x1 x2, dispersion(constant) `o'
margins, dydx(x1 x2) predict(cm) post
wr `h' tnbreg_constant_dydx_cm
tnbreg y x1 x2, dispersion(constant) `o'
margins, dydx(x1) predict(cpr(1,3)) post
wr `h' tnbreg_constant_dydx_cpr
tnbreg y x1 x2, dispersion(constant) `o' vce(cluster id)
wr `h' tnbreg_constant_cluster
keep if y > 1
gen one = 1
tnbreg y x1 x2, dispersion(constant) ll(one) `o'
wr `h' tnbreg_constant_ll1

* --- quantile of a count ------------------------------------------------
foreach q in 25 50 75 90 {
    use `full', clear
    qcount y x1 x2, q(.`q') rep(3000)
    mat b = e(b)
    mat V = e(V)
    local j 0
    foreach v in x1 x2 _cons {
        local ++j
        file write `h' "qcount_`q',`v'," %20.15g (b[1,`j']) "," %20.15g (sqrt(V[`j',`j'])) _n
    }
}

* --- bivariate counts ---------------------------------------------------
use `full', clear
local i 0
foreach s in "pfamoye" "famoye" "gfamoye" "molkin" ///
    "copula(normal) dist1(poisson) dist2(poisson)" ///
    "copula(frank) dist1(poisson) dist2(nbinomial)" ///
    "copula(kimeldorf) dist1(poisson) dist2(gpoisson)" {
    local ++i
    * at the default ml tolerance the fits stop 3e-4 of a standard error away
    if `i' == 2 bivcnto b1 b2 x1 x2, `s' nolog iterate(200)
    else bivcnto b1 b2 x1 x2, `s' `o'
    wr `h' bivcnto`i'
}
bivcnto y yg x1 x2, famoye `o'
wr `h' bivcnto8
mybipoisson (b1 x1 x2) (b2 x1), `o'
wr `h' mybipoisson

* --- glm ----------------------------------------------------------------
tsset t
local g nolog tol(1e-12) ltol(1e-14) nrtol(1e-12)
foreach k in nwest gallant anderson {
    glm y x1 x2, family(poisson) vce(hac `k' 4) `g'
    wr `h' hac_poisson_`k'
    glm c x1 x2, family(gamma) link(log) vce(hac `k' 4) `g'
    wr `h' hac_gamma_`k'
}
constraint 1 x1 = 0.4
constraint 2 x1 + x2 = 0.2
glm y x1 x2 z1, family(poisson) constraints(1) `g'
wr `h' cns_one deviance df
glm y x1 x2 z1, family(poisson) constraints(2) `g'
wr `h' cns_sum deviance df
glm y x1 x2 z1, family(poisson) constraints(2) vce(robust) `g'
wr `h' cns_sum_robust
glm y x1 x2 z1, family(poisson) constraints(2) vce(cluster id) `g'
wr `h' cns_sum_cluster
glm c x1 x2 z1, family(gamma) link(log) constraints(1 2) `g'
wr `h' cns_gamma deviance phi
cnbreg y x1 x2, `o'
wr `h' nb_canonical
nbreg y x1 x2, `o'
local a = e(alpha)
glm y x1 x2, family(nbinomial `a') link(nbinomial) `g'
wr `h' nb_canonical_fixed deviance
file write `h' "nb_canonical_fixed,alpha," %20.15g (`a') "," _n
* influence: first 20 rows
local i 0
foreach s in "glm c x1 x2 [aw=fw], family(gaussian)" ///
    "glm y x1 x2, family(binomial m)" ///
    "glm y x1 x2, family(poisson)" ///
    "glm c x1 x2, family(gamma) link(log)" {
    local ++i
    `s' nolog ltol(1e-13)
    foreach v in hat cooksd {
        predict double _`v', `v'
    }
    foreach r in pearson deviance {
        predict double _`r', `r'
        predict double _`r'_standardized, `r' standardized
        predict double _`r'_studentized, `r' studentized
        predict double _`r'_modified, `r' modified
    }
    foreach v of varlist _hat-_deviance_modified {
        forvalues r = 1/20 {
            file write `h' "infl`i'`v',`r'," %20.15g (`v'[`r']) "," _n
        }
    }
    drop _hat-_deviance_modified
}
* estat gof
poisson y x1 x2, `o'
estat gof
foreach s in chi2_d chi2_p df {
    file write `h' "gof,`s'," %20.15g (r(`s')) "," _n
}
poisson y x1 x2 [fw=fw], exposure(expo) `o'
estat gof
foreach s in chi2_d chi2_p df {
    file write `h' "gof_fw,`s'," %20.15g (r(`s')) "," _n
}

* --- gee ----------------------------------------------------------------
import delimited using b7_gee_data.csv, clear asdouble
xtset id t
local g nolog tol(1e-10) iterate(500)
program wrg
    args h case
    wr `h' `case' phi N
    cap mat R = e(R)
    if _rc == 0 {
        forvalues j = 2/`=colsof(R)' {
            file write `h' "`case',r`=`j'-1'," %20.15g (R[1,`j']) "," _n
        }
    }
end
foreach s in all bal {
    local c = cond("`s'" == "all", "", "if bal==1")
    foreach k in 1 2 3 {
        xtgee yc x1 x2 `c', corr(ar `k') `g'
        wrg `h' gee_`s'_ar`k'
    }
    xtgee yc x1 x2 `c', corr(ar 2) `g' vce(robust)
    wrg `h' gee_`s'_ar2_robust
    xtgee yc x1 x2 `c', corr(ar 2) `g' nmp
    wrg `h' gee_`s'_ar2_nmp
    xtgee yn x1 x2 `c', corr(ar 2) `g' family(poisson) exposure(expo)
    wrg `h' gee_`s'_ar2_poisson
    xtgee yn x1 x2 `c', corr(ind) `g' family(nbinomial .6) link(log)
    wrg `h' gee_`s'_nb_ind
    xtgee yn x1 x2 `c', corr(exch) `g' family(nbinomial 1) link(log)
    wrg `h' gee_`s'_nb1_exch
    xtgee yn x1 x2 `c', corr(ar 2) `g' family(nbinomial 1) link(log)
    wrg `h' gee_`s'_nb1_ar2
}
file close `h'
