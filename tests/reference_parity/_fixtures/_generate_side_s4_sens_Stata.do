* Stata 18 references for sensitivity analysis, two-step bootstrap and target
* trial weights (side_s4, family sens). SSC: sensemakr, evalue.
* Run from the repository root after _generate_side_s4_data.py.
version 18
clear all
set processors 1
set type double
set linesize 200
global FX "tests/reference_parity/_fixtures"
do "$FX/_side_s4_put.do"
global S4H s4h
file open $S4H using "$FX/side_s4_sens_Stata.csv", write replace text
file write $S4H "key,value" _n

* ---- sensemakr with a benchmark, evalue on the standardized coefficient
import delimited using $FX/misc_sens_ovb.csv, clear asdouble case(preserve)
sensemakr y d x1 x2 x3, treat(d) benchmark(x2) kd(1 2 3)
matrix s_m = e(bounds)
putm ovb.bounds s_m
foreach s in treat_coef treat_se r2yd_x rv_q rv_qa dof {
    put ovb.`s' e(`s')
}
sensemakr y d x1 x2 x3, treat(d) benchmark(x2) kd(1 2) ky(1 1) alpha(.1)
matrix s_m = e(bounds)
putm ovb10.bounds s_m
regress y d x1 x2 x3
scalar s_b = _b[d]
scalar s_se = _se[d]
summarize y
scalar s_sd = r(sd)
evalue smd `=s_b/s_sd', se(`=s_se/s_sd')
put ev.point r(eval_est)
put ev.ci r(eval_ci)
foreach k in d x2 {
    regress y d x1 x2 x3
    put ovb.r2y.`k' (_b[`k']/_se[`k'])^2/((_b[`k']/_se[`k'])^2 + e(df_r))
}
regress d x1 x2 x3
put ovb.r2d.x2 (_b[x2]/_se[x2])^2/((_b[x2]/_se[x2])^2 + e(df_r))

* ---- two-step estimators on the recorded resamples, then bstat
import delimited using $FX/side_s4_boot_counts.csv, clear asdouble case(preserve)
tempfile counts
save `counts'
import delimited using $FX/two_step_boot_data.csv, clear asdouble case(preserve)
merge 1:1 row using `counts', nogenerate assert(match)
sort row
generate one = 1
capture program drop twostep
program define twostep
    args case w
    capture drop s_h
    capture drop s_m1
    if "`case'" == "rows" {
        regress d z x [fw=`w']
        predict double s_h, xb
        regress y s_h x [fw=`w']
    }
    if "`case'" == "cluster" {
        probit s z x [fw=`w'], tolerance(0) ltolerance(0) nrtolerance(1e-10)
        predict double s_h, xb
        generate double s_m1 = normalden(s_h)/normal(s_h)
        regress y d x s_m1 [fw=`w'] if s == 1
    }
    if "`case'" == "idcluster" {
        regress d z [fw=`w']
        predict double s_h, xb
        areg y s_h [fw=`w'], absorb(g)
    }
end
foreach case in rows cluster idcluster {
    quietly twostep `case' one
    matrix s_est = e(b)
    if "`case'" == "idcluster" matrix s_est = s_est[1, 1..1]
    putm boot.`case'.est s_est
    local k = colsof(s_est)
    matrix s_R = J(80, `k', .)
    forvalues b = 1/80 {
        quietly twostep `case' `case'`b'
        matrix s_t = e(b)
        forvalues j = 1/`k' {
            matrix s_R[`b', `j'] = s_t[1, `j']
        }
    }
    putm boot.`case'.rep s_R
    preserve
    clear
    svmat double s_R, names(b)
    unab bv : b*
    bstat `bv', stat(s_est)
    matrix s_V = e(V)
    putm boot.`case'.V s_V
    estat bootstrap, percentile
    matrix s_c = e(ci_percentile)
    putm boot.`case'.ci s_c
    restore
}

* ---- target trial: weighted regression among the eligible
import delimited using $FX/tte_point.csv, clear asdouble case(preserve)
keep if age >= 45 & ldl > 110
regress Y A, vce(robust)
put tte.none.b _b[A]
put tte.none.se _se[A]*sqrt(e(df_r)/e(N))
put tte.none.hc1 _se[A]
logit A x ldl, tolerance(0) ltolerance(0) nrtolerance(1e-10)
predict double s_p, pr
summarize A
generate double w_ipw = cond(A, 1/s_p, 1/(1 - s_p))
generate double w_stab = cond(A, r(mean)/s_p, (1 - r(mean))/(1 - s_p))
foreach w in ipw stab {
    regress Y A [pw=w_`w'], vce(robust)
    put tte.`w'.b _b[A]
    put tte.`w'.se _se[A]*sqrt(e(df_r)/e(N))
    put tte.`w'.hc1 _se[A]
}
mkmat id w_ipw w_stab, matrix(s_w)
putm tte.w s_w

* ---- clones: pooled logit for deviation on the at-risk rows
foreach strat in always never {
    import delimited using $FX/ccw_panel.csv, clear asdouble case(preserve)
    sort id time
    generate C = treat != ("`strat'" == "always")
    by id: generate cum = sum(C)
    keep if cum == 0 | (cum == 1 & C == 1)
    count
    put ccw.`strat'.risk r(N)
    logit C L age, tolerance(0) ltolerance(0) nrtolerance(1e-10)
    predict double s_p, pr
    summarize C
    generate double s_1 = ln(1 - s_p)
    generate double s_0 = ln(1 - r(mean))
    by id: generate double w_un = exp(-sum(s_1))
    by id: generate double w_st = exp(sum(s_0) - sum(s_1))
    keep if C == 0
    mkmat id time w_un w_st, matrix(s_w)
    putm ccw.`strat' s_w
}
file close $S4H
