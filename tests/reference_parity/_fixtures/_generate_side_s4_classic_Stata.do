* Stata 18 reference numbers for functions whose other reference is R:
* p-value adjustment (qqvalue, SSC), difference in means and lm_lin (regress),
* Jarque-Bera (summarize; jb6, SSC), Huber location (robstat, SSC), bootstrap
* intervals (bstat on the replicates boot::boot drew).
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s4_classic_Stata.do
version 18
set processors 1
clear all
set type double
local fx "tests/reference_parity/_fixtures"
do "`fx'/_side_s4_put.do"
global S4H s4h
file open $S4H using "`fx'/side_s4_classic_Stata.csv", write replace text
file write $S4H "key,value" _n

* ------------------------------------------------- p-value adjustment
import delimited "`fx'/side_s4_pvalues.csv", clear asdouble
foreach m in bonferroni holm simes {
    qqvalue p, method(`m') qvalue(q_`m')
    forvalues i = 1/`=_N' {
        put `m'[`i'] q_`m'[`i']
    }
}
* --------------------------------------------- difference in means
import delimited "`fx'/inference_dec20.csv", clear asdouble
capture program drop row
program define row   // key coefficient level: b se df p ci
    args key c level
    tempname b se df t
    scalar `b' = _b[`c']
    scalar `se' = _se[`c']
    scalar `df' = e(df_r)
    capture confirm matrix e(df)
    scalar `t' = invttail(`df', (1 - `level'/100)/2)
    put `key'.b `b'
    put `key'.se `se'
    put `key'.df `df'
    put `key'.p 2*ttail(`df', abs(`b'/`se'))
    put `key'.lo `b' - `t'*`se'
    put `key'.hi `b' + `t'*`se'
end
regress y i.d, vce(hc2)
put dim.simple.b _b[1.d]
put dim.simple.se _se[1.d]
foreach lv in 95 90 {
    ttest y, by(d) unequal level(`lv')
    put dim.ttest`lv'.b r(mu_2) - r(mu_1)
    put dim.ttest`lv'.se r(se)
    put dim.ttest`lv'.df r(df_t)
    put dim.ttest`lv'.p r(p)
    put dim.ttest`lv'.lo (r(mu_2) - r(mu_1)) - invttail(r(df_t), (1-`lv'/100)/2)*r(se)
    put dim.ttest`lv'.hi (r(mu_2) - r(mu_1)) + invttail(r(df_t), (1-`lv'/100)/2)*r(se)
}
regress y i.dc, vce(hc2 g, dfadjust)
matrix T = r(table)
matrix T = T[1..6, 2]
putm dim.cl T
* blocked: size-weighted block differences, block variances from ttest
quietly count
local N = r(N)
scalar s_est = 0
scalar s_va = 0
levelsof blk, local(B)
foreach k of local B {
    quietly ttest y if blk == `k', by(db) unequal
    scalar s_w = (r(N_1) + r(N_2)) / `N'
    scalar s_est = s_est + s_w * (r(mu_2) - r(mu_1))
    scalar s_va = s_va + s_w^2 * r(se)^2
}
local nb : word count `B'
put dim.blk.b s_est
put dim.blk.se sqrt(s_va)
put dim.blk.df `N' - 2 * `nb'
put dim.blk.p 2 * ttail(`N' - 2 * `nb', abs(s_est / sqrt(s_va)))
put dim.blk.lo s_est - invttail(`N' - 2 * `nb', .025) * sqrt(s_va)
put dim.blk.hi s_est + invttail(`N' - 2 * `nb', .025) * sqrt(s_va)
* ------------------------------------------------------- Jarque-Bera
summarize y, detail
put jb.skew r(skewness)
put jb.kurt r(kurtosis)
scalar s_jb = r(N)/6 * (r(skewness)^2 + (r(kurtosis) - 3)^2/4)
put jb.stat s_jb
put jb.p chi2tail(2, s_jb)
jb6 y
return list
* ----------------------------------------------------- Huber location
foreach v in y y2 {
    robstat `v', statistics(huber95 mad)
    matrix b = e(b)
    put huber.`v'.mu b[1,1]
    put huber.`v'.mad b[1,2]
}
ereturn list
* -------------------------------------------------- bootstrap intervals
keep in 1/80
quietly correlate y x
scalar t0 = r(rho)
matrix J = J(80, 1, .)
forvalues i = 1/80 {
    quietly correlate y x if _n != `i'
    matrix J[`i', 1] = r(rho)
}
mata: jj = st_matrix("J"); dd = mean(jj) :- jj
mata: st_numscalar("acc", sum(dd:^3) / (6 * sum(dd:^2)^1.5))
import delimited "`fx'/side_s4_boot_reps.csv", clear asdouble
matrix t0 = scalar(t0)
matrix ac = scalar(acc)
bstat rho, stat(t0) accel(ac) n(80)
put boot.b _b[rho]
put boot.se _se[rho]
matrix z = e(z0)
put boot.z0 z[1,1]
put boot.acc acc
foreach c in normal percentile bc bca {
    matrix c = e(ci_`c')
    put boot.`c'.lo c[1,1]
    put boot.`c'.hi c[2,1]
}
matrix bi = e(bias)
put boot.bias bi[1,1]
* -------------------------------------------------------------- lm_lin
import delimited "`fx'/lm_lin.csv", clear asdouble
encode g, generate(gg)
tabulate gg, generate(gd)
foreach v in x1 x2 gd2 gd3 gd4 {
    capture confirm variable `v'
    if !_rc {
        summarize `v', meanonly
        generate double c_`v' = `v' - r(mean)
        local C `C' c.c_`v'
    }
}
foreach v in "ols" "robust" "hc2" "hc3" {
    regress y i.d##(`C'), vce(`v')
    row lin.`v' 1.d 95
}
regress y i.dc##(`C'), vce(cluster cl)
row lin.cl 1.dc 95
regress y i.dc##(`C'), vce(hc2 cl, dfadjust)
matrix T = r(table)
local j = colnumb(T, "1.dc")
matrix T = T[1..6, `j']
putm lin.cr2 T
file close $S4H
