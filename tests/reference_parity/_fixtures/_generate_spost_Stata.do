* Reference values for tests/reference_parity/test_spost_parity.py
* SPost13 in Stata 18, run as a black box: fitstat 4.1.10, listcoef 5.0.0,
* mchange 4.0.0, countfit 3.2.2 (net install spost13_ado).
* Run from this folder: do _generate_spost_Stata.do
* Reads ldv_margins_counts.csv; writes spost_Stata.csv (block|row|column|value).
version 18
clear all
set more off
set linesize 250
set type double
file open out using "spost_Stata.csv", write text replace
import delimited using ldv_margins_counts.csv, asdouble clear
local opt "nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
generate double yt = max(0, .3+.8*x-.5*z+.4*f+(y-1)/2)
generate byte yb = y>0
generate byte yo = min(y,3)
generate byte ym = min(y,2)
generate double w = g+1

capture program drop putfit
program define putfit
    args tag
    quietly fitstat
    foreach s in ll ll_0 N Nparm dev_df dev lrx2 x2_df r2_mf r2_mfadj r2_ml r2_cu aic aicbyn bic bic_p {
        file write out "`tag'|fitstat|`s'|" %20.15g (r(`s')) _n
    }
end
capture program drop putmat
program define putmat
    args tag M
    local rows : rowfullnames `M'
    local cols : colnames `M'
    tempname v
    forvalues i = 1/`=rowsof(`M')' {
        forvalues j = 1/`=colsof(`M')' {
            scalar `v' = `M'[`i',`j']
            file write out "`tag'|`i'|`j'|" %20.15g (`v') _n
        }
    }
end

* ------------------------------------------------------------- fitstat
quietly zip y x i.f, inflate(z x) `opt'
putfit zip
quietly zinb y x i.f, inflate(z x) `opt'
putfit zinb
quietly tobit yt x z i.f, ll(0) `opt'
putfit tobit
quietly tnbreg y x i.f if y>0, ll(0) `opt'
putfit tnbreg
quietly tpoisson y x i.f if y>0, ll(0) `opt'
putfit tpoisson

* ------------------------------------------------------------ listcoef
capture program drop lc
program define lc
    args tag what
    quietly listcoef, `what'
    matrix T = r(table)
    putmat `tag'_`what' T
end
quietly logit yb x z i.f, `opt'
foreach k in factor percent std {
    lc lc_logit `k'
}
quietly logit yb x z i.f [pw=w], `opt'
lc lc_wlogit factor
quietly probit yb x z i.f, `opt'
lc lc_probit std
quietly ologit yo x z i.f, `opt'
lc lc_ologit factor
lc lc_ologit std
quietly regress yt x z i.f
lc lc_regress std
quietly tobit yt x z i.f, ll(0) `opt'
lc lc_tobit std
quietly nbreg y x z i.f, `opt'
lc lc_nbreg factor
quietly mlogit ym x z i.f, base(0) `opt'
lc lc_mlogit factor
quietly zinb y x i.f, inflate(z x) `opt'
quietly listcoef
matrix T = r(table)
matrix T2 = r(table2)
putmat lc_zinb_count T
putmat lc_zinb_binary T2

* ------------------------------------------------------------- mchange
capture program drop mc
program define mc
    gettoken tag 0 : 0
    quietly mchange `0'
    matrix T = r(table)
    putmat `tag' T
end
quietly logit yb x z i.f, `opt'
mc mc_logit , amount(all) stats(all) centered
mc mc_logit_means , atmeans stats(all)
mc mc_logit_trim , amount(range) trim(10) stats(all) at(z=1)
quietly zinb y x i.f, inflate(z x) `opt'
mc mc_zinb , stats(all)
mc mc_zinb_pr x f, pr(0 2) stats(all)
quietly ologit yo x z i.f, `opt'
mc mc_ologit , stats(all)
quietly poisson y x i.g, `opt'
mc mc_poisson , stats(all)

* ------------------------------------------------------------ countfit
quietly countfit y x f, inflate(z x) nograph maxcount(9) stub(c) replace
foreach m in PRM NBRM ZIP ZINB {
    forvalues i = 1/10 {
        foreach v in obeq preq dif pearson {
            file write out "countfit|`m'`=`i'-1'|`v'|" %20.15g (c`m'`v'[`i']) _n
        }
    }
}
file close out
