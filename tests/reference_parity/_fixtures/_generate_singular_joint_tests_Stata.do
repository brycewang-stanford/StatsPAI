* Joint tests whose covariance is singular: fewer clusters than restrictions.
* Run from this directory: stata-mp -b do _generate_singular_joint_tests_Stata.do
* Needs boottest, ivreg2, ranktest, mlogtest (spost13_ado), did_imputation, reghdfe, xtoverid.
version 18
clear all
set type double
tempname f
file open `f' using singular_joint_tests_Stata.csv, write replace
file write `f' "case,statistic,df,df_r,p" _n
capture program drop put
program put
  args f case s d r p
  file write `f' "`case'," %21.0g (`s') "," (`d') "," (`r') "," %21.0g (`p') _n
end

import delimited singular_joint_tests_wald.csv, asdouble
gen h=floor((id-1)/2)+1
xtset id t
foreach c in g h {
  * headers Stata leaves blank when the slopes cannot all be tested
  qui regress y x1-x5, vce(cluster `c')
  put `f' regress_`c' e(F) e(df_m) e(df_r) Ftail(5,e(df_r),e(F))
  qui slogit ym x1-x5, vce(cluster `c') baseoutcome(1)
  put `f' slogit_`c' e(chi2) e(df_m) . e(p)
  qui hetprobit yb x1-x5, het(x1 x2) vce(cluster `c') tol(1e-12) ltol(1e-13) nrtol(1e-12)
  put `f' hetprobit_`c' e(chi2) e(df_m) . e(p)
  put `f' hetprobit_het_`c' e(chi2_c) e(df_m_c) . e(p_c)
  qui hetregress y x1-x5, het(x1-x5) vce(cluster `c') tol(1e-12) ltol(1e-13) nrtol(1e-12)
  * with 12 clusters and 12 parameters the header is blank too, but the five
  * coefficients of the mean can be tested
  if "`c'"=="g" put `f' hetregress_`c' e(chi2) 5 . e(p)
  else {
    qui test [y]x1 [y]x2 [y]x3 [y]x4 [y]x5
    put `f' hetregress_`c' r(chi2) r(df) . r(p)
  }
  put `f' hetregress_het_`c' e(chi2_c) e(df_m_c) . e(p_c)
  * tests that drop
  qui ivregress 2sls y x1-x4 (d=z1-z5), vce(cluster `c')
  qui estat firststage
  mat S=r(singleresults)
  put `f' ivreg_first_`c' S[1,4] S[1,5] S[1,6] S[1,7]
  qui ivregress 2sls y x1 (d d2=z1-z5), vce(cluster `c')
  qui estat firststage
  mat S=r(multiresults)
  qui regress d x1 z1-z5, vce(cluster `c')
  qui test z1 z2 z3 z4 z5
  put `f' ivreg_first_d_`c' r(F) r(df) r(df_r) r(p)
  qui regress d2 x1 z1-z5, vce(cluster `c')
  qui test z1 z2 z3 z4 z5
  put `f' ivreg_first_d2_`c' r(F) r(df) r(df_r) r(p)
  qui regress y x1-x5, vce(cluster `c')
  qui test x1 x2 x3 x4
  put `f' cnsreg_test_`c' r(F)*r(df) r(df) . chi2tail(r(df),r(F)*r(df))
  constraint 1 x1=x2
  qui cnsreg y x1-x5, c(1) vce(cluster `c')
  put `f' cnsreg_model_`c' e(F) e(df_m) . .
  qui ivprobit yb x1-x4 (d=z1-z2), vce(cluster `c') nrtol(1e-10) tol(1e-10)
  put `f' ivprobit_`c' e(chi2) e(df_m) . e(p)
  qui ivtobit yt x1-x4 (d=z1-z2), ll(0) vce(cluster `c') nrtol(1e-10) tol(1e-10)
  put `f' ivtobit_`c' e(chi2) e(df_m) . e(p)
  qui intreg ylo yhi x1-x5, vce(cluster `c') het(x1 x2) nrtol(1e-10) tol(1e-10)
  qui test [model]x1 [model]x2 [model]x3 [model]x4 [model]x5
  put `f' intreg_het_`c' r(chi2) r(df) . r(p)
  qui stset dur, failure(ev)
  qui stcox x1-x5, vce(cluster `c') nolog
  qui test x1 x2 x3 x4 x5
  put `f' cox_`c' r(chi2) r(df) . r(p)
  qui xthtaylor y x1-x4 d w1, endog(d) vce(cluster `c')
  * with twelve clusters the header differs from the test of the same terms
  qui test x1 x2 x3 x4 d w1
  put `f' xthtaylor_`c' r(chi2) r(df) . r(p)
  foreach m in fe re fd {
    qui xtivreg y x1-x4 (d=z1-z5), `m' vce(cluster `c')
    if "`m'"=="fd" qui test D1.x1 D1.x2 D1.x3 D1.x4 D1.d
    else qui test x1 x2 x3 x4 d
    put `f' xtivreg_`m'_`c' r(chi2) r(df) . r(p)
  }
  preserve
  forvalues j=1/5 {
    bysort id (t): egen m`j'=mean(x`j')
  }
  sort id t
  qui xtreg y x1-x5 m1-m5, re vce(cluster `c')
  qui test m1 m2 m3 m4 m5
  put `f' mundlak_`c' r(chi2) r(df) . r(p)
  restore
  qui xtreg y x1-x5, re vce(cluster `c')
  qui xtoverid
  put `f' xtoverid_`c' r(j) r(jdf) . r(jp)
  * tech(bfgs) gets closest to the maximum: other rules stop 2e-5 from it
  qui mixed y x1-x5 || id:, ml vce(cluster `c') tech(bfgs) nrtol(1e-10) ltol(1e-13)
  qui test x1 x2 x3 x4 x5
  put `f' mixed_`c' r(chi2) r(df) . r(p)
  forvalues b=1/3 {
    qui mlogit ym x1-x5, base(`b') vce(cluster `c')
    qui test x1 x2 x3 x4 x5
    put `f' mlogit_all_b`b'_`c' r(chi2) r(df) . r(p)
    qui test x1 x2 x3
    put `f' mlogit_a_b`b'_`c' r(chi2) r(df) . r(p)
  }
  qui mlogit ym x1-x5, base(1) vce(cluster `c')
  foreach k in 2 3 {
    qui test [`k']x1 [`k']x2 [`k']x3 [`k']x4 [`k']x5
    put `f' mlogit_combine_1`k'_`c' r(chi2) r(df) . r(p)
  }
  qui test [2=3]
  put `f' mlogit_combine_23_`c' r(chi2) r(df) . r(p)
  forvalues k=1/3 {
    local b = cond(`k'==1,2,1)
    local o = cond(`k'==3,2,3)
    qui mlogit ym x1-x5, base(`b') tol(1e-12) nrtol(1e-12)
    est store full
    qui mlogit ym x1-x5 if ym!=`k', base(`b') tol(1e-12) nrtol(1e-12)
    est store r`k'
    qui suest full r`k', cluster(`c')
    qui test [full_`o'=r`k'_`o'], cons
    put `f' mlogit_iia_`k'_`c' r(chi2) r(df) . r(p)
  }
  qui regress y x1-x5
  est store a
  qui regress yt x1-x5
  est store b
  qui suest a b, cluster(`c')
  qui test [a_mean=b_mean]
  put `f' suest_`c' r(chi2) r(df) . r(p)
  * ivreg2 leaves the Wald forms missing and keeps the LM form
  qui ivreg2 y x1 (d d2=z1-z5), cluster(`c') ffirst
  put `f' ivreg2_ar_`c' e(arf) e(arfdf1) e(arfdf2) e(arfp)
  put `f' ivreg2_j_`c' e(j) e(jdf) . e(jp)
  put `f' ivreg2_rklm_`c' e(idstat) e(iddf) . e(idp)
  mat M=e(first)
  foreach r in F df df_r pvalue SWF SWFdf1 SWFdf2 SWFp {
    local at = rownumb(M,"`r'")
    scalar z`r' = M[`at',1]
  }
  put `f' ivreg2_first_d_`c' zF zdf zdf_r zpvalue
  put `f' ivreg2_swf_d_`c' zSWF zSWFdf1 zSWFdf2 zSWFp
  qui ivreg2 y x1 (d=z1-z5), cluster(`c') redundant(z2 z3 z4 z5)
  put `f' ivreg2_redundant_`c' e(redstat) e(reddf) . e(redp)
  qui ivreg2 y x1 (d=z1-z5), cluster(`c') orthog(z4 z5)
  if "`c'"=="g" put `f' ivreg2_orthog_`c' e(cstat) 2 . e(cstatp)
  else put `f' ivreg2_orthog_`c' e(cstat) e(cstatdf) . e(cstatp)
  * gmm weights as many moments as the rank allows; the estimates move with it
  qui gmm (y-{b0}-{b1}*x1-{b2}*d), instruments(x1 z1-z5) vce(cluster `c') wmatrix(cluster `c')
  put `f' gmm_b_`c' _b[/b2] . . .
  put `f' gmm_se_`c' _se[/b2] . . .
  qui estat overid
  put `f' gmm_j_`c' r(J) r(J_df) . r(J_p)
  qui ivpoisson gmm yc x1 (d=z1-z5), add vce(cluster `c') conv_ptol(1e-14) conv_vtol(1e-14)
  put `f' ivpoisson_b_`c' _b[d] . . .
  put `f' ivpoisson_se_`c' _se[d] . . .
  qui estat overid
  put `f' ivpoisson_j_`c' r(J) r(J_df) . r(J_p)
}

* four clusters give all 16 sign flips, so the bootstrap has no randomness
qui regress y x1-x5, vce(cluster g)
qui boottest x1 x2 x3 x4 x5, nograph reps(999)
put `f' boottest_g r(F) r(df) r(df_r) r(p)

import delimited singular_joint_tests_did.csv, clear asdouble
gen first=cohort if cohort>0
gen cl2=1+(state>3)
gen cl3=min(state,3)
foreach c in state id {
  did_imputation y id t first, horizons(0/2) pretrends(5) cluster(`c') tol(1e-12)
  put `f' bjs5_`c' e(pre_F) . e(pre_df) e(pre_p)
}
foreach c in cl2 cl3 {
  did_imputation y id t first, horizons(0/2) pretrends(4) cluster(`c') tol(1e-12)
  put `f' bjs4_`c' e(pre_F) . e(pre_df) e(pre_p)
}
gen K=t-first
forvalues k=2/7 {
  gen F`k'=cond(`k'==7,K<=-7,K==-`k') & !missing(K)
}
forvalues k=0/3 {
  gen L`k'=cond(`k'==3,K>=3,K==`k') & !missing(K)
}
foreach c in state cl3 id {
  qui reghdfe y F7 F6 F5 F4 F3 F2 L0 L1 L2 L3, absorb(id t) cluster(`c') tol(1e-12)
  qui test F7 F6 F5 F4 F3 F2
  put `f' event_study_`c' r(F) r(df) r(df_r) r(p)
}
gen D1=state<=2 & t>=6
qui xtset id t
qui xtdidregress (y) (D1) if state<=4, group(state) time(t)
qui estat granger
put `f' granger_state r(F) r(df) r(df_r) r(p)
file close `f'
