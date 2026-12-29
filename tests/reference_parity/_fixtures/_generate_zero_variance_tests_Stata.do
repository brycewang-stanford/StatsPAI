* Joint tests on variances that are zero in exact arithmetic (dummies of the
* clusters, cohorts that are one cluster), and ivreg2's rank statistics with
* fewer clusters than instruments or two-way clusters.
* Run from this directory: stata-mp -b do _generate_zero_variance_tests_Stata.do
* Needs ivreg2, ranktest, ivreghdfe, reghdfe, eventstudyinteract.
version 18
clear all
set type double
tempname f
file open `f' using zero_variance_tests_Stata.csv, write replace
file write `f' "case,statistic,df,df_r,p" _n
capture program drop put
program put
  args f case s d r p
  file write `f' "`case'," %21.0g (`s') "," (`d') "," (`r') "," %21.0g (`p') _n
end

import delimited singular_joint_tests_wald.csv, asdouble
gen h=floor((id-1)/2)+1
forvalues k=2/4 {
  gen g`k'=g==`k'
}
qui regress y g2-g4, vce(cluster g)
qui test g2 g3 g4
put `f' test_dummies r(F) r(df) r(df_r) r(p)
qui regress y g2-g4 x1, vce(cluster g)
qui test g2 g3 g4
put `f' test_dummies_x r(F) r(df) r(df_r) r(p)
foreach w in "" "z1" "z1 z2" {
  local nm : subinstr local w " " "", all
  qui ivregress 2sls y x1 (d=g2 g3 g4 `w'), vce(cluster g)
  qui estat firststage
  mat S=r(singleresults)
  put `f' first_dummies_`nm' S[1,4] S[1,5] S[1,6] S[1,7]
}
qui ivregress 2sls y (d=g2 g3 g4), vce(cluster g)
qui estat firststage
mat S=r(singleresults)
put `f' first_dummies_only S[1,4] S[1,5] S[1,6] S[1,7]

gen z1u=1000*z1
gen hh=mod(id,8)
local zs "z1 z2 z3 z4 z5"
local rev "z5 z3 z1 z4 z2"
local unit "z1u z2 z3 z4 z5"
foreach c in "g" "h" "g t" "hh t" {
  local nm : subinstr local c " " "", all
  foreach o in zs rev unit {
    qui ivreg2 y x1 (d=``o''), cluster(`c')
    put `f' kp_wald_`nm'_`o' e(widstat) . . .
    put `f' kp_lm_`nm'_`o' e(idstat) e(iddf) . e(idp)
  }
}
foreach c in g h {
  qui ranktest (d) (z1-z5), partial(x1) cluster(`c') wald
  put `f' ranktest_`c' r(chi2) r(df) . r(p)
  qui ivreghdfe y x1 (d=z1-z5), absorb(id) cluster(`c')
  put `f' hdfe_wald_`c' e(widstat) . . .
  put `f' hdfe_lm_`c' e(idstat) e(iddf) . e(idp)
}

* two of the three states are a cohort each
import delimited singular_joint_tests_did.csv, clear asdouble
gen first=cohort if cohort>0
gen K=t-first
gen never=missing(first)
local L ""
forvalues k=7(-1)2 {
  gen F`k'=K==-`k' & !missing(K)
  local L "`L' F`k'"
}
forvalues k=0/4 {
  gen L`k'=K==`k' & !missing(K)
}
foreach s in "1,2,4" "1,2,4,5" "1,3,5" {
  local nm : subinstr local s "," "", all
  preserve
  qui keep if inlist(state,`s')
  * no event time without observations
  local J ""
  foreach v of local L {
    qui count if `v'
    if r(N)>0 local J "`J' `v'"
  }
  local P ""
  forvalues k=0/4 {
    qui count if L`k'
    if r(N)>0 local P "`P' L`k'"
  }
  qui eventstudyinteract y `J' `P', cohort(first) control_cohort(never) absorb(id t) vce(cluster state)
  mat b=e(b_iw)
  mat V=e(V_iw)
  ereturn post b V
  qui test `J'
  put `f' sunab_`nm' r(chi2) r(df) . r(p)
  restore
}
file close `f'
