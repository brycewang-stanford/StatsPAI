* Stata's test when there are fewer clusters than restrictions.
* Run from this directory: stata-mp -b do _generate_few_cluster_test_Stata.do
version 18
clear all
set type double
import delimited few_cluster_test_panel.csv, asdouble
xtset id t
tempname f
file open `f' using few_cluster_test_Stata.csv, write replace
file write `f' "model,clusters,hypothesis,statistic,df,df_r,p,dropped" _n
foreach G in 2 3 4 5 8 {
  foreach m in regress xtreg {
    if "`m'" == "regress" qui regress y x0 x1 x2 x3, vce(cluster cl`G')
    else qui xtreg y x0 x1 x2 x3, re vce(cluster cl`G')
    foreach h in "x0 x1 x2 x3" "x3 x2 x1 x0" "x1 x2" "(x0=1) (x1=0) (x0+x2=0)" {
      qui test `h'
      local s = cond("`m'" == "regress", r(F), r(chi2))
      local d = cond("`m'" == "regress", r(df_r), .)
      local z ""
      forvalues i = 1/4 {
        if "`r(dropped_`i')'" != "" local z "`z' `r(dropped_`i')'"
      }
      file write `f' "`m',`G',`h'," %21.0g (`s') "," (r(df)) "," (`d') "," %21.0g (r(p)) ",`z'" _n
    }
  }
}
file close `f'
