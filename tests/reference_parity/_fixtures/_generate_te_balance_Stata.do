* Stata 18: tebalance summarize / overid after teffects ipw, teffects ra and
* ipwra with vce(cluster), and SSC imbalance 1.0.0 (Guo, 15 May 2009), all run
* as black boxes on te_balance_data.csv. Output: te_balance_Stata.txt,
* fields separated by "|".
version 18
set processors 2
set more off
import delimited using te_balance_data.csv, clear asdouble case(preserve)
tempfile all
save `all'
capture file close f
file open f using te_balance_Stata.txt, write replace text
foreach mod in logit probit {
 foreach st in ate atet {
  quietly teffects ipw (y) (d x1 x2 x3, `mod'), `st'
  quietly tebalance overid
  file write f "overid|`mod'|`st'|" %21.16g (r(chi2)) "|" (r(df)) "|" %21.16g (r(p)) _n
  quietly tebalance summarize
  matrix T = r(table)
  forvalues i = 1/3 {
   file write f "summ|`mod'|`st'|x`i'|" %21.16g (T[`i',1]) "|" %21.16g (T[`i',2]) "|" %21.16g (T[`i',3]) "|" %21.16g (T[`i',4]) _n
  }
 }
}
quietly teffects ipw (y) (d x1 x2 x3 c.x1#c.x1 c.x1#c.x2)
quietly tebalance overid
file write f "overid|int|all|" %21.16g (r(chi2)) "|" (r(df)) "|" %21.16g (r(p)) _n
quietly tebalance overid, bconly
file write f "overid|int|bconly|" %21.16g (r(chi2)) "|" (r(df)) "|" %21.16g (r(p)) _n
quietly teffects ipw (y) (m x1 x2 x3)
quietly tebalance summarize
matrix T = r(table)
forvalues g = 1/2 {
 forvalues i = 1/3 {
  local r = 3*(`g'-1) + `i'
  file write f "summ|multi|`g'|x`i'|" %21.16g (T[`r',1]) "|" %21.16g (T[`r',2]) "|" %21.16g (T[`r',3]) "|" %21.16g (T[`r',4]) _n
 }
}
foreach v in "robust" "cluster cl" {
 foreach st in ate atet {
  foreach o in "y x1 x2 x3" "yb x1 x2 x3, logit" "yc x1 x2 x3, poisson" {
   quietly teffects ra (`o') (d), `st' vce(`v')
   matrix b = e(b)
   matrix V = e(V)
   file write f "ra|`v'|`st'|`o'|" %21.16g (b[1,1]) "|" %21.16g (sqrt(V[1,1])) "|" %21.16g (b[1,2]) "|" %21.16g (sqrt(V[2,2])) _n
  }
  quietly teffects ipwra (y x1 x2 x3) (d x1 x2), `st' vce(`v')
  matrix b = e(b)
  matrix V = e(V)
  file write f "ipwra|`v'|`st'|y|" %21.16g (b[1,1]) "|" %21.16g (sqrt(V[1,1])) "|" %21.16g (b[1,2]) "|" %21.16g (sqrt(V[2,2])) _n
 }
}
foreach s in all matched {
 use `all', clear
 if "`s'" == "matched" keep if mset < .
 tempfile t`s'
 save `t`s''
 foreach v in x1 x2 x3 {
  tempfile junk
  quietly imbalance `t`s'' `v' d mset `junk'
  file write f "imbalance|`s'|`v'|" %21.16g (r(dx)) "|" %21.16g (r(dxm)) _n
 }
}
file close f
