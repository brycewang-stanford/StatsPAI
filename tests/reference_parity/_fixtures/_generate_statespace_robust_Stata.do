* Run in this folder: stata -b do _generate_statespace_robust_Stata.do
* AR(1) plus noise by sspace, observed-information and robust covariance.
import delimited statespace_robust.csv, clear asdouble
tsset t
constraint 1 [y]u = 1
file open f using statespace_robust_Stata.csv, write replace
file write f "vce,name,b,se" _n
foreach v in oim robust {
  sspace (u L.u, state noconstant) (y u, noconstant), constraints(1) vce(`v') tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
  matrix b = e(b)
  matrix V = e(V)
  local j = 0
  foreach n in phi u_is_one q r {
    local ++j
    if "`n'" != "u_is_one" file write f "`v',`n'," %21.0g (b[1,`j']) "," %21.0g (sqrt(V[`j',`j'])) _n
  }
}
file close f
