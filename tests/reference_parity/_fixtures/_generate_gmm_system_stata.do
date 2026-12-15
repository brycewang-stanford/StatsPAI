* Reference values for sp.gmm_system and sp.three_sls(constraints=).
* Stata 18: official gmm and reg3. Run in this folder:
*   stata-mp -b do _generate_gmm_system_stata.do
* Reads gmm_system_data.csv and reg3_constraints_data.csv (synthetic, 5
* decimals); writes gmm_system_stata.csv.
* Columns: case, j (position in e(b)), b, var, cov (with the first
* coefficient), J, J_df.
version 18
set processors 2
capture file close fh
file open fh using gmm_system_stata.csv, write replace
file write fh "case;j;b;var;cov;J;J_df" _n
capture program drop putres
program putres
  args lab
  matrix b=e(b)
  matrix V=e(V)
  local K=colsof(b)
  local J : display %24.16g e(J)
  forvalues j=1/`K' {
     file write fh "`lab';`j';" (string(b[1,`j'],"%24.16g")) ";" (string(V[`j',`j'],"%24.16g")) ";" (string(V[1,`j'],"%24.16g")) ";`=trim("`J'")';" (e(J_df)) _n
  }
end
import delimited using gmm_system_data.csv, clear asdouble
tsset t
local eq (a: y1 - {a:p x1 _cons}) (b: y2 - {b:p x2 x1 _cons})
local iv instruments(a: x1 z1 z2) instruments(b: x2 x1 z2 z3) winitial(unadjusted, independent)
local tight conv_ptol(1e-13) conv_vtol(1e-14)
foreach o in "twostep" "twostep center" "twostep wmatrix(unadjusted)" "twostep wmatrix(unadjusted) vce(robust)" "twostep wmatrix(cluster g)" "twostep wmatrix(hac bartlett 3)" "twostep wmatrix(hac parzen 4)" "twostep wmatrix(hac quadraticspectral 2)" "onestep vce(robust)" "onestep vce(unadjusted)" "igmm igmmeps(1e-13) igmmweps(1e-13)" "twostep wmatrix(robust) vce(unadjusted)" {
  gmm `eq', `iv' `o' `tight'
  putres "`o'"
}
local eq2 (a: y1 - {p=0.5}*p - {a:x1 _cons}) (b: y2 - {p}*p - {b: x2 x1 _cons})
gmm `eq2', `iv' twostep `tight'
putres "common"
gmm `eq2', `iv' twostep wmatrix(unadjusted) `tight'
putres "common unadjusted"
gmm `eq', instruments(a: x1 z1 z2) instruments(b: x2 x1 z2 z3) winitial(identity) twostep `tight'
putres "identity"

import delimited using reg3_constraints_data.csv, clear asdouble
constraint 1 [y1]p = [y2]p
constraint 2 [y1]x1 + [y1]x2 = 1
constraint 3 [y2]x3 = [y1]x1
foreach o in "constraints(1 2)" "constraints(1 2) dfk small" "constraints(1 3) 2sls" "constraints(1 3) 2sls dfk small" "constraints(2) 2sls" {
  reg3 (y1 p x1 x2) (y2 p x3), exog(x1 x2 x3 z) endog(p) `o'
  putres "reg3 `o'"
}
file close fh
