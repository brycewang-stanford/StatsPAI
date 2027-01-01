* Stata 18 with rdrobust 11.1.3 (21 December 2026); run from the repository root:
*   stata-mp -b do tests/reference_parity/_generate_rd_translated_options_Stata.do [ado dir]
* 11.1.3 comes from
*   net install rdrobust, from(https://raw.githubusercontent.com/rdpackages/rdrobust/main/stata)
* With 11.1.1 only the conventional standard errors of vce(cluster) and vce(hc1)
* at data-driven bandwidths differ.
version 18
args plus
if "`plus'" != "" sysdir set PLUS "`plus'"
which rdrobust
import delimited "tests/reference_parity/_fixtures/rd_translated_options_data.csv", clear asdouble
file open f using "tests/reference_parity/_fixtures/rd_translated_options_Stata.txt", write replace
file write f "opt|h|b|tau|tau_bc|se|se_rb" _n
foreach o in "" "scaleregul(0)" "scaleregul(0.5)" "vce(nn 5)" "vce(cluster g)" "vce(nncluster g)" "vce(nncluster g 5)" "vce(hc2)" "covs(z) bwselect(cerrd) scaleregul(0) rho(1)" "bwselect(msetwo) vce(hc3) scaleregul(0)" "h(.3) vce(nncluster g)" "h(.3) vce(cluster g)" {
  capture rdrobust y x, `o'
  if _rc file write f "`o'|rc" (_rc) _n
  else file write f "`o'|" %20.15g (e(h_l)) "|" %20.15g (e(b_l)) "|" %20.15g (e(tau_cl)) "|" %20.15g (e(tau_bc)) "|" %20.15g (e(se_tau_cl)) "|" %20.15g (e(se_tau_rb)) _n
}
foreach o in "" "scaleregul(0)" "vce(hc2)" "vce(nn 5)" "vce(cluster g)" "vce(nncluster g)" "covs(z) bwselect(msetwo) vce(hc2)" {
  capture rdbwselect y x, `o'
  if _rc file write f "BW `o'|rc" (_rc) _n
  else {
    file write f "BW `o'"
    local cn : e(scalars)
    foreach s of local cn {
      if regexm("`s'","^[hb]_") file write f "|`s'=" %20.15g (e(`s'))
    }
    file write f _n
  }
}
file close f
