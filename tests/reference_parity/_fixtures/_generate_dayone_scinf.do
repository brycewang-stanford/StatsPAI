* ---------------------------------------------------------------------------
* Stata side of sp.conformal_synth and sp.synth_ttest: scinference 0.1.0
* (github.com/gorgeousfish/sc-inference), run as a black box on
* dayone_scinf.csv (30 periods before, 6 after, 8 donors). From the root:
*
*   DAYONE_SCI=<folder of sc-inference> stata-mp -b do ///
*       tests/reference_parity/_fixtures/_generate_dayone_scinf.do
* ---------------------------------------------------------------------------
clear all
version 18
adopath ++ "`: env DAYONE_SCI'"
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
set linesize 250
putopen dayone_scinf_Stata.csv
import delimited using "$SIDE_FIX/dayone_scinf.csv", clear asdouble

* the joint test under several constant effects
local i 0
foreach t in 0 0.5 1 1.5 2 {
    local ++i
    scinference y d1-d8, t0(30) t1(6) theta0(`t')
    matrix J = nullmat(J) \ (`t', r(p_val))
}
putmat joint J

* period by period, on a grid of effects
scinference y d1-d8, t0(30) t1(6) ci cigrid(-3(0.1)6) alpha(0.1)
matrix P = r(lb)', r(ub)'
putmat pointwise P

* debiased average effect with cross-fitting
foreach k in 2 3 5 {
    scinference y d1-d8, t0(30) t1(6) inference(ttest) k(`k') alpha(0.1)
    matrix T = nullmat(T) \ (`k', r(att), r(se), r(lb), r(ub))
}
putmat ttest T
file close fh
