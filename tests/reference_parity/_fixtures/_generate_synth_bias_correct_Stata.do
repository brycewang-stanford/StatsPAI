* Stata 18 MP, allsynth (2026-02-09) and synth from SSC, run as a black box:
* stata-mp -b do _generate_synth_bias_correct_Stata.do
set processors 2
import delimited using synth_bias_correct.csv, clear asdouble
quietly tsset unit year
quietly allsynth y x1 x2 y(5) y(10) y(14), trunit(1) trperiod(15) ///
    bcorrect(merge) pvalues(rmspe) keep(zz_allsynth.dta) replace
use zz_allsynth.dta, clear
erase zz_allsynth.dta
rename (_time _Co_Number _W_Weight) (year co_unit co_weight)
format gap gap_bc co_weight p p_bc %12.0g
keep unit year gap gap_bc co_unit co_weight p p_bc
order unit year gap gap_bc co_unit co_weight p p_bc
export delimited using synth_bias_correct_Stata.csv, replace
