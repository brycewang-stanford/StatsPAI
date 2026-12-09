* Reference for tests/test_b6_survreg_llogis_entry.py (Stata 18 MP).
* Data: b6_survreg_llogis_entry.csv (_generate_b6_survreg_llogis_data.py).
import delimited using "b6_survreg_llogis_entry.csv", clear asdouble
stset lifespan, failure(death) enter(age)
streg sick retd male lnage, d(loglogistic)
display %21.0g e(ll)
matrix b = e(b)
matrix list b, format(%21.0g)
mata: st_matrix("se", sqrt(diagonal(st_matrix("e(V)")))')
matrix list se, format(%21.0g)
* The same fit to full precision: the test pins these numbers (the default
* tolerances leave lnage, nearly collinear with _cons, 3e-8 short).
streg sick retd male lnage, d(loglogistic) nrtolerance(1e-13) tolerance(1e-13) ltolerance(1e-15) nolog
display %21.0g e(ll)
matrix list e(b), format(%21.0g)
mata: st_matrix("se", sqrt(diagonal(st_matrix("e(V)")))')
matrix list se, format(%21.0g)
