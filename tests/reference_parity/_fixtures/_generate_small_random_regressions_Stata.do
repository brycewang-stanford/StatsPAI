* Reference values for tests/reference_parity/test_random_data_sweep_parity.py
* Run in this folder with Stata 18.
version 18
set more off
import delimited using small_random_regressions.csv, clear asdouble case(preserve)
heckman y x1 x2, select(sel = x1 z1) twostep
matrix list e(b), format(%18.12g)
mata: st_matrix("S", sqrt(diagonal(st_matrix("e(V)")))')
matrix list S, format(%18.12g)
display e(N) " " e(N_selected) " " e(N_nonselected) " " %18.12g e(sigma)
nbreg c z1 big, dispersion(constant) nrtolerance(1e-14)
matrix list e(b), format(%18.12g)
mata: st_matrix("S", sqrt(diagonal(st_matrix("e(V)")))')
matrix list S, format(%18.12g)
