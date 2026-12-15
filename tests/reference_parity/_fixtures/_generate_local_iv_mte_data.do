* Data of tests/reference_parity/test_local_iv_parity.py (Stata 18 MP); the
* committed file adds g = row number modulo 40.
version 18
set seed 7
clear
set obs 600
gen x = round(rnormal(), .0001)
gen w = runiform() < .4
gen z = round(rnormal(), .0001)
gen v = rnormal()
gen d = .3*x + .2*w + .8*z > v
gen y = round(1 + .5*x + .2*w + d*(.5 + .3*x - .6*(normal(v) - .5)) + .5*v ///
    + .5*rnormal(), .0001)
probit d x w z
predict double p0
gen prnew = normal(invnormal(p0) + .3)
export delimited x w z d y prnew using local_iv_mte.csv, replace
