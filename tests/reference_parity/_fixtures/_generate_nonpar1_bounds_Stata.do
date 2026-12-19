* Stata 18 MP references for sp.iv_bounds and the plain-means Manski
* bounds of sp.ml_bounds: imperfectiv (Matta and Clarke, SSC, v1.1.0) on
* nonpar1_iv.csv and tebounds (McCarthy, Millimet and Roy, SJ 15-2, st0386,
* v1.8) on nonpar1_binary.csv.
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_nonpar1_bounds_Stata.do
* Writes nonpar1_bounds_Stata.csv: family, case, name, value. Both packages
* sit in a private ado directory (never PLUS) and are run as black boxes:
*   ssc install imperfectiv
*   net install st0386, from(http://www.stata-journal.com/software/sj15-2)
version 18.0
clear all
set more off
set type double
adopath ++ "~/.statspai-ado-pc-nonpar1"
tempname h
file open `h' using nonpar1_bounds_Stata.csv, write replace
file write `h' "family,case,name,value" _n

* ---- imperfectiv ----------------------------------------------------------
* e(LRbounds) = (ci_LB, LB, UB, ci_UB); a missing value is an open side.
import delimited using nonpar1_iv.csv, clear case(preserve) asdouble
local c1 "y (x = zneg)"
local c2 "y w1 w2 (x = zneg)"
local c3 "y (x = zpos)"
local c4 "y w1 w2 (x = zpos)"
local c5 "y (x = zneg), ncorr"
local c6 "y w1 w2 (x = zpos), ncorr"
local c7 "y w1 (x = zneg), ncorr"
local c8 "y (x = zneg), noassumption4"
local c9 "y w1 w2 (x = zneg), noassumption4"
forvalues s = 1/9 {
    imperfectiv `c`s''
    matrix B = e(LRbounds)
    file write `h' "imperfectiv,c`s',lower," %24.17g (B[1,2]) _n
    file write `h' "imperfectiv,c`s',upper," %24.17g (B[1,3]) _n
    file write `h' "imperfectiv,c`s',ci_lower," %24.17g (B[1,1]) _n
    file write `h' "imperfectiv,c`s',ci_upper," %24.17g (B[1,4]) _n
}

* ---- tebounds: worst-case selection, no measurement error ------------------
* e(lb21_ate_0) / e(ub21_ate_0): model j = 2 (no monotonicity assumptions),
* arbitrary errors, error rate 0.
import delimited using nonpar1_binary.csv, clear case(preserve) asdouble
local t1 ""
local t2 "if x2 == 0"
local t3 "if x1 > 0"
local t4 "in 1/97"
forvalues s = 1/4 {
    quietly count `t`s''
    local nn = r(N)
    tebounds yb `t`s'', treat(d) erates(0)
    file write `h' "tebounds,t`s',n," %24.17g (`nn') _n
    file write `h' "tebounds,t`s',worst_lower," %24.17g (e(lb21_ate_0)) _n
    file write `h' "tebounds,t`s',worst_upper," %24.17g (e(ub21_ate_0)) _n
    file write `h' "tebounds,t`s',exogenous," %24.17g (e(lb11_ate_0)) _n
}
file close `h'
which imperfectiv
which tebounds
