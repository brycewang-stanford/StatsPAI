* The F statistic Stata fect prints for its pre-trend test, with the bootstrap
* draws it is computed from. Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_fect_printed_F_Stata.do
* Package: fect (MIT licence, github.com/xuyiqing/fect_stata).
version 18
clear all
set processors 1
local fx "tests/reference_parity/_fixtures"
do `fx'/_side_s2_put.do
global S2H "s2h"
import delimited using "`fx'/fect_stata.csv", clear asdouble
quietly fect y, treat(d) unit(id) time(t) method("fe") se nboots(100) ///
    preperiod(-6) offperiod(3) equiTest seed(3) tol(1e-9) title("x")
scalar printed = F
matrix A = e(ATTs)
mata: st_matrix("D", delta_m)
file open s2h using "`fx'/fect_printed_F_Stata.csv", write replace text
file write s2h "key,value" _n
put F printed
put N A[16, 2]
matrix b7 = A[10..16, 3]
putm b7 b7
putm D D
file close s2h
