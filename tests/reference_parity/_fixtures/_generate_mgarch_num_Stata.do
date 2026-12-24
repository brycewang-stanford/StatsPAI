* Stata 18: the log likelihood of -mgarch dcc- differenced with extrapolation
* around its estimates (_numhess.do), for the standard errors that its own
* one-step numerical Hessian approximates. Run in this folder, about five
* minutes: stata-mp -b do _generate_mgarch_num_Stata.do
version 18
set more off
set type double
run _numhess.do
import delimited "mgarch_data.csv", clear asdouble
tsset t
mgarch dcc (r1 r2 = ), arch(1) garch(1)
numhess, cmd(mgarch dcc (r1 r2 = ), arch(1) garch(1))
matrix b = e(b)
matrix S = r(se)
local names : colfullnames b
tempname fh
file open `fh' using "mgarch_num_Stata.csv", write replace text
file write `fh' "case,kind,name,value" _n
forvalues i = 1/`=colsof(b)' {
    local nm : word `i' of `names'
    local nm = subinstr("`nm'", ",", ";", .)
    file write `fh' `"dcc2,b,"`nm'","' %24.17g (b[1,`i']) _n
    file write `fh' `"dcc2,se_num,"`nm'","' %24.17g (S[1,`i']) _n
}
file close `fh'
