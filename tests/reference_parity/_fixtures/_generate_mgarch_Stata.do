* Reference values for sp.mgarch from Stata 18 mgarch (ccc, dcc, vcc, dvech).
* Run from this folder:  stata-mp -b do _generate_mgarch_Stata.do
* Writes mgarch_Stata.csv with one row per number: case, kind, name, value.
*   kind = ll | b | V (vec of e(V), "row|col") | fc (forecast covariances)
* Data: mgarch_data.csv (_generate_mgarch_data.py).
version 18
set more off
set processors 2
import delimited "mgarch_data.csv", clear asdouble
tsset t
tempname fh
file open `fh' using "mgarch_Stata.csv", write replace text
file write `fh' "case,kind,name,value" _n
program wr
    args fh case
    file write `fh' "`case',ll,ll," %24.17g (e(ll)) _n
    file write `fh' "`case',meta,converged," %4.0f (e(converged)) _n
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    local K = colsof(`b')
    forvalues i = 1/`K' {
        local nm : word `i' of `names'
        local nm = subinstr("`nm'", ",", ";", .)
        file write `fh' `"`case',b,"`nm'","' %24.17g (`b'[1,`i']) _n
        file write `fh' `"`case',se,"`nm'","' %24.17g (sqrt(`V'[`i',`i'])) _n
    }
end
mgarch ccc (r1 r2 = ), arch(1) garch(1)
wr `fh' ccc2
mgarch dcc (r1 r2 = ), arch(1) garch(1)
wr `fh' dcc2
mgarch vcc (r1 r2 = ), arch(1) garch(1)
wr `fh' vcc2
mgarch dcc (r1 r2 = ), arch(1) garch(1) vce(robust)
wr `fh' dcc2_robust
mgarch dcc (r1 r2 r3 = ), arch(1) garch(1)
wr `fh' dcc3
mgarch vcc (r1 r2 r3 = ), arch(1) garch(1)
wr `fh' vcc3
mgarch dcc (r1 r2 r3 = ), arch(1) garch(1) distribution(t)
wr `fh' dcc3_t
mgarch ccc (r1 = x) (r2 = ), arch(1/2) garch(1)
wr `fh' ccc2_x_arch2
mgarch ccc (r1 r2 = ), arch(1) garch(1) het(x)
wr `fh' ccc2_het
* Stata's own search for the diagonal VECH does not converge on these data
* (log likelihood -2287.8 after 300 iterations); start it near the maximum.
matrix b0 = (.0949, .1596, .0949, .0400, .0892, .1137, .0787, .1194, .819, .850, .780)
mgarch dvech (r1 r2 = ), arch(1) garch(1) from(b0)
wr `fh' dvech2
tsappend, add(10)
predict double fv*, variance dynamic(801)
foreach t in 801 802 805 810 {
    foreach v of varlist fv* {
        file write `fh' "dvech2,fc,`v'|`t'," %24.17g (`v'[`t']) _n
    }
}
drop if t > 800
mgarch ccc (r1 r2 = ), arch(1) garch(1)
tsappend, add(10)
predict double fc*, variance dynamic(801)
foreach t in 801 802 805 810 {
    foreach v of varlist fc* {
        file write `fh' "ccc2,fc,`v'|`t'," %24.17g (`v'[`t']) _n
    }
}
file close `fh'
