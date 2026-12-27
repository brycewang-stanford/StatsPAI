* Options of sp.mgarch and sp.structural_break that no comparison had used
* (2026-12-27): two lagged variances, and a break in some coefficients only.
* Reads mgarch_data.csv and opt27_ts_data.csv, writes opt27_ts_Stata.csv.
* Run in this folder: stata-mp -b do _generate_opt27_ts_Stata.do
version 18
clear all
set processors 2
set type double
tempname fh
file open `fh' using opt27_ts_Stata.csv, write replace
file write `fh' "case,kind,name,value" _n

program define wr
    args fh case
    matrix b = e(b)
    matrix V = e(V)
    local names : colfullnames b
    local j = 0
    foreach n of local names {
        local ++j
        local m = subinstr("`n'", ",", ";", .)
        file write `fh' "`case',b,`m'," %24.17g (b[1, `j']) _n
        file write `fh' "`case',se,`m'," %24.17g (sqrt(V[`j', `j'])) _n
    }
    file write `fh' "`case',ll,ll," %24.17g (e(ll)) _n
end

import delimited using mgarch_data.csv, clear asdouble
gen long s = _n
tsset s
mgarch ccc (r1 r3 = ), arch(1) garch(1/2) tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
wr `fh' ccc_garch2

import delimited using opt27_ts_data.csv, clear asdouble
gen long s = _n
tsset s
foreach v in "" "vce(robust)" {
    regress y1 x1 y2, `v'
    local c = cond("`v'" == "", "ols", "robust")
    estat sbsingle, breakvars(x1, constant) swald ltrim(20) rtrim(20)
    file write `fh' "`c',stat,x1+const," %24.17g (r(chi2_swald)) _n
    file write `fh' "`c',p,x1+const," %24.17g (r(p_swald)) _n
    estat sbsingle, breakvars(y2) swald ltrim(20) rtrim(20)
    file write `fh' "`c',stat,y2," %24.17g (r(chi2_swald)) _n
    file write `fh' "`c',p,y2," %24.17g (r(p_swald)) _n
    return list
    foreach b in 80 150 {
        estat sbknown, break(`b') breakvars(x1, constant)
        file write `fh' "`c',stat,`b'," %24.17g (r(chi2)) _n
        file write `fh' "`c',p,`b'," %24.17g (r(p)) _n
    }
    return list
}
file close `fh'
