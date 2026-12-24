* Stata 18 reference for sp.ivqreg: ivqregress iqr with its analytic
* standard errors. From the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_parts_m1_ivqreg.do
* Writes parts_m1_ivqreg_Stata.csv (key,value).
*
* ivqregress iqr reports the best point of a grid laid over the dual
* confidence interval. level(10) makes that interval narrow, so the same
* number of points is spaced far more finely.
version 18
set more off
set type double
local fix "tests/reference_parity/_fixtures"
capture file close fh
file open fh using "`fix'/parts_m1_ivqreg_Stata.csv", write replace text
file write fh "key,value" _n
capture program drop put
program define put
    args key val
    file write fh "`key'," %23.16e (`val') _n
end
capture program drop putfit
program define putfit
    args key d q
    local cols `d' x _cons
    matrix V = e(V)
    foreach a of local cols {
        put `key'.b.`a' _b[`a']
        foreach b of local cols {
            scalar v_ = V[rownumb(V,"`a'"),colnumb(V,"`b'")]
            put `key'.V.`a'.`b' v_
        }
    }
    scalar v_ = e(bwidth_q`q')
    put `key'.bwidth v_
end
import delimited "`fix'/parts_m1_ivqreg_small.csv", clear asdouble
foreach q in 25 50 75 {
    ivqregress iqr y x (d1 = z1), quantile(`q') ngrid(1001) level(10) nolog
    putfit small.q`q' d1 1
}
import delimited "`fix'/parts_m1_ivqreg_multi.csv", clear asdouble
ivqregress iqr y x (d1 = z1 z2 z3), quantile(50) ngrid(1001) level(10) nolog
putfit over.q50 d1 1
foreach k in epanechnikov epan2 biweight gaussian parzen rectangle triangle {
    ivqregress iqr y x (d1 = z1 z2 z3), quantile(30) nolog vce(robust, kernel(`k'))
    putfit kernel.`k' d1 1
}
foreach b in silverman hsheather bofinger 0.7 {
    local nm = subinstr("`b'", ".", "", .)
    ivqregress iqr y x (d1 = z1 z2 z3), quantile(30) nolog vce(robust, bwidth(`b'))
    putfit bwidth.`nm' d1 1
}
file close fh
