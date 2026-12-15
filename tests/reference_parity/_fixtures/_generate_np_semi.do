* Stata references: SSC semipar (Verardi and Debarsy) and sls (Barker).
* Run in this directory after _generate_np_semi.R:
*   stata-mp -b do _generate_np_semi.do
* (ssc install semipar; ssc install sls)
set processors 2
set type double
import delimited np_semi_data.csv, clear asdouble
file open f using np_semi_stata.json, write replace
file write f "{" _n `""stata": "`c(stata_version)'","' _n
local k 0
foreach o in "" "robust" "cluster(g)" "degree(0)" "kernel(epanechnikov)" {
    local ++k
    quietly semipar y a w, nonpar(z) nograph `o'
    file write f `""semipar`k'": ["'
    file write f %21.16e (_b[a]) ", " %21.16e (_b[w]) ", "
    file write f %21.16e (_se[a]) ", " %21.16e (_se[w]) "],"  _n
}
quietly sls s a b w, trim(0,100) pilot
matrix b = e(b)
matrix h = e(h)
file write f `""sls": ["' %21.16e (b[1,1]) ", " %21.16e (b[1,2]) ", "
file write f %21.16e (h[1,1]) ", " %21.16e (e(sse)) "]" _n "}" _n
file close f
