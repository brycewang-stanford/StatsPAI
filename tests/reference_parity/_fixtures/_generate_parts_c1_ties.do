* Stata 18 reference: kdensity's kernels and swilk with tied values.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_parts_c1_ties.do
version 18
set processors 1
set type double
local fix "tests/reference_parity/_fixtures"
import delimited "`fix'/parts_m1_anova.csv", clear asdouble
gen double yr = round(y, .5)
gen double at = -2 + _n / 9
capture file close fh
file open fh using "`fix'/parts_c1_ties_Stata.csv", write replace text
file write fh "key,value" _n
foreach k in epanechnikov epan2 biweight cosine gaussian parzen rectangle triangle {
    kdensity yr, kernel(`k') bwidth(.75) at(at) generate(g_`k' f_`k') nograph
    forvalues i = 1/57 {
        file write fh "`k'," %23.16e (f_`k'[`i']) _n
    }
    kdensity yr, kernel(`k') n(5) generate(g2_`k' f2_`k') nograph
    file write fh "bw_`k'," %23.16e (r(bwidth)) _n
}
foreach o in "" "noties" {
    swilk yr, `o'
    file write fh "swilk`o'," %23.16e (r(W)) _n "swilk`o'," %23.16e (r(p)) _n
}
file close fh
