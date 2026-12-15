* Stata 18 cmxtmixlogit with a Halton sequence, read by
* test_cmxtmixlogit_halton_parity.py. Run beside cmxtmixlogit_data.csv.
version 18
set processors 2
clear all
import delimited using cmxtmixlogit_data.csv, clear asdouble
cmset id t alt
tempname h
file open `h' using cmxtmixlogit_stata.csv, write replace
file write `h' "intburn,ll,price,qual,speed,sd_qual,sd_speed,se_price,se_qual" _n
foreach b in 0 15 {
    cmxtmixlogit choice price, random(qual speed) noconstant ///
        intmethod(halton) intpoints(50) intburn(`b') tolerance(1e-10) ltolerance(1e-12)
    file write `h' "`b'," %21.0g (e(ll)) "," %21.0g (_b[price]) "," %21.0g (_b[qual]) ///
        "," %21.0g (_b[speed]) "," %21.0g (_b[/Normal:sd(qual)]) ///
        "," %21.0g (_b[/Normal:sd(speed)]) "," %21.0g (_se[price]) "," %21.0g (_se[qual]) _n
}
file close `h'
