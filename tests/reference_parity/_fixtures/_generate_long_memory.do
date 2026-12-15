* Stata reference for sp.rescaled_range_test: lomodrs (SSC, Baum and Room).
* Run in this folder after _generate_long_memory.R; needs  ssc install lomodrs
*   stata-mp -b do _generate_long_memory.do
version 18
clear all
import delimited using long_memory_series.csv, asdouble
gen t = _n
tsset t
tempname h
postfile `h' str8 series lags double(statistic nobs) using lomodrs_tmp, replace
foreach v in e ar fd {
  foreach q in 0 1 5 12 {
    quietly lomodrs `v', maxlag(`q')
    post `h' ("`v'") (`q') (r(lomodrs)) (r(N))
  }
}
postclose `h'
use lomodrs_tmp, clear
format statistic %21.17g
export delimited using long_memory_lomodrs.csv, replace datafmt
erase lomodrs_tmp.dta
