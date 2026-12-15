* Stata 18 reference for sp.tssmooth: nonlinear smoothers with even spans,
* splitting and twicing, and shwinters starting values.
* Run in this folder:  stata-mp -b do _generate_tssmooth_ext.do
* The series are multiples of 1/1024 (or integers), so that medians, halves and
* Stata's end-point extrapolation are exact in floating point.
version 18
clear all
set processors 2
set linesize 200

* 1. compound smoothers on three series of 60
set obs 60
set seed 4321
gen t = _n
tsset t
gen double a = round(rnormal()*1024)/1024
gen double b = round(3*rnormal())
gen double c = sum(a)
foreach s in 22 4253eh 4253h 4523 453r2 43rsr2h 426428 62 84 3s 3sss 3rssh 3rsr 3rsshe 3srh 3ss5r h3 "4253eh,twice" "3rssh,twice" "43rsr2h,twice" {
  local n = subinstr("`s'", ",", "_", .)
  foreach v in a b c {
    tssmooth nl double `v'_`n' = `v', smoother(`s')
  }
}
qui ds t, not
format `r(varlist)' %21.16g
export delimited using tssmooth_nl_stata.csv, replace datafmt

* 2. splitting on 120 short integer series (flats next to the ends)
clear
set obs 8
set seed 77
gen t = _n
tsset t
forvalues k = 1/120 {
  gen double x`k' = round(6*runiform())
  tssmooth nl double x`k'_3rsr = x`k', smoother(3rsr)
}
drop t
export delimited using tssmooth_split_stata.csv, replace

* 3. seasonal Holt-Winters starting values
clear
set obs 40
set seed 5
gen t = tq(1990q1) + _n - 1
format t %tq
tsset t
gen double y = 100 + 1.5*_n + 8*(mod(_n,4)==1) - 5*(mod(_n,4)==3) + round(64*rnormal())/64*3
gen double sm = .
gen double sa = .
local fm "1.1 1.0 0.9 1.02"
local fa "8 1 -5 0.5"
forvalues j = 1/4 {
  replace sm = `: word `j' of `fm'' in `j'
  replace sa = `: word `j' of `fa'' in `j'
}
tempname h
file open `h' using tssmooth_shw_stata.txt, write replace
file write `h' "model|options|level|slope|rss" _n
local i = 0
foreach add in "" "additive" {
  local sv = cond("`add'" == "", "sm", "sa")
  foreach o in "" "s0(101 1.4)" "sn0_0(`sv')" "s0(101 1.4) sn0_0(`sv')" "altstarts" "samp0(3) altstarts" "samp0(3) sn0_0(`sv')" "normalize" {
    local i = `i' + 1
    tssmooth shwinters double f`i' = y, parms(.3 .2 .4) `o' `add' forecast(6) snt_v(v`i')
    file write `h' "`add'|`o'|" %21.15g (r(constant)) "|" %21.15g (r(linear)) "|" %21.15g (r(rss)) _n
  }
}
file close `h'
qui ds t, not
format `r(varlist)' %21.16g
export delimited using tssmooth_shw_stata.csv, replace datafmt
