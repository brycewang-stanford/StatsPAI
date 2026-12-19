* Stata 18 MP references of test_dec20_ts2_parity.py.
* Run in this folder:
*   /Applications/Stata/StataMP.app/Contents/MacOS/stata-mp -b do _generate_dec20_ts2_Stata.do
* Reads the dec20_ts2_*.csv files written by _generate_dec20_ts2_data.py and
* writes dec20_ts2_Stata.txt ("key value" per line, %21.17g). No SSC packages.
clear all
set type double
set more off
tempname out
file open `out' using "dec20_ts2_Stata.txt", write text replace
file write `out' "stata_version `c(stata_version)'" _n
local born = subinstr("`c(born_date)'", " ", "_", .)
file write `out' "born_date `born'" _n

* ---- Clark-West: t ratio of the adjusted loss differential, Newey-West
import delimited using "dec20_ts2_errors.csv", clear asdouble
tsset t
gen double a = e1^2 - (e2^2 - (e1 - e2)^2)
foreach L in 0 3 {
    newey a, lag(`L')
    file write `out' "cw.lag`L'.b " %21.17g (_b[_cons]) _n
    file write `out' "cw.lag`L'.se " %21.17g (_se[_cons]) _n
    file write `out' "cw.lag`L'.t " %21.17g (_b[_cons] / _se[_cons]) _n
}

* ---- Giacomini-White (one step): n times the uncentred R-squared of the
* regression of a constant on Z_t = h_{t-1} d_t
gen double one = 1
foreach p in 1 2 {
    gen double d`p' = abs(e1)^`p' - abs(e2)^`p'
    gen double z1_`p' = d`p' if !missing(L.d`p')
    gen double z2_`p' = L.d`p' * d`p'
    regress one z1_`p' z2_`p', noconstant
    file write `out' "gw.lag.p`p'.stat " %21.17g (e(N) * e(r2)) _n
    file write `out' "gw.lag.p`p'.n " %21.17g (e(N)) _n
    file write `out' "gw.lag.p`p'.p " %21.17g (chi2tail(2, e(N) * e(r2))) _n
    regress one d`p', noconstant
    file write `out' "gw.const.p`p'.stat " %21.17g (e(N) * e(r2)) _n
    file write `out' "gw.const.p`p'.p " %21.17g (chi2tail(1, e(N) * e(r2))) _n
}
* an outside instrument: h_{t-1} = (1, x_{t-1}); row t of the instrument
* matrix holds what was known when the forecast for t was made
gen double zx = L.x * d2
gen double zc = d2 if !missing(L.x)
regress one zc zx, noconstant
file write `out' "gw.x.stat " %21.17g (e(N) * e(r2)) _n
file write `out' "gw.x.n " %21.17g (e(N)) _n

* ---- Markov switching: log likelihoods of one and two regimes
import delimited using "dec20_ts2_uni.csv", clear asdouble
tsset t
foreach n in 150 300 {
    regress msw if t <= `n'
    file write `out' "ms.n`n'.ll0 " %21.17g (e(ll)) _n
    mswitch dr msw if t <= `n', states(2) nolog
    file write `out' "ms.n`n'.ll1 " %21.17g (e(ll)) _n
    file write `out' "ms.n`n'.mu1 " %21.17g (_b[State1:_cons]) _n
    file write `out' "ms.n`n'.mu2 " %21.17g (_b[State2:_cons]) _n
}

* ---- Mixed-frequency VAR in stacked form: var on (x_1, x_2, x_3, y)
import delimited using "dec20_ts2_high.csv", clear asdouble
gen quarter = ceil(month / 3)
gen sub = month - 3 * (quarter - 1)
drop month
reshape wide x z, i(quarter) j(sub)
tempfile wide
save `wide'
import delimited using "dec20_ts2_low.csv", clear asdouble
merge 1:1 quarter using `wide', nogenerate
tsset quarter
foreach p in 1 2 {
    var x1 x2 x3 y, lags(1/`p')
    file write `out' "mfvar.l`p'.ll " %21.17g (e(ll)) _n
    file write `out' "mfvar.l`p'.n " %21.17g (e(N)) _n
    foreach eq in x1 x2 x3 y {
        foreach v in x1 x2 x3 y {
            forvalues l = 1/`p' {
                file write `out' "mfvar.l`p'.b.`eq'.L`l'.`v' " %21.17g (_b[`eq':L`l'.`v']) _n
                file write `out' "mfvar.l`p'.se.`eq'.L`l'.`v' " %21.17g (_se[`eq':L`l'.`v']) _n
            }
        }
        file write `out' "mfvar.l`p'.b.`eq'._cons " %21.17g (_b[`eq':_cons]) _n
        file write `out' "mfvar.l`p'.se.`eq'._cons " %21.17g (_se[`eq':_cons]) _n
    }
    * the months of the quarter jointly excluded from the y equation
    if `p' == 1 test [y]L1.x1 [y]L1.x2 [y]L1.x3
    if `p' == 2 test [y]L1.x1 [y]L1.x2 [y]L1.x3 [y]L2.x1 [y]L2.x2 [y]L2.x3
    file write `out' "mfvar.l`p'.granger_x_y.chi2 " %21.17g (r(chi2)) _n
    file write `out' "mfvar.l`p'.granger_x_y.p " %21.17g (r(p)) _n
    file write `out' "mfvar.l`p'.granger_x_y.df " %21.17g (r(df)) _n
}
* two high-frequency series and two low-frequency series
var x1 x2 x3 z1 z2 z3 y w, lags(1)
file write `out' "mfvar.big.ll " %21.17g (e(ll)) _n
foreach v in x1 x2 x3 z1 z2 z3 y w {
    file write `out' "mfvar.big.b.w.L1.`v' " %21.17g (_b[w:L1.`v']) _n
    file write `out' "mfvar.big.se.w.L1.`v' " %21.17g (_se[w:L1.`v']) _n
}
test [w]L1.z1 [w]L1.z2 [w]L1.z3
file write `out' "mfvar.big.granger_z_w.chi2 " %21.17g (r(chi2)) _n
file close `out'
