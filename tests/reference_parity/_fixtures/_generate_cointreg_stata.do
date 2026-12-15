* Reference values for sp.cointreg: the user command cointreg of Wang and Wu
* (Stata Journal package st0272), run under Stata 18, and official newey for
* the HAC standard errors of dynamic OLS.
*   net install st0272, from(http://www.stata-journal.com/software/sj12-3)
*   stata-mp -b do _generate_cointreg_stata.do
* Reads cointreg_data.csv (synthetic); writes cointreg_stata.csv.
* The command stores its results in single precision in places: agreement
* stops at about 4e-8 relative.
version 18
set processors 2
capture adopath ++ ado
import delimited using cointreg_data.csv, clear asdouble
tsset t
capture file close fh
file open fh using cointreg_stata.csv, write replace
file write fh "case;term;b;se;lrse;bwidth" _n
foreach o in "est(fmols) kernel(bartlett) bwidth(5)" "est(fmols) kernel(bartlett) bwidth(5) nodivn" "est(fmols) kernel(bartlett) bwidth(5) eqtrend(1) nodivn" "est(fmols) kernel(bartlett) bwidth(5) eqtrend(0) xtrend(1) nodivn" "est(fmols) kernel(qs) bmeth(andrews) nodivn" "est(fmols) kernel(parzen) bwidth(6) vlag(1) nodivn" "est(fmols) bmeth(nwfixed) nodivn" "est(fmols) kernel(bartlett) bwidth(5) nocons nodivn" "est(ccr) kernel(bartlett) bwidth(5) nodivn" "est(ccr) kernel(bartlett) bwidth(5)" "est(ccr) kernel(bartlett) bwidth(5) eqtrend(1) nodivn" "est(dols) dlead(2) dlag(1) kernel(bartlett) bwidth(5) nodivn" "est(dols) dlead(2) dlag(1) kernel(bartlett) bwidth(5)" {
  cointreg y x1 x2, `o'
  matrix b=e(b)
  matrix V=e(V)
  foreach v in x1 x2 _cons linear {
     local j=colnumb(b,"`v'")
     if `j'<. file write fh "`o';`v';" (string(b[1,`j'],"%24.16g")) ";" (string(sqrt(V[`j',`j']),"%24.16g")) ";" (string(e(lrse),"%24.16g")) ";" (e(bwidth)) _n
  }
}
* the command's dlead() counts lags and its dlag() leads
* dynamic OLS, one lead and two lags, with newey (bandwidth 5 = 4 lags)
newey y x1 x2 f.d.x1 d.x1 l(1/2).d.x1 f.d.x2 d.x2 l(1/2).d.x2, lag(4)
foreach v in x1 x2 _cons {
  file write fh "newey;`v';" (string(_b[`v'],"%24.16g")) ";" (string(_se[`v'],"%24.16g")) ";.;." _n
}
file close fh
