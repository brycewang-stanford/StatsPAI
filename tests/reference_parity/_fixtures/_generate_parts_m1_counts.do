* Stata 18 reference for test_parts_m1_counts_parity.py, with SPost13
* (fitstat 4.1.10, listcoef 5.0.0, mchange 4.0.0; net install spost13_ado).
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_parts_m1_counts.do
* Reads ldv_margins_counts.csv; writes parts_m1_counts_Stata.csv
* (block|row|column|value).
version 18
set more off
set linesize 250
set type double
local fix "tests/reference_parity/_fixtures"
file open out using "`fix'/parts_m1_counts_Stata.csv", write text replace
import delimited using "`fix'/ldv_margins_counts.csv", asdouble clear
local opt "nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
generate double yt = max(0, .3+.8*x-.5*z+.4*f+(y-1)/2)
generate byte yb = y>0
generate byte yo = min(y,3)
generate byte ym = min(y,2)
capture program drop putfit
program define putfit
    args tag
    quietly fitstat
    foreach s in ll ll_0 N Nparm dev_df dev lrx2 x2_df r2_mf r2_mfadj r2_ml r2_cu aic aicbyn bic bic_p r2_mz r2_ct r2_ctadj v_ystar v_error {
        capture file write out "`tag'|fitstat|`s'|" %20.15g (r(`s')) _n
    }
end
capture program drop putmat
program define putmat
    args tag M
    tempname v
    forvalues i = 1/`=rowsof(`M')' {
        forvalues j = 1/`=colsof(`M')' {
            scalar `v' = `M'[`i',`j']
            file write out "`tag'|`i'|`j'|" %20.15g (`v') _n
        }
    }
end
capture program drop mc
program define mc
    gettoken tag 0 : 0
    quietly mchange `0'
    matrix T = r(table)
    putmat `tag' T
end
capture program drop lc
program define lc
    args tag what
    quietly listcoef, `what'
    matrix T = r(table)
    putmat `tag'_`what' T
end

quietly mlogit ym x z i.f, base(0) `opt'
putfit mlogit
mc mc_mlogit , stats(all)
matrix list T
nlcom _b[1:x]/_b[2:x]
matrix N = r(b), r(V)
putmat nl_mlogit N
quietly oprobit yo x z i.f, `opt'
putfit oprobit
nlcom -_b[/cut1]/_b[yo:x]
matrix N = r(b), r(V)
putmat nl_oprobit N
quietly tobit yt x z i.f, ll(0) `opt'
mc mc_tobit , stats(all)
matrix list T

* hurdle as its two parts
quietly logit yb x z i.f, `opt'
foreach s in ll ll_0 k N {
    file write out "h_logit|e|`s'|" %20.15g (e(`s')) _n
}
quietly tpoisson y x i.f if y>0, ll(0) `opt'
foreach s in ll k N {
    file write out "h_tpois|e|`s'|" %20.15g (e(`s')) _n
}
lc lc_tpoisson factor
lc lc_tpoisson percent
quietly tpoisson y if y>0, ll(0) `opt'
file write out "h_tpois|e|ll_0|" %20.15g (e(ll)) _n
quietly tnbreg y x i.f if y>0, ll(0) `opt'
lc lc_tnbreg factor
lc lc_tnbreg percent
quietly clogit yb x z i.f, group(g) `opt'
lc lc_clogit factor
lc lc_clogit percent
generate double lo = cond(mod(_n,3)==0, yt-.25, yt)
generate double hi = cond(mod(_n,3)==0, yt+.5, cond(mod(_n,3)==1, ., yt))
quietly intreg lo hi x z i.f, `opt'
file write out "intreg|e|sigma|" %20.15g (e(sigma)) _n
lc lc_intreg std

* hurdle: changes of the expected count and of pr(0), joint likelihood in mlexp
quietly mlexp (cond(y==0, ln(invlogit(-{z: z x f _cons})), ln(invlogit({z:})) + y*{c: x f _cons} - exp({c:}) - lngamma(y+1) - ln(1-exp(-exp({c:}))))), `opt'
estimates store hp
quietly summarize x
local sd = r(sd)
local up1 "at(x=generate(x)) at(x=generate(x+1))"
local up2 "at(x=generate(x)) at(x=generate(x+`sd'))"
local up3 "at(f=0) at(f=1)"
local e1 "invlogit(xb(z))*exp(xb(c))/(1-exp(-exp(xb(c))))"
local e2 "1-invlogit(xb(z))"
forvalues e = 1/2 {
    forvalues u = 1/3 {
        quietly margins, expression(`e`e'') `up`u'' post
        quietly lincom _b[2._at] - _b[1._at]
        matrix M = (r(estimate), r(se), _b[1._at], _b[2._at])
        putmat hur_`e'_`u' M
        quietly estimates restore hp
    }
}
file close out

* zero counts of zero-inflated models, predictions of a log regression
file open out using "`fix'/parts_m1_counts_Stata.csv", write text append
quietly zip y x i.f, inflate(z x) `opt'
predict double p0, pr(0)
quietly summarize p0
file write out "zeros|zip|sum|" %20.15g (r(sum)) _n
nlcom _b[inflate:x]/_b[y:x]
matrix N = r(b), r(V)
putmat nl_zip N
quietly zinb y x i.f, inflate(z x) `opt'
predict double q0, pr(0)
quietly summarize q0
file write out "zeros|zinb|sum|" %20.15g (r(sum)) _n
quietly logit yb x z i.f, `opt'
predict double pb
quietly summarize pb
file write out "zeros|hurdle|sum|" %20.15g (_N - r(sum)) _n
generate double ly = ln(1 + y) + .2*x
quietly regress ly x z i.f if g < 3
predict double xb if g == 3, xb
local s2 = e(rmse)^2
predict double e_ if e(sample), residuals
generate double ee = exp(e_)
quietly summarize ee
local duan = r(mean)
sort g, stable
generate double ln_ = exp(xb + `s2'/2)
generate double ld_ = exp(xb) * `duan'
quietly summarize ln_
file write out "lev|normal|mean|" %20.15g (r(mean)) _n
file write out "lev|normal|max|" %20.15g (r(max)) _n
quietly summarize ld_
file write out "lev|duan|mean|" %20.15g (r(mean)) _n
file write out "lev|duan|max|" %20.15g (r(max)) _n
levpredict lv_ , print
summarize lv_ if g == 3
file write out "lev|package|new|" %20.15g (r(mean)) _n
summarize lv_ if g < 3
file write out "lev|package|in|" %20.15g (r(mean)) _n

* changes in the expected duration
import delimited using "`fix'/ldv_margins_durations.csv", asdouble clear
stset t, failure(died)
quietly streg x i.f, distribution(weibull) time `opt'
mc mc_streg , stats(all)
matrix list T
file close out
