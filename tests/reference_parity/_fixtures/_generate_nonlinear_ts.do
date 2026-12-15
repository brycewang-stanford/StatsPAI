* Reference values for the nonlinear time-series models from Stata.
* Input nonlinear_ts_data.csv, output nonlinear_ts_stata.csv (item, pos, value).
* Run in this folder: stata-mp -b do _generate_nonlinear_ts.do
version 18
clear all
set processors 2
set type double
capture program drop put
tempname h
global H `h'
file open $H using nonlinear_ts_stata.csv, write replace text
file write $H "item,pos,value" _n
program put
    args item M
    local n = colsof(`M')
    forvalues j = 1/`n' {
        file write $H "`item',`j'," %24.17g (el(`M',1,`j')) _n
    }
end
program keep_est
    args item
    tempname b V s L
    matrix `b' = e(b)
    matrix `V' = e(V)
    mata: st_matrix("`s'", sqrt(diagonal(st_matrix("`V'")))')
    put `item'_b `b'
    put `item'_se `s'
    if e(ll) < . {
        matrix `L' = e(ll)
        put `item'_ll `L'
    }
end
matrix v = c(stata_version)
put version v
import delimited nonlinear_ts_data.csv, clear asdouble
gen t = _n
tsset t

* LSTAR and ESTAR by nl
gen l1 = L.star
gen l2 = L2.star
local f (star = ({a0=-1.5}+{a1=.6}*l1+{a2=-.3}*l2)*(1-invlogit({g=2.5}*(l2-{c=.2}))) + ({b0=1.6}+{b1=.2}*l1+{b2=-.4}*l2)*invlogit({g}*(l2-{c})))
nl `f' if !missing(star, l2), eps(1e-14)
keep_est lstar
matrix RR = e(rss)
put lstar_rss RR
nl `f' if !missing(star, l2), eps(1e-14) vce(robust)
keep_est lstar_robust
gen e1 = L.estar
nl (estar = ({a0=0}+{a1=1.1}*e1)*exp(-{g=.8}*(e1-{c=0})^2) + ({b0=.3}+{b1=.2}*e1)*(1-exp(-{g}*(e1-{c})^2))) if !missing(estar, e1), eps(1e-14)
keep_est estar
matrix RR = e(rss)
put estar_rss RR

* auxiliary regression of the linearity test, order 2, delay 1
foreach j of numlist 1/3 {
    gen a`j' = l1*l1^`j'
    gen b`j' = l2*l1^`j'
}
regress star l1 l2 a1 a2 a3 b1 b2 b3
test a1 a2 a3 b1 b2 b3
matrix RR = (r(F), r(df), r(df_r), r(p))
put star_test RR

* the same for two equations: Rao's F for Wilks' lambda
gen x1 = L.sv_a
gen x2 = L.sv_b
foreach j of numlist 1/3 {
    gen p`j' = x1*x2^`j'
    gen q`j' = x2*x2^`j'
}
manova sv_a sv_b = c.x1 c.x2 c.p1 c.p2 c.p3 c.q1 c.q2 c.q3 if !missing(x1)
manovatest c.p1 c.p2 c.p3 c.q1 c.q2 c.q3
matrix w = r(stat)
matrix RR = w[1, 1...]
put stvar_test RR

* VAR(1) with a logistic transition and one covariance matrix
nlsur (sv_a = ({a0=-.57}+{a1=.65}*x1+{a2=-.33}*x2)*(1-invlogit({g=2.3}*(x2-{c=.28}))) + ({a3=.85}+{a4=-.22}*x1+{a5=.2}*x2)*invlogit({g}*(x2-{c}))) (sv_b = ({b0=1.46}+{b1=.19}*x1+{b2=.32}*x2)*(1-invlogit({g}*(x2-{c}))) + ({b3=-1.6}+{b4=.33}*x1+{b5=.62}*x2)*invlogit({g}*(x2-{c}))) if !missing(sv_a, x1), ifgnls eps(1e-12) ifgnlseps(1e-14)
keep_est stvar

* threshold VECM at a given threshold: robust standard errors
gen w1 = L.tv_a - L.tv_b
gen low = w1 <= -0.803042
gen da = D.tv_a
gen db = D.tv_b
gen k0 = low
gen kw = low*w1
gen ka = low*L.da
gen kb = low*L.db
gen h0 = 1 - low
gen hw = h0*w1
gen ha = h0*L.da
gen hb = h0*L.db
foreach y in a b {
    regress d`y' kw k0 ka kb hw h0 ha hb if !missing(ka), noconstant
    keep_est tvecm_`y'
    regress d`y' kw k0 ka kb hw h0 ha hb if !missing(ka), noconstant vce(robust)
    keep_est tvecm_`y'_robust
}

* random-coefficient AR(2) and CHARMA(2) with an AR(1) mean
gen r1 = L.rca
gen r2 = L2.rca
local f (ln(normalden(rca, {b0}+{b1}*r1+{b2}*r2, sqrt({s2=1}+{w11=.2}*r1^2+2*{w21=0}*r1*r2+{w22=.05}*r2^2))))
mlexp `f' if !missing(rca, r2), tol(1e-12) nrtol(1e-12)
keep_est rcar
mlexp `f' if !missing(rca, r2), tol(1e-12) nrtol(1e-12) vce(robust)
keep_est rcar_robust
gen c1 = L.charma
gen c2 = L2.charma
gen c3 = L3.charma
mlexp (ln(normalden(charma, {c=.5}+{f=.4}*c1, sqrt({s2=1}+{w11=.3}*(c1-{c}-{f}*c2)^2+2*{w21=.1}*(c1-{c}-{f}*c2)*(c2-{c}-{f}*c3)+{w22=.1}*(c2-{c}-{f}*c3)^2)))) if !missing(charma, c3), tol(1e-12) nrtol(1e-12)
keep_est charma

* price changes: two logits and two geometric regressions
gen A = tick != 0 if !missing(tick)
gen D = sign(tick)
gen S = abs(tick)
gen U = D == 1
logit A L.A tick_x, tol(1e-14) ltol(0) nrtol(1e-14)
keep_est activity
logit A L.A tick_x, vce(robust) tol(1e-14) ltol(0) nrtol(1e-14)
keep_est activity_robust
logit U L.D if A == 1 & !missing(L.D), tol(1e-14) ltol(0) nrtol(1e-14)
keep_est direction
foreach s in 1 -1 {
    local nm = cond(`s' == 1, "size_up", "size_down")
    mlexp (ln(invlogit({b1}*L.S+{b0}))+(S-1)*ln(1-invlogit({b1}*L.S+{b0}))) if D == `s' & !missing(L.S), tol(1e-12) nrtol(1e-12)
    keep_est `nm'
}
file close $H
