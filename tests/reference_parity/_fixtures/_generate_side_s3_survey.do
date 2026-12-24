* ---------------------------------------------------------------------------
* Stata 18 side of functions first compared with R: survey totals, jackknife
* replicate weights, poststratification, censoring weights, regime means.
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s3_survey.do
*
* from the repository root. Needs survwgt from SSC. Reads committed files:
* survey_replicate_data.csv, design2_poll.csv, design2_cells.csv,
* teffects_surv.csv, long_ipw.csv, long_tv.csv.
* ---------------------------------------------------------------------------
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
putopen side_s3_survey_Stata.csv

* ---- svy: total, with and without strata, clusters, fpc and a subpopulation
import delimited using "$SIDE_FIX/survey_replicate_data.csv", clear asdouble
gen fpc = 60
gen sub = x2 == 1
capture program drop puttot
program define puttot
    args key
    putbse `key'
    put `key'.df e(df_r)
    matrix T = r(table)
    forvalues j = 1/2 {
        put `key'.t.`j' T[3,`j']
        put `key'.p.`j' T[4,`j']
        put `key'.lb.`j' T[5,`j']
        put `key'.ub.`j' T[6,`j']
    }
    estat effects, deff
    matrix D = r(deff)
    put `key'.deff.1 D[1,1]
    put `key'.deff.2 D[1,2]
end
svyset [pw = w]
svy: total y x1
puttot tot.w
svyset psu [pw = w], strata(stratum)
svy: total y x1
puttot tot.sc
svy, subpop(sub): total y x1
puttot tot.sub
svyset psu [pw = w], strata(stratum) fpc(fpc)
svy: total y x1
puttot tot.fpc

* ---- jackknife weights: one line per PSU and replicate. survwgt ends
* with -svrset-, a command of its 2002 companion package that no longer
* exists; the weights are complete by then, hence -capture-.
capture survwgt create jkn, strata(stratum) psu(psu) weight(w) stem(kn_)
capture survwgt create jk1, psu(psu) weight(w) stem(k1_)
forvalues r = 1/20 {
    forvalues i = 1/20 {
        summarize kn_`r' if psu == `i', meanonly
        put jkn.`i'.`r' r(sum)
        summarize k1_`r' if psu == `i', meanonly
        put jk1.`i'.`r' r(sum)
    }
}
* the variance those weights give: delete-one jackknife, mse form, with the
* stratum multiplier (n_h - 1)/n_h = 1/2 (jkn) or 19/20 (jk1)
* svy keeps the replicates in single precision unless they are saved double
tempfile jk
svyset [pw = w], jkrweight(kn_*, multiplier(0.5))
svy jackknife, saving(`jk', double replace) mse: total y x1
putbse vjkn.total
svy jackknife, saving(`jk', double replace) mse: mean y x1
putbse vjkn.mean
svyset, clear
svyset [pw = w], jkrweight(k1_*, multiplier(0.95))
svy jackknife, saving(`jk', double replace) mse: total y x1
putbse vjk1.total
svy jackknife, saving(`jk', double replace) mse: mean y x1
putbse vjk1.mean

* ---- poststratified mean; model-based cells
import delimited using "$SIDE_FIX/design2_cells.csv", clear asdouble
tempfile cells pop
save `cells'
collapse (sum) n, by(pid age)
save `pop'
import delimited using "$SIDE_FIX/design2_poll.csv", clear asdouble
merge m:1 pid age using `pop', assert(match) nogen
egen cell = group(pid age)
gen one = 1
svyset [pw = one], poststrata(cell) postweight(n)
svy: mean score vote
put post.score _b[score]
put post.vote _b[vote]
encode pid, gen(pidn)
encode age, gen(agen)
logit vote i.pidn i.agen, tolerance(1e-14) ltolerance(0) nrtolerance(1e-14)
use `cells', clear
encode pid, gen(pidn)
encode age, gen(agen)
predict p, pr
summarize p [iw = n], meanonly
put post.logit.all r(mean)
levelsof region, local(rs)
foreach r of local rs {
    summarize p [iw = n] if region == "`r'", meanonly
    put post.logit.`r' r(mean)
}

* ---- censoring weights: Cox model of the censoring time, Breslow
import delimited using "$SIDE_FIX/teffects_surv.csv", clear asdouble
gen cens = 1 - event
stset time, failure(cens)
stcox z1 z2, breslow nohr tolerance(1e-14) ltolerance(0) nrtolerance(1e-14)
put ipcw.b1 _b[z1]
put ipcw.b2 _b[z2]
predict H, basechazard
predict xb, xb
stcox, estimate breslow
predict H0, basechazard
* survival just before the event time: carry the previous distinct time
gen long row = _n
sort time row
foreach v in H H0 {
    gen m`v' = 0
    forvalues i = 2/`=_N' {
        quietly replace m`v' = cond(time[`i'] == time[`i'-1], m`v'[`i'-1], `v'[`i'-1]) in `i'
    }
}
gen wu = cond(event == 1, exp(mH * exp(xb)), 0)
gen ws = cond(event == 1, exp(mH * exp(xb) - mH0), 0)
sort row
putvar ipcw.u wu
putvar ipcw.s ws

* ---- regime means: inverse-probability weights
import delimited using "$SIDE_FIX/long_ipw.csv", clear asdouble
bysort id (time): keep if _n == _N
logit a b, tolerance(1e-14) ltolerance(0) nrtolerance(1e-14)
predict ps, pr
gen w = cond(a == 1, 1 / ps, 1 / (1 - ps))
* regress, vce(robust) carries n/(n-k); take it off to get HC0
foreach s in 1 0 {
    regress y [pw = w] if a == `s', vce(robust)
    put ipw.`s'.b _b[_cons]
    put ipw.`s'.se "_se[_cons]*sqrt((e(N)-1)/e(N))"
}
regress y a [pw = w], vce(robust)
put ipw.d.b _b[a]
put ipw.d.se "_se[a]*sqrt((e(N)-2)/e(N))"

* ---- regime means: g-formula by iterated linear regressions
import delimited using "$SIDE_FIX/long_tv.csv", clear asdouble
reshape wide a l y, i(id) j(time)
foreach s in 1 0 {
    gen q = y2
    regress q b l0 a0 l1 a1 l2 a2
    replace a2 = `s'
    predict q2, xb
    regress q2 b l0 a0 l1 a1
    replace a1 = `s'
    predict q1, xb
    regress q1 b l0 a0
    replace a0 = `s'
    predict q0, xb
    summarize q0, meanonly
    put gf.`s' r(mean)
    drop q q2 q1 q0 a0 a1 a2 l0 l1 l2 y0 y1 y2 b
    import delimited using "$SIDE_FIX/long_tv.csv", clear asdouble
    reshape wide a l y, i(id) j(time)
}
file close fh
