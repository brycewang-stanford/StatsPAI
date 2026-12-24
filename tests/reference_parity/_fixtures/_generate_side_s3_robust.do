* ---------------------------------------------------------------------------
* Stata side of sp.hurdle, sp.sqreg and sp.ltsreg (first compared with R pscl,
* quantreg and robustbase).
*
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s3_robust.do
*
* from the repository root. Needs robreg and moremata (SSC). side_s3_lts_data.csv
* holds the three data sets of lts_robustbase.json in one file.
* ---------------------------------------------------------------------------
global SIDE_FIX "tests/reference_parity/_fixtures"
do "$SIDE_FIX/_side_s3_put.do"
putopen side_s3_robust_Stata.csv

* ----- hurdle: a logit for y > 0 and a zero-truncated count model -----------
import delimited using "$SIDE_FIX/glm_ext_data.csv", clear asdouble
gen byte pos = ycount > 0
gen int g = mod(_n, 30)
global hard tolerance(1e-13) ltolerance(1e-14) nrtolerance(1e-13)
foreach v in oim robust {
    local o = cond("`v'" == "oim", "", "vce(robust)")
    logit pos x1 x2, `o' $hard
    putbse hu.`v'.zero
    put hu.`v'.zero.ll e(ll)
    tpoisson ycount x1 x2 if pos, ll(0) `o' $hard
    putbse hu.`v'.poisson
    put hu.`v'.poisson.ll e(ll)
    put hu.`v'.poisson.N e(N)
}
logit pos x1 x2, vce(cluster g) $hard
putbse hu.cluster.zero
tpoisson ycount x1 x2 if pos, ll(0) vce(cluster g) $hard
putbse hu.cluster.poisson
* both parts at once: one covariance, clusters shared
logit pos x1 x2, $hard
estimates store z
tpoisson ycount x1 x2 if pos, ll(0) $hard
estimates store c
suest z c
putbse hu.suest
suest z c, vce(cluster g)
putbse hu.suestcl
* overdispersed counts
import delimited using "$SIDE_FIX/b7_count_data.csv", clear asdouble
gen byte pos = yh > 0
logit pos x1 x2, $hard
putbse hu.nb.zero
put hu.nb.zero.ll e(ll)
tnbreg yh x1 x2 if pos, ll(0) $hard
putbse hu.nb.mean
put hu.nb.mean.ll e(ll)
tnbreg yh x1 x2 if pos, ll(0) dispersion(constant) $hard
putbse hu.nb.constant
put hu.nb.constant.ll e(ll)

* ----- sqreg: the estimates; the analytic errors are those of qreg ----------
import delimited using "$SIDE_FIX/sqreg_data.csv", clear asdouble
set seed 1
sqreg y x1 x2 x3, quantiles(.1 .25 .5 .75 .9) reps(20)
putbse sq.all
foreach q in 10 25 50 75 90 {
    qreg y x1 x2 x3, quantile(`q')
    putbse sq.q`q'
}

* ----- ltsreg ---------------------------------------------------------------
import delimited using "$SIDE_FIX/side_s3_lts_data.csv", clear asdouble varnames(1)
foreach s in stackloss starsCYG syn {
    local x = cond("`s'" == "stackloss", "x1 x2 x3", cond("`s'" == "syn", "x1 x2", "x1"))
    foreach bp in 50 25 {
        set seed 1
        robreg lts y `x' if set == "`s'", bp(`bp') nsamp(3000) nkeep(500) csteps(20)
        put lts.`s'`bp'.n e(N)
        put lts.`s'`bp'.h e(h)
        put lts.`s'`bp'.crit e(crit)
        put lts.`s'`bp'.s0 e(s0)
        matrix b = e(b)
        matrix b = b[1, "LTS:"]
        putmat lts.`s'`bp'.raw b
        * the reweighting step: least squares on the rows whose residual over the
        * raw scale is inside the central 97.5 per cent of the normal
        capture drop kept res
        predict double res, residuals
        gen byte kept = abs(res) <= invnormal(.9875) * e(s0) if set == "`s'"
        regress y `x' if kept == 1 & set == "`s'"
        put lts.`s'`bp'.kept e(N)
        putbse lts.`s'`bp'.rls
    }
}
file close fh
