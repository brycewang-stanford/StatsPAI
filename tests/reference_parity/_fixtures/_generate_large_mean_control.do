* Stata 18: least squares and count / binary models with a control whose mean
* is very large beside its spread (a Unix timestamp).
*
* Moving the origin of a control changes the constant and nothing else, so the
* slopes, their standard errors and the slope F test of the shifted model are
* those of `sec0`, on which Stata's arithmetic is safe. The plain model is run
* on `sec` as well: -regress- centres the columns for the coefficients and the
* conventional variance. Its robust and cluster variances do not and lose all
* digits on `sec` (the last block records them for the note in the test).
*
* Usage: stata-mp -b do _generate_large_mean_control.do   (in this folder)
version 18
import delimited using stata_more_commands_data.csv, clear asdouble case(preserve)
keep if !missing(y, x1, x2, cnt, bb, id)
* a dyadic fraction, so that adding the origin is exact in double precision
gen double sec0 = round(1024 * x2) / 1024
gen double sec  = sec0 + 1700000000
gen double w = 1 + mod(id, 3)
gen cl = mod(id, 12)
gen long obs = _n
tsset obs
file open o using large_mean_control_Stata.csv, write replace
file write o "key,value" _n
program define put_row
    args key
    foreach v in x1 $T {
        file write o "`key'.b.`=cond("`v'"=="x1","x1","sec")'," %21.0g (_b[`v']) _n
        file write o "`key'.se.`=cond("`v'"=="x1","x1","sec")'," %21.0g (_se[`v']) _n
    }
end
global T sec
regress y x1 sec
put_row raw_nonrobust
global T sec0
regress y x1 sec0
put_row nonrobust
file write o "nonrobust.F," %21.0g (e(F)) _n
regress y x1 sec0, vce(robust)
put_row robust
file write o "robust.F," %21.0g (e(F)) _n
regress y x1 sec0, vce(hc2)
put_row hc2
regress y x1 sec0, vce(hc3)
put_row hc3
regress y x1 sec0, vce(cluster cl)
put_row cluster
file write o "cluster.F," %21.0g (e(F)) _n
regress y x1 sec0 [aw=w]
put_row aw
regress y x1 sec0 [aw=w], vce(cluster cl)
put_row aw_cluster
newey y x1 sec0, lag(2)
put_row newey
poisson cnt x1 sec0, vce(robust) tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
put_row poisson
logit bb x1 sec0, vce(cluster cl) tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
put_row logit
* the likelihood commands omit `sec' for collinearity and say so
poisson cnt x1 sec, vce(robust) tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
file write o "raw_poisson.b.x1," %21.0g (_b[x1]) _n
file write o "raw_poisson.se.x1," %21.0g (_se[x1]) _n
logit bb x1 sec, vce(cluster cl) tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
file write o "raw_logit.b.x1," %21.0g (_b[x1]) _n
file write o "raw_logit.se.x1," %21.0g (_se[x1]) _n
regress y x1 sec, vce(robust)
file write o "raw_robust.se.x1," %21.0g (_se[x1]) _n
regress y x1 sec, vce(cluster cl)
file write o "raw_cluster.se.x1," %21.0g (_se[x1]) _n
file close o
