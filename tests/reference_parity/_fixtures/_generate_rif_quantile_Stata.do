* Stata 18: the quantile RIF of Rios-Avila's rif package (rifvar / rifhdreg
* 2.55), run as a black box, on data built to separate the rules it could use:
*   a  uniform, where the standard deviation is below IQR/1.349
*   b  rounded normal with ties at the quantiles
*   c  lognormal, where IQR/1.349 is below the standard deviation
* each without weights, with sampling weights and with frequency weights.
* rif may sit in a private folder: pass it as the argument.
*   stata-mp -b do _generate_rif_quantile_Stata.do [ado folder]
version 18
args adofolder
if "`adofolder'" != "" adopath ++ "`adofolder'"
set more off
set type double
set processors 2
clear
set seed 20261224
set obs 120
gen double a = round(runiform(0, 3), 1e-6)
gen double b = round(rnormal(2, 1), .1)
gen double c = round(exp(rnormal(0, .7)), 1e-6)
gen double w = round(runiform(.3, 4), .001)
gen double fw = 1 + floor(4 * runiform())
gen double x = round(.5 * b + rnormal(), 1e-6)
foreach v in a b c {
    foreach q in 10 50 85 {
        egen double u_`v'_`q' = rifvar(`v'), q(`q')
        egen double w_`v'_`q' = rifvar(`v'), q(`q') weight(w)
        egen double f_`v'_`q' = rifvar(`v'), q(`q') weight(fw)
    }
    egen double u_`v'_iqr = rifvar(`v'), iqr(25 75)
}
* rifhdreg uses the same RIF, for [aw], [pw] and [fw] alike
rifhdreg b x [pw = w], rif(q(50)) retain(chk)
assert reldif(chk, w_b_50) < 1e-14
drop chk
rifhdreg b x [fw = fw], rif(q(50)) retain(chk)
assert reldif(chk, f_b_50) < 1e-14
drop chk
format * %24.16g
export delimited using rif_quantile_Stata.csv, replace datafmt
