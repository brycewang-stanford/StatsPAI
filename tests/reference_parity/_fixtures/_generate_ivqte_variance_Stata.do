* Reference numbers for tests/reference_parity/test_ivqte_variance_parity.py:
* the standard errors of ivqte, variance for unconditional exogenous effects.
* Stata 18 MP, ivqte 2.1.15 (Stata Journal 10-3), kdens (SSC).
* Data: ivqte_weights.csv, written by _generate_ivqte_weights_Stata.do. "grid" is
* the outcome in steps of 1/256, "ties" in steps of 1/4, "tails" its cube in
* steps of 1/64 (the interquartile range then sets the bandwidth of the
* densities); "raw" is the outcome itself.
* Rounding in ivqte: it holds the propensity score as a float, and it adds two
* coefficients to get the quantile of the treated, so that the last bit of the
* sum decides whether the observation at the quantile counts as below it.
* Run in this folder: stata-mp -b do _generate_ivqte_variance_Stata.do
version 18
set processors 2
import delimited using ivqte_weights.csv, clear asdouble
rename y raw
gen double grid = round(raw*256)/256
gen double ties = round(raw*4)/4
gen double tails = round(raw^3*64)/64
file open out using ivqte_variance_Stata.csv, write replace text
file write out "outcome,trim,tau,estimate,se" _n
foreach v in grid ties tails raw {
    foreach t in 0 .001 .05 .1 {
        ivqte `v' (dd), quantiles(.1 .25 .5 .75 .9) continuous(x) dummy(b) trim(`t') variance
        local i = 0
        foreach q in .1 .25 .5 .75 .9 {
            local ++i
            file write out "`v',`t',`q'," %21.15g (_b[Quantile_`i']) "," %21.15g (_se[Quantile_`i']) _n
        }
    }
}
file close out
which ivqte
