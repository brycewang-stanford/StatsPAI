* Second side (Stata) of the MCMC diagnostics, 2026-12-24, line s2.
* Three chains of 700 draws of a logit; the draws themselves are part of the
* fixture, so both programs summarise the same numbers. 700 and the levels
* 87.3 and 95 make n * q fractional, 80 makes it whole.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s2_bayesdiag_Stata.do
clear all
set processors 1
set type double
version 18
global FX tests/reference_parity/_fixtures
do $FX/_side_s2_put.do
tempname h
global S2H "s2h"
file open s2h using $FX/side_s2_bayesdiag_Stata.csv, write replace
file write s2h "key,value" _n
import delimited using $FX/bayes2_seedmc_data.csv, clear asdouble
tempfile sim
bayesmh b x1 x2, likelihood(logit) prior({b:}, normal(0, 100)) ///
    mcmcsize(700) burnin(500) nchains(3) rseed(11) saving(`sim')
foreach lev in 80 87.3 95 {
    foreach kind in eq hpd {
        local o = cond("`kind'" == "hpd", "hpd", "")
        quietly bayesstats summary, clevel(`lev') `o' sepchains
        forvalues c = 1/3 {
            matrix M = r(summary_chain`c')
            putm `kind'`lev'_`c' M
        }
        quietly bayesstats summary, clevel(`lev') `o'
        matrix M = r(summary)
        putm `kind'`lev'_all M
    }
}
quietly bayesstats ess, sepchains
forvalues c = 1/3 {
    matrix M = r(ess_chain`c')
    putm ess_`c' M
}
quietly bayesstats ess
matrix M = r(ess)
putm ess_all M
quietly bayesstats grubin
foreach m in Rc B W V t_df {
    matrix M = r(`m')
    putm grubin_`m' M
}
file close s2h
use `sim', clear
expand _frequency
sort _chain _index
rename (eq1_p1 eq1_p2 eq1_p3) (x1 x2 cons)
format x1 x2 cons %21.17g
keep _chain x1 x2 cons
rename _chain chain
export delimited using $FX/side_s2_bayesdiag_chains.csv, replace datafmt
