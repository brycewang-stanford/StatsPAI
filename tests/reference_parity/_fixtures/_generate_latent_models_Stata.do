* Reference for sp.gsem, sp.xtheckman, sp.mtreatreg and the two-response
* sp.fmm: Stata 18's gsem and xtheckman on latent_models.csv (written by
* _generate_latent_models_data.py), with tightened convergence criteria.
*
* The data must be sorted by panel: with unsorted data xtheckman (Stata 18.0)
* converges to another, lower "log likelihood" without a warning.
*
* The last cases use mtreatreg from SSC (P. Deb, 2009).
*
* Dumped per case: e(b), diag of e(V), e(ll), e(N), and sample means of the
* predictions or up to two margins calls.
*
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_latent_models_Stata.do
version 18
set type double
clear all
set more off
set processors 2

local DIR "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`DIR'/latent_models_Stata.json", write replace text
file write `fh' "{" _n `""stata_version": "`c(stata_version)'""'

capture program drop _wmat
program define _wmat
    args fh M
    local cn : colfullnames `M'
    file write `fh' `"{"names": ["'
    local j = 0
    foreach c of local cn {
        local ++j
        if `j' > 1 file write `fh' ", "
        file write `fh' `""`c'""'
    }
    file write `fh' "], " `""values": ["'
    forvalues i = 1/`=rowsof(`M')' {
        if `i' > 1 file write `fh' ", "
        file write `fh' "["
        forvalues j = 1/`=colsof(`M')' {
            if `j' > 1 file write `fh' ", "
            local v = `M'[`i', `j']
            if missing(`v') file write `fh' "null"
            else file write `fh' %20.13e (`v')
        }
        file write `fh' "]"
    }
    file write `fh' "]}"
end

global TOL "tolerance(1e-10) ltolerance(1e-13)"
capture program drop _case
program define _case
    * _case fh key "command" ["margins 1" "margins 2"] ; pred list in $PRED
    args fh key cmd m1 m2
    `cmd' nrtolerance(1e-12) $TOL
    assert e(converged) == 1
    tempname B V S
    matrix `B' = e(b)
    matrix `V' = vecdiag(e(V))
    file write `fh' "," _n `""`key'": {"ll": "' %24.17e (e(ll)) `", "N": "' (e(N))
    file write `fh' `", "b": "'
    _wmat `fh' `B'
    file write `fh' `", "V": "'
    _wmat `fh' `V'
    if `"$PRED"' != "" {
        local k = 0
        file write `fh' `", "predict": ["'
        foreach p in $PRED {
            local ++k
            if `k' > 1 file write `fh' ", "
            tempvar pv
            predict `pv', `p'
            file write `fh' "["
            forvalues i = 1/6 {
                if `i' > 1 file write `fh' ", "
                file write `fh' %20.13e (`pv'[`i'])
            }
            file write `fh' "]"
            drop `pv'
        }
        file write `fh' "]"
    }
    forvalues i = 1/2 {
        if `"`m`i''"' != "" {
            margins, `m`i''
            matrix `S' = r(b) \ vecdiag(r(V))
            file write `fh' `", "margins`i'": "'
            _wmat `fh' `S'
        }
    }
    file write `fh' "}"
    global PRED
end

import delimited using "`DIR'/latent_models.csv", clear case(preserve)
sort id, stable
xtset id

* ------------------------------------------------------------ xtheckman
global PRED `""psel" "ycond" "xb""'
_case `fh' xth "xtheckman y x w, select(s = x z)"
_case `fh' xth_robust "xtheckman y x w, select(s = x z) intpoints(12) vce(robust)"
_case `fh' xth_cluster "xtheckman y x w, select(s = x z) vce(cluster g)"

* ------------------------------------------------------------ gsem
* a count with an endogenous binary regressor, MUS 2e section 23.6
global PRED `""mu outcome(cnt) conditional(ebmeans)" "latent(L)""'
_case `fh' endog "gsem (cnt <- d x L@1, poisson) (d <- x z L, probit), vce(robust)"
_case `fh' endog_var1 "gsem (cnt <- d x L, poisson) (d <- x z L@1, probit), var(L@1) intpoints(12)"
* a factor with mixed items
global PRED `""latent(L)" "latent(L) se(LSE)""'
global PRED
_case `fh' factor "gsem (L -> y1@1 y2) (L -> y3, logit) (L -> y4, ologit), intpoints(12)"
_case `fh' mimic "gsem (L -> y1@1 y2) (L -> y3, probit) (L -> y4, oprobit) (L <- x z), vce(cluster g)" "dydx(x) predict(mu outcome(y3))"
* random intercepts shared by two responses, and free to differ
_case `fh' shared "gsem (c1 <- x M[id]@1, poisson) (b1 <- z M[id], logit), intpoints(7)" "dydx(x) predict(mu outcome(c1))"
_case `fh' two_re "gsem (c1 <- x M1[id]@1, poisson) (b1 <- z M2[id]@1, logit), cov(M1[id]*M2[id])"

* ------------------------------------------------------------ multinomial treatment
gen byte m1 = m == 1
gen byte m2 = m == 2
local T "(1.m <- x z w L1@1, mlogit) (2.m <- x z w L2@1, mlogit)"
local O "var(L1@1) var(L2@1) cov(L1*L2@0) intpoints(10)"
_case `fh' mt_nbreg "gsem (visits <- m1 m2 x L1 L2, nbreg) `T', `O'"
_case `fh' mt_nb1 "gsem (visits <- m1 m2 x L1 L2, family(nbinomial constant) link(log)) `T', `O'"
_case `fh' mt_gamma "gsem (cost <- m1 m2 x L1 L2, gamma) `T', `O' vce(robust)"
_case `fh' mt_normal "gsem (score <- m1 m2 x L1 L2) `T', `O'"

* ------------------------------------------------------------ latent classes
_case `fh' lc_poisson "gsem (k1 k2 <- x), poisson lclass(C 2) startvalues(randomid, draws(10) seed(1))"
_case `fh' lc_nbreg "gsem (k1 k2 <- x) (C <- z), nbreg lclass(C 2) lcinvariant(none) startvalues(randomid, draws(10) seed(1)) vce(robust)"
_case `fh' lc_mixed "gsem (k1 <- x, poisson) (y2 <- x), lclass(C 2) lcinvariant(none) startvalues(randomid, draws(10) seed(1))"

* ------------------------------------------------------------ SSC mtreatreg
* simulated maximum likelihood with 50 Halton draws; base category 2 (its
* default, the most frequent)
* one more Newton step than the criteria above ask for: without it the
* standard errors of ssc_negbin2 are off in the sixth digit
global TOL "tolerance(1e-14) ltolerance(1e-16)"
local M "mtreat(m = x z w) simulationdraws(50)"
_case `fh' ssc_negbin2 "mtreatreg visits x, `M' density(negbin2)"
_case `fh' ssc_gamma "mtreatreg cost x, `M' density(gamma) vce(robust)"
_case `fh' ssc_normal "mtreatreg score x, `M' density(normal)"
_case `fh' ssc_logit "mtreatreg y3 x, `M' density(logit)"

file write `fh' _n "}" _n
file close `fh'
