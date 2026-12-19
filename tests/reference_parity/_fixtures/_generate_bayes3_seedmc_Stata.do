* Third Bayesian seed-replication round, Stata side (parity round 2026-12-20,
* package blocked). K = 20 runs of bayes: streg on data split at the
* cutpoints, seeds 1000 + 100000 k; the model and priors of
* sp.bayes_cox(baseline='piecewise'). The protocol and the margins are in
* _generate_bayes3_seedmc_py.py, written before either side was run.
*   stata-mp -b do _generate_bayes3_seedmc_Stata.do
clear all
set type double
version 18
import delimited "bayes3_survival.csv", clear asdouble
stset time, failure(died) id(id)
stsplit piece, at(0.4 1.0)
generate byte p1 = piece == 0
generate byte p2 = piece == float(0.4) | abs(piece - 0.4) < 1e-6
generate byte p3 = abs(piece - 1.0) < 1e-6
assert p1 + p2 + p3 == 1
* Level h ~ Gamma(2, rate 2): the density of g = log(h) is proportional to
* exp(2 g - 2 exp(g)).
tempname fh
file open `fh' using "bayes3_cox_Stata.csv", write replace
file write `fh' "seed,name,mean,sd,stata_version" _n
forvalues k = 1/20 {
    local seed = 1000 + 100000 * `k'
    quietly bayes, rseed(`seed') mcmcsize(20000) burnin(5000)                 ///
        prior({_t:x z}, normal(0, 100))                                       ///
        prior({_t:p1}, logdensity(2*{_t:p1} - 2*exp({_t:p1})))                ///
        prior({_t:p2}, logdensity(2*{_t:p2} - 2*exp({_t:p2})))                ///
        prior({_t:p3}, logdensity(2*{_t:p3} - 2*exp({_t:p3})))                ///
        block({_t:x z}) block({_t:p1}) block({_t:p2}) block({_t:p3}):         ///
        streg x z p1 p2 p3, distribution(exponential) nohr noconstant
    quietly bayesstats summary {_t:x} {_t:z} (h1: exp({_t:p1}))               ///
        (h2: exp({_t:p2})) (h3: exp({_t:p3}))
    matrix S = r(summary)
    local i = 0
    foreach nm in x z h1 h2 h3 {
        local ++i
        file write `fh' "`seed',`nm'," %21.17g (S[`i', 1]) "," %21.17g (S[`i', 2]) ",`c(stata_version)'" _n
    }
}
file close `fh'
