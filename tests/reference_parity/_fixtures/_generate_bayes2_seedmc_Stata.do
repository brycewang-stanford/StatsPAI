* Seed-replication study, Stata side (parity round 2026-12-20, package
* bayes2). K = 20 runs of bayesmh per model, seeds 1e5 apart; posterior mean
* and sd of every parameter per run.
*   stata-mp -b do _generate_bayes2_seedmc_Stata.do
clear all
set type double
version 18
import delimited "bayes2_seedmc_data.csv", clear asdouble
tempname fh
file open `fh' using "bayes2_seedmc_Stata.csv", write replace
file write `fh' "case,seed,name,mean,sd,stata_version" _n
forvalues k = 1/20 {
    local seed = 100000 * `k'
    * logit with N(0, 100) priors: the posterior sp.bayes_custom is given
    quietly bayesmh b x1 x2, likelihood(logit) prior({b:}, normal(0, 100)) ///
        mcmcsize(20000) burnin(2500) rseed(`seed')
    quietly bayesstats summary
    matrix S = r(summary)
    local rn : rownames S
    local i = 0
    foreach nm of local rn {
        local ++i
        file write `fh' "custom,`seed',`nm'," %21.17g (S[`i', 1]) "," %21.17g (S[`i', 2]) ",`c(stata_version)'" _n
    }
    * growth curve: the model of sp.bayes_nl, error variance sigma2
    quietly bayesmh size = ({a} - {b} * {g}^age), likelihood(normal({sigma2})) ///
        prior({a} {b}, normal(0, 100)) prior({g}, uniform(0.5, 1))            ///
        prior({sigma2}, igamma(2, 0.05)) block({sigma2})                      ///
        initial({a} 2.6 {b} 1 {g} 0.85 {sigma2} 0.01)                         ///
        mcmcsize(20000) burnin(2500) rseed(`seed')
    quietly bayesstats summary
    matrix S = r(summary)
    local rn : rownames S
    local i = 0
    foreach nm of local rn {
        local ++i
        file write `fh' "nl,`seed',`nm'," %21.17g (S[`i', 1]) "," %21.17g (S[`i', 2]) ",`c(stata_version)'" _n
    }
}
file close `fh'
