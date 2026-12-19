* Stata side of the seed-replication study of sp.bayes_rd and sp.bayes_its
* (2026-12-20, package bayes1). Official Stata bayesmh, no user packages.
*
* The same posteriors as the PyMC models, written out:
*   coefficients ~ independent normal priors (bayesmh's normal(mean, VARIANCE))
*   sigma ~ HalfNormal(s)  <=>  sigma^2 ~ Gamma(shape 1/2, scale 2 s^2)
* Twenty seeds 1000 + 100000 k; 20,000 draws after 5,000 burn-in; the
* coefficients are drawn by Gibbs, the variance by adaptive
* Metropolis-Hastings. Writes bayes1_seed_Stata.csv (config, seed, posterior
* mean, sd and MCSE of the estimand).
*   stata-mp -b do _generate_bayes1_seed_Stata.do   (from this directory)

clear all
set type double
import delimited using bayes1_data.csv, clear
gen double t = _n - 1

* --- sharp RD: y on x1, cutoff 0, bandwidth 1.5, local linear
gen byte in_window = (x1 >= -1.5 & x1 <= 1.5)
gen double treated = (x1 >= 0)
gen double xc = x1
gen double txc = treated * xc

* --- interrupted time series: intervention at row position 35
summarize t, meanonly
gen double t_c = t - r(mean)
gen double post = (t >= 35)
gen double t_post = cond(t >= 35, t - 35, 0)

tempname fh
file open `fh' using bayes1_seed_Stata.csv, write replace
file write `fh' "config,seed,mean,sd,mcse" _n

forvalues k = 0/19 {
    local seed = 1000 + 100000 * `k'

    * rd, default priors: every coefficient N(0, 10^2), sigma HalfNormal(5)
    quietly bayesmh y treated xc txc if in_window, likelihood(normal({var})) ///
        prior({y:}, normal(0, 100)) prior({var}, gamma(0.5, 50)) ///
        block({y:}, gibbs) block({var}) ///
        mcmcsize(20000) burnin(5000) rseed(`seed')
    quietly bayesstats summary {y:treated}
    matrix M = r(summary)
    file write `fh' "rd,`seed'," %21.17g (M[1,1]) "," %21.17g (M[1,2]) "," %21.17g (M[1,3]) _n

    * its, default priors: level change N(0, 10^2), trend, slope change and
    * intercept N(0, 10^2), sigma HalfNormal(5)
    quietly bayesmh y post t_c t_post, likelihood(normal({var})) ///
        prior({y:}, normal(0, 100)) prior({var}, gamma(0.5, 50)) ///
        block({y:}, gibbs) block({var}) ///
        mcmcsize(20000) burnin(5000) rseed(`seed')
    quietly bayesstats summary {y:post}
    matrix M = r(summary)
    file write `fh' "its,`seed'," %21.17g (M[1,1]) "," %21.17g (M[1,2]) "," %21.17g (M[1,3]) _n
}
file close `fh'
file open `fh' using bayes1_seed_Stata_meta.txt, write replace
file write `fh' "Stata `c(stata_version)' `c(edition_real)' (born `c(born_date)'), official bayesmh" _n
file close `fh'
