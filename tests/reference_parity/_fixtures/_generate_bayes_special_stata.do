* Stata 18 posteriors of the models of sp.bayes_mvn, sp.bayes_heckman and
* sp.bayes_recurrent under the same priors. Run in this folder:
*   stata-mp -b do _generate_bayes_special_stata.do
* Writes bayes_special_stata.csv: model, parameter, mean, sd, mcse, median,
* lower, upper, ess.
version 18
set processors 1
set more off
cap file close h
file open h using bayes_special_stata.csv, write replace
file write h "model,parameter,mean,sd,mcse,median,lower,upper,ess" _n
cap program drop put
program put
    args model par name
    bayesstats summary `par'
    mat S = r(summary)
    bayesstats ess `par'
    mat E = r(ess)
    file write h "`model',`name'"
    forvalues j = 1/6 {
        file write h "," %18.10g (S[1,`j'])
    }
    file write h "," %12.4f (E[1,1]) _n
end

* 1. repeated measures, common coefficients, unstructured covariance
import delimited bayes_mvn_data.csv, clear
mat R = (1, .3, .2 \ .3, 2, .5 \ .2, .5, 1.5)
bayesmh (y1 = ({b0} + {b1}*0 + {b2}*x)) (y2 = ({b0} + {b1}*1 + {b2}*x)) ///
    (y3 = ({b0} + {b1}*2 + {b2}*x)), likelihood(mvnormal({S, matrix})) ///
    prior({b0} {b1} {b2}, normal(0, 4)) prior({S, matrix}, iwishart(3, 6, R)) ///
    block({b0} {b1} {b2}) block({S, matrix}, gibbs) ///
    mcmcsize(40000) burnin(5000) thinning(5) rseed(17)
put mvn {b0} Intercept
put mvn {b1} t
put mvn {b2} x
put mvn {S_1_1} S11
put mvn {S_2_1} S12
put mvn {S_3_1} S13
put mvn {S_2_2} S22
put mvn {S_3_2} S23
put mvn {S_3_3} S33

* 2. selection model: the prior of (rho, sigma) is that of sp.bayes_heckman,
* w = sigma^2 / cosh(athrho)^2 ~ IG(2, 1) and sinh(athrho) ~ N(0, 1).
* bayesmh adds the logdensity of a joint prior once for every parameter it
* names, two here, so the expression carries a factor of one half.
import delimited bayes_heckman_data.csv, clear
bayes, prior({y:} {s:}, normal(0, 100)) ///
    prior({athrho} {lnsigma}, logdensity(0.5*(-0.5*sinh({athrho})^2 ///
        + ln(cosh({athrho})) - 2*(2*{lnsigma} - 2*ln(cosh({athrho}))) ///
        - cosh({athrho})^2*exp(-2*{lnsigma})))) ///
    mcmcsize(40000) burnin(5000) thinning(5) rseed(18): heckman y x, select(s = x z)
put heckman {y:_cons} Intercept
put heckman {y:x} x
put heckman {s:_cons} select:Intercept
put heckman {s:x} select:x
put heckman {s:z} select:z
put heckman (exp({lnsigma})) sigma
put heckman (tanh({athrho})) rho

* 3. recurrent events in gap time: Weibull hazard, normal frailty
import delimited bayes_recurrent_data.csv, clear
gen double gap = stop - start
stset gap, failure(event)
bayes, prior({_t:}, normal(0, 10)) prior({ln_p}, logdensity(2*{ln_p} - exp({ln_p}))) ///
    prior({U0:sigma2}, igamma(2, 0.5)) ///
    mcmcsize(40000) burnin(5000) thinning(5) rseed(19): ///
    mestreg x || id:, distribution(weibull) nohr
put gap {_t:_cons} Intercept
put gap {_t:x} x
put gap (exp({ln_p})) shape
put gap (sqrt({U0:sigma2})) sd:frailty

* 4. the same model in calendar time, with delayed entry
stset stop, failure(event) enter(start) id(id) exit(time .)
cap noi mestreg x || id:, distribution(weibull) nohr
file close h
