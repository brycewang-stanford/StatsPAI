* Reference values for tests/reference_parity/test_bayes_extensions_parity.py
* Run inside this folder: stata-mp -b do _generate_bayes_extensions_stata.do
version 18
set processors 2
clear all
set seed 20261214
set obs 120
gen double x = round(rnormal(), .0001)
gen double z = round(rnormal(), .0001)
gen double u = rnormal()
gen double y = round(.5 + .8*x - .4*z + rt(4), .0001)
gen byte d = cond(.6*x + z + u < -.6, 0, cond(.6*x + z + u < .6, 1, 2))
gen double ys = round(.3*x + .6*(d==1) + 1.1*(d==2) + .5*u + rnormal(), .0001)
gen byte yo = cond(ys < 0, 0, cond(ys < 1, 1, 2))
gen byte b = (.5 + x + rlogistic() > 0)
gen byte c = rpoisson(exp(.3 + .4*x))
drop u
export delimited using bayes_extensions_data.csv, replace datafmt

tempname h
file open `h' using bayes_extensions_stata.csv, write text replace
file write `h' "model,parameter,mean,sd,mcse" _n
file write `h' "version,`c(stata_version)',`c(born_date)',," _n

capture program drop keepsum
program keepsum
    args h model
    * r(summary): mean, sd, mcse, median, cri
    qui bayesstats summary
    tempname S
    matrix `S' = r(summary)
    local rn : rowfullnames `S'
    local i = 0
    foreach r of local rn {
        local ++i
        file write `h' "`model',`r'," %21.16g (`S'[`i',1]) "," ///
            %21.16g (`S'[`i',2]) "," %21.16g (`S'[`i',3]) _n
    }
end

local opt mcmcsize(40000) burnin(5000) rseed(17) nomodelsummary notable noheader
* Student-t errors with the degrees of freedom estimated
bayesmh y x z, likelihood(t({var}, {df})) ///
    prior({y:}, normal(0, 100)) prior({var}, igamma(1.5, 1.5)) ///
    prior({df}, exponential(25)) block({var}) block({df}) `opt' thinning(3)
keepsum `h' t_dof
* priors by coefficient
bayes, prior({y:x}, laplace(0, .3)) prior({y:z}, cauchy(0, .2)) ///
    prior({y:_cons}, normal(0, 25)) prior({sigma2}, igamma(1, 1)) ///
    block({sigma2}) `opt' thinning(3): regress y x z
keepsum `h' normal_priors
bayes, prior({b:x}, t(0, .25, 3)) prior({b:_cons}, flat) `opt' thinning(3): ///
    logit b x
keepsum `h' logit_priors
bayes, prior({c:x z}, laplace(0, .1)) prior({c:_cons}, normal(0, 4)) `opt' ///
    thinning(3): poisson c x z
keepsum `h' poisson_priors
* cutpoints with priors of their own
bayes, prior({yo:x}, normal(0, 4)) prior({cut1}, normal(0, 1)) ///
    prior({cut2}, normal(1, .25)) `opt' thinning(3): ologit yo x
keepsum `h' ologit_cuts
* known-form heteroskedasticity: variance sigma2 * exp(gamma * z)
bayesmh y x, likelihood(normal({s2}*exp({g}*z))) prior({y:}, normal(0, 100)) ///
    prior({s2}, igamma(1, 1)) prior({g}, normal(0, 1)) block({s2}) block({g}) ///
    `opt' thinning(3)
keepsum `h' variance_exp

* ordered treatment, maximum likelihood
eoprobit yo x, entreat(d = x z, nointeract nocutsinteract) nolog
matrix B = e(b)
local rn : colfullnames B
local i = 0
foreach r of local rn {
    local ++i
    file write `h' "eoprobit,`r'," %21.16g (B[1,`i']) ",," _n
}
file write `h' "eoprobit,ll," %21.16g (e(ll)) ",," _n
eregress ys x, entreat(d = x z, nointeract) nolog
matrix B = e(b)
local rn : colfullnames B
local i = 0
foreach r of local rn {
    local ++i
    file write `h' "eregress,`r'," %21.16g (B[1,`i']) ",," _n
}
file write `h' "eregress,ll," %21.16g (e(ll)) ",," _n
file close `h'
