* Synthetic counts for the b7 count-model references (Stata 18 MP).
*     do _generate_b7_count_data.do
* writes b7_count_data.csv: 600 rows; y NB2, yg NB2 whose ln(alpha) depends
* on z1, yz with structural zeros, yh heaped at multiples of 5, (b1, b2) with
* a common Poisson shock, yw generalized Waring, yzw the same with zeros, yf
* and yzf the same for Famoye's generalized negative binomial.
version 18
clear all
set processors 2
set seed 20261214
set obs 600
gen double x1 = rnormal()
gen double x2 = runiform() < .4
gen double z1 = runiform()
gen long id = ceil(_n/5)
gen double expo = 1 + 3*runiform()
gen double mu = exp(.4 + .4*x1 - .3*x2)
gen double g = rgamma(1/.6, .6)
gen long y = rpoisson(mu*g)
gen double a2 = exp(-1 + 1*z1)
gen double g2 = rgamma(1/a2, a2)
gen long yg = rpoisson(mu*g2)
gen long yz = cond(runiform() < invlogit(-1+1.2*z1), 0, rpoisson(mu*g))
gen long yh = cond(runiform()<.25, 5*rpoisson(3*mu/5), rpoisson(3*mu*g))
gen double xi = rpoisson(.5)
gen long b1 = rpoisson(mu) + xi
gen long b2 = rpoisson(exp(.1 - .3*x1 + .5*z1)) + xi
foreach v in x1 x2 z1 expo {
    replace `v' = round(`v', 1e-8)
}
set seed 4711
replace mu = exp(.9 + .4*x1 - .3*x2)
gen double v = rbeta(3.5, 2)
gen double lam = rgamma(mu*2.5/2, (1-v)/v)
gen long yw = rpoisson(lam)
gen long yzw = cond(runiform() < invlogit(-1+1.2*z1), 0, rpoisson(lam))
* yf: Famoye's distribution with phi = 1.5, theta = 2, drawn by inversion
set seed 815
gen double u = runiform()
gen double pf = mu/(2 + 1.5*mu)
gen double cdf = 0
gen long yf = .
quietly forvalues k = 0/400 {
    replace cdf = cdf + exp(ln(2) - ln(2 + 1.5*`k') + lngamma(3 + 1.5*`k') ///
        - lngamma(`k' + 1) - lngamma(3 + .5*`k') + `k'*ln(pf) ///
        + (2 + .5*`k')*ln(1 - pf))
    replace yf = `k' if yf == . & u <= cdf
}
replace yf = 401 if yf == .
gen long yzf = cond(runiform() < invlogit(-1+1.2*z1), 0, yf)
keep x1 x2 z1 id expo y yg yz yh b1 b2 yw yzw yf yzf
order id x1 x2 z1 expo
format x1 x2 z1 expo %12.8f
export delimited using b7_count_data.csv, replace datafmt
