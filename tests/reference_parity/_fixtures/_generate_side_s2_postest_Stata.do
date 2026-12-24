* Stata numbers for sp.predictions / comparisons / slopes / hypotheses and
* sp.profile_ci, whose other reference is R. Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s2_postest_Stata.do
* margins, lincom, nlcom (Stata 18) and pllf (Stata Journal st0132).
* Reads marginaleffects_data.csv; writes side_s2_postest_Stata.csv.
version 18
set processors 1
set more off
set type double
global fx "tests/reference_parity/_fixtures"
run "$fx/_side_s2_put.do"
global S2H s2h
file open s2h using "$fx/side_s2_postest_Stata.csv", write replace
file write s2h "key,value" _n
import delimited using "$fx/marginaleffects_data.csv", clear asdouble

program define cells
    args m
    * mean changes are taken between fixed points around the sample mean of x
    quietly summarize x if e(sample), detail
    local a = r(mean) - r(sd) / 2
    local b = r(mean) + r(sd) / 2
    local a2 = r(mean) - r(sd)
    local b2 = r(mean) + r(sd)
    local mn = r(min)
    local mx = r(max)
    quietly margins
    putt `m'.avg
    quietly margins, over(g)
    putt `m'.avg_g
    forvalues i = 1/5 {
        quietly margins if _n == `i'
        putt `m'.row`i'
        quietly margins if _n == `i', dydx(x)
        putt `m'.slope`i'
        quietly margins if _n == `i', at(x = generate(x)) at(x = generate(x + 1)) ///
            contrast(atcontrast(r) effects)
        putt `m'.comp`i'
    }
    quietly margins, dydx(*)
    putt `m'.dydx
    foreach s in eyex eydx dyex {
        quietly margins, `s'(x)
        putt `m'.`s'
    }
    quietly margins, dydx(x) over(g)
    putt `m'.dydx_g
    quietly margins [aw=w], dydx(x)
    putt `m'.dydx_w
    quietly margins, at(x = generate(x)) at(x = generate(x + 5)) contrast(atcontrast(r) effects)
    putt `m'.x5
    quietly margins, at(x = (`a' `b')) contrast(atcontrast(r) effects)
    putt `m'.sd
    quietly margins, at(x = (`a2' `b2')) contrast(atcontrast(r) effects)
    putt `m'.2sd
    quietly margins, at(x = (`mn' `mx')) contrast(atcontrast(r) effects)
    putt `m'.minmax
    quietly margins, at(x = (-1 2)) contrast(atcontrast(r) effects)
    putt `m'.pair
end

quietly regress yc c.x##c.x i.b i.g
cells lm
quietly lincom x - c.x#c.x
putr lm.hyp estimate se p lb ub
quietly nlcom -_b[x] / (2 * _b[c.x#c.x])
matrix _M = (r(b), r(V))
putm lm.nl _M
quietly logit y c.x##i.b z i.g, tolerance(1e-10) nrtolerance(1e-13)
cells logit
quietly lincom x - 1.b
putr logit.hyp estimate se p lb ub
quietly nlcom exp(_b[x] + _b[1.b#c.x])
matrix _M = (r(b), r(V))
putm logit.nl _M
estimates store lg
quietly margins g, post
quietly nlcom (r: _b[1.g] / _b[0bn.g]) (l: ln(_b[1.g] / _b[0bn.g])) ///
    (d: _b[1.g] - _b[2.g])
matrix _M = (r(b) \ r(V))
putm logit.ratio _M
estimates restore lg
quietly probit y x z i.b, tolerance(1e-10) nrtolerance(1e-13)
cells probit
quietly lincom x - z
putr probit.hyp estimate se p lb ub
quietly poisson cnt x z i.g, tolerance(1e-10) nrtolerance(1e-13)
cells poisson
quietly lincom x - z
putr poisson.hyp estimate se p lb ub

* ---- profile likelihood limits ------------------------------------------
* pllf interpolates linearly on a grid of the profile log likelihood, so the
* ends are also solved here: secant steps on ll(b) - ll(bhat) + chi2/2 with
* the coefficient of x (or z) held at b through offset().
program define prof
    args key cmd y x other
    quietly `cmd' `y' `x' `other', tolerance(1e-10) nrtolerance(1e-13)
    scalar b0 = _b[`x']
    scalar s0 = _se[`x']
    scalar target = e(ll) - invchi2(1, 0.95) / 2
    tempvar o
    quietly gen double `o' = .
    foreach side in -1 1 {
        scalar u = b0 + `side' * 1.8 * s0
        scalar v = b0 + `side' * 2.1 * s0
        foreach p in u v {
            quietly replace `o' = `p' * `x'
            quietly `cmd' `y' `other', offset(`o') tolerance(1e-10) nrtolerance(1e-13)
            scalar f`p' = e(ll) - target
        }
        forvalues k = 1/30 {
            if abs(v - u) > 1e-13 * abs(v) & fv != fu {
                scalar t = v - fv * (v - u) / (fv - fu)
                scalar u = v
                scalar fu = fv
                scalar v = t
                quietly replace `o' = v * `x'
                quietly `cmd' `y' `other', offset(`o') tolerance(1e-10) nrtolerance(1e-13)
                scalar fv = e(ll) - target
            }
        }
        put `key'.end`side' v
    }
    quietly pllf `cmd' `y' `x' `other', profile(`x') n(1000) nograph
    putr `key' l_llci l_ulci
end
prof p.logit.x logit y x z
prof p.logit.z logit y z x
prof p.probit.x probit y x z
prof p.poisson.x poisson cnt x z
file close s2h
