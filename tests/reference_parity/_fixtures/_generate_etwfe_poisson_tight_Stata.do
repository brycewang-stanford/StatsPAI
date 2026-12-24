* What is left between sp.etwfe(family='poisson', fe='unit') and jwdid's
* response-scale averages: the fixed effects ppmlhdfe leaves behind.
*
* margins after jwdid averages exp(xb + d) - exp(xb0 + d) over the treated
* rows, d being the "sum of fixed effects" that ppmlhdfe saves. That d is not
* the sum of a unit and a period effect: "nonadditive" is the largest absolute
* residual of d on unit and period dummies. The fitted means it implies miss
* the outcomes: "gap" is the largest relative failure of sum(mu) = sum(y) by
* unit. This file recomputes the averages by hand from e(b) and d ("jwdid",
* equal to margins) and again with the effects solved at the same e(b)
* ("solved"). ppmlhdfe's tolerance() and itolerance() at 1e-14 leave d as it is.
*
* Panel: etwfe_poisson_jwdid_hettype.csv. Stata 18, jwdid 2.201, ppmlhdfe 2.3.0.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_etwfe_poisson_tight_Stata.do
version 18
set type double
clear all
set processors 1
import delimited "tests/reference_parity/_fixtures/etwfe_poisson_jwdid_hettype.csv", clear asdouble

file open fh using "tests/reference_parity/_fixtures/etwfe_poisson_tight_Stata.csv", write text replace
file write fh "spec,run,agg,level,value" _n

capture program drop averages
program define averages
    args spec run
    tempvar es xb xb0 mu te sy sm r
    tempname b b0
    quietly {
        gen `es' = e(sample)
        matrix `b' = e(b)
        matrix score `xb' = `b'
        gen `mu' = exp(`xb' + _ppmlhdfe_d)
        clonevar `r' = __tr__
        replace __tr__ = 0
        matrix score `xb0' = `b'
        replace __tr__ = `r'
        gen `te' = `mu' - exp(`xb0' + _ppmlhdfe_d)
        bysort id: egen `sy' = total(y * `es')
        bysort id: egen `sm' = total(`mu' * `es')
        replace `sm' = abs(`sm' / `sy' - 1)
        summarize `sm' if `es', meanonly
    }
    local gap = r(max)
    tempvar u
    tempname keep
    estimates store `keep'
    quietly {
        areg _ppmlhdfe_d i.year if `es', absorb(id)
        predict double `u' if `es', residuals
        replace `u' = abs(`u')
        summarize `u', meanonly
        local nonadditive = r(max)
        estimates restore `keep'
        estimates drop `keep'
    }
    file write fh "`spec',`run',nonadditive,0," %21.15e (`nonadditive') _n
    file write fh "`spec',`run',gap,0," %21.15e (`gap') _n
    summarize `te' if `es' & __etr__ == 1, meanonly
    file write fh "`spec',`run',simple,0," %21.15e (r(mean)) _n
    tempvar event
    quietly gen `event' = year - g
    foreach a in group calendar event xcat {
        local v = cond("`a'" == "group", "g", cond("`a'" == "calendar", "year", ///
            cond("`a'" == "event", "`event'", "xcat")))
        quietly levelsof `v' if `es' & __etr__ == 1, local(levels)
        foreach l of local levels {
            summarize `te' if `es' & __etr__ == 1 & `v' == `l', meanonly
            file write fh "`spec',`run',`a',`l'," %21.15e (r(mean)) _n
        }
    }
end

foreach spec in default xcat {
    local vars "y"
    if "`spec'" == "xcat" local vars "y i.xcat"
    quietly jwdid `vars', ivar(id) tvar(year) gvar(g) method(ppmlhdfe)
    averages `spec' jwdid
    * The unit and period effects at the coefficients of e(b): closed-form
    * updates from zero, until the fitted means add up to the outcomes in every
    * unit and period
    quietly {
        capture drop xb mu
        matrix b = e(b)
        matrix score xb = b
        gen mu = .
        replace _ppmlhdfe_d = 0 if e(sample)
        foreach i of numlist 1/200 {
            foreach v in id year {
                replace mu = exp(xb + _ppmlhdfe_d) if e(sample)
                bysort `v': egen sy = total(y * e(sample))
                bysort `v': egen sm = total(cond(e(sample), mu, 0))
                replace _ppmlhdfe_d = _ppmlhdfe_d + ln(sy / sm) if e(sample)
                drop sy sm
            }
        }
    }
    averages `spec' solved
    drop _ppmlhdfe_d
}
file close fh
