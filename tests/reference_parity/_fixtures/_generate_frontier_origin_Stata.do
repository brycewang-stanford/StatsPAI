* Reference numbers for tests/reference_parity/test_frontier_origin_stata_parity.py
* Run in Stata 18 from this folder:  do _generate_frontier_origin_Stata.do
* Data: frontier_origin_data.csv, the ``firms`` data of
* tests/test_units_large_scale.py with 8 added to x, so that x lies 8 standard
* deviations from zero. Models: x in the variance of u, in the variance of v and
* in the mean of u, with the tolerances at rounding level.
*
* fit = uhet / vhet / cm    Stata's own -frontier-
* fit = uhet_ml / vhet_ml   the same likelihood written out for -ml-, started at
*                           the estimates of -frontier-. Its standard errors are
*                           the inverse of the numerical Hessian. Those that
*                           -frontier, uhet()- reports are 10 percent larger at
*                           the same maximum; R sfaR agrees with -ml-.
clear all
set more off
import delimited frontier_origin_data.csv, clear case(preserve) asdouble
file open out using frontier_origin_Stata.csv, write text replace
file write out "fit,term,b,se" _n

capture program drop emit
program emit
    args fit
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local eqs : coleq `b'
    local names : colnames `b'
    forvalues j = 1/`=colsof(`b')' {
        local q : word `j' of `eqs'
        local v : word `j' of `names'
        file write out "`fit',`q':`v'," %21.0g (`b'[1,`j']) "," ///
            %21.0g (sqrt(`V'[`j',`j'])) _n
    }
    file write out "`fit',ll," %21.0g (e(ll)) ",." _n
end

capture program drop hnormal
program hnormal
    args lnf xb gv gu
    tempvar s lam e
    quietly gen double `s' = sqrt(exp(`gv') + exp(`gu'))
    quietly gen double `lam' = exp((`gu' - `gv')/2)
    quietly gen double `e' = $ML_y1 - `xb'
    quietly replace `lnf' = ln(2) - ln(`s') + lnnormalden(`e'/`s') ///
        + lnnormal(-`e'*`lam'/`s')
end

local tight "iterate(500) tolerance(1e-13) ltolerance(1e-15) nrtolerance(1e-13)"

frontier y z, distribution(hnormal) uhet(x) `tight'
assert e(converged) == 1
emit uhet
matrix b0 = e(b)
ml model lf hnormal (y: y = z) (lnsig2v:) (lnsig2u: x)
ml init b0, copy
ml maximize, nrtolerance(1e-12)
emit uhet_ml

frontier y z, distribution(hnormal) vhet(x) `tight'
assert e(converged) == 1
emit vhet
matrix b0 = e(b)
ml model lf hnormal (y: y = z) (lnsig2v: x) (lnsig2u:)
ml init b0, copy
ml maximize, nrtolerance(1e-12)
emit vhet_ml

frontier mean z, distribution(tnormal) cm(x) `tight'
assert e(converged) == 1
emit cm

file close out
