* Reference numbers for tests/reference_parity/test_probit_systems_parity.py
* Stata 18 MP; SSC mvprobit 3.0.2; SJ6-2 st0101 (egen mvnp) 3.0.7.
* Run from this folder after _generate_b7_discrete_data.py and
* _generate_b7_choice_data.py:
*     do _generate_b7_probit_Stata.do [folder with the user-written ados]
* It writes b7_probit_stata.txt: one "name value" pair per line.
version 18
clear all
set more off
set processors 2
args ados
if "`ados'" != "" adopath ++ "`ados'"
program emit
    args name value
    file write out "`name' " %24.0g (`value') _n
end
program emitb
    args tag
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    forvalues j = 1/`=colsof(`b')' {
        emit `tag'.b`j' `b'[1,`j']
        emit `tag'.se`j' sqrt(`V'[`j',`j'])
    }
    emit `tag'.ll e(ll)
    local names : colfullnames `b'
    file write out "`tag'.names `names'" _n
end
file open out using b7_probit_stata.txt, write text replace
local tight tol(1e-12) ltol(1e-14) nrtol(1e-12)

* ---- multinomial probit, independent errors (quadrature in both programs)
import delimited b7_discrete.csv, clear asdouble
foreach v in oim robust "cluster g" {
    quietly mprobit y x1 x2 b, base(1) intpoints(64) vce(`v') `tight'
    emitb mprobit.`=word("`v'", 1)'
}
* ---- multinomial probit, unstructured covariance: cmmprobit simulates
import delimited b7_mixed.csv, clear asdouble
quietly cmset case alt
quietly cmmprobit choice a b c, intpoints(5000) vce(robust)
emitb cmmprobit.robust
quietly cmmprobit choice a b c, intpoints(5000) vce(cluster pid)
emitb cmmprobit.cluster
matrix b0 = (.5, .9, -.35, -.15, -.2, .1, .8)
quietly cmmprobit choice a b c, from(b0, copy) iterate(0) intpoints(5000)
emit cmmprobit.at_b0 e(ll)

* ---- two equations: biprobit integrates exactly
import delimited b7_mvp.csv, clear asdouble
quietly biprobit (y1 = x) (y2 = x z), `tight'
emitb biprobit
quietly biprobit (y1 = x) (y2 = x z), vce(cluster g) `tight'
emitb biprobit_cluster
* ---- three equations on the draws of the file, by ml and egen mvnp
capture program drop tri
program tri
    args lnf xb1 xb2 xb3 a21 a31 a32
    tempvar p k1 k2 k3
    tempname R C
    quietly {
        forvalues m = 1/3 {
            gen double `k`m'' = 2 * ${ML_y`m'} - 1
        }
        matrix `R' = I(3)
        foreach s in 21 31 32 {
            summarize `a`s'', meanonly
            local i = substr("`s'", 1, 1)
            local j = substr("`s'", 2, 1)
            matrix `R'[`i', `j'] = tanh(r(mean))
            matrix `R'[`j', `i'] = tanh(r(mean))
        }
        * a trial step outside the correlation region has no likelihood
        capture matrix `C' = cholesky(`R')
        if _rc {
            replace `lnf' = .
            exit
        }
        egen double `p' = mvnp(`xb1' `xb2' `xb3'), prefix(u) draws(10) ///
            chol(`C') signs(`k1' `k2' `k3') adoonly
        replace `lnf' = ln(`p')
    }
end
foreach v in oim robust "cluster g" {
    quietly ml model lf tri (y1 = x) (y2 = x z) (y3 = z) /a21 /a31 /a32, ///
        vce(`v') maximize `tight' init(_cons = 0) search(off)
    emitb triprobit.`=word("`v'", 1)'
}
* ---- mvprobit on its own 400 draws: simulation error only
quietly mvprobit (y1 = x) (y2 = x z) (y3 = z), dr(400) seed(7)
emitb mvprobit
* ---- a four-dimensional probability on the same kind of draws
forvalues r = 1/10 {
    gen double w1_`r' = u1_`r'
    gen double w2_`r' = u2_`r'
    gen double w3_`r' = u3_`r'
    gen double w4_`r' = u1_`=11-`r''
}
gen double l1 = .3 + .5 * x
gen double l2 = -.2 + .4 * z
gen double l3 = .6 * x - .3 * z
gen double l4 = .1
gen int s1 = 2 * y1 - 1
gen int s2 = 2 * y2 - 1
gen int s3 = 2 * y3 - 1
gen int s4 = cond(x > 0, 1, -1)
matrix R = (1, .4, .2, -.1 \ .4, 1, .3, .25 \ .2, .3, 1, .5 \ -.1, .25, .5, 1)
matrix C = cholesky(R)
egen double p4 = mvnp(l1 l2 l3 l4), prefix(w) draws(10) chol(C) signs(s1 s2 s3 s4) adoonly
forvalues i = 1/20 {
    emit mvnp4.p`i' p4[`i']
}
quietly summarize p4
emit mvnp4.sum r(sum)
file close out
