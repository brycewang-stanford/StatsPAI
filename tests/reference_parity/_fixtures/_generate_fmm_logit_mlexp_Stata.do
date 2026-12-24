* Two-class logit mixture of fmm_logit2.csv with the likelihood written out in
* Stata's mlexp and analytic derivatives, run to nrtolerance(1e-13). fmm's own
* e(ll) for logit is 3.6e-7 above the likelihood at its estimates
* (_generate_fmm_Stata.do), and its maximum is that of the inflated function.
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_fmm_logit_mlexp_Stata.do
version 18
clear all
set type double
import delimited "tests/reference_parity/_fixtures/fmm_logit2.csv", clear asdouble
gen double s=cond(y,1,-1)
local p invlogit({g})
local A (1-`p')*invlogit(s*({e1:}))
local B `p'*invlogit(s*({e2:}))
mlexp (ln((1-invlogit({g}))*invlogit(s*({e1: x1 x2 _cons})) + invlogit({g})*invlogit(s*({e2: x1 x2 _cons})))), ///
 from(g=.1476 e1:x1=3.19 e1:x2=-.72 e1:_cons=-2.34 e2:x1=-4.2 e2:x2=2.64 e2:_cons=2.62) ///
 derivative(/g = `B'/(`A'+`B') - `p') ///
 derivative(/e1 = `A'/(`A'+`B')*s*(1-invlogit(s*({e1:})))) ///
 derivative(/e2 = `B'/(`A'+`B')*s*(1-invlogit(s*({e2:})))) nrtolerance(1e-13) tolerance(1e-12) ltolerance(1e-15) iterate(50)
mat b = e(b)
mat V = e(V)
tempname fh
file open `fh' using "tests/reference_parity/_fixtures/fmm_logit_mlexp_Stata.csv", write replace
file write `fh' "name,b,se" _n "ll," %23.16e (e(ll)) "," _n
local names "2.Class:_cons y:1.Class#x1 y:1.Class#x2 y:1.Class#_cons y:2.Class#x1 y:2.Class#x2 y:2.Class#_cons"
forvalues j = 1/7 {
    file write `fh' "`: word `j' of `names''," %23.16e (b[1,`j']) "," %23.16e (sqrt(V[`j',`j'])) _n
}
file close `fh'
