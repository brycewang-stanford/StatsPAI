* Reference numbers for test_far_offset_Stata_parity.py (Stata 18).
* Run in this folder; writes far_offset_Stata.csv. Do not edit that by hand.
clear all
set more off
import delimited far_offset_data.csv, clear case(preserve) asdouble
generate double l2 = 0.015*(year - 2010) + 0.1*nb + 0.5*l + 0.4*c - 0.6*o3
xtset id t
file open out using far_offset_Stata.csv, write text replace
file write out "case,term,b,se" _n
capture program drop emit
program emit
    args name term
    local b = _b[`term']
    local s = _se[`term']
    file write out "`name',`term'," %21.0g (`b') "," %21.0g (`s') _n
end
constraint 1 year = 0.02
constraint 2 year = 0.1*w
constraint 3 [1]year = 0.02
constraint 4 [1]year = 0.1*[1]w

glm b year w, family(binomial) constraints(1)
emit glm_logit_fixed b:w
emit glm_logit_fixed b:_cons
glm c year w, family(poisson) constraints(1)
emit glm_poisson_fixed c:w
emit glm_poisson_fixed c:_cons
glm c year w, family(poisson) constraints(2)
emit glm_poisson_ratio c:w
emit glm_poisson_ratio c:_cons
glm b w, family(binomial) offset(o40)
emit glm_logit_offset b:w
emit glm_logit_offset b:_cons
glm b w, family(binomial) link(probit) offset(o40)
emit glm_probit_offset b:w
glm c w, family(poisson) offset(o40)
emit glm_poisson_offset c:w
emit glm_poisson_offset c:_cons
cnsreg l year w, constraints(2) vce(robust)
emit cnsreg_robust w
emit cnsreg_robust _cons
constraint 5 [l]year = [l2]year
sureg (l year w) (l2 year nb), constraints(5)
emit sureg l:year
emit sureg l:w
emit sureg l2:nb
emit sureg l2:_cons
sureg (l year w) (l2 year nb), constraints(5) isure tolerance(1e-13)
emit isure l:year
emit isure l2:nb
reg3 (l year w nb) (l2 year nb), endog(nb) exog(lpop c) constraints(5)
emit reg3 l:year
emit reg3 l:nb
emit reg3 l2:_cons
* the interactive gmm takes no constraints(): one parameter in both equations
gmm (l - {d}*year - {a:w _cons}) (l2 - {d}*year - {b:nb _cons}), instruments(1: year w c) instruments(2: year nb w) winitial(unadjusted, independent) twostep conv_ptol(1e-13) conv_vtol(1e-14)
emit gmm d:_cons
emit gmm a:w
emit gmm b:nb
mlogit m year w, base(0) constraints(3)
emit mlogit_fixed 1:w
emit mlogit_fixed 2:w
emit mlogit_fixed 2:year
mlogit m year w, base(0) constraints(4)
emit mlogit_ratio 1:w
emit mlogit_ratio 2:w
xtnbreg nb w, fe offset(lpop) nolog tolerance(1e-10) nrtolerance(1e-12)
emit xtnbreg_fe nb:w
emit xtnbreg_fe nb:_cons
xtnbreg nb w, re offset(lpop) nolog tolerance(1e-10) nrtolerance(1e-12)
emit xtnbreg_re nb:w
emit xtnbreg_re nb:_cons
melogit b w, offset(o40) || id:, intpoints(12) tolerance(1e-10) nrtolerance(1e-12)
emit melogit b:w
emit melogit b:_cons
meologit o3 w, offset(o40) || id:, intpoints(12) tolerance(1e-10) nrtolerance(1e-12)
emit meologit o3:w
file close out
