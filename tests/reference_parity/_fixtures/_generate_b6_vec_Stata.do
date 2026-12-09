* Frozen Stata 18 reference for tests/test_b6_vec_lm_svar_bvar.py:
*   veclmar / vecnorm after vec with aconstraints() and bconstraints(),
*   e(V_beta) after vec with aconstraints() only, svar with aeq() only.
* Data: b6_vec_coint3.csv (_generate_b6_vec_data.py, synthetic).
*
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_b6_vec_Stata.do
* Writes tests/reference_parity/_fixtures/b6_vec_stata.txt, one "key value"
* per line (matrices row by row as key[i,j]).
version 18
clear all
set type double
local FX "tests/reference_parity/_fixtures"
import delimited using "`FX'/b6_vec_coint3.csv", clear varnames(1) asdouble
tsset t

* the switching algorithm stopped far inside its default tolerances, so that
* beta (and the relations veclmar conditions on) is converged
local tight "ltolerance(1e-14) tolerance(1e-14) iterate(5000)"

tempname fh
file open `fh' using "`FX'/b6_vec_stata.txt", write replace
capture program drop emit
program define emit
    args fh key value
    file write `fh' "`key' " %21.17g (`value') _n
end
capture program drop emitm
program define emitm
    args fh key M
    forvalues i = 1/`=rowsof(`M')' {
        forvalues j = 1/`=colsof(`M')' {
            file write `fh' "`key'[`i',`j'] " %21.17g (`M'[`i',`j']) _n
        }
    }
end

constraint 1 [D_y1]L1._ce2 = 0
constraint 2 [D_y2]L1._ce1 = 0
constraint 3 [_ce1]y1 = 1
constraint 4 [_ce1]y2 = 0
constraint 5 [_ce2]y1 = 0
constraint 6 [_ce2]y2 = 1
* a restriction across equations and one inside an equation
constraint 7 [D_y3]L._ce1 - [D_y1]L._ce1 = 0
constraint 8 [D_y3]L._ce1 + [D_y3]L._ce2 = 0

* unrestricted model
quietly vec y1 y2 y3, rank(2) lags(2) trend(none)
emit `fh' u.ll e(ll)
quietly veclmar
matrix L = r(lm)
emitm `fh' u.lm L

* alpha and beta restrictions (coint-3.do of Becketti)
local i 0
foreach spec in "1/2|none" "1 7|none" "1 2 8|none" "1/2|constant" {
    gettoken acns trend : spec, parse("|")
    local trend : subinstr local trend "|" ""
    quietly vec y1 y2 y3, rank(2) lags(2) trend(`trend') aconstraints(`acns') ///
        bconstraints(3/6) `tight'
    emit `fh' ab`i'.ll e(ll)
    quietly veclmar
    matrix L = r(lm)
    emitm `fh' ab`i'.lm L
    if `i' == 0 {
        quietly vecnorm, jbera skewness kurtosis
        matrix J = r(jb)
        emitm `fh' ab0.jb J
        matrix S = r(skewness)
        emitm `fh' ab0.sk S
        matrix K = r(kurtosis)
        emitm `fh' ab0.ku K
    }
    local ++i
}

* alpha restrictions only: beta is underidentified, e(V_beta) is still set,
* veclmar refuses the model
quietly vec y1 y2 y3, rank(2) lags(2) trend(none) aconstraints(1/2)
emit `fh' a.ll e(ll)
emit `fh' a.beta_iden e(beta_iden)
matrix A = e(alpha)
emitm `fh' a.alpha A
matrix B = e(beta)
emitm `fh' a.beta B
matrix O = e(omega)
emitm `fh' a.omega O
matrix V = e(V_beta)
emitm `fh' a.V_beta V
emit `fh' a.k_rank e(k_rank)
capture veclmar
emit `fh' a.veclmar_rc _rc

* svar with aeq() only: B = I
generate double d1 = D.y1
generate double d2 = D.y2
generate double d3 = D.y3
matrix AF = (.,0,0 \ .,.,0 \ .,.,.)
quietly svar d1 d2 d3, lags(1/2) aeq(AF)
emit `fh' s.ll e(ll)
matrix AH = e(A)
emitm `fh' s.A AH
foreach e in 1_1 2_1 2_2 3_1 3_2 3_3 {
    emit `fh' s.se_A`e' _se[/A:`e']
}
file close `fh'
