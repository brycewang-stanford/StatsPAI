* Stata 18 references for parts of treatment-effect estimators that no fixture
* had covered (2026-12-24). Writes parts_m2_te_Stata.csv.
*   cd tests/reference_parity/_fixtures
*   stata-mp -b do _generate_parts_m2_te.do
version 18
clear all
set processors 1
set type double
tempname fh
file open `fh' using parts_m2_te_Stata.csv, write replace
file write `fh' "key,value" _n
program put
    args fh key value
    file write `fh' "`key'," %24.17g (`value') _n
end

* ---- sp.mediate_linear, one mediator: Stata's mediate ----------------------
import delimited using dtr_backward.csv, clear asdouble
foreach w in int noint {
    local o = cond("`w'" == "noint", "nointeraction", "")
    mediate (y x1) (x2 x1) (a1), `o' all
    matrix b = r(table)
    local names : colfullnames b
    local i = 0
    foreach nm of local names {
        local ++i
        local e = cond(strpos("`nm'", "_"), "", "")
        file write `fh' "mediate_`w'_`nm'_b," %24.17g (b[1, `i']) _n
        file write `fh' "mediate_`w'_`nm'_se," %24.17g (b[2, `i']) _n
    }
}

* ---- two mediators: every regression as one gmm system ---------------------
generate dm1 = a1 * x2
generate dm2 = a1 * x3
gmm (y - {b1}*a1 - {b2}*x2 - {b3}*x3 - {b4}*dm1 - {b5}*dm2 - {b6}*x1 - {b0}) ///
    (x2 - {p1}*a1 - {p2}*x1 - {p0}) (x3 - {q1}*a1 - {q2}*x1 - {q0}) (x1 - {c}), ///
    instruments(1: a1 x2 x3 dm1 dm2 x1) instruments(2: a1 x1) instruments(3: a1 x1) ///
    instruments(4: ) onestep winitial(identity) vce(robust) conv_ptol(1e-13) conv_vtol(1e-13)
local nie  (_b[/b2] + _b[/b4]) * _b[/p1] + (_b[/b3] + _b[/b5]) * _b[/q1]
local pnie _b[/b2] * _b[/p1] + _b[/b3] * _b[/q1]
local nde  _b[/b1] + _b[/b4] * (_b[/p0] + _b[/p2] * _b[/c]) + _b[/b5] * (_b[/q0] + _b[/q2] * _b[/c])
local tnde `nde' + _b[/b4] * _b[/p1] + _b[/b5] * _b[/q1]
foreach e in nie pnie nde tnde {
    nlcom ``e''
    matrix b = r(b)
    matrix V = r(V)
    put `fh' two_`e'_b b[1,1]
    put `fh' two_`e'_se sqrt(V[1,1])
}
nlcom (`nde') + (`nie')
matrix b = r(b)
matrix V = r(V)
put `fh' two_te_b b[1,1]
put `fh' two_te_se sqrt(V[1,1])

* ---- sp.breakdown_frontier(rybar =): authors' module -----------------------
* breakdown points need rybar >= rmax(c) there, bounds rxbar <= rmax or rybar
capture mkdir "~/.statspai-ado-m2"
sysdir set PLUS "~/.statspai-ado-m2"
capture which regsensitivity
if _rc ssc install regsensitivity, replace
import delimited using dmp_regsens.csv, clear asdouble
foreach c in 5 10 {
    regsensitivity bounds y x w1 w2 w3, rxbar(.3 .5 .6) cbar(`=`c'/10') rybar(2)
    matrix m = e(idset_table)
    forvalues i = 1/3 {
        put `fh' rybar_c`c'_`i'_lower m[`i',2]
        put `fh' rybar_c`c'_`i'_upper m[`i',3]
    }
}
regsensitivity breakdown y x w1 w2 w3, cbar(.5 1) rybar(=rxbar)
matrix m = e(breakfront_table)
put `fh' rybar_tied_c5 m[1,2]
put `fh' rybar_tied_c10 m[2,2]

* ---- sp.partial_identification(method = "iv") ------------------------------
file close `fh'
