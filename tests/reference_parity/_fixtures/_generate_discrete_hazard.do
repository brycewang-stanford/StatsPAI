* Reference values for sp.discrete_hazard: SSC pgmhaz8 2.1.1 and hshaz 1.2.0
* (S. P. Jenkins) on Stata 18 and the shipped cancer data.
* Run inside this folder:  stata-mp -b do _generate_discrete_hazard.do
* (ssc install pgmhaz8; ssc install hshaz)
version 18
set processors 2
args plus
if "`plus'" != "" sysdir set PLUS "`plus'"
tempname fh
file open `fh' using discrete_hazard_stata.csv, write replace text
file write `fh' "spec,stat,term,value" _n
capture program drop dump
program dump
    args fh spec
    matrix b = e(b)
    matrix V = e(V)
    local names : colfullnames b
    local j = 0
    foreach nm of local names {
        local ++j
        file write `fh' `"`spec',b,`nm',"' %24.17g (b[1,`j']) _n
        file write `fh' `"`spec',se,`nm',"' %24.17g (sqrt(V[`j',`j'])) _n
    }
    local sc : e(scalars)
    foreach s of local sc {
        file write `fh' `"`spec',e,`s',"' %24.17g (e(`s')) _n
    }
end
local tight "tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
sysuse cancer, clear
generate id = _n
recode drug 1=0 2/3=1
export delimited id studytime died drug age using discrete_hazard_data.csv, nolabel replace
expand studytime
bysort id: generate t = _n
bysort id: generate dead = died & _n == _N
generate double logt = ln(t)
pgmhaz8 drug age logt, id(id) seq(t) d(dead) nolog `tight'
ereturn list
dump `fh' "gamma_cancer"
hshaz drug age logt, id(id) seq(t) d(dead) difficult
ereturn list
dump `fh' "hs2_cancer"
capture noisily hshaz drug age logt, id(id) seq(t) d(dead) nmp(3) difficult tech(dfp)
if _rc == 0 dump `fh' "hs3_cancer"
* simulated spells with a two-type population
import delimited discrete_hazard_sim.csv, clear asdouble
expand weeks
bysort id: generate t = _n
bysort id: generate dead = exit & _n == _N
generate double logt = ln(t)
pgmhaz8 x1 x2 logt, id(id) seq(t) d(dead) nolog
dump `fh' "gamma_sim"
hshaz x1 x2 logt, id(id) seq(t) d(dead) difficult
dump `fh' "hs2_sim"
* gamma population
import delimited discrete_hazard_sim.csv, clear asdouble
expand gweeks
bysort id: generate t = _n
bysort id: generate dead = gexit & _n == _N
generate double logt = ln(t)
pgmhaz8 x1 x2 logt, id(id) seq(t) d(dead) nolog `tight'
dump `fh' "gamma_gsim"
hshaz x1 x2 logt, id(id) seq(t) d(dead) difficult
dump `fh' "hs2_gsim"
file close `fh'
