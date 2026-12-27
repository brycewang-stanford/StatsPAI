* stintreg, epsilon(#) (test_opt27_survival_Stata_parity.py)
* Run inside this folder: stata-mp -b do _generate_opt27_stintreg.do
* Input stintreg_data.csv; intervals narrower than epsilon are exact times.
version 18
set processors 1
set type double
import delimited stintreg_data.csv, clear asdouble
tempname fh
file open `fh' using opt27_stintreg_stata.csv, write replace text
file write `fh' "dist,epsilon,stat,term,value" _n
local tight "nolog tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)"
foreach d in weibull lognormal {
    foreach e in 0.7 1.5 {
        local opt = cond("`d'" == "weibull", "nohr", "")
        stintreg x1 x2, interval(lo hi) distribution(`d') `opt' epsilon(`e') `tight'
        matrix b = e(b)
        matrix V = e(V)
        local names : colfullnames b
        local j = 0
        foreach nm of local names {
            local ++j
            file write `fh' "`d',`e',b,`nm'," %24.17g (b[1,`j']) _n
            file write `fh' "`d',`e',se,`nm'," %24.17g (sqrt(V[`j',`j'])) _n
        }
        file write `fh' "`d',`e',ll,," %24.17g (e(ll)) _n
        file write `fh' "`d',`e',n_exact,," %24.17g (e(N_unc)) _n
    }
}
file close `fh'
