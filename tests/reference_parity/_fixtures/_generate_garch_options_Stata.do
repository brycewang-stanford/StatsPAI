* Reference values for the options of sp.garch added in batch 7 (variance
* regressors, linear constraints, conditional likelihood), Stata 18 arch.
* Run from this folder:  stata-mp -b do _generate_garch_options_Stata.do
* Writes garch_options_Stata.csv: case, kind, name, value.
* Data: mgarch_data.csv (_generate_mgarch_data.py).
version 18
set more off
set processors 2
import delimited "mgarch_data.csv", clear asdouble
tsset t
tempname fh
file open `fh' using "garch_options_Stata.csv", write replace text
file write `fh' "case,kind,name,value" _n
program wr
    args fh case
    file write `fh' "`case',ll,ll," %24.17g (e(ll)) _n
    file write `fh' "`case',meta,N," %8.0f (e(N)) _n
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colfullnames `b'
    forvalues i = 1/`=colsof(`b')' {
        local nm : word `i' of `names'
        file write `fh' `"`case',b,"`nm'","' %24.17g (`b'[1,`i']) _n
        file write `fh' `"`case',se,"`nm'","' %24.17g (sqrt(`V'[`i',`i'])) _n
    }
end
local o vce(oim) nolog tolerance(1e-10) ltolerance(1e-13) nrtolerance(1e-9)
arch r1, arch(1) garch(1) het(x) `o'
wr `fh' het
arch r1 x, arch(1) garch(1) het(x) distribution(t) `o'
wr `fh' het_t_x
arch r1, arch(1) tarch(1) garch(1) het(x) `o'
wr `fh' het_gjr
arch r1, earch(1) egarch(1) het(x) `o'
wr `fh' het_egarch
arch r1, earch(1) egarch(1) `o'
wr `fh' egarch
constraint 1 [ARCH]L2.arch = (2/3)*[ARCH]L1.arch
constraint 2 [ARCH]L3.arch = (1/3)*[ARCH]L1.arch
arch r1, noconstant arch(1/3) constraints(1 2) `o'
wr `fh' arch3_cns
arch r1, noconstant arch(1/3) constraints(1 2) condobs(3) `o'
wr `fh' arch3_cns_cond
arch r1, arch(1/2) condobs(2) `o'
wr `fh' arch2_cond
arch r1, arch(1) garch(1) condobs(1) `o'
wr `fh' garch_cond
constraint 3 [ARCH]L1.arch + [ARCH]L1.garch = 0.95
arch r1, arch(1) garch(1) constraints(3) `o'
wr `fh' garch_sum
file close `fh'
