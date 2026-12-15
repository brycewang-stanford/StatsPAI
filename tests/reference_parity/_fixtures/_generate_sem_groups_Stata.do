* Reference for sp.path_analysis(group=, group_equal=, weights=, cluster=,
* se="sandwich" / "oim"): Stata 18 sem on sem_groups.csv, which
* _generate_sem_groups.R writes.
*
* Dumped per case: e(b), diag of e(V), e(ll), e(N), and from estat gof the
* model chi-squared, degrees of freedom, RMSEA, CFI, TLI and SRMR.
*
* Run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_sem_groups_Stata.do
version 18
set type double
clear all
set more off
set processors 2

local DIR "tests/reference_parity/_fixtures"
tempname fh
file open `fh' using "`DIR'/sem_groups_Stata.json", write replace text
file write `fh' "{" _n `""stata_version": "`c(stata_version)'""'

capture program drop _case
program define _case
    args fh key cmd
    `cmd' tolerance(1e-9) ltolerance(0) nrtolerance(1e-9)
    assert e(converged) == 1
    tempname B V
    matrix `B' = e(b)
    matrix `V' = vecdiag(e(V))
    file write `fh' "," _n `""`key'": {"N": "' (e(N)) `", "ll": "' %24.17e (e(ll))
    local cn : colfullnames `B'
    file write `fh' `", "names": ["'
    local j = 0
    foreach c of local cn {
        local ++j
        if `j' > 1 file write `fh' ", "
        file write `fh' `""`c'""'
    }
    foreach m in B V {
        file write `fh' `"], "`=lower("`m'")'": ["'
        forvalues j = 1/`=colsof(`B')' {
            if `j' > 1 file write `fh' ", "
            local v = ``m''[1, `j']
            if missing(`v') file write `fh' "null"
            else file write `fh' %20.13e (`v')
        }
    }
    file write `fh' "]"
    estat gof, stats(all)
    foreach s in chi2_ms df_ms rmsea cfi tli srmr chi2_bs df_bs {
        capture confirm scalar r(`s')
        if !_rc {
            if r(`s') < . file write `fh' `", "`s'": "' %20.13e (r(`s'))
        }
    }
    file write `fh' "}"
end

import delimited using "`DIR'/sem_groups.csv", clear case(preserve) asdouble

local cfa "(a1 a2 a3 <- F1) (b1 b2 b3 <- F2)"
local path "(a1 <- x) (y <- a1 x)"
* the default of group(): measurement coefficients and intercepts equal
_case `fh' scalar "sem `cfa', group(g)"
_case `fh' configural "sem `cfa', group(g) ginvariant(none) means(F1@0 F2@0)"
_case `fh' metric "sem `cfa', group(g) ginvariant(mcoef) means(F1@0 F2@0)"
_case `fh' path_pw "sem `path' [pw = w],"
_case `fh' path_robust "sem `path', vce(robust)"
_case `fh' path_cluster "sem `path', vce(cluster psu)"
_case `fh' path_group_pw "sem `path' [pw = w], group(g) ginvariant(scoef)"
_case `fh' cfa_pw "sem `cfa' [pw = w],"
_case `fh' scalar_pw "sem `cfa' [pw = w], group(g)"

file write `fh' _n "}" _n
file close `fh'
