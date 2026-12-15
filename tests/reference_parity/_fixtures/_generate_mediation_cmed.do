* Stata side of test_mediation_cmed_parity.py: package cmed 0.5.1 (04jan2026).
* stata-mp -b do _generate_mediation_cmed.do <folder of cmed> <table_6-3.do>
* The second argument is the authors' program for the multiply robust
* interventional effects (github.com/causalMedAnalysis/repFiles,
* code/ch6/table_6-3); it is run unchanged apart from the variable names.
version 18
clear all
set processors 2
set type double
adopath ++ "`1'"
import delimited mediation_cmed.csv, asdouble clear
tempname fh
file open `fh' using mediation_cmed_stata.csv, write replace
file write `fh' "case,effect,estimate" _n

program define keepb
    args fh tag
    matrix b = e(b)
    local names : colfullnames b
    local j = 0
    foreach nm of local names {
        local ++j
        file write `fh' "`tag',`nm'," %24.16e (b[1,`j']) _n
    }
end
global R reps(2) seed(1)
global C x1 x2

* linear models
cmed linear y m2 d = $C, $R
keepb `fh' lin_nat
cmed linear y (m2 m1) d = $C, $R
keepb `fh' lin_joint
cmed linear y (m2 m1) d = $C, $R paths nointer
keepb `fh' lin_paths
cmed linear y (m2 m1) d = $C, $R paths cxd cxm
keepb `fh' lin_paths_x
cmed linear y m2 d = $C, $R cxd cxm
keepb `fh' lin_nat_x
cmed linear y m2 d = $C, $R mvalue(1)
keepb `fh' lin_cde
cmed linear y m2 d = $C, $R mvalue(1) cxd cxm
keepb `fh' lin_cde_x
cmed linear y m2 lo d = $C, $R
keepb `fh' rwr_nat
cmed linear y m2 (lo lb) d = $C, $R cat(lb) cxd cxm lxm
keepb `fh' rwr_x
cmed linear y m2 lo d = $C, $R mvalue(1)
keepb `fh' rwr_cde

* simulation, for the logit confounder model of sp.mediate_interventional
cmed simulate y m2 ((logit) lb) d = $C, $R nsim(3000)
keepb `fh' sim_int

* regression imputation, for sp.mediate_paths
cmed impute y (m2 m1) d = $C, $R paths
keepb `fh' imp_paths
cmed impute y (m2 m1) d = $C, $R paths cxd cxm
keepb `fh' imp_paths_x
cmed impute ((logit) yb) (m2 m1) d = $C, $R paths cxd cxm
keepb `fh' imp_paths_logit

* inverse probability weighting
foreach c in none cens {
    local o = cond("`c'" == "cens", "censor(1 99)", "")
    cmed ipw y m1 d = $C, $R `o'
    keepb `fh' ipw_nat_`c'
    cmed ipw y (m2 m1) d = $C, $R `o'
    keepb `fh' ipw_joint_`c'
    cmed ipw y (m2 m1) d = $C, $R paths `o'
    keepb `fh' ipw_paths_`c'
    cmed ipw y ((logit) m1) d = $C, $R mvalue(1) `o'
    keepb `fh' ipw_cdeb_`c'
    cmed ipw y ((regress) m2) (lb lo) d = $C, $R mvalue(0.5) lxd cxd `o'
    keepb `fh' ipw_cdec_`c'
    cmed ipw y ((regress) m2) ((logit) lb) d = $C, $R `o'
    keepb `fh' ipw_int_`c'
    cmed ipw y ((logit) m1) ((ologit) lo) d = $C, $R `o'
    keepb `fh' ipw_into_`c'

* multiply robust
    cmed mr y m2 d = $C, $R `o'
    keepb `fh' mr_nat_`c'
    cmed mr y (m2 m1) d = $C, $R cxd cxm `o'
    keepb `fh' mr_joint_x_`c'
    cmed mr y (m2 m1) d = $C, $R paths `o'
    keepb `fh' mr_paths_`c'
    cmed mr y m1 d = $C, $R rmpw `o'
    keepb `fh' mr_rmpw_`c'
}

* multiply robust interventional effects: program mrvent of the book's do-file
tempfile prog
tempname in out
file open `in' using "`2'", read text
file open `out' using "`prog'", write text replace
local on 0
file read `in' line
while r(eof) == 0 {
    if strpos(`"`macval(line)'"', "program define mrvent") local on 1
    if `on' {
        local z : subinstr local line "std_cesd_age40" "y", all
        local z : subinstr local z "att22" "d", all
        local z : subinstr local z "log_faminc_adj_age3539" "m2", all
        local z : subinstr local z "ever_unemp_age3539" "lb", all
        local z : subinstr local z "i.female" "c.x1", all
        local z : subinstr local z "female" "x1", all
        local z : subinstr local z "black" "x2", all
        foreach gone in hispan paredu parprof parinc_prank famsize afqt3 {
            local z : subinstr local z "c.`gone'" "", all
            local z : subinstr local z "i.`gone'" "", all
            local z : subinstr local z "`gone'" "", all
        }
        file write `out' `"`macval(z)'"' _n
    }
    if strpos(`"`macval(line)'"', "end mrvent") local on 0
    file read `in' line
}
file close `in'
file close `out'
run "`prog'"
mrvent
foreach s in psi11 psi00 psi01 {
    file write `fh' "mr_int,`s'," %24.16e (r(`s')) _n
}
file close `fh'
