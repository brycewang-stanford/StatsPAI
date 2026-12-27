* Stata ddml 1.4.4 on the shared folds, regress and logit as learners. Usage: DMLCMP_DATA=<data folder> stata-mp -b do run_stata.do
version 16
local data : env DMLCMP_DATA
set linesize 200
set type double
which ddml
display "VERSION Stata " c(stata_version)
capture program drop show
program show
    args case key
    display "RESULT `case' `key' " %18.0g _b[`3'] " " %18.0g _se[`3']
end
global Xp age inc educ fsize marr twoearn db pira hown
import delimited using "`data'/pension.csv", clear asdouble case(preserve)
gen byte f = fold + 1
foreach m in regress logit {
    ddml init partial, foldvar(f)
    quietly ddml E[Y|X]: regress net_tfa $Xp
    quietly ddml E[D|X]: `m' e401 $Xp
    quietly ddml crossfit
    ddml estimate, robust
    show pension plr_`m' e401
}
ddml init interactive, foldvar(f)
quietly ddml E[Y|X,D]: regress net_tfa $Xp
quietly ddml E[D|X]: logit e401 $Xp
quietly ddml crossfit
ddml estimate, robust
show pension irm_ate_linear e401
ddml estimate, robust atet
show pension irm_att_linear e401
ddml init iv, foldvar(f)
quietly ddml E[Y|X]: regress net_tfa $Xp
quietly ddml E[D|X]: regress p401 $Xp
quietly ddml E[Z|X]: regress e401 $Xp
quietly ddml crossfit
ddml estimate, robust
show pension pliv_linear p401

import delimited using "`data'/sim.csv", clear asdouble case(preserve)
gen byte f = fold + 1
ddml init partial, foldvar(f)
quietly ddml E[Y|X]: regress y x1-x5
quietly ddml E[D|X]: regress d x1-x5
quietly ddml crossfit
ddml estimate, robust
show sim plr_regress d
ddml init interactive, foldvar(f)
quietly ddml E[Y|X,D]: regress y x1-x5
quietly ddml E[D|X]: logit d x1-x5
quietly ddml crossfit
ddml estimate, robust
show sim irm_ate_linear d
ddml estimate, robust atet
show sim irm_att_linear d

import delimited using "`data'/cluster.csv", clear asdouble case(preserve)
gen byte f = fold + 1
ddml init partial, foldvar(f) fcluster(g)
quietly ddml E[Y|X]: regress y x1-x5
quietly ddml E[D|X]: regress d1 x1-x5
quietly ddml crossfit
ddml estimate, cluster(g)
show cluster plr_clustered d1
