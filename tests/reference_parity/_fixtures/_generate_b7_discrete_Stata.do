* Reference numbers for tests/reference_parity/test_discrete_choice_parity.py
* Stata 18 MP; SPost mlogtest 3.5.0, SSC oglm 2.3.3, STB-44 ocratio 1.0.1.
* Run from this folder after _generate_b7_discrete_data.py:
*     do _generate_b7_discrete_Stata.do [folder with the user-written ados]
* It writes b7_discrete_stata.txt: one "name value" pair per line.
version 18
clear all
set more off
set processors 2
args ados
if "`ados'" != "" adopath ++ "`ados'"
capture program drop emit
program emit
    args name value
    file write out "`name' " %24.0g (`value') _n
end
capture program drop emitb
program emitb
    * every coefficient and standard error, by position
    args tag
    tempname b V
    matrix `b' = e(b)
    matrix `V' = e(V)
    forvalues j = 1/`=colsof(`b')' {
        emit `tag'.b`j' `b'[1,`j']
        emit `tag'.se`j' sqrt(`V'[`j',`j'])
    }
    emit `tag'.ll e(ll)
    local names : colfullnames `b'
    file write out "`tag'.names `names'" _n
end
capture program drop emitm
program emitm
    args tag mat
    forvalues i = 1/`=rowsof(`mat')' {
        forvalues j = 1/`=colsof(`mat')' {
            emit `tag'.r`i'c`j' `mat'[`i',`j']
        }
    }
end
file open out using b7_discrete_stata.txt, write text replace
import delimited b7_discrete.csv, clear asdouble

* ---- mlogtest
local tight tol(1e-12) ltol(1e-14) nrtol(1e-14)
quietly mlogit y x1 x2 b, base(1) `tight'
foreach t in wald lr combine lrcombine hausman suest {
    quietly mlogtest, `t'
    local m `t'
    if "`t'" == "lr" local m lrtest
    if "`t'" == "lrcombine" local m lrcomb
    matrix M = r(`m')
    emitm mlogtest.`t' M
}
* mlogtest refits with mlogit's default tolerance; the same tests from fits
* at the tight one. The base category is tested against outcome 2 as base.
forvalues j = 1/4 {
    local base = cond(`j' == 1, 2, 1)
    quietly mlogit y x1 x2 b, base(`base') `tight'
    estimates store full
    quietly mlogit y x1 x2 b if y != `j', base(`base') `tight'
    estimates store rest
    quietly hausman rest full, alleqs constant
    emit hausman.chi2_`j' r(chi2)
    emit hausman.df_`j' r(df)
    quietly suest full rest
    local first 1
    forvalues e = 1/4 {
        if `e' != `j' & `e' != `base' {
            if `first' quietly test [full_`e' = rest_`e'], cons
            else quietly test [full_`e' = rest_`e'], cons accumulate
            local first 0
        }
    }
    emit suest.chi2_`j' r(chi2)
    emit suest.df_`j' r(df)
}
* Small-Hsiao: smhsiao draws one uniform per row after set seed and puts
* u < .5 in the first half
quietly mlogit y x1 x2 b, base(1) `tight'
set seed 4321
quietly mlogtest, smhsiao
matrix M = r(smhsiao)
emitm mlogtest.smhsiao M
set seed 4321
gen double u = runiform()
preserve
keep u
export delimited b7_smhsiao_split.csv, replace
restore

* ---- cross-equation constraints
constraint 1 [2]x1 = [3]x1
constraint 2 [4]x2 = 0
constraint 3 [3]b + [4]b = 0.5
quietly mlogit y x1 x2 b, base(1) constraints(1 2 3) `tight'
emitb mlogit.cns
quietly mlogit y x1 x2 b, base(1) constraints(1 2 3) `tight' vce(robust)
emitb mlogit.cns_robust
quietly mlogit y x1 x2 b, base(1) constraints(1 2 3) `tight' vce(cluster g)
emitb mlogit.cns_cluster

* ---- stereotype logit
quietly slogit y x1 x2 b, `tight'
emitb slogit.d1
emit slogit.d1.wald e(chi2)
quietly slogit y x1 x2 b, vce(robust) `tight'
emitb slogit.d1_robust
quietly slogit y x1 x2 b, vce(cluster g) `tight'
emitb slogit.d1_cluster
quietly slogit y x1 x2 b, dimension(2) `tight'
emitb slogit.d2
quietly slogit y x1 x2 b, baseoutcome(1) `tight'
emitb slogit.base1

* ---- ordinal links (oglm maximises with numerical derivatives: it cannot
* meet the tight tolerances)
local loose tol(1e-9) ltol(1e-11) nrtol(1e-8)
foreach l in logit probit cloglog loglog cauchit {
    quietly oglm o x1 x2 b, link(`l') `loose'
    emitb oglm.`l'
}
quietly oglm o x1 x2 b, link(logit) het(x2) `loose'
emitb oglm.het_logit
quietly oglm o x1 x2 b, link(loglog) het(x2) vce(robust) `loose'
emitb oglm.het_loglog_robust
quietly oglm o x1 x2 b, link(cauchit) vce(cluster g) `loose'
emitb oglm.cauchit_cluster

foreach l in logit probit cloglog {
    quietly ocratio o x1 x2 b, link(`l')
    emitb ocratio.`l'
}

* the stopping-ratio model is a binary regression on the data expanded to one
* row per person and cut reached: the observed-information standard errors
preserve
gen long id = _n
expand min(o, 3)
bysort id: gen cut = _n
gen byte stop = o == cut
foreach l in logit probit cloglog {
    quietly `l' stop x1 x2 b ibn.cut, noconstant `tight'
    emitb stacked.`l'
}
gen byte go = 1 - stop
quietly cloglog go x1 x2 b ibn.cut, noconstant `tight'
emitb stacked.go_cloglog
restore

* ---- rank-ordered logit
import delimited b7_rank.csv, clear asdouble
quietly rologit rank a c, group(id) `tight'
emitb rologit.full
emit rologit.full.ll0 e(ll_0)
foreach t in exactm efron breslow {
    quietly rologit tied a c, group(id) ties(`t') `tight'
    emitb rologit.tied_`t'
    quietly rologit partial a c, group(id) ties(`t') `tight'
    emitb rologit.partial_`t'
    emit rologit.partial_`t'.ll0 e(ll_0)
}
quietly rologit tied a c, group(id) reverse `tight'
emitb rologit.tied_reverse
quietly rologit partial a c, group(id) ties(efron) vce(robust) `tight'
emitb rologit.partial_robust
quietly rologit partial a c, group(id) ties(efron) vce(cluster region) `tight'
emitb rologit.partial_cluster
file close out
