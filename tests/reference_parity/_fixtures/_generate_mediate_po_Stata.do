* Stata 18 mediate on sp.datasets.nsw_dw(): reference for
* sp.mediate(inference="robust"). Run from the repository root:
*   python -c "import statspai as sp, numpy as np; d = sp.datasets.nsw_dw(); d['emp75'] = (d.re75 > 0).astype(int); d['lre78'] = np.log(d.re78 + 1); d[['lre78','treat','emp75','age','education','black','married']].to_csv('mediate_po_tmp.csv', index=False)"
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_mediate_po_Stata.do
* The same values twice: every variable stored as double, and the integers
* stored as byte (what compress and import delimited give). mediate takes
* numerical derivatives, and its standard errors depend on the storage type.
version 18
clear all
set processors 1
tempname fh
file open `fh' using "tests/reference_parity/_fixtures/mediate_po_Stata.json", write replace
local X "age education black married"
local c1 "linear_interaction"
local m1 "(lre78 `X') (emp75 `X') (treat), all"
local c2 "logit_interaction"
local m2 "(lre78 `X') (emp75 `X', logit) (treat), all"
local c3 "probit_interaction"
local m3 "(lre78 `X') (emp75 `X', probit) (treat), all"
local c4 "linear_no_interaction"
local m4 "(lre78 `X') (emp75 `X') (treat), nointeraction"
file write `fh' "{" _n
foreach s in double byte {
    import delimited using "mediate_po_tmp.csv", clear asdouble
    if "`s'" == "double" recast double _all
    else quietly compress
    file write `fh' `" "`s'": {"' _n
    forvalues k = 1/4 {
        qui mediate `m`k''
        file write `fh' `"  "`c`k''": {"'
        local names : colfullnames e(b)
        foreach nm of local names {
            local eq = substr("`nm'", 1, strpos("`nm'", ":") - 1)
            if inlist("`eq'", "POmeans", "NIE", "NDE", "TE", "PNIE", "TNDE") {
                local key = cond("`eq'" == "POmeans", substr("`nm'", strpos("`nm'", ":") + 1, .), "`eq'")
                file write `fh' `""`key'": ["' %23.16e (_b[`nm']) ", " %23.16e (_se[`nm']) "], "
            }
        }
        qui estat proportion
        matrix b = r(b)
        matrix V = r(V)
        file write `fh' `""Prop. Mediated": ["' %23.16e (b[1,1]) ", " %23.16e (sqrt(V[1,1])) "]}"
        file write `fh' (cond(`k' < 4, ",", "")) _n
    }
    file write `fh' (cond("`s'" == "double", " },", " }")) _n
}
file write `fh' "}" _n
file close `fh'
