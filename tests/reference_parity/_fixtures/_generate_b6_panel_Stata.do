* Stata 18 MP reference numbers of tests/test_b6_panel_fixes.py.
* The CSVs are written by `python tests/_b6_panel_data.py <dir>`; run this
* file with D set to that directory. The numbers printed here are pasted
* into the test file.
local D "`1'"

* ---- xtpcse: panel 3's regress AR(1) coefficient exceeds one ----------
import delimited using "`D'/b6_panel_pcse.csv", clear asdouble
xtset id t
foreach c in ar1 psar1 {
    qui xtpcse y x1 x2, corr(`c') rhotype(regress)
    di "`c' b " %21.16e _b[x1] " " %21.16e _b[x2] " " %21.16e _b[_cons]
    di "`c' se " %21.16e _se[x1] " " %21.16e _se[x2] " " %21.16e _se[_cons]
    matrix r = e(rhomat)
    local s
    forvalues j = 1/`=colsof(r)' {
        local s `s' `=string(r[1,`j'], "%21.16e")'
    }
    di "`c' rho `s'"
}

* ---- xtsum: p identical across panels, z constant within panels --------
import delimited using "`D'/b6_panel_xtsum.csv", clear asdouble
xtset id t
foreach v in p z x {
    qui xtsum `v'
    di "`v' sd " %21.16e r(sd) " sd_b " %21.16e r(sd_b) " sd_w " %21.16e r(sd_w)
}

* ---- CIPS: plm's cipstest (cmg, 2 lags, not truncated) by hand ---------
* mean t of L.e in the unit regressions of D.e on L.e, two lagged D.e and
* the period means of all four (no constant / constant / constant + trend)
capture program drop cipsx
program define cipsx, rclass
    syntax varname, id(varname) t(varname) [noconstant trend]
    preserve
    quietly {
        xtset `id' `t'
        gen double de = D.`varlist'
        gen double le = L.`varlist'
        gen double d1e = L.de
        gen double d2e = L2.de
        keep if !missing(de, le, d1e, d2e)
        foreach c in de le d1e d2e {
            bysort `t': egen double `c'_bar = mean(`c')
        }
        local tr
        if "`trend'" != "" {
            bysort `id' (`t'): gen double tt = _n
            local tr tt
        }
        local s 0
        local n 0
        levelsof `id', local(ids)
        foreach i of local ids {
            regress de le d1e d2e de_bar le_bar d1e_bar d2e_bar `tr' if `id' == `i', `constant'
            local s = `s' + _b[le]/_se[le]
            local ++n
        }
    }
    return scalar cips = `s'/`n'
    restore
end
import delimited using "`D'/b6_panel_cips.csv", clear asdouble
cipsx e, id(id) t(t) noconstant
di "none " %21.16e r(cips)
cipsx e, id(id) t(t)
di "drift " %21.16e r(cips)
cipsx e, id(id) t(t) trend
di "trend " %21.16e r(cips)

* ---- xthtaylor, amacurdy with a float32 age^2 ---------------------------
import delimited using "`D'/b6_panel_am.csv", clear asdouble
xtset id t
xthtaylor y age agesq x1 x2 yr3 white deg, endog(x2 deg) amacurdy
foreach v in age agesq x1 x2 yr3 white deg _cons {
    di "`v' " %21.16e _b[`v'] " " %21.16e _se[`v']
}
di "sigma " %21.16e e(sigma_u) " " %21.16e e(sigma_e)
