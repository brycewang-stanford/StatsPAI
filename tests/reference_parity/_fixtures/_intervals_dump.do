* ---------------------------------------------------------------------------
* iv_dump: every coefficient of the last estimation with the p-value and the
* 95% and 90% confidence limits Stata prints for it.
*
* Included by the _generate_intervals_*.do files. The numbers are r(table) of
* the command's own coefficient table, replayed at each level. Writes one CSV row per coefficient to the file handle IV:
*   spec,term,b,se,p,lo95,hi95,lo90,hi90,df      (df empty: normal)
* ---------------------------------------------------------------------------
capture program drop iv_open
program define iv_open
    args name
    capture file close IV
    file open IV using "`name'", write replace text
    file write IV "spec,term,b,se,p,lo95,hi95,lo90,hi90,df" _n
end

capture program drop _iv_rows
program define _iv_rows
    args spec T U
    local names : colfullnames `T'
    local k = colsof(`T')
    forvalues j = 1/`k' {
        local nm : word `j' of `names'
        if `T'[2, `j'] < . & `T'[2, `j'] > 0 {
            file write IV `"`spec',`nm'"'
            foreach cell in "`T'[1, `j']" "`T'[2, `j']" "`T'[4, `j']" "`T'[5, `j']" "`T'[6, `j']" "`U'[5, `j']" "`U'[6, `j']" "`T'[7, `j']" {
                local v = `cell'
                if `v' < . file write IV "," (string(`v', "%24.17e"))
                else file write IV ","
            }
            file write IV _n
        }
    }
end

* _iv_level <matrix> <level>: the coefficient table at one level. The
* command's own replay (`regress, level(90)') is used when it works and shows
* the same coefficients at that level (qreg2 ignores the option), because some
* commands print degrees of freedom that e(df_r) does not hold (vce(hc2 g,
* dfadjust)); `ereturn display' otherwise.
capture program drop _iv_level
program define _iv_level
    args M lev
    tempname D A B
    quietly ereturn display, level(`lev')
    matrix `D' = r(table)
    capture quietly `e(cmd)', level(`lev')
    if !_rc {
        capture matrix `M' = r(table)
        if !_rc {
            if colsof(`M') == colsof(`D') {
                matrix `A' = `M'[1..2, 1...]
                matrix `B' = `D'[1..2, 1...]
                local same = mreldif(`A', `B') < 1e-14
                local df = `M'[7, 1]
                local p = 1 - (1 - `lev' / 100) / 2
                local crit = cond(`df' < ., invt(`df', `p'), invnormal(`p'))
                if `same' & reldif(`M'[8, 1], `crit') < 1e-10 exit
            }
        }
    }
    matrix `M' = `D'
end

capture program drop iv_dump
program define iv_dump
    args spec
    tempname T U
    _iv_level `T' 95
    _iv_level `U' 90
    _iv_rows "`spec'" `T' `U'
end

* iv_run <spec> <command ...>: run a command quietly and dump it. A command
* that fails stops the do-file: a missing row must never pass unnoticed.
capture program drop iv_run
program define iv_run
    gettoken spec 0 : 0
    capture quietly `0'
    if _rc {
        display as error "iv_run `spec' failed (" _rc "): `0'"
        exit _rc
    }
    iv_dump "`spec'"
end

* iv_table <spec> <command ...>: for commands that report through r(table)
* (margins, lincom, estat): run at each level and dump r(table) itself.
capture program drop iv_table
program define iv_table
    gettoken spec 0 : 0
    tempname T U
    local comma = cond(strpos(`"`0'"', ","), "", ",")
    quietly `0' `comma' level(95)
    matrix `T' = r(table)
    quietly `0' `comma' level(90)
    matrix `U' = r(table)
    _iv_rows "`spec'" `T' `U'
end
