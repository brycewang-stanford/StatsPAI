* Helpers shared by the _generate_side_s1_*.do files (second-side comparisons,
* 2026-12-24). Every generator is run from the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_side_s1_<family>.do
* Packages that are not on SSC live in the private tree _ado_side_s1 (ignored
* by git); each generator installs what it needs when the command is missing.
*
*   jopen <file>            start a JSON object
*   jnum <key> <expression> one number, 17 significant digits, missing = null
*   jmat <key> <matrix>     a matrix as a list of rows
*   jvar <key> <varname>    a variable as a list, in the current sort order
*   jstr <key> <text>
*   jclose
version 18
set processors 1
set type double
set more off
global SIDE_FIX "tests/reference_parity/_fixtures"
capture mkdir "$SIDE_FIX/_ado_side_s1"
adopath ++ "$SIDE_FIX/_ado_side_s1"
net set ado "$SIDE_FIX/_ado_side_s1"

capture program drop jopen jnum jmat jvar jstr jclose jkey_ jval_
program jopen
    global SIDE_OUT `"`1'"'
    global SIDE_FIRST 1
    capture file close jout_
    file open jout_ using `"`1'"', write replace text
    file write jout_ "{"
end
program jkey_
    if $SIDE_FIRST == 0 file write jout_ ","
    global SIDE_FIRST 0
    file write jout_ _n `""`1'": "'
end
program jval_
    tempname x
    scalar `x' = `0'
    if missing(`x') file write jout_ "null"
    else if `x' == int(`x') & abs(`x') < 1e15 file write jout_ (strtrim(string(`x', "%18.0f")))
    else file write jout_ (strtrim(string(`x', "%24.16e")))
end
program jnum
    gettoken key exp : 0
    jkey_ `key'
    tempname v
    scalar `v' = `exp'
    jval_ `v'
end
program jstr
    gettoken key txt : 0
    jkey_ `key'
    local txt = strtrim(subinstr(`"`txt'"', char(34), "", .))
    file write jout_ (char(34) + `"`txt'"' + char(34))
end
program jmat
    gettoken key mat : 0
    jkey_ `key'
    tempname M
    matrix `M' = `mat'
    file write jout_ "["
    forvalues i = 1/`=rowsof(`M')' {
        if `i' > 1 file write jout_ ","
        file write jout_ "["
        forvalues j = 1/`=colsof(`M')' {
            if `j' > 1 file write jout_ ","
            jval_ `M'[`i',`j']
        }
        file write jout_ "]"
    }
    file write jout_ "]"
end
program jvar
    args key var
    jkey_ `key'
    file write jout_ "["
    forvalues i = 1/`=_N' {
        if `i' > 1 file write jout_ ","
        jval_ `var'[`i']
    }
    file write jout_ "]"
end
program jclose
    file write jout_ _n "}" _n
    file close jout_
end
