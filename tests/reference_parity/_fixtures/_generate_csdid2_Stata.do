* csdid 1.81 and csdid2 1.3 on csdid2_panel.csv (Stata 18 MP).
*   python tests/reference_parity/_fixtures/_generate_csdid2_data.py
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_csdid2_Stata.do
* Each case runs once per aggregation. csdid2_Stata_cases.csv holds the
* command lines, which the test hands to sp.from_stata;
* csdid2_Stata.csv holds every coefficient with its standard error.
* Samples: all rows; unbal = the rows with held == 1; nonever = without the
* never-treated units.
version 18
clear all
set type double
set linesize 200
local dir "tests/reference_parity/_fixtures"
which csdid
which csdid2
file open C using "`dir'/csdid2_Stata_cases.csv", write replace
file write C "case|sample|command" _n
file open F using "`dir'/csdid2_Stata.csv", write replace
file write F "case,agg,term,b,se" _n

program define onecase
    args name sample command
    file write C "`name'|`sample'|`command'" _n
    preserve
    if "`sample'" == "unbal" qui keep if held == 1
    if "`sample'" == "nonever" qui drop if g == 0
    foreach agg in attgt simple group calendar event {
        ereturn clear
        qui `command' agg(`agg')
        matrix b = e(b)
        matrix V = e(V)
        local terms : colfullnames b
        forvalues j = 1/`=colsof(b)' {
            local term : word `j' of `terms'
            file write F "`name',`agg',`term'," %24.16e (b[1, `j']) "," %24.16e (sqrt(V[`j', `j'])) _n
        }
    }
    restore
end

import delimited using "`dir'/csdid2_panel.csv", clear asdouble
local id "ivar(id) time(t) gvar(g)"
local rc "time(t) gvar(g)"

onecase dripw        all     "csdid2 y x, `id'"
onecase nocov        all     "csdid2 y, `id'"
onecase twocov       all     "csdid2 y x4 z, `id'"
onecase drimp        all     "csdid2 y x, `id' method(drimp)"
onecase reg          all     "csdid2 y x, `id' method(reg)"
onecase stdipw       all     "csdid2 y x, `id' method(stdipw)"
onecase short        all     "csdid2 y x, `id' short"
onecase notyet       all     "csdid2 y x, `id' notyet"
onecase shortnotyet  all     "csdid2 y x, `id' short notyet method(drimp)"
onecase cluster      all     "csdid2 y x, `id' cluster(c)"
onecase missing      all     "csdid2 y x, ivar(id) time(t) gvar(gm)"
onecase weightreg    all     "csdid2 y x [pw=w], `id' method(reg)"
onecase weightnocov  all     "csdid2 y [pw=w], `id'"
onecase unbal        unbal   "csdid2 y x, `id'"
onecase unbalnotyet  unbal   "csdid2 y x, `id' notyet cluster(c)"
onecase unbalweight  unbal   "csdid2 y x [pw=w], `id' method(stdipw)"
onecase nonever      nonever "csdid2 y x, `id'"
onecase rcdripw      all     "csdid2 y x, `rc'"
onecase rcstdipw     all     "csdid2 y x, `rc' method(stdipw) cluster(c)"
* csdid2 has standard errors of its own in the next four
onecase rcnocov      all     "csdid2 y, `rc'"
onecase rcreg        all     "csdid2 y x, `rc' method(reg)"
onecase weightdripw  all     "csdid2 y x [pw=w], `id'"
* and csdid gives StatsPAI's
onecase v1rcnocov    all     "csdid y, `rc' long2"
onecase v1rcreg      all     "csdid y x, `rc' method(reg) long2"
onecase v1weight     all     "csdid y x [iw=w], `id' long2"
* csdid: the same sample rules behind parity='stata'
onecase v1           all     "csdid y x, `id'"
onecase v1long2      all     "csdid y x4 z, `id' long2"
onecase v1notyet     all     "csdid y x, `id' notyet"
onecase v1asinr      all     "csdid y x, `id' notyet asinr"
onecase v1ipw        all     "csdid y x, `id' method(ipw) long2"
onecase v1missing    all     "csdid y x, ivar(id) time(t) gvar(gm) cluster(c)"
onecase v1unbal      unbal   "csdid y x, `id' long2"
onecase v1nonever    nonever "csdid y x, `id' long2"
onecase v1rc         all     "csdid y x, `rc'"
file close C
file close F
