* stackedev 1.0 (with reghdfe 6.12.3) on stacked_did_stackedev.csv, one line
* per case of tests/reference_parity/test_stackedev_translation_Stata_parity.py.
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_stackedev_translation_Stata.do
* stackedev replaces the data in memory by the stacked rows, so each case
* starts from the prepared panel again. stackedev_translation_Stata_cases.csv
* holds the command lines, which the test hands to sp.stata.
version 18
clear all
set type double
set linesize 200
local dir "tests/reference_parity/_fixtures"
which stackedev
file open C using "`dir'/stackedev_translation_Stata_cases.csv", write replace
file write C "case|command" _n
file open F using "`dir'/stackedev_translation_Stata.csv", write replace
file write F "case,term,b,se" _n

program define onecase
    args name command again
    file write C "`name'|`command'" _n
    preserve
    qui `command'
    if "`again'" == "again" qui `command'
    matrix b = e(b)
    matrix V = e(V)
    local terms : colfullnames b
    forvalues j = 1/`=colsof(b)' {
        local term : word `j' of `terms'
        file write F "`name',`term'," %24.16e (b[1, `j']) "," %24.16e (sqrt(V[`j', `j'])) _n
    }
    file write F "`name',N_df," (e(N)) "," (e(df_r)) _n
    qui count
    file write F "`name',rows," (r(N)) ",0" _n
    restore
end

import delimited using "`dir'/stacked_did_stackedev.csv", clear asdouble
* the lines below are the ones the test runs through sp.stata as well
do "`dir'/stackedev_translation_prepare.do"

local events F5event F4event F3event F2event L0event L1event L2event L3event L4event
local base cohort(co) time(year) never_treat(never) unit_fe(id)
local o `base' clust_unit(id)
onecase events     "stackedev y `events', `o'"
onecase covariate  "stackedev y `events', `o' covariates(x)"
onecase interact   "stackedev y `events', `o' covariates(x) interact_cov(yes)"
onecase otherfe    "stackedev y `events', `o' other_fe(st#year)"
onecase coarse     "stackedev y `events', `base' clust_unit(st)"
onecase single     "stackedev y D, `o'"
onecase slopes     "stackedev y D D2, `o' covariates(x i.st#c.x)"
onecase ifin       "stackedev y D if year > 2012 in 1/300, `o'"
onecase aweight    "stackedev y D [aw=w], `o'"
onecase fweight    "stackedev y D [fw=w], `o'"
onecase twice      "stackedev y D, `o'" again
onecase fewnever   "stackedev y D, cohort(co) time(year) never_treat(n2) unit_fe(id) clust_unit(id)"
onecase both       "stackedev y D, cohort(c2) time(year) never_treat(never) unit_fe(id) clust_unit(id)"
onecase always     "stackedev y D, cohort(c3) time(year) never_treat(never) unit_fe(id) clust_unit(id)"
onecase gaps       "stackedev y D, `o' covariates(x2)"
onecase zero       "stackedev y D, `base' clust_unit(neg)"
onecase collide    "stackedev y D, `base' clust_unit(swap)"
onecase misscl     "stackedev y D, `base' clust_unit(cm)"
onecase missunit   "stackedev y D, cohort(co) time(year) never_treat(never) unit_fe(cm) clust_unit(id)"
file close C
file close F
