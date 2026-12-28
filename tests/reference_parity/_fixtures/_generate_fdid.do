* Forward difference-in-differences of Stata fdid (Greathouse, 1.0.2), called as a
* black box, on california_prop99.csv with three choices of outcome, unit and year.
* From the repository root:
*   stata-mp -b do tests/reference_parity/_fixtures/_generate_fdid.do
* Writes fdid_Stata.csv. The package goes into a temporary folder, never into PLUS.
version 18
set type double
local ado "`c(tmpdir)'/ado_fdid"
cap mkdir "`ado'"
sysdir set PLUS "`ado'"
foreach p in sdid sdid_event {
    ssc install `p', replace
}
net install fdid, replace from("https://raw.githubusercontent.com/jgreathouse9/FDIDTutorial/main")
which fdid
tempname fh
file open `fh' using "tests/reference_parity/_fixtures/fdid_Stata.csv", write replace text
file write `fh' "outcome,unit,start,att,se,ll,ul,r2,donors" _n
foreach cell in "cigsale California 1989" "cigsale Nevada 1984" "retprice Georgia 1981" {
    gettoken y rest : cell
    gettoken unit start : rest
    local start = trim("`start'")
    import delimited using "src/statspai/datasets/data/california_prop99.csv", clear asdouble
    encode state, gen(id)
    gen byte treat = state == "`unit'" & year >= `start'
    xtset id year
    fdid `y', treated(treat) unitnames(state)
    matrix r = e(results)
    local u = subinstr("`e(U)'", ", ", ";", .)
    file write `fh' "`y',`unit',`start'"
    foreach j in 1 3 5 6 7 {
        file write `fh' "," %23.16e (r[1,`j'])
    }
    file write `fh' `","`u'""' _n
}
file close `fh'
