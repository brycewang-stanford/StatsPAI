* Bootstrap standard errors of sqreg in Stata 18 under 15 seeds, 1,000
* replications each, on the two cross sections of stata_five_data.csv. Their
* mean is the reference of test_sqreg_standard_errors: a single run has a
* sampling error of 2-3%. Run from this directory (about 20 minutes):
*   stata -b do _generate_stata_sqreg_seeds.do
version 18
clear all
file open refs using stata_sqreg_seeds_Stata.csv, write replace text
file write refs "gap;seed;term;se" _n
forvalues g = 0/1 {
    import delimited using stata_five_data.csv, clear asdouble case(preserve)
    quietly keep if gap == `g' & kind == "cs"
    forvalues s = 1001/1015 {
        set seed `s'
        quietly sqreg y x1 x2, quantiles(.25 .5 .75) reps(1000)
        matrix V = e(V)
        local terms : colfullnames V
        local j = 0
        foreach c of local terms {
            local ++j
            local v = trim(string(sqrt(V[`j', `j']), "%21.17g"))
            file write refs "`g';`s';`c';`v'" _n
        }
    }
}
file close refs
