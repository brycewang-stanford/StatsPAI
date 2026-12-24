* Stata drdid / reghdfe on the paper gallery's data with every generated
* covariate in double precision. The runs in data/did_paper_gallery.json built
* them with plain -gen-, which stores float.
* Prepare the working directory with did_paper_gallery_prepare.py, then
*   stata-mp -b do tests/external_parity/did_paper_gallery_double.do WORKDIR
args work
version 18
clear all
set processors 1
set type double
tempname fh
file open `fh' using "tests/external_parity/data/did_paper_gallery_double_Stata.csv", write replace
file write `fh' "panel,sample,design,spec,estimator,att,se" _n

import delimited using "`work'/lalonde.csv", clear asdouble
gen u74 = re74 == 0
gen age2 = age^2
gen age3 = age^3 / 1000
gen educ2 = educ^2
gen educ_re74 = educ * re74
gen mar_re74 = married * re74
gen mar_u74 = married * u74
local x_lin "age educ black married nodegree hisp re74"
local x_dw "`x_lin' u74 age2 age3 educ2 educ_re74"
local x_adw "`x_dw' mar_re74 mar_u74"
gen byte s_lalonde = sample == 1
gen byte s_dw = sample == 1 & dwincl == 1
gen byte s_era = sample == 1 & early_ra == 1
local e_dr_trad dripw
local e_dr_imp drimp
local e_or_did reg
local e_ipw_abadie ipw
local e_ipw_did stdipw
foreach s in lalonde dw era {
    foreach design in evalbias trt_vs_cps {
        local arm = "`design'" == "trt_vs_cps"
        preserve
        quietly keep if (s_`s' & treated == `arm') | sample == 2
        local specs = cond(`arm', "lin", "lin dw adw")
        foreach spec of local specs {
            foreach e in dr_trad dr_imp or_did ipw_abadie ipw_did {
                quietly drdid re `x_`spec'', ivar(id) time(year) tr(experimental) `e_`e''
                matrix b = e(b)
                matrix V = e(V)
                file write `fh' "lalonde,`s',`design',`spec',`e'," %24.16e (b[1,1]) "," %24.16e (sqrt(V[1,1])) _n
            }
        }
        restore
    }
}

import delimited using "`work'/jel.csv", clear asdouble
gen byte Treat = treat_year == 2014
local covs "perc_female perc_white perc_hispanic unemp_rate poverty_rate median_income"
gen byte D = Treat == 1 & year == 2014
quietly reghdfe crude_rate_20_64 D `covs' [aw = set_wt], absorb(county_code year) vce(cluster county_code)
file write `fh' "jel,2x2,,varying,twfe_xt_weighted," %24.16e (_b[D]) "," %24.16e (_se[D]) _n
foreach x of local covs {
    bysort county_code (year): replace `x' = `x'[1]
}
foreach e in reg ipw dr {
    local opt = cond("`e'" == "reg", "reg", cond("`e'" == "ipw", "stdipw", "dripw"))
    quietly drdid crude_rate_20_64 `covs' [iw = set_wt], ivar(county_code) time(year) tr(Treat) `opt' pscoretrim(0.995)
    matrix b = e(b)
    matrix V = e(V)
    file write `fh' "jel,2x2,,baseline,`e'," %24.16e (b[1,1]) "," %24.16e (sqrt(V[1,1])) _n
}
file close `fh'
