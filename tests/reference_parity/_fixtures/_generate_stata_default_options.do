* Numbers Stata 18 prints at ITS defaults for commands whose StatsPAI default
* differs on purpose.  Read by test_stata_default_options_parity.py.
* Run in a scratch folder that holds stata_default_options_data.csv.
version 18
set processors 2
clear all
set type double
import delimited using stata_default_options_data.csv, clear asdouble case(preserve)
tempname h
file open `h' using stata_default_options.csv, write replace
file write `h' "key,value" _n
program define put
    args h key value
    file write `h' `"`key',"' %24.16g (`value') _n
end
put `h' stata_version c(stata_version)

xtset id t
xtreg y x1 x2, be
put `h' be_N e(N)
put `h' be_N_g e(N_g)
put `h' be_b_x1 _b[x1]
put `h' be_se_x1 _se[x1]
xtreg y x1 x2, fe vce(cluster id)
put `h' fe_se_x1 _se[x1]
xtreg y x1 x2, re vce(cluster id)
put `h' re_se_x1 _se[x1]
xtpoisson count x1 x2, fe
put `h' xtpoisson_b_x1 _b[x1]
put `h' xtpoisson_se_x1 _se[x1]
put `h' xtpoisson_N e(N)

ivregress 2sls yiv x2 (d = z)
put `h' iv_b_d _b[d]
put `h' iv_se_d _se[d]

regress y x1 x2
estat hettest
put `h' hettest_chi2 r(chi2)
put `h' hettest_p r(p)
estat hettest x2
put `h' hettest_x2_chi2 r(chi2)
estat hettest, rhs
put `h' hettest_rhs_chi2 r(chi2)
estat ovtest
put `h' ovtest_F r(F)
put `h' ovtest_df r(df)
put `h' ovtest_df_r r(df_r)
estat ic
matrix S = r(S)
put `h' ols_ll S[1,3]
put `h' ols_aic S[1,5]
put `h' ols_bic S[1,6]

foreach f in gamma igaussian {
    local dep = cond("`f'" == "gamma", "cost", "igcost")
    glm `dep' x1 x2, family(`f') link(log)
    put `h' `f'_b_x1 _b[x1]
    put `h' `f'_ll e(ll)
    put `h' `f'_eaic e(aic)
    estat ic
    matrix S = r(S)
    put `h' `f'_aic S[1,5]
    put `h' `f'_bic S[1,6]
    glm `dep' x1 x2 [fweight=fw], family(`f') link(log)
    put `h' `f'_fw_ll e(ll)
    estat ic
    matrix S = r(S)
    put `h' `f'_fw_aic S[1,5]
    put `h' `f'_fw_bic S[1,6]
    glm `dep' x1 x2 [aweight=fw], family(`f') link(log)
    put `h' `f'_aw_ll e(ll)
}

sureg (a: y x1 x2) (b: yiv d x2)
local names : colfullnames e(b)
file write `h' `"sureg_names,"`names'""' _n
put `h' sureg_a_cons [a]_cons
put `h' sureg_b_cons_se [b]_se[_cons]
biprobit (owns = x1 x2) (rents = x2)
local names : colfullnames e(b)
file write `h' `"biprobit_names,"`names'""' _n
put `h' biprobit_b_owns_x1 [owns]_b[x1]
put `h' biprobit_se_rents_x2 [rents]_se[x2]

stset time, failure(cause==1)
stcox x1 x2, nohr vce(robust)
put `h' cox_se_x1 _se[x1]
stcrreg x1 x2, compete(cause==2) noshr
put `h' crr_se_x1 _se[x1]

power twoproportions .05 .1, power(.9)
put `h' power_N r(N)
power twoproportions .05 .1, power(.9) nratio(2)
put `h' power_N_ratio2 r(N)
power twoproportions .05 .1, power(.9) nfractional
put `h' power_N_fractional r(N)
file close `h'
