* ranksum and signrank with the option exact (Stata 18 MP), for sp.ranksum and
* sp.signrank. Reads rank_options_data.csv written by _generate_rank_options.R
version 18
clear all
import delimited using rank_options_data.csv, clear varnames(1) case(preserve) asdouble
tempname h
file open `h' using rank_options_Stata.csv, write replace
file write `h' "id,z,p,p_exact,p_l_exact,p_u_exact" _n
foreach id in small ties mid tiesmid wide {
    quietly ranksum y if id == "`id'", by(g) exact
    file write `h' "`id'," %21.17g (r(z)) "," %21.17g (r(p)) "," %21.17g (r(p_exact)) "," %21.17g (r(p_l_exact)) "," %21.17g (r(p_u_exact)) _n
}
foreach id in psmall pties pwide pmid pones {
    quietly signrank y = x if id == "`id'", exact
    file write `h' "`id'," %21.17g (r(z)) "," %21.17g (r(p)) "," %21.17g (r(p_exact)) "," %21.17g (r(p_l_exact)) "," %21.17g (r(p_u_exact)) _n
}
file close `h'
