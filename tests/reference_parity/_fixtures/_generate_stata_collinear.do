* Which columns Stata 18 `regress' omits from a collinear design, and the
* coefficient and standard error of d.  Read by test_stata_collinear_parity.py.
* Run in a scratch folder that holds stata_collinear_data.csv.
version 18
set processors 2
clear all
import delimited using stata_collinear_data.csv, clear asdouble case(preserve)
tempname h
file open `h' using stata_collinear.csv, write replace
file write `h' "design;options;omitted;b;se;df_r" _n
program define fitdesign
    args h x opts
    quietly regress y d `x' `opts'
    local om
    foreach v of local x {
        if _b[`v'] == 0 & _se[`v'] == 0 local om `om' `v'
    }
    file write `h' `"`x';`opts';`om';"' %22.0g (_b[d]) ";" %22.0g (_se[d]) ";" (e(df_r)) _n
end
fitdesign `h' "x1 x2 s1"
fitdesign `h' "s1 x2 x1"
fitdesign `h' "x1 x2 x3 x4 s1 s2 s3"
fitdesign `h' "s3 x4 s2 x2 s1 x3 x1"
fitdesign `h' "x1 tiny x2 x3"
fitdesign `h' "tiny x2 x3 s3 x4"
fitdesign `h' "x1 x2 near_in"
fitdesign `h' "x1 x2 near_out"
fitdesign `h' "near_out x1 x2 x3 s2 x4"
fitdesign `h' "x1 x2 x3 x4 s1 s2 s3" "[aw=w]"
fitdesign `h' "s3 x4 s2 x2 s1 x3 x1" ", vce(cluster c)"
fitdesign `h' "x1 x2 x3 x4 s1 s2 s3" ", noconstant"
fitdesign `h' "g0 g1 g2 g3 x1 x2 s1"
file close `h'
