* ---------------------------------------------------------------------------
* Stata p-values and confidence limits for the treatment-effect family
* (tests/reference_parity/test_intervals_te_parity.py): teffects ipw / aipw /
* psmatch / nnmatch. Official commands only (Stata 18).
* Run from this directory:  stata-mp -b do _generate_intervals_te.do
* Reads teffects_design_data.csv, aipw_outcome_models_data.csv,
* psm_options_data.csv. Writes intervals_te_Stata.csv.
*
* psmatch2 and atts have no rows: they print a t statistic and neither a
* p-value nor limits.
* ---------------------------------------------------------------------------
version 18
clear all
set more off
set processors 1
set type double
run _intervals_dump.do
iv_open "intervals_te_Stata.csv"

* aipw refuses [pw=]; [iw=w] with one observation per cluster is the
* sampling-weight sandwich (see _generate_teffects_design_stata.do)
import delimited "teffects_design_data.csv", clear asdouble
local X x1 x2 x3
iv_run aipw_plain           teffects aipw (y `X') (d `X'), ate
iv_run aipw_weights         teffects aipw (y `X') (d `X') [iw=w], ate vce(cluster id)
iv_run aipw_cluster         teffects aipw (y `X') (d `X'), ate vce(cluster g)
iv_run aipw_weights_cluster teffects aipw (y `X') (d `X') [iw=w], ate vce(cluster g)
foreach s in ate atet {
    iv_run ipw_`s'_plain           teffects ipw (y) (d `X'), `s'
    iv_run ipw_`s'_probit          teffects ipw (y) (d `X', probit), `s'
    iv_run ipw_`s'_weights         teffects ipw (y) (d `X') [pw=w], `s'
    iv_run ipw_`s'_cluster         teffects ipw (y) (d `X'), `s' vce(cluster g)
    iv_run ipw_`s'_weights_cluster teffects ipw (y) (d `X') [pw=w], `s' vce(cluster g)
}

import delimited "aipw_outcome_models_data.csv", clear asdouble
gen long id = _n
foreach om in logit probit poisson {
    local yv = cond("`om'" == "poisson", "yc", "yb")
    iv_run aipw_`om'_plain   teffects aipw (`yv' `X', `om') (d `X')
    iv_run aipw_`om'_weights teffects aipw (`yv' `X', `om') (d `X') [iw=w], vce(cluster id)
    iv_run aipw_`om'_cluster teffects aipw (`yv' `X', `om') (d `X'), vce(cluster g)
}

* matching: every option combination sp.match is compared on
import delimited "psm_options_data.csv", clear asdouble
gen byte pos = x4 > 0
local X x1 x2 x3 x4
tempfile base
save `base'
foreach s in atet ate {
    foreach k in 1 3 10 {
        use `base', clear
        iv_run psmatch_`s'_nn`k' teffects psmatch (y) (d `X', logit), `s' nneighbor(`k')
    }
    use `base', clear
    iv_run psmatch_`s'_cal teffects psmatch (y) (d `X', logit), `s' caliper(0.2)
    use `base', clear
    iv_run nnmatch_`s' teffects nnmatch (y `X') (d), `s'
    use `base', clear
    iv_run nnmatch_`s'_biasadj teffects nnmatch (y `X') (d), `s' biasadj(`X')
    use `base', clear
    iv_run nnmatch_`s'_ivariance_nn3 teffects nnmatch (y `X') (d), `s' metric(ivariance) nneighbor(3)
    use `base', clear
    iv_run nnmatch_`s'_euclidean teffects nnmatch (y `X') (d), `s' metric(euclidean)
    use `base', clear
    iv_run nnmatch_`s'_iid teffects nnmatch (y `X') (d), `s' vce(iid)
    use `base', clear
    iv_run nnmatch_`s'_vnn3 teffects nnmatch (y `X') (d), `s' vce(robust, nn(3))
    use `base', clear
    iv_run nnmatch_`s'_vnn4 teffects nnmatch (y `X') (d), `s' vce(robust, nn(4))
    use `base', clear
    iv_run nnmatch_`s'_nn4_vnn3 teffects nnmatch (y `X') (d), `s' nneighbor(4) vce(robust, nn(3))
    use `base', clear
    iv_run nnmatch_`s'_nn5 teffects nnmatch (y `X') (d), `s' nneighbor(5)
    use `base', clear
    iv_run nnmatch_`s'_exact teffects nnmatch (y `X') (d), `s' ematch(pos) biasadj(x1 x2)
    use `base', clear
    iv_run nnmatch_`s'_nn2_biasadj teffects nnmatch (y `X') (d), `s' nneighbor(2) biasadj(x1 x2)
}
use `base', clear
iv_run nnmatch_atet_nn4_cal teffects nnmatch (y `X') (d), atet nneighbor(4) caliper(3)
use `base', clear
iv_run nnmatch_ate_cal teffects nnmatch (y `X') (d), ate caliper(3)
file close IV
